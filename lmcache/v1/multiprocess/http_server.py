# SPDX-License-Identifier: Apache-2.0
# Standard
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import TypedDict
import argparse
import asyncio
import contextlib
import dataclasses
import ssl

# Third Party
from fastapi import FastAPI, HTTPException
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send
import httpx
import uvicorn

# First Party
from lmcache import torch_dev
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.config import (
    StorageManagerConfig,
    add_storage_manager_args,
    l1_exposes_single_memory_region,
    parse_args_to_config,
)
from lmcache.v1.mp_coordinator.cache_events import (
    maybe_create_cache_event_subscriber,
)
from lmcache.v1.mp_coordinator.registrar import keep_registered
from lmcache.v1.mp_observability.config import (
    ObservabilityConfig,
    add_observability_args,
    parse_args_to_observability_config,
)
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.otel_init import shutdown_grpc_otel_metrics
from lmcache.v1.mp_observability.trace.lifecycle import EVENTS_LEVEL
from lmcache.v1.multiprocess.config import (
    DEFAULT_COORDINATOR_CONFIG,
    CoordinatorConfig,
    HTTPFrontendConfig,
    MPServerConfig,
    P2PConfig,
    add_coordinator_args,
    add_http_frontend_args,
    add_mp_server_args,
    add_p2p_args,
    parse_args_to_coordinator_config,
    parse_args_to_http_frontend_config,
    parse_args_to_mp_server_config,
)
from lmcache.v1.multiprocess.http_api_registry import (
    HTTPAPIRegistry,
)
from lmcache.v1.multiprocess.http_apis.dependencies import build_context
from lmcache.v1.multiprocess.http_apis.error_handlers import register_error_handlers
from lmcache.v1.multiprocess.http_auth import (
    HTTPAuthenticationConfig,
    HTTPAuthenticationMiddleware,
)
from lmcache.v1.multiprocess.http_reconfigure import ReconfigureInstanceMiddleware
from lmcache.v1.multiprocess.mp_runtime_plugin_launcher import (
    MPRuntimePluginLauncher,
)
from lmcache.v1.multiprocess.server import run_cache_server

logger = init_logger(__name__)


# Module-level config holders, set by run_http_server() before FastAPI startup.
# Stored in a dict so the lifespan closure captures the mutable container.
_configs: dict = {}


def _with_p2p_write_policies(
    storage_manager_config: StorageManagerConfig,
    p2p_config: P2PConfig,
) -> StorageManagerConfig:
    """Pick the L2 policies of a server that stores objects into its peers.

    Args:
        storage_manager_config: The storage manager configuration as parsed.
        p2p_config: P2P configuration with writes enabled.

    Returns:
        The configuration with the ``p2p`` store policy and the ``skip_l1``
        prefetch policy, each replacing a policy that was ``default``. A
        policy that was chosen explicitly is kept.
    """
    store_policy = storage_manager_config.store_policy
    prefetch_policy = storage_manager_config.prefetch_policy
    if store_policy in ("default", "p2p"):
        l1_config = storage_manager_config.l1_manager_config
        eviction = l1_config.eviction or storage_manager_config.eviction_config
        if (
            eviction.eviction_policy != "noop"
            and p2p_config.write_l1_usage_threshold >= eviction.trigger_watermark
        ):
            logger.warning(
                "--p2p-write-l1-usage-threshold (%s) is not below the L1 "
                "eviction trigger watermark (%s): local eviction will discard "
                "objects before they are stored into a peer",
                p2p_config.write_l1_usage_threshold,
                eviction.trigger_watermark,
            )
        store_policy = "p2p"
    else:
        logger.warning(
            "P2P writes are enabled with store policy %r: it decides which "
            "objects go to peers, and --p2p-write-l1-usage-threshold does not "
            "apply",
            store_policy,
        )

    # An object read back from a peer must not stay in the local L1: the
    # copies would fill it and evict objects that live nowhere else.
    if prefetch_policy == "default":
        prefetch_policy = "skip_l1"
    elif prefetch_policy != "skip_l1":
        logger.warning(
            "P2P writes are enabled with prefetch policy %r: objects read "
            "back from a peer may stay in the local L1 and evict objects "
            "that are stored nowhere else",
            prefetch_policy,
        )

    logger.info(
        "P2P writes are enabled: using store policy %r and prefetch policy %r",
        store_policy,
        prefetch_policy,
    )
    return dataclasses.replace(
        storage_manager_config,
        store_policy=store_policy,
        prefetch_policy=prefetch_policy,
    )


# ----------------------------
# FastAPI lifespan for initialization and cleanup
# ----------------------------
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """
    Manage the lifecycle of the LMCache HTTP server.

    On startup: Initialize the selected request server and cache engine.
    On shutdown: Clean up request server and cache engine resources.
    """
    # Startup
    logger.info(
        "Starting LMCache HTTP server... (accelerator available: %s)",
        torch_dev.is_available(),
    )
    mp_config = _configs["mp"]
    coordinator_config = _configs.get("coordinator") or DEFAULT_COORDINATOR_CONFIG

    result = run_cache_server(
        mp_config=mp_config,
        storage_manager_config=_configs["storage_manager"],
        obs_config=_configs["observability"],
        return_engine=True,
        start_prometheus_http_server=False,
        coordinator_config=coordinator_config,
    )
    assert result is not None, "run_cache_server returned None with return_engine=True"
    request_server, engine = result

    # Launch runtime plugins if configured. Plugins receive the full
    # server config (including HTTP host/port) via the
    # LMCACHE_RUNTIME_PLUGIN_CONFIG environment variable.
    plugin_launcher = None
    if mp_config.runtime_plugin_config.locations:
        extra_kwargs = {}
        http_config = _configs.get("http")
        if http_config is not None:
            extra_kwargs["http_config"] = http_config
        plugin_launcher = MPRuntimePluginLauncher(
            runtime_plugin_config=mp_config.runtime_plugin_config,
            mp_config=mp_config,
            storage_manager_config=_configs["storage_manager"],
            obs_config=_configs["observability"],
            **extra_kwargs,
        )
        plugin_launcher.launch_plugins()

    app.state.request_server = request_server
    app.state.engine = engine
    # Typed per-app context the cache handlers resolve via ``get_context``
    # (built now that the engine is ready).
    app.state.context = build_context(engine)
    app.state.plugin_launcher = plugin_launcher

    # Optionally register this server with an MP coordinator (enabled when
    # coordinator config has a URL). A generic HTTP client sends the requests;
    # the keep_registered task registers, heartbeats, and deregisters on
    # shutdown. Best-effort: failures are logged and retried, never fatal.
    http_config = _configs.get("http")
    coordinator_client = None
    coordinator_registration_task = None
    if coordinator_config.url and http_config is not None:
        # Present the shared fleet key when one is configured, so registration
        # and heartbeats pass a coordinator that enforces authentication.
        # First Party
        from lmcache.v1.transport.auth import (
            request_client_auth_headers,
        )

        coordinator_client = httpx.AsyncClient(
            timeout=10.0,
            headers=request_client_auth_headers(mp_config.api_key_files),
        )
        # Canonical id resolved by run_cache_server above; shared with
        # the OTel service.instance.id so membership matches metrics/traces.
        coordinator_registration_task = asyncio.create_task(
            keep_registered(
                coordinator_client,
                coordinator_config.url,
                http_port=http_config.http_port,
                instance_id=mp_config.instance_id,
                advertise_ip=coordinator_config.advertise_ip,
                heartbeat_interval=coordinator_config.heartbeat_interval,
                p2p_advertised_url=mp_config.p2p_config.advertise_url,
                mq_port=engine.mq_port,
                on_registered=engine.storage_manager.publish_capacity,
                chunk_size=engine.context.default_chunk_size,
            )
        )
    # Optionally emit cache events: to the coordinator, to an events-level
    # trace file, or both.
    subscriber = maybe_create_cache_event_subscriber(
        mp_config,
        http_config,
        coordinator_config,
        mq_port=engine.mq_port,
    )
    if subscriber is not None:
        get_event_bus().register_subscriber(subscriber)

    app.state.coordinator_client = coordinator_client
    app.state.coordinator_registration_task = coordinator_registration_task

    logger.info("LMCache HTTP server initialized")

    yield

    # Shutdown
    logger.info("Shutting down LMCache HTTP server...")
    launcher = getattr(app.state, "plugin_launcher", None)
    if launcher is not None:
        launcher.stop_plugins()
    # Stop the bus, which flushes the last cache events, before deregistering:
    # the coordinator fences our L1 then, and nothing fences what arrives after.
    get_event_bus().stop()
    coordinator_registration_task = getattr(
        app.state, "coordinator_registration_task", None
    )
    if coordinator_registration_task is not None:
        coordinator_registration_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await coordinator_registration_task
    coordinator_client = getattr(app.state, "coordinator_client", None)
    if coordinator_client is not None:
        await coordinator_client.aclose()
    request_server.close()
    engine.close()
    shutdown_grpc_otel_metrics()
    logger.info("LMCache HTTP server stopped")


class _TLSOptions(TypedDict, total=False):
    """Uvicorn keyword arguments supplied only for an HTTPS listener."""

    ssl_certfile: str
    ssl_keyfile: str | None
    ssl_ca_certs: str | None
    ssl_cert_reqs: ssl.VerifyMode


class _JSONRequestMiddleware:
    """Check JSON media types and count bytes as FastAPI reads the body."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not scope["path"].startswith(
            ("/cache/", "/quota/", "/reconfigure/")
        ):
            await self.app(scope, receive, send)
            return

        media_type = (
            Headers(scope=scope)
            .get("content-type", "")
            .partition(";")[0]
            .strip()
            .lower()
        )
        is_json = media_type == "application/json" or (
            media_type.startswith("application/") and media_type.endswith("+json")
        )
        received = 0

        async def receive_json() -> Message:
            nonlocal received
            message = await receive()
            chunk = message.get("body", b"")
            if chunk and not is_json:
                raise HTTPException(415, "Expected an application/json body")
            received += len(chunk)
            if received > 16 * 1024 * 1024:
                raise HTTPException(413, "JSON body exceeds 16 MiB")
            return message

        await self.app(scope, receive_json, send)


app = FastAPI(title="LMCache HTTP API", version="1.0.0", lifespan=lifespan)
app.state.http_authentication = HTTPAuthenticationConfig()
app.add_middleware(_JSONRequestMiddleware)
app.add_middleware(ReconfigureInstanceMiddleware)
app.add_middleware(HTTPAuthenticationMiddleware)

# Automatically discover and register all HTTP API endpoints
registry = HTTPAPIRegistry(app)
registry.register_all_apis()

# Map cache-control domain errors to HTTP responses centrally, so routes need
# no try/except (auto-discovery finds routers, not exception handlers).
register_error_handlers(app)


def run_http_server(
    http_config: HTTPFrontendConfig,
    mp_config: MPServerConfig,
    storage_manager_config: StorageManagerConfig,
    obs_config: ObservabilityConfig,
    coordinator_config: CoordinatorConfig,
    http_authentication: HTTPAuthenticationConfig | None = None,
) -> None:
    """
    Run the LMCache HTTP server with an integrated MP request server.

    Args:
        http_config: Configuration for the HTTP frontend
        mp_config: Configuration for the multiprocess request server
        storage_manager_config: Configuration for the storage manager
        obs_config: Configuration for the observability stack
        coordinator_config: Configuration for MP coordinator registration
            (an empty URL disables registration)
        http_authentication: Bearer API keys accepted by the HTTP frontend.
            ``None`` leaves authentication disabled.

    Raises:
        ValueError: If P2P is enabled without a coordinator URL, or with an L1
            tier that is not a single registerable memory region; if P2P
            writes are enabled without P2P; or if
            coordinator event reporting or ``--trace-level events`` is enabled
            with observability disabled (the cache-event stream rides the
            event bus).
    """
    if mp_config.p2p_config.enabled:
        if not coordinator_config.url:
            raise ValueError(
                "P2P requires a coordinator for peer discovery: set "
                "--coordinator-url (or LMCACHE_COORDINATOR_URL) when "
                "--p2p-advertise-url is set."
            )
        if not l1_exposes_single_memory_region(storage_manager_config):
            raise ValueError(
                "P2P requires a single L1 memory region the transfer channel "
                "can register; it is incompatible with GDS L1 (--gds-l1-path) "
                "and Device-DAX L1 (--l1-devdax-path), as well as managed "
                "DRAM (--l1-use-uvm)."
            )
    if mp_config.p2p_config.enable_write:
        if not mp_config.p2p_config.enabled:
            raise ValueError(
                "--enable-p2p-write requires P2P: set --p2p-advertise-url."
            )
        storage_manager_config = _with_p2p_write_policies(
            storage_manager_config, mp_config.p2p_config
        )
    if coordinator_config.event_reporting and not obs_config.enabled:
        raise ValueError(
            "--coordinator-event-reporting rides the observability event "
            "bus: remove --disable-observability to report cache events."
        )
    if obs_config.trace_level == EVENTS_LEVEL and not obs_config.enabled:
        raise ValueError(
            "--trace-level events records the cache-event stream, which rides "
            "the observability event bus: remove --disable-observability."
        )
    _configs["mp"] = mp_config
    _configs["storage_manager"] = storage_manager_config
    _configs["observability"] = obs_config
    _configs["http"] = http_config
    _configs["coordinator"] = coordinator_config
    app.state.configs = _configs
    app.state.http_authentication = http_authentication or HTTPAuthenticationConfig()

    tls_options: _TLSOptions = {}
    if http_config.ssl_certfile is not None:
        tls_options = _TLSOptions(
            ssl_certfile=http_config.ssl_certfile,
            ssl_keyfile=http_config.ssl_keyfile,
            ssl_ca_certs=http_config.ssl_ca_certs,
            ssl_cert_reqs=ssl.CERT_REQUIRED
            if http_config.require_client_cert
            else ssl.CERT_NONE,
        )
    config = uvicorn.Config(
        app=app,
        host=http_config.http_host,
        port=http_config.http_port,
        log_level=http_config.http_log_level,
        access_log=http_config.http_access_log,
        **tls_options,
    )
    server = uvicorn.Server(config)

    logger.info(
        "Starting LMCache HTTP server on %s://%s:%d",
        "https" if config.is_ssl else "http",
        http_config.http_host,
        http_config.http_port,
    )
    server.run()


def parse_args():
    parser = argparse.ArgumentParser(
        description="LMCache HTTP Server with integrated MP Cache Server"
    )
    add_http_frontend_args(parser)
    add_mp_server_args(parser)
    add_p2p_args(parser)
    add_storage_manager_args(parser)
    add_observability_args(parser)
    add_coordinator_args(parser)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    http_config = parse_args_to_http_frontend_config(args)
    mp_config = parse_args_to_mp_server_config(args)
    storage_manager_config = parse_args_to_config(args)
    obs_config = parse_args_to_observability_config(args)
    coordinator_config = parse_args_to_coordinator_config(args)
    http_authentication = HTTPAuthenticationConfig.from_sources(args.api_key_file)
    run_http_server(
        http_config=http_config,
        mp_config=mp_config,
        storage_manager_config=storage_manager_config,
        obs_config=obs_config,
        coordinator_config=coordinator_config,
        http_authentication=http_authentication,
    )
