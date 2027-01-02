# SPDX-License-Identifier: Apache-2.0
"""MPCacheServer compositor and unified cache server entry point."""

# Future
from __future__ import annotations

# Standard
from contextlib import ExitStack
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING
import argparse
import shutil
import signal
import sys
import time

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.usage_telemetry.l1_usage import InitializeL1Usage
from lmcache.usage_telemetry.l2_usage import InitializeL2ConnectorUsage
from lmcache.usage_telemetry.mp import InitializeMPUsageContext
from lmcache.usage_telemetry.mp_continuous import InitializeMPContinuousUsage
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemorySegment
from lmcache.v1.distributed.config import (
    L1MemoryManagerConfig,
    StorageManagerConfig,
    add_storage_manager_args,
    parse_args_to_config,
    with_shadow_l1,
)
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
)
from lmcache.v1.mp_observability.config import (
    ObservabilityConfig,
    add_observability_args,
    init_observability,
    parse_args_to_observability_config,
    resolve_grpc_metrics_enabled,
)
from lmcache.v1.mp_observability.event_bus import EventBus
from lmcache.v1.mp_observability.gc_monitor import (
    init_gc_monitor,
    shutdown_gc_monitor,
)
from lmcache.v1.mp_observability.otel_init import shutdown_grpc_otel_metrics
from lmcache.v1.mp_observability.trace import maybe_initialize_trace_recorder
from lmcache.v1.multiprocess.config import (
    DEFAULT_COORDINATOR_CONFIG,
    CoordinatorConfig,
    MPServerConfig,
    add_coordinator_args,
    add_mp_server_args,
    parse_args_to_coordinator_config,
    parse_args_to_mp_server_config,
)
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    ModuleBuildContext,
    discover_modules,
    modules_for_service,
    order_modules,
)
from lmcache.v1.multiprocess.ext_server_module import (
    build_server_module_router,
    load_server_module_classes,
)
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    choose_l1_engine,
    l1_registration,
    reset_l1_engine_choices,
)
from lmcache.v1.multiprocess.transport.base import RequestServer
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.ipc_policy import set_isolated_ipc

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.transport.grpc_impl.server_base import (
        GrpcMultiprocessServerBase,
    )

logger = init_logger(__name__)


class _WorkerSets:
    """Bind the local worker-set operations for the HTTP API."""

    def __init__(self, modules: list[EngineModule]) -> None:
        self._management = next(
            (m for m in modules if isinstance(m, ManagementModule)), None
        )
        self._transfers = [
            m
            for m in modules
            if isinstance(m, (LMCacheDrivenTransferModule, EngineDrivenTransferModule))
        ]

    def list_ids(self) -> list[str]:
        """List registered sets without refreshing heartbeats."""
        if self._management is None:
            raise RuntimeError("No ManagementModule registered")
        return self._management.list_worker_sets()

    def unregister(self, worker_set_id: str) -> None:
        """Remove current registrations after all workers in the set stop."""
        for module in self._transfers:
            module.unregister_kv_cache(worker_set_id=worker_set_id)


class MPCacheServer:
    """Compositor that assembles pluggable engine modules.

    Holds the shared :class:`MPCacheServerContext` and a list of
    :class:`EngineModule` instances.  Provides aggregated
    ``report_status()`` and ``close()`` across all modules.

    Args:
        context: The shared engine context.
        modules: Engine modules in construction and handler-registration order.
        p2p_server: Independent peer listener owned by this engine lifecycle.
    """

    def __init__(
        self,
        context: MPCacheServerContext,
        modules: list[EngineModule],
        p2p_server: GrpcMultiprocessServerBase | None = None,
    ) -> None:
        self._context = context
        self._modules = modules
        self.worker_sets = _WorkerSets(modules)
        self._p2p_server = p2p_server

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context."""
        return self._context

    @property
    def mq_port(self) -> int:
        """Return the independent peer listener port, or zero when disabled."""
        return self._p2p_server.bound_port if self._p2p_server is not None else 0

    def attach_p2p_server(self, p2p_server: GrpcMultiprocessServerBase) -> None:
        """Attach an already built peer listener; ``close`` then owns it."""
        self._p2p_server = p2p_server

    def report_status(self) -> dict:
        """Return an aggregated status dict from all modules.

        Returns:
            Combined status from the storage manager, engine metadata,
            and each module's ``report_status()`` output.
        """
        sm = self._context.storage_manager.report_status()
        status: dict = {
            "is_healthy": sm["is_healthy"],
            "engine_type": self.__class__.__name__,
            "chunk_size": self._context.default_chunk_size,
            "hash_algorithm": self._context.hash_algorithm_name,
            "active_sessions": self._context.session_manager.active_count(),
            "storage_manager": sm,
        }
        for module in self._modules:
            status.update(module.report_status())
        return status

    def close(self) -> None:
        """Close modules in reverse build order, then release shared resources."""
        if self._p2p_server is not None:
            self._p2p_server.close(wait=True)
        for module in reversed(self._modules):
            module.close()
        self._context.close()
        # Last: the modules' cache contexts and the storage manager's peer
        # adapters hold registrations on the transfer channel.
        reset_l1_engine_choices()
        delete_transfer_channel_context()
        logger.info("MPCacheServer closed")

    # HTTP-layer passthroughs lost in the engine refactor.

    @property
    def storage_manager(self) -> StorageManager:
        """Used by ``/quota/*``."""
        return self._context.storage_manager

    @property
    def cache_contexts(self) -> dict[int, BaseCacheContext] | None:
        """Used by ``/cache/checksums``; unwraps :class:`ContextEntry`."""
        for module in self._modules:
            if isinstance(module, LMCacheDrivenTransferModule):
                return {
                    i: e.cache_context
                    for i, e in module.context_entries_snapshot().items()
                }
        return None

    def clear(self, force: bool = False) -> None:
        """Used by ``/cache/clear``; delegates to :class:`ManagementModule`."""
        for module in self._modules:
            if isinstance(module, ManagementModule):
                module.clear(force=force)
                return
        raise RuntimeError("MPCacheServer.clear: no ManagementModule registered")


@dataclass(frozen=True)
class ServerBuildComponents:
    """Modules composed for one MP server instance."""

    modules: list[EngineModule]


def _build_module(
    module_cls: type[DiscoverableModule],
    build_ctx: ModuleBuildContext,
) -> None:
    """Run one module factory and register whatever it returns."""
    module = module_cls.create(build_ctx)
    if module is not None:
        build_ctx.register(module_cls, module)


def _build_modules(
    ctx: MPCacheServerContext,
    mp_config: MPServerConfig,
    coordinator_config: CoordinatorConfig,
) -> list[EngineModule]:
    """Assemble only engine modules based on configuration.

    Args:
        ctx: The shared engine context.
        mp_config: Server configuration determining which modules to load.
        coordinator_config: Coordinator connection used by the P2P controller
            for peer discovery.

    Returns:
        List of initialized engine modules.
    """
    return _build_server_components(ctx, mp_config, coordinator_config).modules


def _build_server_components(
    ctx: MPCacheServerContext,
    mp_config: MPServerConfig,
    coordinator_config: CoordinatorConfig,
) -> ServerBuildComponents:
    """Assemble the modules and transport registrars for one server.

    Modules are discovered by scanning ``lmcache.v1.multiprocess.modules``
    and built in dependency order (each module after the siblings referenced by
    its ``module_dependencies``). Close order is the reverse of build order,
    so a module is torn down before the dependencies it holds. ``deferred``
    modules are built after normal modules because they consume contributions
    collected during normal construction.
    """
    configured_external = load_server_module_classes(mp_config.server_modules)
    module_configs = {
        module_type: config for module_type, config in configured_external
    }
    external_modules = [module_type for module_type, _ in configured_external]
    builtin_modules = discover_modules()
    builtin_by_name = {
        module_type.module_name: module_type for module_type in builtin_modules
    }
    for external_module in external_modules:
        builtin_module = builtin_by_name.get(external_module.module_name)
        if builtin_module is not None and not issubclass(
            external_module, builtin_module
        ):
            raise ValueError(
                f"{external_module.__name__} uses built-in module name "
                f"{external_module.module_name!r}, but does not subclass "
                f"{builtin_module.__name__}."
            )
    external_names = {module_type.module_name for module_type in external_modules}
    module_classes = [
        *external_modules,
        *(
            module_type
            for module_type in builtin_modules
            if module_type.module_name not in external_names
        ),
    ]
    build_ctx = ModuleBuildContext(
        ctx,
        mp_config,
        coordinator_config,
        module_configs=module_configs,
    )
    known_modules = set(module_classes)

    for module_cls in order_modules(
        [cls for cls in module_classes if not cls.deferred], known_modules
    ):
        _build_module(module_cls, build_ctx)

    for module_cls in order_modules(
        [cls for cls in module_classes if cls.deferred], known_modules
    ):
        _build_module(module_cls, build_ctx)

    built_types = build_ctx.built_types
    modules = build_ctx.built
    plugin_router = build_server_module_router(ctx, modules)
    if plugin_router is not None:
        modules.append(plugin_router)

    module_details = [
        "%s(dependencies=[%s])"
        % (
            module_type.module_name,
            ", ".join(
                dependency.module_name for dependency in module_type.module_dependencies
            ),
        )
        for module_type in built_types
    ]
    if plugin_router is not None:
        module_details.append("server_module_router(internal)")
    logger.info(
        "Composed %d engine modules: %s",
        len(modules),
        "; ".join(module_details),
    )
    return ServerBuildComponents(modules=modules)


def _prepare_first_l1(
    mp_config: MPServerConfig, storage_manager_config: StorageManagerConfig
) -> None:
    """Check the first L1's transfer_engine and fit the L1's memory to it.

    An engine that registers the L1 itself gets plain memory, allocated at
    once. Such an L1 has no host/device copies and no SHM segment, and the
    blend engine copies between L1 host memory and the device outside the
    transfer engines.

    Raises:
        ValueError: If the L1 cannot choose the engine, or the engine cannot
            serve the blend engine, a named SHM segment, hugepages or
            Device-DAX.
    """
    first_l1 = storage_manager_config.l1_manager_config
    engine_name = first_l1.transfer_engine
    if not engine_name or l1_registration(engine_name).registers_with_device:
        return
    if mp_config.engine_type == "blend" or mp_config.shm_name:
        raise ValueError(
            "--engine-type blend and --shm-name cannot be used with an L1 "
            f"whose transfer_engine is {engine_name}"
        )
    if mp_config.server_modules:
        logger.warning(
            "The first L1 uses transfer_engine %s and is not registered with "
            "the device: a server module that copies between L1 host memory "
            "and the device itself, such as qstore, is slow or fails on it",
            engine_name,
        )
    # Only the default segment name is dropped; a named one is refused.
    memory_config = first_l1.memory_config
    default_shm_name = L1MemoryManagerConfig(0, use_lazy=False).shm_name
    shm_name = memory_config.shm_name.replace(default_shm_name, "")
    if shm_name or memory_config.use_hugepages or memory_config.devdax_path:
        raise ValueError(
            f"An L1 whose transfer_engine is {engine_name} cannot use SHM, "
            "hugepages or Device-DAX"
        )
    first_l1.memory_config = replace(memory_config, use_lazy=False, shm_name="")


def run_cache_server(
    mp_config: MPServerConfig,
    storage_manager_config: StorageManagerConfig,
    obs_config: ObservabilityConfig,
    return_engine: bool = False,
    start_prometheus_http_server: bool = True,
    coordinator_config: CoordinatorConfig = DEFAULT_COORDINATOR_CONFIG,
) -> tuple[RequestServer, MPCacheServer] | None:
    """Run the LMCache cache server with the selected request transport.

    Args:
        mp_config: Configuration for the multiprocess server.
        storage_manager_config: Configuration for the storage manager.
        obs_config: Configuration for the observability stack.
        coordinator_config: Coordinator connection used by the P2P controller
            for peer discovery.
        return_engine: If True, return (server, engine) after starting;
                       if False, run blocking loop to keep server alive.
        start_prometheus_http_server: Whether to start a standalone
            Prometheus HTTP server in a background thread.  Set to
            ``False`` when an external HTTP framework already serves
            ``/metrics`` to avoid port conflicts or redundant servers.

    Returns:
        If return_engine is True: tuple of (request server, MPCacheServer).
        If return_engine is False: None (blocks until interrupted).
    """
    try:
        server, engine, event_bus = _start_cache_server(
            mp_config,
            storage_manager_config,
            obs_config,
            start_prometheus_http_server,
            coordinator_config,
        )
    except BaseException:
        # The gRPC metrics plugin's export thread isn't a daemon, so the
        # process couldn't exit after a failed start.
        shutdown_grpc_otel_metrics()
        raise

    if return_engine:
        return server, engine

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Shutting down server...")
        event_bus.stop()
        server.close()
        engine.close()
    finally:
        shutdown_gc_monitor()
        shutdown_grpc_otel_metrics()
    return None


def _start_cache_server(
    mp_config: MPServerConfig,
    storage_manager_config: StorageManagerConfig,
    obs_config: ObservabilityConfig,
    start_prometheus_http_server: bool,
    coordinator_config: CoordinatorConfig,
) -> tuple[RequestServer, MPCacheServer, EventBus]:
    # Before anything is started, so a refused configuration leaves nothing
    # to shut down.
    _prepare_first_l1(mp_config, storage_manager_config)

    # Before any event IPC backend is resolved (KV-cache registration), so
    # the setting is observed by every resolver in this process.
    set_isolated_ipc(mp_config.isolated_ipc)

    # mp_config.instance_id is this server's single source of identity (set via
    # --instance-id, else a random UUID v4). Project it onto the OTel
    # service.instance.id unless observability set that attribute explicitly, so
    # metrics/traces and coordinator membership all key on the same id.
    if obs_config.service_instance_id is None:
        obs_config.service_instance_id = mp_config.instance_id
    if obs_config.grpc_metrics_enabled is None:
        obs_config.grpc_metrics_enabled = resolve_grpc_metrics_enabled(
            obs_config.grpc_metrics_enabled,
            mp_config.transport,
        )

    event_bus = init_observability(
        obs_config, start_prometheus_http_server=start_prometheus_http_server
    )

    init_gc_monitor(obs_config.gc_monitor)

    maybe_initialize_trace_recorder(
        event_bus, obs_config, storage_manager_config, instance_id=mp_config.instance_id
    )

    # When the engine-driven path is loaded (auto or engine_driven):
    # apply shm_name from mp_config and verify capacity.
    if (
        mp_config.supported_transfer_mode != "lmcache_driven"
        and len(storage_manager_config.l1_manager_configs) == 1
    ):
        mem_cfg = storage_manager_config.l1_manager_config.memory_config
        if mp_config.shm_name is not None:
            mem_cfg.shm_name = mp_config.shm_name
        if mem_cfg.shm_name and (mem_cfg.use_lazy or mem_cfg.devdax_path):
            # _compute_shm_pool_info advertises an empty pool for these
            # combinations; warn here where the operator's explicit
            # --shm-name intent is still visible.
            logger.warning(
                "--shm-name %r is set but SHM transfer is disabled: %s. "
                "Engine-driven workers will fall back to pickle transfers.",
                mem_cfg.shm_name,
                "lazy L1 allocation cannot back a named SHM segment "
                "(--l1-use-lazy defaults to on; pass --no-l1-use-lazy)"
                if mem_cfg.use_lazy
                else "a devdax-backed L1 cannot back a named SHM segment "
                "(unset --l1-devdax-path)",
            )
        elif mem_cfg.shm_name and sys.platform.startswith("linux"):
            logger.info("Checking if shm capacity is larger than L1 request")
            try:
                free_bytes = shutil.disk_usage("/dev/shm").free
                if free_bytes < mem_cfg.size_in_bytes:
                    logger.warning(
                        "Insufficient /dev/shm capacity: need %d bytes, have %d bytes. "
                        "Disabling SHM, falling back to safe inline transfer.",
                        mem_cfg.size_in_bytes,
                        free_bytes,
                    )
                    mem_cfg.shm_name = ""
            except OSError:
                logger.warning(
                    "Cannot verify /dev/shm capacity; disabling SHM.",
                    exc_info=True,
                )
                mem_cfg.shm_name = ""

    first_l1 = storage_manager_config.l1_manager_config

    if mp_config.p2p_config.is_borrowing:
        # Borrowed peer chunks are indexed by a DRAM shadow L1.
        storage_manager_config = with_shadow_l1(
            storage_manager_config, MemorySegment.DRAM
        )

    # blend engine: full per-chunk SWA KV (blended chunks reuse at arbitrary
    # positions). full_sw_kv widens attention groups only; recurrent groups
    # keep their one-block restore window, so a blend server also serves
    # stock hybrid clients.
    is_blend = mp_config.engine_type == "blend"

    # TODO(chunxiaozheng): Support multiple chunk sizes in CacheBlend and
    # Coordinator, then remove this compatibility guard.
    ctx = MPCacheServerContext(
        storage_manager_config=storage_manager_config,
        chunk_size=mp_config.chunk_size,
        hash_algorithm=mp_config.hash_algorithm,
        null_block_id=mp_config.null_block_id,
        separate_object_groups=mp_config.separate_object_groups,
        full_sw_kv=is_blend,
        session_ttl_seconds=mp_config.session_ttl_seconds,
        requires_global_chunk_size=is_blend or bool(coordinator_config.url),
    )

    components = _build_server_components(ctx, mp_config, coordinator_config)
    with ExitStack() as startup_resources:
        # Registered before the peer listener is built, so a bind failure still
        # releases the modules and the context.
        engine = MPCacheServer(ctx, components.modules)
        startup_resources.callback(engine.close)

        if first_l1.transfer_engine:
            # After the modules: P2P has created its transfer channel by now.
            owner, info = next(iter(ctx.storage_manager.describe_l1_memory().items()))
            choose_l1_engine(first_l1.transfer_engine, owner, info)

        p2p_server = None
        if mp_config.p2p_config.enabled:
            # First Party
            from lmcache.v1.distributed.p2p import P2PClient
            from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
                build_grpc_request_server,
            )

            p2p_server = build_grpc_request_server(
                modules_for_service(components.modules, "p2p"),
                replace(mp_config, port=mp_config.p2p_config.rpc_port),
                rpc_client=P2PClient,
            )
            engine.attach_p2p_server(p2p_server)

        InitializeMPUsageContext(mp_config, storage_manager_config)
        InitializeMPContinuousUsage(event_bus)
        InitializeL2ConnectorUsage(event_bus, ctx.storage_manager)
        InitializeL1Usage(event_bus, ctx.storage_manager)

        server: RequestServer = create_request_server(
            modules_for_service(components.modules, "worker"),
            mp_config,
        )
        startup_resources.callback(server.close)

        logger.info(
            "LMCache gRPC cache server is running on %s:%d",
            mp_config.host,
            mp_config.port,
        )

        if not hasattr(torch_dev, "init"):
            logger.warning(
                "Backend '%s' does not support init(), skipping device init",
                torch_device_type,
            )
        else:
            torch_dev.init()
        server.start()
        if p2p_server is not None:
            p2p_server.start()
        startup_resources.pop_all()

    logger.info("LMCache cache server is running...")

    return server, engine, event_bus


def parse_args():
    """Parse command line arguments for the cache server.

    Returns:
        Parsed arguments namespace.
    """
    parser = argparse.ArgumentParser(description="LMCache Cache Server (without HTTP)")
    add_mp_server_args(parser)
    add_storage_manager_args(parser)
    add_observability_args(parser)
    add_coordinator_args(parser)
    return parser.parse_args()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    args = parse_args()
    mp_config = parse_args_to_mp_server_config(args)
    storage_manager_config = parse_args_to_config(args)
    obs_config = parse_args_to_observability_config(args)
    coordinator_config = parse_args_to_coordinator_config(args)
    run_cache_server(
        mp_config=mp_config,
        storage_manager_config=storage_manager_config,
        obs_config=obs_config,
        coordinator_config=coordinator_config,
    )
