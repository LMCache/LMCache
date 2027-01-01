# SPDX-License-Identifier: Apache-2.0
"""REST resource for fleet membership: the ``/instances`` collection.

mp servers register themselves, heartbeat, and deregister here; operators can
list the fleet. Endpoints operate directly on the shared ``InstanceRegistry``
reached via the :class:`CoordinatorContext` -- membership is thin enough to need
no service layer.
"""

# Standard
from typing import Any
from urllib.parse import urlparse
import ipaddress
import time
import uuid

# Third Party
from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.mp_coordinator.config import normalize_peer_host
from lmcache.v1.mp_coordinator.http_apis.dependencies import get_context
from lmcache.v1.mp_coordinator.schemas import (
    HeartbeatResponse,
    RegisterRequest,
    RegisterResponse,
)
from lmcache.v1.mp_coordinator.views.instance_registry import (
    InstanceRegistry,
    MPInstance,
)
from lmcache.v1.mp_coordinator.views.server_config import (
    ServerConfigRegistry,
)

logger = init_logger(__name__)

router = APIRouter()


def _extract_url_host(url: str) -> str:
    """Extract and normalize the hostname from a URL or ``host[:port]`` string."""
    stripped = url.strip()
    try:
        return ipaddress.ip_address(stripped).compressed.lower()
    except ValueError:
        pass
    candidate = stripped if "://" in stripped else f"//{stripped}"
    try:
        hostname = urlparse(candidate).hostname
    except ValueError:
        return ""
    if not hostname:
        return ""
    return normalize_peer_host(hostname)


def _peer_hosts_allowed(
    ip: str, p2p_url: str, allowed: set[str] | frozenset[str]
) -> None:
    """Enforce an optional peer-host allowlist against ``ip`` and ``p2p_url``.

    Args:
        ip: Normalized or raw instance IP / hostname from ``RegisterRequest.ip``.
        p2p_url: Advertised peer transfer URL (may be empty).
        allowed: Normalized allowlisted hosts; empty disables the check.

    Raises:
        HTTPException: 403 when any declared host is outside ``allowed``.
    """
    if not allowed:
        return
    hosts = {normalize_peer_host(ip)}
    if p2p_url:
        hosts.add(_extract_url_host(p2p_url))
    if not hosts <= allowed:
        raise HTTPException(
            status_code=403,
            detail="peer host is outside the coordinator peer-host allowlist",
        )


@router.post("/instances")
async def register_instance(
    body: RegisterRequest, request: Request
) -> RegisterResponse:
    """Register (or re-register) an mp server.

    The body is validated by :class:`RegisterRequest`; FastAPI returns 422 on a
    malformed body. An empty ``instance_id`` is replaced with a generated one,
    returned in the response so the caller learns its assigned id.

    Returns:
        A :class:`RegisterResponse` carrying the (possibly generated) id.
    """
    instance_id = body.instance_id or f"mp-{uuid.uuid4().hex}"
    ctx = get_context(request)
    config = getattr(request.app.state, "config", None)
    allowed_hosts = (
        frozenset(normalize_peer_host(host) for host in config.allowed_peer_hosts)
        if config is not None and config.allowed_peer_hosts
        else frozenset()
    )
    _peer_hosts_allowed(body.ip, body.p2p_advertised_url, allowed_hosts)
    if body.chunk_size is not None:
        try:
            ctx.validate_chunk_size(body.chunk_size)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    # Capacity is not taken here: it arrives as a report on the cache-event
    # stream, fenced by (incarnation, revision).
    # Wall-clock registration_time for display; monotonic last_heartbeat_time for
    # NTP-safe stale detection (see registry.stale). register() does the
    # exists-check and write under one lock, so the re_registered flag is correct
    # even under concurrent registrations of the same id.
    re_registered = ctx.views.get(InstanceRegistry).register(
        MPInstance(
            instance_id=instance_id,
            ip=body.ip,
            http_port=body.http_port,
            registration_time=time.time(),
            last_heartbeat_time=time.monotonic(),
            metadata=dict(body.metadata),
            p2p_advertised_url=body.p2p_advertised_url,
            mq_port=body.mq_port,
        )
    )
    ctx.event_gate.readmit_instance(instance_id)
    logger.info("Registered instance %s at %s:%s", instance_id, body.ip, body.http_port)
    return RegisterResponse(instance_id=instance_id, re_registered=re_registered)


@router.put("/instances/{instance_id}/heartbeat")
async def heartbeat(instance_id: str, request: Request) -> Any:
    """Record a heartbeat for an instance.

    Returns:
        ``{"instance_id": str}`` with 200 if known, or a 404 JSON error if the
        instance is unknown (the caller should re-register via ``POST
        /instances``).
    """
    if (
        get_context(request)
        .views.get(InstanceRegistry)
        .update_heartbeat(instance_id, time.monotonic())
    ):
        return HeartbeatResponse(instance_id=instance_id)
    return JSONResponse(
        status_code=404,
        content={"error": f"unknown instance {instance_id}; re-register"},
    )


@router.delete("/instances/{instance_id}")
async def deregister_instance(instance_id: str, request: Request) -> Response:
    """Deregister an mp server.

    Idempotent: returns 204 whether or not the instance was registered.

    Returns:
        An empty 204 response.
    """
    ctx = get_context(request)
    if ctx.views.get(InstanceRegistry).deregister(instance_id) is not None:
        logger.info("Deregistered instance %s", instance_id)
    else:
        logger.info("Instance %s not registered, skipping deregistration", instance_id)
    # A departing process takes its L1 pool with it, so its reported L1
    # bytes are void. Only the stale-eviction loop fenced them before, and
    # it never sees an instance that left cleanly -- deregistration already
    # removed it from the registry, so its bytes lingered for good.
    ctx.event_gate.drop_instance(instance_id)
    # Dropped with the membership, or declarations grow without bound
    # across a churning fleet. Surviving L2 bytes lose their ratio.
    ctx.views.get(ServerConfigRegistry).forget(instance_id)
    return Response(status_code=204)


@router.get("/instances")
async def list_instances(request: Request) -> Any:
    """List all registered mp servers.

    Returns:
        ``{"instances": [ {instance_id, ip, http_port, ...}, ... ]}``.
    """
    instances = [
        {
            "instance_id": instance.instance_id,
            "ip": instance.ip,
            "http_port": instance.http_port,
            "registration_time": instance.registration_time,
            "metadata": instance.metadata,
            "p2p_advertised_url": instance.p2p_advertised_url,
            "mq_port": instance.mq_port,
        }
        for instance in get_context(request).views.get(InstanceRegistry).all_instances()
    ]
    return {"instances": instances}
