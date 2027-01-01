# SPDX-License-Identifier: Apache-2.0
"""Typed per-app context for the coordinator's HTTP handlers.

Instead of each handler reaching into ``request.app.state`` with stringly-typed
``getattr`` calls, handlers resolve a single :class:`CoordinatorContext` via
:func:`get_context`. The context is built complete in ``create_app``. The
outbound HTTP client is deliberately *not* part of it: it must bind to the
running event loop, so the lifespan parks it on ``app.state`` and dispatch
handlers fetch it via :func:`get_outbound_client`.
"""

# Standard
from dataclasses import dataclass

# Third Party
from fastapi import Request
import httpx

# First Party
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.mp_coordinator.background_loops import (
    BackgroundLoops,
    EventLoopMonitor,
)
from lmcache.v1.mp_coordinator.controllers.base import Controller, ControllerStatus
from lmcache.v1.mp_coordinator.discovery import Registry
from lmcache.v1.mp_coordinator.ingest.event_broadcaster import (
    CacheEventBroadcaster,
)
from lmcache.v1.mp_coordinator.ingest.event_gate import EventGate
from lmcache.v1.mp_coordinator.ingest.event_source import CacheEventSource
from lmcache.v1.mp_coordinator.instance_departures import InstanceDepartures
from lmcache.v1.mp_coordinator.persistence.metadata import MetadataPersister
from lmcache.v1.mp_coordinator.views.base import View


@dataclass
class CoordinatorContext:
    """Shared collaborators the coordinator's HTTP handlers operate on.

    Attributes:
        controllers: The coordinator's controllers, addressed by type --
            ``controllers.get(FleetEvictionController)`` for the fleet L2
            eviction loop (which owns the quota registry and the L2 pin
            set, enforced against the ``l2`` half of the usage view), and
            ``PrefetchManager`` for warm prefetch. Addressing by type only
            works for a class the coordinator imports, so a controller
            shipped out of tree registers its own routes instead (see
            ``HttpRoutes``) rather than being resolved here.
        token_hasher: Resolves a pin request's ``token_ids`` to object keys
            (configured to match the fleet's ``chunk_size`` / ``hash_algorithm``).
        views: The fleet's read models, addressed by type --
            ``views.get(KeyDirectory)`` for key → placements,
            ``CacheUsageManager`` for per-tier byte usage,
            ``InstanceRegistry`` for fleet membership, and
            ``ServerConfigRegistry`` for the declared capacities a usage
            ratio divides by.
        event_gate: Admission authority after a source delivers cache events.
        instance_departures: Drops a departed instance off the event loop.
            A handler awaits it rather than calling
            ``event_gate.drop_instance``, which blocks for seconds.
        event_source: The one source adapter delivering cache events to the
            gate, per ``MPCoordinatorConfig.event_source_config``: the HTTP
            push source behind ``POST /events``, or the Kafka pull source
            (in which case ``POST /events`` answers 404).
        metadata_persister: Durable store for operator intent. Every
            handler that changes a pin or a quota must ``save`` so the
            change survives a restart.
        event_broadcaster: Fans admitted batches out to the consumers;
            keeps each consumer's delivery and failure counts.
        background_loops: Runs the periodic work; keeps each loop's stats.
        event_loop_monitor: How long the event loop was blocked.
        controller_status: Which controllers started.
    """

    controllers: Registry[Controller]
    token_hasher: TokenHasher
    views: Registry[View]
    event_gate: EventGate
    instance_departures: InstanceDepartures
    event_source: CacheEventSource
    metadata_persister: MetadataPersister
    event_broadcaster: CacheEventBroadcaster
    background_loops: BackgroundLoops
    event_loop_monitor: EventLoopMonitor
    controller_status: ControllerStatus

    def validate_chunk_size(self, chunk_size: int) -> int:
        """Validate an MP server's chunk size against the coordinator.

        Args:
            chunk_size: The MP server's configured chunk size.

        Returns:
            The matching coordinator chunk size.

        Raises:
            ValueError: If the MP server uses a different chunk size.
        """
        configured_chunk_size = self.token_hasher.chunk_size
        if chunk_size != configured_chunk_size:
            raise ValueError(
                f"Coordinator uses chunk size {configured_chunk_size}, but the "
                f"MP server uses {chunk_size}"
            )
        return configured_chunk_size


def get_context(request: Request) -> CoordinatorContext:
    """Return the per-app :class:`CoordinatorContext`.

    Args:
        request: The FastAPI request whose ``app.state`` carries the context.

    Returns:
        The shared :class:`CoordinatorContext`.

    Raises:
        RuntimeError: If the context is not initialized (wired by
            ``create_app``, so this should not happen in practice).
    """
    ctx = getattr(request.app.state, "ctx", None)
    if ctx is None:
        raise RuntimeError("coordinator context not initialized")
    return ctx


def get_outbound_client(request: Request) -> httpx.AsyncClient:
    """Return the lifespan-bound outbound client, or raise if unset.

    Args:
        request: The FastAPI request.

    Returns:
        The shared outbound :class:`httpx.AsyncClient`.

    Raises:
        RuntimeError: If accessed before the lifespan filled it in (e.g. a bare
            app with no startup).
    """
    client = getattr(request.app.state, "outbound_client", None)
    if client is None:
        raise RuntimeError("outbound client not initialized")
    return client
