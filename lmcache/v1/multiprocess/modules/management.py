# SPDX-License-Identifier: Apache-2.0
"""Management and utility operations for the MPCacheServer."""

# Standard
from collections.abc import Sequence
import threading

# First Party
from lmcache import torch_device_type
from lmcache.v1.common.custom_types import BlockAllocationRecord, ServerCapabilities
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.periodic_thread import (
    PeriodicThread,
    ThreadLevel,
    ThreadRunSummary,
    create_periodic_thread,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.engine_module import (
    DiscoverableModule,
    EngineModule,
    InstanceLivenessTarget,
    ModuleBuildContext,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.platform.transfer_mode import MPTransferMode

logger = init_logger(__name__)


class ManagementModule(DiscoverableModule):
    """Handles management and utility operations for the cache engine.

    Owns the lock used during cache clearing and provides handlers for
    ping, chunk-size and server-info queries, clear, debug, and
    block-allocation reporting.
    Also owns the periodic reaper that evicts workers which have gone
    silent, driving the injected liveness targets.

    Args:
        ctx: The shared engine context.
        liveness_targets: Modules the reaper drives -- the transfer modules
            whose per-instance registrations are refreshed on PING and scanned
            for staleness, plus any state mirror (e.g. ``BlendModule``)
            notified via ``drop_instance_state`` when an instance is reaped.
        worker_reap_timeout_seconds: Silence budget for a ping-proven worker;
            0 disables reaping (no thread is started).
        worker_registration_grace_seconds: Silence budget for a worker that
            registered but never pinged.
        experimental: Experimental features advertised to clients through
            ``get_experimental`` (e.g. ``transfer_query``).
        supported_transfer_mode: The server's ``--supported-transfer-mode``,
            reported to clients through ``get_server_info``.
    """

    module_name = "management"
    # Build last so every liveness target is available; reverse close order
    # then stops the reaper before those targets release their state.
    deferred = True

    @classmethod
    def create(cls, build_ctx: ModuleBuildContext) -> EngineModule | None:
        """Build with every liveness target collected so far."""
        mp_config = build_ctx.mp_config
        return cls(
            build_ctx.engine_context,
            liveness_targets=build_ctx.liveness_targets,
            worker_reap_timeout_seconds=mp_config.worker_reap_timeout_seconds,
            worker_registration_grace_seconds=(
                mp_config.worker_registration_grace_seconds
            ),
            experimental=build_ctx.experimental,
            supported_transfer_mode=mp_config.supported_transfer_mode,
        )

    def __init__(
        self,
        ctx: MPCacheServerContext,
        liveness_targets: Sequence[InstanceLivenessTarget] = (),
        worker_reap_timeout_seconds: float = 0.0,
        worker_registration_grace_seconds: float = 0.0,
        experimental: Sequence[str] = (),
        supported_transfer_mode: str = MPTransferMode.LMCACHE_DRIVEN.value,
    ) -> None:
        self._ctx = ctx
        self._clear_lock = threading.Lock()
        self._liveness_targets = tuple(liveness_targets)
        self._reap_timeout = worker_reap_timeout_seconds
        self._reap_grace = worker_registration_grace_seconds
        self._experimental = tuple(experimental)
        # "auto" loads both transfer modules (see the transfer modules' create).
        self._transfer_modes: tuple[str, ...]
        if supported_transfer_mode == MPTransferMode.AUTO.value:
            self._transfer_modes = (
                MPTransferMode.LMCACHE_DRIVEN.value,
                MPTransferMode.ENGINE_DRIVEN.value,
            )
        else:
            self._transfer_modes = (supported_transfer_mode,)

        # Periodic reaper, started only when reaping is enabled and there is
        # something to scan. Scans every reap_timeout/4, so an instance is
        # reaped between timeout and timeout + interval after its last signal.
        self._reaper: PeriodicThread | None = None
        if self._reap_timeout > 0 and self._liveness_targets:
            reaper = create_periodic_thread(
                name="lmcache-mp-worker-reaper",
                interval=self._reap_timeout / 4,
                execute_fn=self._reap_cycle,
                level=ThreadLevel.MEDIUM,
            )
            reaper.start()
            self._reaper = reaper

    @property
    def context(self) -> MPCacheServerContext:
        """Return the shared engine context. Exposed for testing only."""
        return self._ctx

    def report_status(self) -> dict:
        """Return module-specific status information.

        Returns:
            A dict with a ``worker_liveness`` summary when reaping targets
            are present, otherwise empty.
        """
        if not self._liveness_targets:
            return {}
        tracked = sum(t.tracked_instance_count() for t in self._liveness_targets)
        return {
            "worker_liveness": {
                "enabled": self._reaper is not None,
                "reap_timeout_seconds": self._reap_timeout,
                "registration_grace_seconds": self._reap_grace,
                "tracked_instances": tracked,
            }
        }

    def close(self) -> None:
        """Stop the reaper, if one is running."""
        if self._reaper is not None:
            self._reaper.stop()

    @request_handler(HandlerType.BLOCKING)
    def ping(self, instance_id: int | None) -> bool:
        """Respond to a ping and refresh the sender's liveness.

        Args:
            instance_id: Worker registration or scheduler subscription identity,
                or None for an untracked prober. When not None, the sender's
                last-seen time is refreshed on every liveness target.

        Returns:
            Always True.
        """
        if instance_id is not None:
            for target in self._liveness_targets:
                target.touch_instance(instance_id)
        return True

    def _reap_cycle(self) -> ThreadRunSummary:
        """Run one reaper scan: reap stale workers, drop mirrored state.

        Each reaped instance id is passed to ``drop_instance_state`` on every
        target; it is a no-op for targets that mirror nothing for that id.

        Returns:
            A summary recording how many instances were reaped this scan.
        """
        reaped: list[int] = []
        for target in self._liveness_targets:
            reaped.extend(
                target.reap_stale_instances(self._reap_timeout, self._reap_grace)
            )
        for instance_id in reaped:
            for target in self._liveness_targets:
                target.drop_instance_state(instance_id)
        return ThreadRunSummary(success=True, message=f"reaped={len(reaped)}")

    @request_handler()
    def get_chunk_size(self) -> int:
        """Return the chunk size used for KV cache operations.

        Returns:
            The chunk size.
        """
        return self._ctx.finalize_chunk_size()

    @request_handler()
    def negotiate_chunk_size(self, required_chunk_alignment: int) -> int:
        """Negotiate the server chunk size against model geometry.

        Args:
            required_chunk_alignment: The least common multiple of cacheable
                engine group ``tokens_per_block`` values.

        Returns:
            The concrete server chunk size.

        Raises:
            ValueError: If the context cannot bind or validate the requested
                geometry.
        """
        return self._ctx.negotiate_chunk_size(required_chunk_alignment)

    @request_handler()
    def get_experimental(self) -> list[str]:
        """Return the experimental features enabled on this server."""
        return list(self._experimental)

    @request_handler()
    def get_server_info(self) -> ServerCapabilities:
        """Return what this server can serve, for the client's transfer mode.

        Returns:
            The server's device type and the transfer modes it loaded.
        """
        return ServerCapabilities(
            device_type=torch_device_type,
            supported_transfer_modes=list(self._transfer_modes),
        )

    @request_handler(HandlerType.BLOCKING)
    def clear(self, force: bool = False) -> None:
        """Clear all stored KV cache data from the storage manager."""
        with self._clear_lock:
            self._ctx.storage_manager.memcheck()
            self._ctx.storage_manager.clear(force=force)
            self._ctx.storage_manager.memcheck()

    @request_handler(operation="noop")
    def debug(self) -> str:
        """Return a simple health-check string.

        Returns:
            The literal string ``"OK"``.
        """
        return "OK"

    @request_handler(
        HandlerType.BLOCKING,
        operation="report_block_allocation",
    )
    def report_block_allocations(
        self,
        instance_id: int,
        model_name: str,
        records: list[BlockAllocationRecord],
    ) -> None:
        """Publish vLLM block allocation records to the EventBus.

        Args:
            instance_id: The scheduler instance ID.
            model_name: The model name from the adapter.
            records: List of BlockAllocationRecord with per-request
                block and token allocation deltas.
        """
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_VLLM_BLOCK_ALLOCATION,
                metadata={
                    "instance_id": instance_id,
                    "model_name": model_name,
                    "records": records,
                },
            )
        )
