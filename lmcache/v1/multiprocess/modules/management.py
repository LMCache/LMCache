# SPDX-License-Identifier: Apache-2.0
"""Management and utility operations for the MPCacheServer."""

# Standard
from collections.abc import Iterable, Mapping, Sequence
import threading

# First Party
from lmcache.v1.common.custom_types import BlockAllocationRecord, RequestSnapshot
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
    _LivenessTargets,
    drop_mirrored_instance_state,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.platform import get_device_spec

logger = init_logger(__name__)


def _sample_daemon_mem_available() -> dict[str, int | str] | None:
    """Read the kernel's node memory availability estimate at status request time.

    Parses the ``MemAvailable`` entry (in KiB) from Linux ``/proc/meminfo``.

    Returns:
        A dict with ``"bytes"`` (``int``) and ``"source"`` (``str``,
        ``"/proc/meminfo MemAvailable"``) when available, or ``None`` when
        ``/proc/meminfo`` cannot be read or does not contain a valid
        ``MemAvailable`` line.
    """
    try:
        with open("/proc/meminfo", encoding="ascii") as meminfo:
            for line in meminfo:
                fields = line.split()
                if (
                    len(fields) == 3
                    and fields[0] == "MemAvailable:"
                    and fields[1].isdecimal()
                    and fields[2] == "kB"
                ):
                    return {
                        "bytes": int(fields[1]) * 1024,
                        "source": "/proc/meminfo MemAvailable",
                    }
    except (OSError, ValueError):
        return None  # procfs may be unavailable or malformed.
    return None


def _device_shares_host_dram(
    owner: LMCacheDrivenTransferModule,
) -> dict[str, bool | None]:
    """Query the host DRAM capability once per distinct registered device."""
    entries = owner.context_entries_snapshot().values()
    devices = dict.fromkeys(entry.cache_context.device for entry in entries)
    topology = {}
    for device in devices:
        try:
            spec = get_device_spec(device.type)
            shared = spec.shares_host_dram(device) if spec is not None else None
        except Exception:
            logger.exception("Could not query shared DRAM capability for %s", device)
            shared = None
        topology[str(device)] = shared
    return topology


class ManagementModule(DiscoverableModule):
    """Handles management and utility operations for the cache engine.

    Owns the lock used during cache clearing and provides handlers for
    ping, chunk-size queries, clear, debug, and block-allocation reporting.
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
        registration_targets: Registration RPC names mapped to their owners.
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
            registration_targets=build_ctx.registration_targets,
            worker_reap_timeout_seconds=mp_config.worker_reap_timeout_seconds,
            worker_registration_grace_seconds=(
                mp_config.worker_registration_grace_seconds
            ),
            experimental=build_ctx.experimental,
        )

    def __init__(
        self,
        ctx: MPCacheServerContext,
        liveness_targets: Iterable[InstanceLivenessTarget] = (),
        worker_reap_timeout_seconds: float = 0.0,
        worker_registration_grace_seconds: float = 0.0,
        experimental: Sequence[str] = (),
        registration_targets: Mapping[str, InstanceLivenessTarget] | None = None,
    ) -> None:
        self._ctx = ctx
        self._clear_lock = threading.Lock()
        self._liveness_targets = (
            liveness_targets
            if isinstance(liveness_targets, _LivenessTargets)
            else tuple(liveness_targets)
        )
        self._registration_targets = dict(registration_targets or {})
        self._reap_timeout = worker_reap_timeout_seconds
        self._reap_grace = worker_registration_grace_seconds
        self._experimental = tuple(dict.fromkeys((*experimental, "ping_registered")))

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
        """Return registered device topology, daemon memory and worker liveness.

        Returns:
            A dict containing:
                - ``device_shares_host_dram`` when an LMCache-driven registration
                  owner is present, keyed by the daemon-local device name.
                - ``daemon_mem_available`` (``dict[str, int | str]``): Present
                  when Linux ``/proc/meminfo`` reports ``MemAvailable``, with
                  ``"bytes"`` and ``"source"`` keys.
                - ``worker_liveness`` (``dict[str, bool | float | int]``):
                  Present when reaping targets are configured, summarizing
                  reaper state, timeouts, and tracked instance count.
        """
        status: dict[str, object] = {}
        owner = self._registration_targets.get("register_kv_cache")
        if isinstance(owner, LMCacheDrivenTransferModule):
            status["device_shares_host_dram"] = _device_shares_host_dram(owner)
        sample = _sample_daemon_mem_available()
        if sample is not None:
            status["daemon_mem_available"] = sample
        if self._liveness_targets:
            status["worker_liveness"] = {
                "enabled": self._reaper is not None,
                "reap_timeout_seconds": self._reap_timeout,
                "registration_grace_seconds": self._reap_grace,
                "tracked_instances": sum(
                    t.tracked_instance_count() for t in self._liveness_targets
                ),
            }
        return status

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

    @request_handler(HandlerType.BLOCKING)
    def ping_registered(self, instance_id: int, registration_type: str) -> bool:
        """Refresh liveness and check the selected KV registration.

        Args:
            instance_id: Worker identity used by REGISTER.
            registration_type: Registration RPC name identifying its owner.

        Returns:
            True if that registration exists. Other registrations are refreshed
            but do not determine the result. Unknown registration types return False.
        """
        target = self._registration_targets.get(registration_type)
        registered = target is not None and target.touch_instance(instance_id) is True
        for other in self._liveness_targets:
            if other is not target:
                other.touch_instance(instance_id)
        return registered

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
        drop_mirrored_instance_state(self._liveness_targets, reaped)
        return ThreadRunSummary(success=True, message=f"reaped={len(reaped)}")

    @request_handler(HandlerType.BLOCKING)
    def list_worker_sets(self) -> list[str]:
        """List worker-set IDs without refreshing worker liveness."""
        return sorted(
            {
                worker_set_id
                for target in self._registration_targets.values()
                for worker_set_id in target.list_worker_sets()
            }
        )

    @request_handler()
    def get_chunk_size(self) -> int:
        """Return the server minimum chunk size.

        Returns:
            The immutable server minimum chunk size.
        """
        return self._ctx.default_chunk_size

    @request_handler()
    def get_experimental(self) -> list[str]:
        """Return the experimental features enabled on this server."""
        return list(self._experimental)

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

    @request_handler()
    def report_request_snapshot(self, snapshot: RequestSnapshot) -> None:
        """Publish request observations to interested event-bus subscribers.

        Args:
            snapshot: Immutable scheduler observations, including empty updates.

        Returns:
            None. Completion does not acknowledge subscriber delivery.
        """
        if self._ctx.event_bus.has_subscribers(EventType.MP_REQUEST_SNAPSHOT):
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_REQUEST_SNAPSHOT,
                    metadata={"snapshot": snapshot},
                )
            )
