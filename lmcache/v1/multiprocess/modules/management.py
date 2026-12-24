# SPDX-License-Identifier: Apache-2.0
"""Management and utility operations for the MPCacheServer."""

# Standard
from collections.abc import Iterable, Mapping, Sequence
import threading

# First Party
from lmcache.v1.common.custom_types import (
    BlockAllocationRecord,
    RequestSnapshot,
    RequestSnapshotEntry,
)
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
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2 as management_pb,
)

logger = init_logger(__name__)


class ManagementModule(DiscoverableModule, EngineModule):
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
    def ping(self, request: management_pb.PingRequest) -> management_pb.PingResponse:
        """Respond to a ping and refresh the sender's liveness.

        Args:
            request: A ``PingRequest`` with these fields:
                instance_id: Worker registration or scheduler subscription identity,
                    or None for an untracked prober. When not None, the sender's
                    last-seen time is refreshed on every liveness target.

        Returns:
            ``ok`` is always True.
        """
        instance_id = request.instance_id if request.HasField("instance_id") else None
        if instance_id is not None:
            for target in self._liveness_targets:
                target.touch_instance(instance_id)
        return management_pb.PingResponse(ok=True)

    @request_handler(HandlerType.BLOCKING)
    def ping_registered(
        self, request: management_pb.PingRegisteredRequest
    ) -> management_pb.PingRegisteredResponse:
        """Refresh liveness and check the selected KV registration.

        Args:
            request: A ``PingRegisteredRequest`` with these fields:
                instance_id: Worker identity used by REGISTER.
                registration_type: Registration RPC name identifying its owner.

        Returns:
            ``registered`` is True if that registration exists. Other
            registrations are refreshed but do not determine the result.
            Unknown registration types return False.
        """
        target = self._registration_targets.get(request.registration_type)
        registered = (
            target is not None and target.touch_instance(request.instance_id) is True
        )
        for other in self._liveness_targets:
            if other is not target:
                other.touch_instance(request.instance_id)
        return management_pb.PingRegisteredResponse(registered=registered)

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
    def list_worker_sets(
        self, _request: management_pb.ListWorkerSetsRequest
    ) -> management_pb.ListWorkerSetsResponse:
        """List worker-set IDs without refreshing worker liveness."""
        return management_pb.ListWorkerSetsResponse(
            worker_set_ids=sorted(
                {
                    worker_set_id
                    for target in self._registration_targets.values()
                    for worker_set_id in target.list_worker_sets()
                }
            )
        )

    @request_handler()
    def get_chunk_size(
        self, _request: management_pb.GetChunkSizeRequest
    ) -> management_pb.GetChunkSizeResponse:
        """Return the server minimum chunk size.

        Args:
            request: A ``GetChunkSizeRequest``.

        Returns:
            The immutable server minimum chunk size.
        """
        return management_pb.GetChunkSizeResponse(
            chunk_size=self._ctx.default_chunk_size
        )

    @request_handler()
    def get_experimental(
        self, _request: management_pb.GetExperimentalRequest
    ) -> management_pb.GetExperimentalResponse:
        """Return the experimental features enabled on this server."""
        return management_pb.GetExperimentalResponse(names=list(self._experimental))

    @request_handler(HandlerType.BLOCKING)
    def clear(self, request: management_pb.ClearRequest) -> management_pb.ClearResponse:
        """Clear cached KV data."""
        self.clear_cache(request.force)
        return management_pb.ClearResponse()

    def clear_cache(self, force: bool = False) -> None:
        """Clear all stored KV cache data from the storage manager."""
        with self._clear_lock:
            self._ctx.storage_manager.memcheck()
            self._ctx.storage_manager.clear(force=force)
            self._ctx.storage_manager.memcheck()

    @request_handler()
    def noop(self, _request: management_pb.NoopRequest) -> management_pb.NoopResponse:
        """Return the server health reply."""
        return management_pb.NoopResponse(message="OK")

    @request_handler(HandlerType.BLOCKING)
    def report_block_allocation(
        self, request: management_pb.ReportBlockAllocationRequest
    ) -> management_pb.ReportBlockAllocationResponse:
        """Publish the scheduler's block allocation records to the event bus."""
        self._ctx.event_bus.publish(
            Event(
                event_type=EventType.MP_VLLM_BLOCK_ALLOCATION,
                metadata={
                    "instance_id": request.instance_id,
                    "model_name": request.model_name,
                    "records": [
                        BlockAllocationRecord(
                            req_id=record.req_id,
                            new_block_ids=list(record.new_block_ids),
                            new_token_ids=list(record.new_token_ids),
                        )
                        for record in request.records
                    ],
                },
            )
        )
        return management_pb.ReportBlockAllocationResponse()

    @request_handler()
    def report_request_snapshot(
        self, request: management_pb.ReportRequestSnapshotRequest
    ) -> management_pb.ReportRequestSnapshotResponse:
        """Publish request observations to interested event-bus subscribers.

        Args:
            request: A ``ReportRequestSnapshotRequest`` with these fields:
                snapshot: Immutable scheduler observations, including empty updates.

        Returns:
            An empty response. Completion does not acknowledge subscriber
            delivery.
        """
        snapshot = RequestSnapshot(
            scheduler_id=request.snapshot.scheduler_id,
            sequence=request.snapshot.sequence,
            model_name=request.snapshot.model_name,
            scheduling_policy=request.snapshot.scheduling_policy,
            requests=tuple(
                (
                    RequestSnapshotEntry(
                        request_id=item.request_id,
                        token_ids=tuple(item.token_ids),
                        priority=item.priority,
                        arrival_time=item.arrival_time,
                        status=item.status,
                    )
                    for item in request.snapshot.requests
                )
            ),
        )
        if self._ctx.event_bus.has_subscribers(EventType.MP_REQUEST_SNAPSHOT):
            self._ctx.event_bus.publish(
                Event(
                    event_type=EventType.MP_REQUEST_SNAPSHOT,
                    metadata={"snapshot": snapshot},
                )
            )
        return management_pb.ReportRequestSnapshotResponse()
