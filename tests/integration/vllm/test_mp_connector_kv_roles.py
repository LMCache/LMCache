# SPDX-License-Identifier: Apache-2.0
"""Role contracts through public MP connector APIs; network/GPU I/O is stubbed."""

# Standard
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock
from weakref import ref
import gc
import os
import weakref

# Third Party
import pytest
import torch

pytest.importorskip("vllm", reason="MP connector imports vLLM at module top")

# Third Party
from vllm.config import KVTransferConfig, VllmConfig  # noqa: E402
from vllm.distributed.kv_events import (  # noqa: E402
    BlockRemoved,
    BlockStored,
)
from vllm.distributed.kv_transfer.kv_connector.factory import (  # noqa: E402
    KVConnectorFactory,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (  # noqa: E402
    MultiConnector,
)
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.v1 import kv_cache_interface  # noqa: E402
from vllm.v1.core.sched.output import SchedulerOutput  # noqa: E402
from vllm.v1.kv_cache_interface import KVCacheConfig  # noqa: E402
from vllm.v1.outputs import KVConnectorOutput  # noqa: E402
from vllm.v1.request import Request, RequestStatus  # noqa: E402
from vllm.v1.utils import ConstantList  # noqa: E402

# First Party
from lmcache import torch_dev, torch_device_type  # noqa: E402
from lmcache.integration.vllm import lmcache_mp_connector as connector_mod  # noqa: E402
from lmcache.integration.vllm import vllm_multi_process_adapter as adapter_mod
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (  # noqa: E402
    LMCacheMPConnectorMetadata,
)
from lmcache.integration.vllm.utils import mm_hash_to_token_values  # noqa: E402
from lmcache.integration.vllm.vllm_multi_process_adapter import LoadStoreOp
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.common.utils import CacheRemoveEvent, CacheStoreEvent  # noqa: E402
from lmcache.v1.multiprocess.custom_types import RequestSnapshotEntry
from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend  # noqa: E402


def _config(transfer_config: KVTransferConfig) -> VllmConfig:
    return cast(
        VllmConfig,
        SimpleNamespace(
            model_config=SimpleNamespace(model="test-model", use_mla=False),
            parallel_config=SimpleNamespace(
                world_size=1, rank=0, tensor_parallel_size=1, pipeline_parallel_size=1
            ),
            cache_config=SimpleNamespace(block_size=4, enable_prefix_caching=True),
            scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
            kv_transfer_config=transfer_config,
        ),
    )


def _request(request_id: str = "request") -> Request:
    return cast(
        Request,
        SimpleNamespace(
            request_id=request_id,
            cache_salt="",
            lora_request=None,
            all_token_ids=list(range(12)),
            num_prompt_tokens=12,
            status=RequestStatus.WAITING,
            priority=0,
            arrival_time=1.0,
            resumable=False,
            num_computed_tokens=0,
            kv_transfer_params=None,
        ),
    )


def _schedule(
    request_id: str = "request",
    num_tokens: int = 0,
    block_ids: tuple[list[int], ...] = (),
    *,
    new: bool = False,
    num_computed_tokens: int = 0,
) -> SchedulerOutput:
    return cast(
        SchedulerOutput,
        SimpleNamespace(
            scheduled_new_reqs=(
                [
                    SimpleNamespace(
                        req_id=request_id,
                        block_ids=block_ids,
                        num_computed_tokens=num_computed_tokens,
                    )
                ]
                if new and num_tokens
                else []
            ),
            scheduled_cached_reqs=SimpleNamespace(
                req_ids=[request_id] if not new and num_tokens else [],
                new_block_ids=[block_ids] if not new and num_tokens else [],
                resumed_req_ids=set(),
                num_computed_tokens=(
                    [num_computed_tokens] if not new and num_tokens else []
                ),
            ),
            num_scheduled_tokens={request_id: num_tokens} if num_tokens else {},
            total_num_scheduled_tokens=num_tokens,
        ),
    )


@pytest.fixture(params=["kv_consumer", "kv_producer", "kv_both"])
def kv_role(request: pytest.FixtureRequest) -> str:
    """Exercise all roles supported by KVTransferConfig."""
    return request.param


@pytest.fixture(params=[False, True])
def lazy_offload(request: pytest.FixtureRequest) -> bool:
    """Exercise eager storage and actual FIFO lazy draining."""
    return request.param


@pytest.fixture
def mock_io(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Stub transport, telemetry and GPU resources, keeping worker logic real."""
    # Direct connector tests can exercise readiness with the stable vLLM wheel.
    # Real MultiConnector readiness dispatch is tested only when upstream has it.
    monkeypatch.setattr(
        KVConnectorBase_V1, "on_kv_cache_ready", MagicMock(), raising=False
    )
    scheduler = MagicMock(lmcache_tokens_per_chunk=4)
    scheduler.check_lookup_result.return_value = 0
    scheduler.report_request_snapshot.return_value = True
    transfer = MagicMock()
    transfer.create_recorded_event.return_value = None
    for submit in (transfer.submit_store, transfer.submit_retrieve):
        submit.return_value.query.return_value = True
        submit.return_value.result.return_value = True
    telemetry = MagicMock()
    heartbeat = MagicMock()
    pool = MagicMock(blocks=[SimpleNamespace(block_hash=bytes([i])) for i in range(8)])
    monkeypatch.setattr(
        connector_mod, "LMCacheMPSchedulerAdapter", lambda **kw: scheduler
    )
    monkeypatch.setattr(connector_mod, "print_banner_once", MagicMock())
    monkeypatch.setattr(connector_mod, "vllm_layout_hints", lambda config: {})
    monkeypatch.setattr(adapter_mod.RequestClientFactory, "create", MagicMock())
    monkeypatch.setattr(adapter_mod, "get_lmcache_chunk_size", lambda *a, **kw: 4)
    monkeypatch.setattr(adapter_mod, "get_experimental", lambda *a, **kw: set())
    monkeypatch.setattr(adapter_mod, "HeartbeatThread", heartbeat)
    monkeypatch.setattr(adapter_mod, "set_ipc_policy", MagicMock())
    monkeypatch.setattr(
        adapter_mod, "create_transfer_context", lambda *a, **kw: transfer
    )
    monkeypatch.setattr(
        adapter_mod.RequestTelemetryFactory, "create", lambda **kw: telemetry
    )
    return SimpleNamespace(
        scheduler=scheduler,
        transfer=transfer,
        telemetry=telemetry,
        heartbeat=heartbeat,
        pool=pool,
        kv_caches={"layer": torch.empty(2, 8, 4, 1, 8)},
    )


@pytest.fixture
def connectors(
    kv_role: str, lazy_offload: bool, mock_io: SimpleNamespace
) -> Iterator[tuple[LMCacheMPConnector, LMCacheMPConnector]]:
    """Construct real scheduler/worker connectors and a bound lazy manager."""
    config = _config(
        KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role=kv_role,
            kv_connector_extra_config={
                "lmcache.mp.lazy_offload": lazy_offload,
                "lmcache.mp.lazy_offload_policy": "FIFO",
                "lmcache.mp.lazy_offload_threshold": 1,
                "lmcache.mp.lazy_offload_select_count": 1,
            },
        )
    )
    scheduler = LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)
    worker = LMCacheMPConnector(config, KVConnectorRole.WORKER)
    scheduler.bind_gpu_block_pool(mock_io.pool)
    worker.register_kv_caches(mock_io.kv_caches)
    worker.on_kv_cache_ready()
    try:
        yield scheduler, worker
    finally:
        worker.shutdown()
        scheduler.shutdown()


@pytest.fixture
def snapshot_connector(mock_io: SimpleNamespace) -> Iterator[LMCacheMPConnector]:
    """Enable scheduler snapshots with the regular transport stubs."""
    config = _config(
        KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"lmcache.mp.request_snapshot": True},
        )
    )
    config.scheduler_config.policy = "priority"
    connector = LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)
    try:
        yield connector
    finally:
        connector.shutdown()


@pytest.fixture
def throttled_snapshot_connector(
    mock_io: SimpleNamespace,
) -> Iterator[LMCacheMPConnector]:
    """Report snapshots at a 100 ms interval using the public configuration."""
    config = _config(
        KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "lmcache.mp.request_snapshot": True,
                "lmcache.mp.request_snapshot_interval_ms": 100,
            },
        )
    )
    config.scheduler_config.policy = "priority"
    connector = LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)
    try:
        yield connector
    finally:
        connector.shutdown()


@pytest.mark.parametrize("enabled", [None, False])
def test_disabled_request_snapshots_do_not_read_tokens(
    mock_io: SimpleNamespace, enabled: bool | None
) -> None:
    """Default and explicit opt-out preserve the existing no-lookup arrival path."""
    options = {} if enabled is None else {"lmcache.mp.request_snapshot": enabled}
    connector = LMCacheMPConnector(
        _config(
            KVTransferConfig(
                kv_connector="LMCacheMPConnector",
                kv_role="kv_both",
                kv_connector_extra_config=options,
            )
        ),
        KVConnectorRole.SCHEDULER,
    )
    request = _request()
    tokens = MagicMock()
    tokens.__iter__.side_effect = AssertionError("disabled snapshots read tokens")
    request.all_token_ids = tokens
    try:
        connector.on_new_request(request)
        connector.build_connector_meta(_schedule())
        mock_io.scheduler.report_request_snapshot.assert_not_called()
        mock_io.scheduler.maybe_submit_lookup_request.assert_not_called()
    finally:
        connector.shutdown()


def test_request_snapshot_includes_waiting_and_resumable_requests_once(
    snapshot_connector: LMCacheMPConnector, mock_io: SimpleNamespace
) -> None:
    """Arrival bookkeeping includes unscheduled requests without initiating lookup."""
    waiting = _request("waiting")
    resumable = _request("resumable")
    resumable.resumable = True
    for request in (waiting, resumable, waiting):
        snapshot_connector.on_new_request(request)
    mock_io.scheduler.report_request_snapshot.assert_not_called()

    snapshot_connector.build_connector_meta(_schedule())

    mock_io.scheduler.report_request_snapshot.assert_called_once()
    entries, policy = mock_io.scheduler.report_request_snapshot.call_args.args
    assert isinstance(entries, tuple)
    assert len(entries) == 2
    assert set(entries) == {
        RequestSnapshotEntry("waiting", tuple(range(12)), 0, 1.0, "WAITING"),
        RequestSnapshotEntry("resumable", tuple(range(12)), 0, 1.0, "WAITING"),
    }
    assert policy == "priority"
    mock_io.scheduler.maybe_submit_lookup_request.assert_not_called()


def test_request_snapshot_copies_live_state_at_each_step(
    snapshot_connector: LMCacheMPConnector, mock_io: SimpleNamespace
) -> None:
    """Later tokens and preemption update the next snapshot, preserving old copies."""
    request = _request()
    tokens = list(range(12))
    request.all_token_ids = tokens
    snapshot_connector.on_new_request(request)
    snapshot_connector.build_connector_meta(_schedule())
    first_snapshot = mock_io.scheduler.report_request_snapshot.call_args.args[0]

    for status in (RequestStatus.RUNNING, RequestStatus.PREEMPTED):
        request.status = status
        request.priority = -1
        tokens.append(len(tokens))
        snapshot_connector.build_connector_meta(_schedule())
        mock_io.scheduler.report_request_snapshot.assert_called_with(
            (RequestSnapshotEntry("request", tuple(tokens), -1, 1.0, status.name),),
            "priority",
        )

    assert first_snapshot == (
        RequestSnapshotEntry("request", tuple(range(12)), 0, 1.0, "WAITING"),
    )
    assert mock_io.scheduler.report_request_snapshot.call_count == 3


def test_request_snapshot_interval_skips_copying_and_reports_latest_state(
    throttled_snapshot_connector: LMCacheMPConnector,
    mock_io: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skipped steps avoid token copies; the due step includes current arrivals."""
    now = 100.0
    monkeypatch.setattr(connector_mod.time, "monotonic", lambda: now)
    connector = throttled_snapshot_connector
    request = _request()
    connector.on_new_request(request)
    connector.build_connector_meta(_schedule())
    assert mock_io.scheduler.report_request_snapshot.call_count == 1

    tokens = MagicMock()
    tokens.__iter__.side_effect = AssertionError("throttled snapshots read tokens")
    request.all_token_ids = tokens
    now = 100.05
    connector.build_connector_meta(_schedule())
    assert mock_io.scheduler.report_request_snapshot.call_count == 1

    arriving = _request("arriving")
    arriving.all_token_ids = tokens
    connector.on_new_request(arriving)
    now = 100.099
    connector.build_connector_meta(_schedule())
    assert mock_io.scheduler.report_request_snapshot.call_count == 1

    request.all_token_ids = list(range(14))
    request.status = RequestStatus.RUNNING
    request.priority = -1
    arriving.all_token_ids = [21, 22]
    now = 100.1
    connector.build_connector_meta(_schedule())

    assert mock_io.scheduler.report_request_snapshot.call_count == 2
    entries, policy = mock_io.scheduler.report_request_snapshot.call_args.args
    assert set(entries) == {
        RequestSnapshotEntry("request", tuple(range(14)), -1, 1.0, "RUNNING"),
        RequestSnapshotEntry("arriving", (21, 22), 0, 1.0, "WAITING"),
    }
    assert policy == "priority"


def test_request_snapshot_interval_reports_final_empty_immediately(
    throttled_snapshot_connector: LMCacheMPConnector,
    mock_io: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry a skipped final empty snapshot on the next step, then resume cadence."""
    now = 100.0
    monkeypatch.setattr(connector_mod.time, "monotonic", lambda: now)
    connector = throttled_snapshot_connector
    request = _request()
    connector.on_new_request(request)
    connector.build_connector_meta(_schedule())

    request.status = RequestStatus.FINISHED_STOPPED
    connector.request_finished(request, [])
    report = mock_io.scheduler.report_request_snapshot
    report.return_value = False
    now = 100.01
    connector.build_connector_meta(_schedule())
    assert report.call_count == 2
    report.assert_called_with((), "priority")

    report.return_value = True
    now = 100.02
    connector.build_connector_meta(_schedule())
    assert report.call_count == 3
    report.assert_called_with((), "priority")

    now = 100.03
    connector.build_connector_meta(_schedule())
    assert report.call_count == 3


@pytest.mark.parametrize("value", [-1, True, False, 100.0, "100", None])
def test_request_snapshot_interval_rejects_invalid_values(
    mock_io: SimpleNamespace, value: object
) -> None:
    """The interval accepts only non-negative integer milliseconds."""
    config = _config(
        KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "lmcache.mp.request_snapshot": True,
                "lmcache.mp.request_snapshot_interval_ms": value,
            },
        )
    )
    with pytest.raises(ValueError, match="request_snapshot_interval_ms"):
        LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)


def test_request_snapshot_shutdown_releases_observed_requests(
    snapshot_connector: LMCacheMPConnector,
) -> None:
    """Shutdown releases scheduler references even when requests have not finished."""
    request = Request(
        request_id="request",
        prompt_token_ids=[1, 2],
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    request_ref = ref(request)
    snapshot_connector.on_new_request(request)
    del request
    assert request_ref() is not None

    snapshot_connector.shutdown()

    assert request_ref() is None


@pytest.mark.parametrize("lookup_started", [False, True])
def test_request_snapshot_removes_finished_or_cancelled_requests(
    snapshot_connector: LMCacheMPConnector,
    mock_io: SimpleNamespace,
    lookup_started: bool,
) -> None:
    """Completion and cancellation before lookup both produce an empty next snapshot."""
    request = _request()
    snapshot_connector.on_new_request(request)
    snapshot_connector.build_connector_meta(_schedule())
    if lookup_started:
        assert snapshot_connector.get_num_new_matched_tokens(request, 0) == (0, False)
        request.status = RequestStatus.FINISHED_STOPPED
    else:
        request.status = RequestStatus.FINISHED_ABORTED

    snapshot_connector.request_finished(request, [])
    snapshot_connector.build_connector_meta(_schedule())

    mock_io.scheduler.report_request_snapshot.assert_called_with((), "priority")


@pytest.mark.parametrize("save_decode_cache", [None, False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_decode_store_policy_through_scheduler(
    mock_io: SimpleNamespace, save_decode_cache: bool | None, lazy: bool
) -> None:
    """The configured write policy applies before immediate or lazy storage."""
    options = {"lmcache.mp.lazy_offload": lazy}
    if save_decode_cache is not None:
        options["lmcache.mp.save_decode_cache"] = save_decode_cache
    config = _config(
        KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config=options,
        )
    )
    connector = LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)
    connector.bind_gpu_block_pool(mock_io.pool)
    request = _request()
    request.num_prompt_tokens = 6
    try:
        assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
        connector.update_state_after_alloc(
            request, MagicMock(get_block_ids=lambda: ([0, 1, 2],)), 0
        )
        connector.build_connector_meta(_schedule(num_tokens=6, new=True))
        # Decode finishes the partial prompt chunk and one all-output chunk.
        metadata = connector.build_connector_meta(_schedule(num_tokens=6))
        tracker = connector.request_trackers[request.request_id]
        assert tracker.num_stored_tokens == (12 if save_decode_cache else 4)
        if not lazy:
            if save_decode_cache:
                assert [(m.op.start, m.op.end) for m in metadata.requests] == [(4, 12)]
            else:
                assert metadata.requests == []
    finally:
        connector.shutdown()


@pytest.mark.parametrize("value", ["false", "true", 0, 1, None])
def test_decode_store_policy_rejects_non_boolean(
    mock_io: SimpleNamespace, value: object
) -> None:
    """A string 'false' must never silently enable decode storage."""
    config = _config(
        KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config={"lmcache.mp.save_decode_cache": value},
        )
    )
    with pytest.raises(ValueError, match="save_decode_cache must be a boolean"):
        LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)


def test_worker_sleep_hooks_drop_and_redo_registration(
    mock_io: SimpleNamespace,
) -> None:
    """vLLM's unregister/restore hooks reach the server once per transition."""
    config = _config(
        KVTransferConfig(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    )
    worker = LMCacheMPConnector(config, KVConnectorRole.WORKER)
    worker.register_kv_caches(mock_io.kv_caches)
    worker.on_kv_cache_ready()
    try:
        worker.unregister_kv_caches()
        worker.unregister_kv_caches()
        mock_io.transfer.unregister.assert_called_once_with()
        mock_io.transfer.close.assert_called_once_with()

        worker.restore_kv_caches()
        worker.restore_kv_caches()
        assert mock_io.transfer.register.call_count == 2
    finally:
        worker.shutdown()


def test_chunked_prefill_stores_and_completion(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    kv_role: str,
    lazy_offload: bool,
    mock_io: SimpleNamespace,
) -> None:
    """Only writers store new/cached chunks and wait for real save completions."""
    scheduler, worker = connectors
    can_store = kv_role != "kv_consumer"
    request = _request()
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    scheduler.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: ([1],)), 0
    )
    mock_io.transfer.submit_store.return_value.query.return_value = False
    for step in range(3):
        metadata = scheduler.build_connector_meta(
            _schedule(num_tokens=4, block_ids=([step + 1],), new=step == 0)
        )
        assert isinstance(metadata, LMCacheMPConnectorMetadata)
        tracker = scheduler.request_trackers[request.request_id]
        assert tracker.num_scheduled_tokens == (step + 1) * 4
        assert tracker.allocated_block_ids == {0: list(range(1, step + 2))}
        assert tracker.num_stored_tokens == ((step + 1) * 4 if can_store else 0)
        if can_store and not lazy_offload:
            assert len(metadata.requests) == 1
            meta = metadata.requests[0]
            assert (meta.direction, meta.op.start, meta.op.end, meta.op.block_ids) == (
                "STORE",
                step * 4,
                (step + 1) * 4,
                [[step + 1]],
            )
        else:
            assert metadata.requests == []
        worker.bind_connector_metadata(metadata)
        worker.wait_for_save()
        assert not any(worker.get_finished(set()))

    mock_io.scheduler.cleanup_lookup_result.reset_mock()
    assert scheduler.request_finished(request, [1, 2, 3]) == (
        can_store and not lazy_offload,
        None,
    )
    assert scheduler.request_trackers == {}
    mock_io.scheduler.cleanup_lookup_result.assert_called_once_with("request")

    if lazy_offload:
        # A later token step drains a writer's completed request, never a consumer's.
        trigger = _request("trigger")
        assert scheduler.get_num_new_matched_tokens(trigger, 0) == (0, False)
        scheduler.update_state_after_alloc(
            trigger, MagicMock(get_block_ids=lambda: ([4],)), 0
        )
        metadata = scheduler.build_connector_meta(
            _schedule("trigger", 1, ([4],), new=True)
        )
        assert len(metadata.requests) == int(can_store)
        if can_store:
            mock_io.scheduler.end_session.assert_not_called()
            meta = metadata.requests[0]
            assert (meta.request_id, meta.op.start, meta.op.end, meta.op.block_ids) == (
                "request",
                0,
                12,
                [[1, 2, 3]],
            )
        assert scheduler.has_pending_push_work() is can_store
        worker.bind_connector_metadata(metadata)
        worker.wait_for_save()
    else:
        # The next step's metadata carries the request_finished decision.
        metadata = scheduler.build_connector_meta(_schedule())
        assert metadata.delay_free_req_ids == ({"request"} if can_store else set())
        worker.bind_connector_metadata(metadata)
        worker.start_load_kv(MagicMock())

    assert not any(worker.get_finished({"request"}))
    mock_io.telemetry.on_request_store_finished.assert_not_called()
    mock_io.transfer.submit_store.return_value.query.return_value = True
    sending, receiving = worker.get_finished({"request"})
    assert (sending or set()) == (
        {"request"} if can_store and not lazy_offload else set()
    )
    assert not receiving
    scheduler.update_connector_output(
        KVConnectorOutput(kv_connector_worker_meta=worker.build_connector_worker_meta())
    )
    assert not scheduler.has_pending_push_work()
    mock_io.scheduler.end_session.assert_called_once_with("request")
    assert mock_io.transfer.submit_store.call_count == (
        (1 if lazy_offload else 3) if can_store else 0
    )
    if can_store:
        mock_io.telemetry.on_request_store_finished.assert_called_once_with(
            request_ids_set={"request"},
            model_name="test-model",
            world_size=1,
            kv_rank=0,
        )
    else:
        mock_io.telemetry.on_request_store_finished.assert_not_called()
    assert not any(worker.get_finished({"request"}))


@pytest.mark.parametrize("retrieve_success", [False, True])
def test_lookup_retrieve_and_cleanup(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    kv_role: str,
    lazy_offload: bool,
    mock_io: SimpleNamespace,
    retrieve_success: bool,
) -> None:
    """Every role retains lookup, receive completion/error reporting and stats."""
    scheduler, worker = connectors
    request = _request()
    request.kv_transfer_params = {"cached_token_stats": True}
    mock_io.scheduler.check_lookup_result.side_effect = [None, 8]
    assert scheduler.get_num_new_matched_tokens(request, 4) == (None, True)
    assert scheduler.get_num_new_matched_tokens(request, 4) == (4, True)
    scheduler.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: ([1, 2],)), 4
    )
    metadata = scheduler.build_connector_meta(_schedule())
    assert len(metadata.requests) == 1
    meta = metadata.requests[0]
    assert (meta.direction, meta.op.start, meta.op.end, meta.op.block_ids) == (
        "RETRIEVE",
        4,
        8,
        [[2]],
    )
    worker.bind_connector_metadata(metadata)
    future = mock_io.transfer.submit_retrieve.return_value
    future.query.return_value = False
    future.result.return_value = retrieve_success
    worker.start_load_kv(MagicMock())
    with pytest.MonkeyPatch.context() as patcher:
        submit = MagicMock(wraps=worker.worker_adapter.batched_submit_store_requests)
        patcher.setattr(worker.worker_adapter, "batched_submit_store_requests", submit)
        worker.wait_for_save()
        submit.assert_not_called()
    mock_io.transfer.submit_store.assert_not_called()
    mock_io.transfer.submit_retrieve.assert_called_once()
    assert not any(worker.get_finished(set()))
    future.query.return_value = True
    sending, receiving = worker.get_finished(set())
    assert not sending
    assert receiving == {"request"}
    scheduler.update_connector_output(KVConnectorOutput(finished_recving=receiving))
    assert worker.get_block_ids_with_load_errors() == (
        set() if retrieve_success else {2}
    )
    assert not any(worker.get_finished(set()))
    mock_io.scheduler.cleanup_lookup_result.reset_mock()
    delay_free, params = scheduler.request_finished(request, [1, 2])
    assert delay_free is False
    assert params == {
        "cached_token_stats": {
            "num_vllm_cached_tokens": 4,
            "num_lmcache_cached_tokens": 8,
            "num_lmcache_extra_cached_tokens": 4,
        }
    }
    assert scheduler.request_trackers == {}
    mock_io.scheduler.cleanup_lookup_result.assert_called_once_with("request")
    mock_io.scheduler.end_session.assert_called_once_with("request")
    worker.bind_connector_metadata(scheduler.build_connector_meta(_schedule()))
    worker.start_load_kv(MagicMock())
    assert not any(worker.get_finished({"request"}))
    # Telemetry still sees the finish (examples/disagg_prefill_mp waits on it).
    if kv_role != "kv_consumer" and not lazy_offload:
        mock_io.telemetry.on_request_store_finished.assert_called_once_with(
            request_ids_set={"request"},
            model_name="test-model",
            world_size=1,
            kv_rank=0,
        )


def test_cached_token_stats_without_lookup(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
) -> None:
    """Aborted while waiting, so it never reached a lookup."""
    scheduler, _ = connectors
    request = _request()
    request.kv_transfer_params = {"cached_token_stats": True}
    request.status = RequestStatus.FINISHED_ABORTED
    _, params = scheduler.request_finished(request, [])
    assert params == {
        "cached_token_stats": {
            "num_vllm_cached_tokens": 0,
            "num_lmcache_cached_tokens": 0,
            "num_lmcache_extra_cached_tokens": 0,
        }
    }
    assert scheduler.request_trackers == {}


@pytest.mark.parametrize("num_groups,legacy_api", [(1, False), (2, False), (2, True)])
@pytest.mark.parametrize("retrieve_success", [False, True])
def test_receive_failure_reporting(
    mock_io: SimpleNamespace,
    lazy_offload: bool,
    monkeypatch: pytest.MonkeyPatch,
    num_groups: int,
    legacy_api: bool,
    retrieve_success: bool,
) -> None:
    """Hybrid failures use request IDs; single-group and old engines keep blocks."""
    if legacy_api:
        monkeypatch.setattr(
            connector_mod, "KVConnectorTransferResults", None, raising=False
        )
    elif not hasattr(KVConnectorBase_V1, "get_transfer_results"):
        pytest.skip("vLLM does not expose request-level transfer results")
    config = _config(
        KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={"lmcache.mp.lazy_offload": lazy_offload},
        )
    )
    spec_type = getattr(
        kv_cache_interface, "FullAttentionSpec", kv_cache_interface.AttentionSpec
    )
    spec = spec_type(block_size=4, num_kv_heads=1, head_size=8, dtype=torch.float32)
    if hasattr(kv_cache_interface, "KVCacheGroup"):
        # Third Party
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        groups = [
            kv_cache_interface.KVCacheGroup(
                kv_cache_specs={f"layer{i}": spec},
                manager_config=kv_cache_interface.ManagerConfig(
                    FullAttentionManager, FullAttentionManager.Params()
                ),
                block_size=spec.block_size,
            )
            for i in range(num_groups)
        ]
    else:
        groups = [
            kv_cache_interface.KVCacheGroupSpec([f"layer{i}"], spec)
            for i in range(num_groups)
        ]
    cache_config = KVCacheConfig(
        num_blocks=8,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )
    worker = LMCacheMPConnector(config, KVConnectorRole.WORKER, cache_config)
    try:
        worker.register_kv_caches(
            {f"layer{i}": mock_io.kv_caches["layer"].clone() for i in range(num_groups)}
        )
        worker.on_kv_cache_ready()
        future = mock_io.transfer.submit_retrieve.return_value
        future.query.return_value = False
        future.result.return_value = retrieve_success
        worker.worker_adapter.submit_retrieve_request(
            "request",
            LoadStoreOp(
                token_bytes=pack_token_ids([1, 2, 3, 4]),
                block_ids=[[2]] * num_groups,
                start=0,
                end=4,
            ),
            None,
        )
        assert not any(worker.get_finished(set()))
        future.query.return_value = True
        if legacy_api:
            sending, receiving = worker.get_finished(set())
        else:
            result = worker.get_transfer_results(set())
            sending, receiving = result.finished_sending, result.finished_recving
            assert result.failed_recving == (
                {"request"} if num_groups > 1 and not retrieve_success else set()
            )
        assert not sending
        assert receiving == {"request"}
        assert worker.get_block_ids_with_load_errors() == (
            {2} if not retrieve_success and (legacy_api or num_groups == 1) else set()
        )
        if legacy_api:
            assert not any(worker.get_finished(set()))
        else:
            result = worker.get_transfer_results(set())
            assert not (
                result.finished_sending
                or result.finished_recving
                or result.failed_recving
            )
        assert worker.get_block_ids_with_load_errors() == set()
    finally:
        worker.shutdown()


@pytest.mark.parametrize("finish_at", ["loading", "reported", "consumed"])
def test_load_only_request_is_never_reported_as_sending(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    mock_io: SimpleNamespace,
    finish_at: str,
) -> None:
    """A request that finishes while loading has no store to wait for.

    vLLM frees it on its finished_recving report, or at once if that report
    was already consumed, and asserts on any finished_sending report for it.
    EngineCore processes aborts after the worker reports and before
    update_from_output ("reported", #5937), or between steps ("consumed").
    """
    scheduler, worker = connectors
    request = _request()
    mock_io.scheduler.check_lookup_result.return_value = 8
    assert scheduler.get_num_new_matched_tokens(request, 4) == (4, True)
    scheduler.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: ([1, 2],)), 4
    )
    future = mock_io.transfer.submit_retrieve.return_value
    future.query.return_value = finish_at != "loading"
    worker.bind_connector_metadata(scheduler.build_connector_meta(_schedule()))
    worker.start_load_kv(MagicMock())
    sending, receiving = worker.get_finished(set())
    assert not sending
    assert receiving == (set() if finish_at == "loading" else {"request"})

    if finish_at == "consumed":
        scheduler.update_connector_output(KVConnectorOutput(finished_recving=receiving))
    assert scheduler.request_finished(request, [1, 2]) == (False, None)
    if finish_at == "reported":
        scheduler.update_connector_output(KVConnectorOutput(finished_recving=receiving))

    metadata = scheduler.build_connector_meta(_schedule())
    assert metadata.delay_free_req_ids == set()
    worker.bind_connector_metadata(metadata)
    worker.start_load_kv(MagicMock())
    assert not any(worker.get_finished({"request"}))
    if finish_at == "loading":
        future.query.return_value = True
        sending, receiving = worker.get_finished(set())
        assert not sending
        assert receiving == {"request"}


@pytest.mark.parametrize("kv_role", ["kv_both"])
@pytest.mark.parametrize("lazy_offload", [False])
def test_reload_after_preemption_is_not_reported_as_sending(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    mock_io: SimpleNamespace,
) -> None:
    """A preempted request starts over: its earlier stores do not delay a
    free while it loads again."""
    scheduler, worker = connectors
    request = _request()
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    scheduler.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: ([1],)), 0
    )
    metadata = scheduler.build_connector_meta(
        _schedule(num_tokens=4, block_ids=([1],), new=True)
    )
    assert [meta.direction for meta in metadata.requests] == ["STORE"]
    worker.bind_connector_metadata(metadata)
    worker.start_load_kv(MagicMock())
    worker.wait_for_save()
    assert not any(worker.get_finished(set()))

    # Preempted; the next lookup hits the stored chunk and loads it again.
    request.status = RequestStatus.PREEMPTED
    mock_io.scheduler.check_lookup_result.return_value = 4
    assert scheduler.get_num_new_matched_tokens(request, 0) == (4, True)
    scheduler.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: ([2],)), 4
    )
    metadata = scheduler.build_connector_meta(_schedule())
    assert [meta.direction for meta in metadata.requests] == ["RETRIEVE"]
    worker.bind_connector_metadata(metadata)
    worker.start_load_kv(MagicMock())
    assert worker.get_finished(set()) == (set(), {"request"})

    assert scheduler.request_finished(request, [2]) == (False, None)
    scheduler.update_connector_output(KVConnectorOutput(finished_recving={"request"}))
    worker.bind_connector_metadata(scheduler.build_connector_meta(_schedule()))
    worker.start_load_kv(MagicMock())
    assert not any(worker.get_finished({"request"}))


@pytest.mark.parametrize("kv_role", ["kv_both"])
@pytest.mark.parametrize("lazy_offload", [False])
@pytest.mark.parametrize("dropped_by", ["non_writer", "unhealthy"])
def test_delayed_request_is_reported_by_ranks_without_its_store(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    mock_io: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    dropped_by: str,
) -> None:
    """vLLM frees a delayed request once every rank reports it, including
    ranks that never created its store future."""
    scheduler, worker = connectors
    request = _request()
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    scheduler.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: ([1],)), 0
    )
    worker.bind_connector_metadata(
        scheduler.build_connector_meta(
            _schedule(num_tokens=4, block_ids=([1],), new=True)
        )
    )
    worker.start_load_kv(MagicMock())
    if dropped_by == "non_writer":
        monkeypatch.setattr(
            adapter_mod.LMCacheMPWorkerAdapter,
            "is_kv_writer",
            property(lambda self: False),
        )
    else:
        worker.worker_adapter._health_event.clear()
    worker.wait_for_save()
    mock_io.transfer.submit_store.assert_not_called()

    assert scheduler.request_finished(request, [1]) == (True, None)
    metadata = scheduler.build_connector_meta(_schedule())
    assert metadata.delay_free_req_ids == {"request"}
    worker.bind_connector_metadata(metadata)
    worker.start_load_kv(MagicMock())
    assert worker.get_finished({"request"}) == ({"request"}, set())
    assert not any(worker.get_finished({"request"}))


@pytest.mark.parametrize("mp_role", ["kv_both", "kv_consumer"])
@pytest.mark.parametrize("peer_delays_free", [False, True])
@pytest.mark.skipif(
    not hasattr(MultiConnector, "on_kv_cache_ready"),
    reason="Real MultiConnector readiness requires vLLM #66574",
)
def test_multi_connector_child_role_and_completion(
    mp_role: str,
    peer_delays_free: bool,
    mock_io: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real MultiConnector construction honors child roles and combines completions."""
    scheduler_peer = MagicMock()
    scheduler_peer.get_num_new_matched_tokens.return_value = (0, False)
    scheduler_peer.request_finished.return_value = (
        peer_delays_free,
        {"remote_engine_id": "peer"},
    )
    worker_peer = MagicMock()
    worker_peer.get_finished.side_effect = [
        (None, None),
        ({"request"} if peer_delays_free else None, None),
    ]
    # MultiConnector polls children through get_transfer_results(), whose base
    # implementation wraps get_finished(). A bare MagicMock would answer that
    # call with a mock whose result sets iterate empty, silently dropping the
    # peer's completions, so route it through the real base implementation.
    worker_peer.get_transfer_results.side_effect = lambda finished_req_ids: (
        KVConnectorBase_V1.get_transfer_results(worker_peer, finished_req_ids)
    )
    peer_factory = MagicMock(side_effect=[scheduler_peer, worker_peer])

    def connector_class(config: KVTransferConfig) -> Any:
        return (
            LMCacheMPConnector
            if config.kv_connector == "LMCacheMPConnector"
            else peer_factory
        )

    monkeypatch.setattr(KVConnectorFactory, "get_connector_class", connector_class)
    config = _config(
        KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
                    {"kv_connector": "LMCacheMPConnector", "kv_role": mp_role},
                ]
            },
        )
    )
    scheduler = MultiConnector(config, KVConnectorRole.SCHEDULER, None)
    worker = MultiConnector(config, KVConnectorRole.WORKER, None)
    worker.register_kv_caches(mock_io.kv_caches)
    worker.on_kv_cache_ready()
    request = _request()
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    scheduler.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: ([1],)), 0
    )
    metadata = scheduler.build_connector_meta(
        _schedule(num_tokens=4, block_ids=([1],), new=True)
    )
    can_store = mp_role == "kv_both"
    assert len(metadata.metadata[1].requests) == int(can_store)
    worker.bind_connector_metadata(metadata)
    worker.wait_for_save()
    assert mock_io.transfer.submit_store.call_count == int(can_store)
    assert scheduler.request_finished(request, [1]) == (
        can_store or peer_delays_free,
        {"remote_engine_id": "peer"},
    )
    worker.bind_connector_metadata(scheduler.build_connector_meta(_schedule()))
    worker.start_load_kv(MagicMock())
    sending, receiving = worker.get_finished({"request"})
    assert (sending or set()) == (
        {"request"} if can_store and not peer_delays_free else set()
    )
    assert not receiving
    sending, receiving = worker.get_finished(set())
    assert (sending or set()) == ({"request"} if peer_delays_free else set())
    assert not receiving
    mock_io.scheduler.end_session.assert_called_once_with("request")
    worker.shutdown()
    scheduler.shutdown()


def _kv_event(block_hash: int) -> CacheStoreEvent:
    """An adapter-level server event, as ``get_kv_events`` returns."""
    return CacheStoreEvent(
        block_hashes=[block_hash],
        parent_block_hash=None,
        token_ids=[0, 1, 2, 3],
        lora_id=None,
        block_size=4,
        medium="CPU",
        lora_name=None,
    )


def _stored_hashes(connector: KVConnectorBase_V1) -> list[Any]:
    """Block hashes of the BlockStored events a scheduler connector publishes."""
    return [e.block_hashes[0] for e in connector.take_events()]


@pytest.fixture
def kv_events_queue(mock_io: SimpleNamespace) -> list[list[CacheStoreEvent]]:
    """Per-call results of the scheduler adapter event drain."""
    queue: list[list[CacheStoreEvent]] = []
    mock_io.scheduler.get_kv_events.side_effect = lambda: queue.pop(0) if queue else []
    return queue


def test_kv_events_survive_multi_connector(
    lazy_offload: bool,
    mock_io: SimpleNamespace,
    kv_events_queue: list[list[CacheStoreEvent]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LMCache store events reach a real MultiConnector's take_events (P/D).

    Two steps, so events keep flowing after the first step.
    """
    peer = MagicMock()
    peer.take_events.return_value = []
    peer.get_kv_connector_kv_cache_events.return_value = None
    peer.build_connector_worker_meta.return_value = None
    monkeypatch.setattr(
        KVConnectorFactory,
        "get_connector_class",
        lambda c: (
            LMCacheMPConnector
            if c.kv_connector == "LMCacheMPConnector"
            else MagicMock(return_value=peer)
        ),
    )
    config = _config(
        KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_producer",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                    {
                        "kv_connector": "LMCacheMPConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {
                            "lmcache.mp.lazy_offload": lazy_offload
                        },
                    },
                ]
            },
        )
    )
    cast(Any, config).kv_events_config = SimpleNamespace(enable_kv_cache_events=True)
    scheduler = MultiConnector(config, KVConnectorRole.SCHEDULER, None)
    worker = MultiConnector(config, KVConnectorRole.WORKER, None)
    scheduler.bind_gpu_block_pool(mock_io.pool)
    try:
        kv_events_queue.extend([[_kv_event(11)], [_kv_event(12)]])
        for expected in ([11], [12]):
            # No worker step or output is needed to drain a MultiConnector child.
            assert worker.get_kv_connector_kv_cache_events() is None
            assert worker.build_connector_worker_meta() is None
            assert _stored_hashes(scheduler) == expected
        assert _stored_hashes(scheduler) == []
    finally:
        worker.shutdown()
        scheduler.shutdown()


def test_kv_events_standalone_drain_scheduler_only(
    mock_io: SimpleNamespace, kv_events_queue: list[list[CacheStoreEvent]]
) -> None:
    """Worker hooks cannot consume events queued on the scheduler."""
    config = _config(
        KVTransferConfig(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    )
    cast(Any, config).kv_events_config = SimpleNamespace(enable_kv_cache_events=True)
    scheduler = LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)
    worker = LMCacheMPConnector(config, KVConnectorRole.WORKER)
    try:
        kv_events_queue.extend([[_kv_event(11)], [_kv_event(12)]])
        for expected in ([11], [12]):
            # Same calls vLLM's model runner makes after each step.
            output = KVConnectorOutput(
                kv_cache_events=worker.get_kv_connector_kv_cache_events(),
                kv_connector_worker_meta=worker.build_connector_worker_meta(),
            )
            assert output.kv_cache_events is None
            assert output.kv_connector_worker_meta is None
            scheduler.update_connector_output(output)
            assert _stored_hashes(scheduler) == expected
    finally:
        worker.shutdown()
        scheduler.shutdown()


def test_scheduler_kv_events_preserve_store_remove_store(
    mock_io: SimpleNamespace,
) -> None:
    """A drain preserves every transition without TP aggregation."""
    config = _config(
        KVTransferConfig(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    )
    cast(Any, config).kv_events_config = SimpleNamespace(enable_kv_cache_events=True)
    scheduler = LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)
    mock_io.scheduler.get_kv_events.return_value = [
        _kv_event(11),
        CacheRemoveEvent(block_hashes=[11], medium="CPU"),
        _kv_event(11),
    ]
    try:
        events = list(scheduler.take_events())
        assert [type(event) for event in events] == [
            BlockStored,
            BlockRemoved,
            BlockStored,
        ]
        assert [event.block_hashes for event in events] == [[11], [11], [11]]
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("replay", [0, 128])
def test_full_prompt_hit_retrieves_only_into_the_blocks_vllm_allocates(
    mock_io: SimpleNamespace, replay: int
) -> None:
    """A full-prompt hit must not retrieve past what vLLM allocates. SWA
    replay floors the hit to a block boundary, so the connector gives back the
    last chunk ([8, 12) released); otherwise the whole prompt is loaded and
    vLLM recomputes the last token."""
    config = _config(
        KVTransferConfig(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    )
    scheduler = LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)
    scheduler.bind_gpu_block_pool(mock_io.pool)
    try:
        scheduler._prefix_replay_tokens = replay
        request = _request()  # 12 prompt tokens, chunk 4
        mock_io.scheduler.check_lookup_result.return_value = 12
        need, async_load = scheduler.get_num_new_matched_tokens(request, 0)
        assert need is not None  # the lookup result is ready
        tracker = scheduler.request_trackers[request.request_id]
        assert (need, async_load) == (8 if replay else 12, True)
        if replay:
            assert tracker.num_lmcache_hit_tokens == 8
            assert tracker.pending_free_ranges == [(8, 12)]
        else:
            assert tracker.num_lmcache_hit_tokens == 12
            assert tracker.pending_free_ranges == []
        # vLLM allocates exactly the blocks it was told about (8 tokens = 2
        # blocks under replay); the retrieve must fit in them.
        n_blocks = -(-need // 4)
        scheduler.update_state_after_alloc(
            request,
            MagicMock(get_block_ids=lambda: (list(range(1, n_blocks + 1)),)),
            need,
        )
        metadata = scheduler.build_connector_meta(_schedule())
        assert isinstance(metadata, LMCacheMPConnectorMetadata)
        assert len(metadata.requests) == 1
        meta = metadata.requests[0]
        assert meta.direction == "RETRIEVE"
        assert (meta.op.start, meta.op.end) == (0, 8 if replay else 12)
        assert len(meta.op.block_ids[0]) * 4 >= meta.op.end
        if replay:
            kwargs = mock_io.scheduler.free_lookup_locks.call_args.kwargs
            assert kwargs["extra_ranges"] == ((8, 12),)
    finally:
        scheduler.shutdown()


def test_full_prompt_hit_with_a_sliding_window_group_holds_back_the_last_token(
    mock_io: SimpleNamespace,
) -> None:
    """With a sliding-window group in vLLM's KV cache config, a full-prompt
    hit is reported as P - 1, so vLLM allocates the window of the last
    token it recomputes; the retrieve still covers the whole prompt."""
    config = _config(
        KVTransferConfig(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    )
    layout = {"block_size": 4, "num_kv_heads": 1, "head_size": 8}
    if hasattr(kv_cache_interface, "KVCacheGroup"):
        # Third Party
        from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager

        # Newer vLLM keeps the window in the group's manager config.
        group: Any = kv_cache_interface.KVCacheGroup(
            kv_cache_specs={
                "layer": kv_cache_interface.AttentionSpec(**layout, dtype=torch.float32)
            },
            manager_config=kv_cache_interface.ManagerConfig(
                SlidingWindowManager, SlidingWindowManager.Params(sliding_window=8)
            ),
            block_size=4,
        )
    else:
        spec = kv_cache_interface.SlidingWindowSpec(
            **layout, dtype=torch.float32, sliding_window=8
        )
        group = kv_cache_interface.KVCacheGroupSpec(["layer"], spec)
    cache_config = KVCacheConfig(
        num_blocks=8, kv_cache_tensors=[], kv_cache_groups=[group]
    )
    scheduler = LMCacheMPConnector(config, KVConnectorRole.SCHEDULER, cache_config)
    scheduler.bind_gpu_block_pool(mock_io.pool)
    try:
        request = _request()  # 12 prompt tokens, chunk 4
        mock_io.scheduler.check_lookup_result.return_value = 12
        assert scheduler.get_num_new_matched_tokens(request, 0) == (11, True)
        scheduler.update_state_after_alloc(
            request, MagicMock(get_block_ids=lambda: ([1, 2, 3],)), 11
        )
        metadata = scheduler.build_connector_meta(_schedule())
        assert isinstance(metadata, LMCacheMPConnectorMetadata)
        (meta,) = metadata.requests
        assert meta.direction == "RETRIEVE"
        assert (meta.op.start, meta.op.end) == (0, 12)
        assert meta.op.block_ids == [[1, 2, 3]]
    finally:
        scheduler.shutdown()


def test_full_prompt_hit_one_past_vllms_hit_loads_nothing_and_frees_locks(
    mock_io: SimpleNamespace,
) -> None:
    """vLLM holds P - 1 tokens and recomputes the last one, so the connector
    loads nothing, as on dev, and frees every lookup lock."""
    config = _config(
        KVTransferConfig(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    )
    scheduler = LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)
    scheduler.bind_gpu_block_pool(mock_io.pool)
    try:
        request = _request()  # 12 prompt tokens, chunk 4
        mock_io.scheduler.check_lookup_result.return_value = 12
        assert scheduler.get_num_new_matched_tokens(request, 11) == (0, False)
        scheduler.update_state_after_alloc(
            request, MagicMock(get_block_ids=lambda: ([1, 2, 3],)), 0
        )
        kwargs = mock_io.scheduler.free_lookup_locks.call_args.kwargs
        assert (kwargs["start"], kwargs["end"]) == (0, 12)
        metadata = scheduler.build_connector_meta(_schedule())
        assert isinstance(metadata, LMCacheMPConnectorMetadata)
        assert [meta.direction for meta in metadata.requests] == []
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("multimodal", [False, True])
def test_block_allocation_records_carry_key_token_ids(
    mock_io: SimpleNamespace, multimodal: bool
) -> None:
    """Each allocation record carries the key token ids its blocks cover."""
    prompt = [1, 2, 3, 4] + [99] * 8 + [5, 6]  # image at [4, 12), 14 tokens
    live_token_ids = list(prompt)
    image = SimpleNamespace(
        identifier="0xabcd", mm_position=SimpleNamespace(offset=4, length=8)
    )
    request = cast(
        Request,
        SimpleNamespace(
            request_id="request",
            cache_salt="",
            lora_request=None,
            prompt_token_ids=list(prompt),
            all_token_ids=ConstantList(live_token_ids),
            num_prompt_tokens=len(prompt),
            mm_features=[image] if multimodal else [],
            status=RequestStatus.WAITING,
            num_computed_tokens=0,
            kv_transfer_params=None,
        ),
    )
    image_ids = list(mm_hash_to_token_values("0xabcd", 8)) if multimodal else [99] * 8
    key_ids = [1, 2, 3, 4, *image_ids, 5, 6]
    config = _config(
        KVTransferConfig(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    )
    connector = LMCacheMPConnector(config, KVConnectorRole.SCHEDULER)
    try:
        assert connector.get_num_new_matched_tokens(request, 0) == (0, False)
        connector.update_state_after_alloc(
            request, MagicMock(get_block_ids=lambda: ([1],)), 0
        )
        # Chunked prefill: block 1 covers [0, 4).
        connector.build_connector_meta(
            _schedule(num_tokens=4, block_ids=([1],), new=True)
        )
        expected = [("request", [1], key_ids[:4])]
        # Blocks [2, 3] cover [4, 12): the image, inside the sequence.
        connector.build_connector_meta(
            _schedule(num_tokens=8, block_ids=([2, 3],), num_computed_tokens=4)
        )
        expected.append(("request", [2, 3], key_ids[4:12]))
        # Block 4 covers [12, 16): across the prompt end and past the last token.
        connector.build_connector_meta(
            _schedule(num_tokens=2, block_ids=([4],), num_computed_tokens=12)
        )
        expected.append(("request", [4], key_ids[12:16]))
        live_token_ids.extend([500, 501, 502])
        key_ids += [500, 501, 502]
        # Block 5 covers [16, 20): decode tokens only, past the last token.
        connector.build_connector_meta(
            _schedule(num_tokens=3, block_ids=([5],), num_computed_tokens=14)
        )
        expected.append(("request", [5], key_ids[16:20]))
        records = [
            (r.req_id, r.new_block_ids, r.new_token_ids)
            for call in mock_io.scheduler.report_block_allocations.call_args_list
            for r in call.args[0]
        ]
        assert records == expected
    finally:
        connector.shutdown()


def test_startup_registration_waits_for_ready(mock_io: SimpleNamespace) -> None:
    """Register and start heartbeat only after vLLM signals readiness."""
    config = _config(
        KVTransferConfig(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    )
    worker = LMCacheMPConnector(config, KVConnectorRole.WORKER)
    try:
        worker.register_kv_caches(mock_io.kv_caches)
        mock_io.transfer.register.assert_not_called()
        mock_io.heartbeat.assert_not_called()
        worker.on_kv_cache_ready()
        worker.on_kv_cache_ready()
        mock_io.transfer.register.assert_called_once()
        mock_io.heartbeat.return_value.start.assert_called_once_with()
    finally:
        worker.shutdown()


def test_startup_registration_failure_does_not_start_heartbeat(
    mock_io: SimpleNamespace,
) -> None:
    """A missing registration ACK fails readiness without starting heartbeat."""
    config = _config(
        KVTransferConfig(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    )
    worker = LMCacheMPConnector(config, KVConnectorRole.WORKER)
    mock_io.transfer.register.side_effect = TimeoutError("registration ACK timed out")
    try:
        worker.register_kv_caches(mock_io.kv_caches)
        with pytest.raises(ConnectionError, match="register_kv_caches"):
            worker.on_kv_cache_ready()
        mock_io.heartbeat.assert_not_called()
        mock_io.transfer.close.assert_called_once_with()
    finally:
        worker.shutdown()


def test_worker_without_ready_hook_keeps_legacy_registration(
    mock_io: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Old engines warn, register immediately, and start heartbeat right after."""
    monkeypatch.delattr(KVConnectorBase_V1, "on_kv_cache_ready")
    monkeypatch.setattr(connector_mod.logger, "handlers", [caplog.handler])
    config = _config(
        KVTransferConfig(kv_connector="LMCacheMPConnector", kv_role="kv_both")
    )
    worker = LMCacheMPConnector(config, KVConnectorRole.WORKER)
    try:
        assert "on_kv_cache_ready" in caplog.text
        assert "Upgrade vLLM" in caplog.text
        mock_io.transfer.register.assert_not_called()
        worker.register_kv_caches(mock_io.kv_caches)
        mock_io.transfer.register.assert_called_once()
        mock_io.heartbeat.return_value.start.assert_called_once_with()
        worker.register_kv_caches(mock_io.kv_caches)
        assert mock_io.transfer.register.call_count == 2
        worker.worker_adapter.submit_retrieve_request(
            "request",
            LoadStoreOp(
                token_bytes=pack_token_ids([1, 2, 3, 4]),
                block_ids=[[2]],
                end=4,
            ),
            None,
        )
        mock_io.transfer.submit_retrieve.assert_called_once()
        mock_io.heartbeat.return_value.start.assert_called_once_with()
        assert worker.get_finished(set()) == (set(), {"request"})
    finally:
        worker.shutdown()


def _retrieve_metadata(
    scheduler: LMCacheMPConnector,
    mock_io: SimpleNamespace,
    request_id: str = "request",
) -> LMCacheMPConnectorMetadata:
    """Build a step's metadata that holds one retrieve, through the scheduler."""
    request = _request(request_id)
    mock_io.scheduler.check_lookup_result.return_value = 8
    assert scheduler.get_num_new_matched_tokens(request, 4) == (4, True)
    scheduler.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: ([1, 2],)), 4
    )
    metadata = scheduler.build_connector_meta(_schedule())
    assert isinstance(metadata, LMCacheMPConnectorMetadata)
    assert [(meta.request_id, meta.direction) for meta in metadata.requests] == [
        (request_id, "RETRIEVE")
    ]
    return metadata


class _OrderingEvent:
    """Stands in for a recorded ordering event; identity is what is tested."""


def _submitted_events(mock_io: SimpleNamespace) -> list[Any]:
    """The ordering events the worker handed to the transfer, per retrieve."""
    return [call.args[4] for call in mock_io.transfer.submit_retrieve.call_args_list]


@pytest.mark.parametrize("kv_role", ["kv_both"])
@pytest.mark.parametrize("lazy_offload", [False])
def test_load_event_is_recorded_at_the_bind_and_used_by_the_load(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    mock_io: SimpleNamespace,
) -> None:
    """A step with a retrieve records one event at the bind; the load uses it.

    vLLM starts a sync load right after the bind and an async load after it
    has launched the forward; both are this sequence, with nothing or with the
    forward between the two calls.
    """
    scheduler, worker = connectors
    create = mock_io.transfer.create_recorded_event
    create.side_effect = lambda: _OrderingEvent()
    metadata = _retrieve_metadata(scheduler, mock_io)

    worker.bind_connector_metadata(metadata)
    assert create.call_count == 1
    mock_io.transfer.submit_retrieve.assert_not_called()

    worker.start_load_kv(MagicMock())
    assert create.call_count == 1
    (event,) = _submitted_events(mock_io)
    assert isinstance(event, _OrderingEvent)
    assert worker.worker_adapter.retrieve_events["request"] is event


@pytest.mark.parametrize("kv_role", ["kv_both"])
@pytest.mark.parametrize("lazy_offload", [False])
def test_no_load_event_for_a_step_without_a_retrieve(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    mock_io: SimpleNamespace,
) -> None:
    """A step that only stores, or does nothing, records no event at the bind."""
    scheduler, worker = connectors
    create = mock_io.transfer.create_recorded_event
    create.side_effect = lambda: _OrderingEvent()

    worker.bind_connector_metadata(scheduler.build_connector_meta(_schedule()))
    worker.start_load_kv(MagicMock())
    create.assert_not_called()

    request = _request()
    assert scheduler.get_num_new_matched_tokens(request, 0) == (0, False)
    scheduler.update_state_after_alloc(
        request, MagicMock(get_block_ids=lambda: ([1],)), 0
    )
    metadata = scheduler.build_connector_meta(
        _schedule(num_tokens=4, block_ids=([1],), new=True)
    )
    assert [meta.direction for meta in metadata.requests] == ["STORE"]
    worker.bind_connector_metadata(metadata)
    worker.start_load_kv(MagicMock())
    create.assert_not_called()
    mock_io.transfer.submit_retrieve.assert_not_called()
    # The store records its own event where it always did.
    worker.wait_for_save()
    assert create.call_count == 1


@pytest.mark.parametrize("kv_role", ["kv_both"])
@pytest.mark.parametrize("lazy_offload", [False])
@pytest.mark.parametrize("dropped_by", ["clear", "next_bind"])
def test_unused_load_event_is_dropped_and_never_reaches_a_later_step(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    mock_io: SimpleNamespace,
    dropped_by: str,
) -> None:
    """An event no load took is released, and a later step records its own."""
    scheduler, worker = connectors
    created: list[weakref.ref[_OrderingEvent]] = []

    def create() -> _OrderingEvent:
        event = _OrderingEvent()
        created.append(weakref.ref(event))
        return event

    mock_io.transfer.create_recorded_event.side_effect = create

    # Step 1 binds a retrieve and never starts its load.
    worker.bind_connector_metadata(_retrieve_metadata(scheduler, mock_io))
    assert len(created) == 1 and created[0]() is not None
    if dropped_by == "clear":
        worker.clear_connector_metadata()
        gc.collect()
        assert created[0]() is None
        # A step without a retrieve in between starts nothing and records nothing.
        worker.bind_connector_metadata(scheduler.build_connector_meta(_schedule()))
        worker.start_load_kv(MagicMock())
        worker.clear_connector_metadata()
        assert len(created) == 1

    # A later step with a retrieve of its own.
    worker.bind_connector_metadata(_retrieve_metadata(scheduler, mock_io, "second"))
    gc.collect()
    assert len(created) == 2
    assert created[0]() is None
    worker.start_load_kv(MagicMock())
    assert len(created) == 2
    (event,) = _submitted_events(mock_io)
    assert event is created[1]()


@pytest.mark.parametrize("kv_role", ["kv_both"])
@pytest.mark.parametrize("lazy_offload", [False])
def test_second_load_of_a_step_records_its_own_event(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    mock_io: SimpleNamespace,
) -> None:
    """The bind's event orders one submission; another call records anew."""
    scheduler, worker = connectors
    create = mock_io.transfer.create_recorded_event
    create.side_effect = lambda: _OrderingEvent()
    worker.bind_connector_metadata(_retrieve_metadata(scheduler, mock_io))
    worker.start_load_kv(MagicMock())
    worker.start_load_kv(MagicMock())
    assert create.call_count == 2
    first, second = _submitted_events(mock_io)
    assert isinstance(first, _OrderingEvent) and isinstance(second, _OrderingEvent)
    assert first is not second


@pytest.mark.parametrize("kv_role", ["kv_both"])
@pytest.mark.parametrize("lazy_offload", [False])
@pytest.mark.parametrize("at_bind", ["none", "raises"])
def test_load_without_an_event_from_the_bind_records_one_as_before(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    mock_io: SimpleNamespace,
    at_bind: str,
) -> None:
    """No event at the bind (unhealthy, or not registered): the load's own."""
    scheduler, worker = connectors
    create = mock_io.transfer.create_recorded_event
    metadata = _retrieve_metadata(scheduler, mock_io)
    if at_bind == "none":
        create.side_effect = [None, _OrderingEvent()]
    else:
        create.side_effect = [RuntimeError("not registered"), _OrderingEvent()]
    worker.bind_connector_metadata(metadata)
    assert create.call_count == 1
    worker.start_load_kv(MagicMock())
    assert create.call_count == 2
    (event,) = _submitted_events(mock_io)
    assert isinstance(event, _OrderingEvent)

    # Still not registered when the load starts: it fails there, as before.
    create.side_effect = RuntimeError("not registered")
    worker.bind_connector_metadata(_retrieve_metadata(scheduler, mock_io, "second"))
    with pytest.raises(RuntimeError, match="not registered"):
        worker.start_load_kv(MagicMock())


def _event_ipc_supported() -> bool:
    if torch_device_type != "cuda" or not torch_dev.is_available():
        return False
    try:
        get_event_ipc_backend(torch.device("cuda:0")).check_event_support(
            torch.device("cuda:0")
        )
    except Exception:
        return False
    return True


# ~0.5 s and ~2 s of GPU busy-wait at 2 GHz.
_BEFORE_BIND_CYCLES = 1_000_000_000
_FORWARD_CYCLES = 4_000_000_000


@pytest.mark.cuda
@pytest.mark.skipif(
    not _event_ipc_supported(),
    reason="requires a CUDA device with interprocess event support",
)
@pytest.mark.parametrize("kv_role", ["kv_both"])
@pytest.mark.parametrize("lazy_offload", [False])
@pytest.mark.parametrize("event_at", ["bind", "load"])
def test_load_event_of_the_bind_waits_for_earlier_stream_work_only(
    connectors: tuple[LMCacheMPConnector, LMCacheMPConnector],
    mock_io: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    event_at: str,
) -> None:
    """On a GPU: what the load's event waits for, by where it is recorded.

    The engine's stream gets a slow write (work queued before the bind), then
    the bind, then a second slow write (the forward), then the load's
    submission. A second stream waits for the submitted event and reads.

    - ``bind``: the reader sees the first write complete and returns while
      the second is still running. Work queued before the bind has ended;
      work queued after it is not waited for.
    - ``load``: the bind records nothing (the base class's bind), so the load
      records its own event after the forward, as before this change, and the
      reader sees the second write. This is the control: it shows the test
      can tell the two orders apart.

    The margins are the busy-waits (0.5 s and 2 s) against a host path of
    milliseconds, so a starved host cannot turn a wrong order into a pass for
    ``bind``; for ``load`` the wait itself enforces the result.
    """
    if os.environ.get("CUDA_LAUNCH_BLOCKING") == "1":
        pytest.skip("synchronous launches leave no window to observe")
    scheduler, worker = connectors
    device = torch.device("cuda:0")
    backend = get_event_ipc_backend(device)

    def create_recorded_event() -> object:
        # What LMCacheDrivenTransferContext.create_recorded_event does.
        event = backend.create_event(device)
        backend.record_event(event, torch_dev.current_stream(device))
        return event

    mock_io.transfer.create_recorded_event.side_effect = create_recorded_event
    if event_at == "load":
        monkeypatch.setattr(
            LMCacheMPConnector,
            "bind_connector_metadata",
            KVConnectorBase_V1.bind_connector_metadata,
        )
    metadata = _retrieve_metadata(scheduler, mock_io)

    buf = torch.zeros(1 << 20, device=device)
    reader_stream = torch_dev.Stream(device=device)
    # Warm the kernels used below so that no lazy load waits behind the delays.
    buf.fill_(0.0)
    with torch_dev.stream(reader_stream):
        buf.clone()
    torch_dev.synchronize(device)

    with torch_dev.device(device):
        torch_dev._sleep(_BEFORE_BIND_CYCLES)
        buf.fill_(1.0)
        worker.bind_connector_metadata(metadata)
        torch_dev._sleep(_FORWARD_CYCLES)
        buf.fill_(2.0)
        forward_done = torch_dev.Event()
        forward_done.record(torch_dev.current_stream(device))
        worker.start_load_kv(MagicMock())

        (event,) = _submitted_events(mock_io)
        backend.wait_event(event, reader_stream)
        with torch_dev.stream(reader_stream):
            observed = buf.clone()
        reader_stream.synchronize()
        forward_was_done = forward_done.query()
        torch_dev.synchronize(device)

    values = set(observed.unique().tolist())
    if event_at == "bind":
        assert values == {1.0}
        assert not forward_was_done
    else:
        assert values == {2.0}
        assert forward_was_done


def _prefix_connector(wait_ms: int, eager: bool = False) -> LMCacheMPConnector:
    config = _config(
        KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "lmcache.mp.shared_prefix_wait_ms": wait_ms,
                "lmcache.mp.eager_prefetch": eager,
            },
        )
    )
    # EngineCore publishes the resolved stride on the scheduler KV config.
    config.cache_config.hash_block_size = None
    layout = KVCacheConfig(num_blocks=64, kv_cache_tensors=[], kv_cache_groups=[])
    layout.hash_block_size = 4
    return LMCacheMPConnector(config, KVConnectorRole.SCHEDULER, layout)


@pytest.mark.parametrize("wait_ms, expected", [(0, 4), (500, 1)])
@pytest.mark.parametrize("replay_window", [0, 4])
def test_shared_external_prefix_uses_published_gpu_blocks(
    mock_io: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    wait_ms: int,
    expected: int,
    replay_window: int,
) -> None:
    monkeypatch.setattr(
        connector_mod, "get_prefix_replay_tokens", lambda _: replay_window
    )
    connector = _prefix_connector(wait_ms)
    mock_io.scheduler.check_lookup_result.return_value = 12 if replay_window else 8
    requests = [_request(str(i)) for i in range(4)]
    try:
        for i, req in enumerate(requests):
            blocks = MagicMock(get_block_ids=lambda i=i: ([10 * i + 1, 10 * i + 2],))
            req.block_hashes = [b"a", b"b", bytes([i])]
            tokens, _ = connector.get_num_new_matched_tokens(req, 0)
            if tokens is not None:
                assert tokens == 8
                connector.update_state_after_alloc(req, blocks, tokens)
        metadata = connector.build_connector_meta(_schedule())
        assert len(metadata.requests) == expected
        if wait_ms:
            assert [r.request_id for r in metadata.requests] == ["0"]
            # Engine publishes the owner's transfer; followers adopt its local hit.
            for req in requests[1:]:
                assert connector.get_num_new_matched_tokens(req, 8) == (0, False)
                connector.update_state_after_alloc(req, blocks, 0)
            assert not connector.build_connector_meta(_schedule()).requests
    finally:
        connector.shutdown()


@pytest.mark.parametrize(
    "event",
    [
        "cancel",
        "failed_load",
        "deadline",
        "different_prefix",
        "different_salt",
        "different_tag",
    ],
)
def test_shared_prefix_followers_can_make_independent_progress(
    mock_io: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, event: str
) -> None:
    connector = _prefix_connector(500)
    mock_io.scheduler.check_lookup_result.return_value = 8
    owner, follower = _request("owner"), _request("follower")
    owner.block_hashes = [b"a", b"b", b"c"]
    follower.block_hashes = [b"a", b"x" if event == "different_prefix" else b"b", b"d"]
    if event == "different_salt":
        follower.cache_salt = "tenant"
    if event == "different_tag":
        follower.sampling_params = SamplingParams(
            extra_args={"kv_transfer_params": {"lmcache.tag.tenant": "other"}}
        )
    now = [100.0]
    monkeypatch.setattr(connector_mod.time, "monotonic", lambda: now[0])
    blocks = MagicMock(get_block_ids=lambda: ([1, 2],))
    try:
        assert connector.get_num_new_matched_tokens(owner, 0) == (8, True)
        connector.update_state_after_alloc(owner, blocks, 8)
        assert len(connector.build_connector_meta(_schedule()).requests) == 1
        if event in {"cancel", "failed_load", "deadline"}:
            assert connector.get_num_new_matched_tokens(follower, 0)[0] is None
            if event == "cancel":
                connector.request_finished(owner, [1, 2])
            elif event == "failed_load":
                assert connector.get_num_new_matched_tokens(owner, 0) == (0, False)
            else:
                now[0] += 0.501
        assert connector.get_num_new_matched_tokens(follower, 0) == (8, True)
        connector.update_state_after_alloc(follower, blocks, 8)
        assert len(connector.build_connector_meta(_schedule()).requests) == 1
    finally:
        connector.shutdown()


@pytest.mark.parametrize("cancel", [False, True])
def test_deferred_prefix_lookup_holds_no_read_locks(
    mock_io: SimpleNamespace, cancel: bool
) -> None:
    """A waiting follower has no lookup to pin, free or repoll on cancellation."""
    connector = _prefix_connector(500)
    adapter = mock_io.scheduler
    adapter.check_lookup_result.return_value = 8
    adapter.maybe_submit_lookup_request.return_value = True
    owner, follower, sibling = (_request(name) for name in ("o", "f", "s"))
    for req in (owner, follower, sibling):
        req.block_hashes = [b"a", b"b", b"c"]
    blocks = MagicMock(get_block_ids=lambda: ([1, 2],))
    try:
        assert connector.get_num_new_matched_tokens(owner, 0) == (8, True)
        connector.update_state_after_alloc(owner, blocks, 8)
        for _ in range(3):
            assert connector.get_num_new_matched_tokens(follower, 4) == (None, False)
        assert adapter.check_lookup_result.call_count == 1
        assert adapter.maybe_submit_lookup_request.call_count == 1
        if not cancel:
            assert connector.get_num_new_matched_tokens(follower, 8) == (0, False)
            connector.update_state_after_alloc(follower, blocks, 0)
        connector.request_finished(follower, [])
        if cancel:
            adapter.free_lookup_locks.assert_not_called()
        else:
            adapter.free_lookup_locks.assert_called_once()
            assert adapter.free_lookup_locks.call_args.kwargs["request_id"] == "f"
        assert connector.get_num_new_matched_tokens(sibling, 0) == (None, False)
    finally:
        connector.shutdown()


@pytest.mark.parametrize("hit", [0, 4])
def test_matching_lookups_proceed_on_pending_or_short_hit(
    mock_io: SimpleNamespace, hit: int
) -> None:
    connector = _prefix_connector(500)
    adapter = mock_io.scheduler
    owner, follower, later = (_request(name) for name in ("o", "f", "later"))
    for req in (owner, follower, later):
        req.block_hashes = [b"a", b"b", b"c"]
    adapter.check_lookup_result.return_value = None
    try:
        assert connector.get_num_new_matched_tokens(owner, 0) == (None, True)
        assert connector.get_num_new_matched_tokens(follower, 0) == (None, True)
        adapter.check_lookup_result.return_value = hit
        assert connector.get_num_new_matched_tokens(owner, 0) == (hit, bool(hit))
        adapter.check_lookup_result.return_value = None
        assert connector.get_num_new_matched_tokens(later, 0) == (None, True)
        assert connector.get_num_new_matched_tokens(follower, 0) == (None, True)
        assert adapter.check_lookup_result.call_args.args[0] == "f"
    finally:
        connector.shutdown()


def test_wait_uses_first_allocated_full_hit(mock_io: SimpleNamespace) -> None:
    """An unresolved request cannot block or retire another request's restore."""
    connector = _prefix_connector(500)
    adapter = mock_io.scheduler
    slow, hit, early, late = (_request(rid) for rid in ("slow", "hit", "early", "late"))
    for req in (slow, hit, early, late):
        req.block_hashes = [b"a", b"b", b"c"]
    adapter.check_lookup_result.side_effect = lambda rid: 8 if rid == "hit" else None
    try:
        assert connector.get_num_new_matched_tokens(slow, 0) == (None, True)
        assert connector.get_num_new_matched_tokens(hit, 0) == (8, True)
        assert connector.get_num_new_matched_tokens(early, 0) == (None, True)
        connector.update_state_after_alloc(
            hit, MagicMock(get_block_ids=lambda: ([1, 2],)), 8
        )
        connector.request_finished(slow, [])
        # An in-flight lookup continues, while a fresh arrival can wait.
        assert connector.get_num_new_matched_tokens(early, 0) == (None, True)
        assert connector.get_num_new_matched_tokens(late, 0) == (None, False)
        adapter.check_lookup_result.side_effect = None
        adapter.check_lookup_result.return_value = 8
        assert connector.get_num_new_matched_tokens(late, 8) == (0, False)
    finally:
        connector.shutdown()


def test_deferred_prefix_lookup_preserves_eager_arrivals(
    mock_io: SimpleNamespace,
) -> None:
    connector = _prefix_connector(500, eager=True)
    adapter = mock_io.scheduler
    adapter.check_lookup_result.return_value = None
    try:
        for rid in ("a", "b"):
            request = _request(rid)
            request.block_hashes = [b"a", b"b", b"c"]
            connector.on_new_request(request)
            assert connector.get_num_new_matched_tokens(request, 0) == (None, True)
        assert adapter.check_lookup_result.call_count == 2
    finally:
        connector.shutdown()


def test_pending_lookup_polls_do_not_rebuild_the_request(
    mock_io: SimpleNamespace,
) -> None:
    """A pending owner only polls the RPC it has already submitted."""
    connector = _prefix_connector(50)
    adapter = mock_io.scheduler
    owner = _request()
    owner.block_hashes = [b"a", b"b", b"c"]
    adapter.check_lookup_result.side_effect = [None, None, 8]
    try:
        assert connector.get_num_new_matched_tokens(owner, 0) == (None, True)
        assert connector.get_num_new_matched_tokens(owner, 0) == (None, True)
        assert connector.get_num_new_matched_tokens(owner, 0) == (8, True)
        adapter.maybe_submit_lookup_request.assert_called_once()
    finally:
        connector.shutdown()


@pytest.mark.parametrize(
    "end", ["publish", "cancel", "short", "deadline", "salt", "slow", "allocated"]
)
def test_warm_repeated_lookup_is_bounded_and_falls_back(
    mock_io: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    """A previous hit can delay another query, never authorize KV reuse."""
    now = [12.0]
    monkeypatch.setattr(connector_mod.time, "monotonic", lambda: now[0])
    connector = _prefix_connector(500 if end in ("slow", "allocated") else 50)
    adapter = mock_io.scheduler
    requests = [_request(label) for label in ("warm", "owner", "peer", "later")]
    for i, req in enumerate(requests):
        req.block_hashes = [b"a", b"b", bytes([i])]
    warm, owner, peer, later = requests
    try:
        adapter.check_lookup_result.return_value = 8
        assert connector.get_num_new_matched_tokens(warm, 0) == (8, True)
        blocks = MagicMock(get_block_ids=lambda: ([1, 2],))
        connector.update_state_after_alloc(warm, blocks, 8)
        connector.build_connector_meta(_schedule())
        connector.update_connector_output(KVConnectorOutput(finished_recving={"warm"}))
        connector.request_finished(warm, [1, 2])
        adapter.check_lookup_result.return_value = None
        assert connector.get_num_new_matched_tokens(owner, 0) == (None, True)
        adapter.maybe_submit_lookup_request.reset_mock()
        if end == "salt":
            peer.cache_salt = "other-tenant"
            assert connector.get_num_new_matched_tokens(peer, 0) == (None, True)
            adapter.maybe_submit_lookup_request.assert_called_once()
            return
        assert connector.get_num_new_matched_tokens(peer, 0) == (None, False)
        adapter.maybe_submit_lookup_request.assert_not_called()
        if end == "slow":
            # A stale store hint cannot serialize followers behind a slow lookup.
            now[0] += 0.017
            assert connector.get_num_new_matched_tokens(peer, 0) == (None, True)
            adapter.maybe_submit_lookup_request.assert_called_once()
            return
        if end in ("publish", "allocated"):
            adapter.check_lookup_result.return_value = 8
            assert connector.get_num_new_matched_tokens(owner, 0) == (8, True)
            connector.update_state_after_alloc(owner, blocks, 8)
            assert len(connector.build_connector_meta(_schedule()).requests) == 1
            if end == "allocated":
                now[0] += 0.100
                assert connector.get_num_new_matched_tokens(peer, 0) == (None, False)
            assert connector.get_num_new_matched_tokens(peer, 8) == (0, False)
            connector.update_state_after_alloc(peer, blocks, 0)
            assert not connector.build_connector_meta(_schedule()).requests
            return
        if end == "cancel":
            connector.request_finished(owner, [])
        elif end == "deadline":
            now[0] += 0.051
        elif end == "short":
            adapter.check_lookup_result.return_value = 4
            assert connector.get_num_new_matched_tokens(owner, 0) == (4, True)
            adapter.check_lookup_result.return_value = None
            assert connector.get_num_new_matched_tokens(later, 0) == (None, True)
        adapter.check_lookup_result.return_value = 8
        assert connector.get_num_new_matched_tokens(peer, 0) == (8, True)
    finally:
        connector.shutdown()


@pytest.mark.parametrize(
    "case",
    ["published", "pending", "extra_chunk", "shrink", "expired", "invalid", "error"],
)
def test_published_follower_skips_only_a_fully_covered_lookup(
    mock_io: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """The engine hit must independently cover the entire published restore."""
    now = [10.0]
    monkeypatch.setattr(connector_mod.time, "monotonic", lambda: now[0])
    connector = _prefix_connector(500)
    adapter = mock_io.scheduler
    adapter.check_lookup_result.return_value = 8
    adapter.maybe_submit_lookup_request.return_value = True
    owner, follower = _request("source"), _request("peer")
    for req in (owner, follower):
        req.block_hashes = [b"a", b"b", b"c"]
        if case != "extra_chunk":
            req.all_token_ids = list(range(10))
            req.num_prompt_tokens = 10
    blocks = MagicMock(get_block_ids=lambda: ([1, 2],))
    try:
        assert connector.get_num_new_matched_tokens(owner, 0) == (8, True)
        connector.update_state_after_alloc(owner, blocks, 8)
        assert len(connector.build_connector_meta(_schedule()).requests) == 1
        assert connector.get_num_new_matched_tokens(follower, 0) == (None, False)
        if case != "pending":
            output = KVConnectorOutput(finished_recving={"source"})
            if case == "error":
                if not hasattr(output, "failed_recving"):
                    pytest.skip("Request-level KV errors require a newer vLLM")
                output.failed_recving = {"source"}
            if case == "invalid":
                output.invalid_block_ids = {1}
            connector.update_connector_output(output)
        if case == "expired":
            now[0] += 1
        adapter.maybe_submit_lookup_request.reset_mock()
        adapter.check_lookup_result.return_value = None
        if case in ("pending", "extra_chunk", "expired", "invalid", "error"):
            assert connector.get_num_new_matched_tokens(follower, 8) == (None, True)
            adapter.maybe_submit_lookup_request.assert_called_once()
            return
        assert connector.get_num_new_matched_tokens(follower, 8) == (0, False)
        adapter.maybe_submit_lookup_request.assert_not_called()
        if case == "shrink":
            connector.request_finished(owner, [])
            adapter.check_lookup_result.return_value = 0
            assert connector.get_num_new_matched_tokens(follower, 0) == (0, False)
            adapter.maybe_submit_lookup_request.assert_called_once()
            connector.update_state_after_alloc(follower, blocks, 0)
            meta = connector.build_connector_meta(
                _schedule("peer", 8, ([1, 2],), new=True)
            )
            assert len(meta.requests) == 1
            assert meta.requests[0].direction == "STORE"
            return
        connector.update_state_after_alloc(follower, blocks, 0)
        meta = connector.build_connector_meta(
            _schedule("peer", 2, ([1, 2, 3],), new=True, num_computed_tokens=8)
        )
        assert not meta.requests
        adapter.free_lookup_locks.assert_not_called()
    finally:
        connector.shutdown()


@pytest.mark.parametrize(
    "case", ["complete", "pending", "abort", "partial", "salt", "tag"]
)
def test_first_replay_after_store_only_defers_a_matching_peer(
    mock_io: SimpleNamespace, case: str
) -> None:
    """An ended full store may defer a lookup, never authorize a load."""
    connector = _prefix_connector(500)
    writer, owner, peer = (_request(name) for name in ("writer", "owner", "peer"))
    for req in (writer, owner, peer):
        req.block_hashes = [b"a", b"b", b"c"]
    adapter = mock_io.scheduler
    try:
        adapter.check_lookup_result.return_value = 0
        assert connector.get_num_new_matched_tokens(writer, 0) == (0, False)
        ids = [1] if case == "partial" else [1, 2, 3]
        connector.update_state_after_alloc(
            writer, MagicMock(get_block_ids=lambda: (ids,)), 0
        )
        meta = connector.build_connector_meta(
            _schedule("writer", len(ids) * 4, (ids,), new=True)
        )
        assert [m.direction for m in meta.requests] == ["STORE"]
        writer.status = (
            RequestStatus.FINISHED_ABORTED
            if case == "abort"
            else RequestStatus.FINISHED_STOPPED
        )
        assert connector.request_finished(writer, ids)[0]
        if case != "pending":
            connector.update_connector_output(
                KVConnectorOutput(finished_sending={"writer"})
            )
        adapter.check_lookup_result.return_value = None
        assert connector.get_num_new_matched_tokens(owner, 0) == (None, True)
        if case == "salt":
            peer.cache_salt = "tenant"
        if case == "tag":
            peer.sampling_params = SamplingParams(
                extra_args={"kv_transfer_params": {"lmcache.tag.tenant": "other"}}
            )
        adapter.maybe_submit_lookup_request.reset_mock()
        if case == "complete":
            assert connector.get_num_new_matched_tokens(peer, 0) == (None, False)
            adapter.maybe_submit_lookup_request.assert_not_called()
            # An eviction or a failed write invalidates this single-use hint.
            adapter.check_lookup_result.return_value = 0
            assert connector.get_num_new_matched_tokens(owner, 0) == (0, False)
            adapter.maybe_submit_lookup_request.reset_mock()
            adapter.check_lookup_result.return_value = None
        assert connector.get_num_new_matched_tokens(peer, 0) == (None, True)
        adapter.maybe_submit_lookup_request.assert_called_once()
    finally:
        connector.shutdown()
