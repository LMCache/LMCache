# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for MP connector abort cleanup and multi-chunk store lifecycle.

Covers three lifecycle bugs without requiring vLLM or CUDA:
1. Unsubmitted load aborts (``cancel_unsubmitted_load`` and ``request_finished``
   in ``PREFETCHING`` / ``WAITING_FOR_LOAD``) and mid-retrieve ``end_session``
   deferral.
2. Multi-chunk per-request ``store_futures`` / ``store_events`` tracking so
   later chunks never overwrite earlier in-flight futures or IPC events, and
   completed earlier chunks never cause premature block release for later ones.
3. Healthy-path ``finished_sending`` / ``finished_recving`` deduplication in
   ``get_finished()`` so the same request ID is never reported in both sets on
   the same step.
"""

# Standard
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
import gc
import importlib
import importlib.util
import sys
import threading
import weakref

# Third Party
import pytest


def _install_stub_module(
    installed: dict[str, ModuleType | None],
    name: str,
    attrs: dict[str, Any] | None = None,
) -> ModuleType:
    """Create and register a stub module, saving any prior ``sys.modules`` entry."""
    parts = name.split(".")
    for i in range(1, len(parts)):
        pkg_name = ".".join(parts[:i])
        if pkg_name not in sys.modules:
            pkg = ModuleType(pkg_name)
            pkg.__path__ = []  # type: ignore[attr-defined]
            installed[pkg_name] = None
            sys.modules[pkg_name] = pkg
            if i > 1:
                parent_pkg = sys.modules[".".join(parts[: i - 1])]
                setattr(parent_pkg, parts[i - 1], pkg)
    mod = ModuleType(name)
    for k, v in (attrs or {}).items():
        setattr(mod, k, v)
    installed[name] = sys.modules.get(name)
    sys.modules[name] = mod
    if len(parts) > 1:
        parent_pkg = sys.modules[".".join(parts[:-1])]
        setattr(parent_pkg, parts[-1], mod)
    return mod


def _build_native_stub(installed: dict[str, ModuleType | None]) -> None:
    """Install a minimal ``lmcache.lmcache_native`` stub when not compiled."""
    if (
        "lmcache.lmcache_native" in sys.modules
        or importlib.util.find_spec("lmcache.lmcache_native") is not None
    ):
        return

    class _EngineKVFormat(IntEnum):
        NB_NL_TWO_BS_NH_HS = 0
        NL_X_TWO_NB_BS_NH_HS = 1
        NL_X_NB_TWO_BS_NH_HS = 2
        NL_X_NB_BS_HS = 3
        NL_X_TWO_NB_NH_BS_HS = 6
        NL_X_NB_TWO_NH_BS_HS = 7
        NB_NL_TWO_NH_BS_HS = 8
        NL_X_NB_NH_BS_TWO_HS = 10
        NL_X_NB_BS_NH_TWO_HS = 11
        NL_X_NB_NH_BS_CS = 12
        NL_X_NB_BS_NH_CS = 13
        NL_X_NB_BSV_BSS = 14
        NL_X_TWO_NB_NH_ONE_BS_HS = 15
        NL_X_TWO_X_NB_BS_NH_HS = 16
        NL_X_NP_X_NB_BS_ONE_HS = 17
        NL_X_NB_BS_NH_HS = 18
        NL_X_NB_TWO_NH_ONE_BS_HS = 19

    class _TransferDirection(IntEnum):
        H2D = 0
        D2H = 1

    class _PageBufferShapeDesc:
        pass

    class _KernelGroupSpec:
        pass

    _install_stub_module(
        installed,
        "lmcache.lmcache_native",
        {
            "EngineKVFormat": _EngineKVFormat,
            "GPUKVFormat": _EngineKVFormat,
            "TransferDirection": _TransferDirection,
            "PageBufferShapeDesc": _PageBufferShapeDesc,
            "KernelGroupSpec": _KernelGroupSpec,
            "is_kv_list": lambda _fmt: False,
            "is_layer_list": lambda _fmt: True,
            "is_cross_layer": lambda _fmt: False,
            "is_mla": lambda _fmt: False,
            "is_kv_second_tuple": lambda _fmt: False,
        },
    )


def _build_vllm_stubs(installed: dict[str, ModuleType | None]) -> None:
    """Install minimal vLLM stubs when ``vllm`` is not installed."""
    if "vllm" in sys.modules or importlib.util.find_spec("vllm") is not None:
        return

    class _KVConnectorRole(Enum):
        SCHEDULER = 0
        WORKER = 1

    class _KVConnectorMetadata:
        pass

    class _KVConnectorWorkerMetadata:
        pass

    class _KVConnectorBaseV1:
        def __init__(
            self,
            vllm_config: Any,
            role: _KVConnectorRole,
            kv_cache_config: Any = None,
        ) -> None:
            self._vllm_config = vllm_config
            self._role = role
            self._kv_cache_config = kv_cache_config
            self._connector_metadata: Any = None

        def bind_connector_metadata(self, connector_metadata: Any) -> None:
            self._connector_metadata = connector_metadata

        def clear_connector_metadata(self) -> None:
            self._connector_metadata = None

    class _SupportsHMA:
        pass

    class _RequestStatus(Enum):
        WAITING = 0
        WAITING_FOR_REMOTE_KVS = 1
        RUNNING = 2
        PREEMPTED = 3
        FINISHED_STOPPED = 4
        FINISHED_ABORTED = 5

    @dataclass
    class _KVConnectorOutput:
        finished_sending: set[str] | None = None
        finished_recving: set[str] | None = None
        kv_connector_worker_meta: Any = None
        kv_cache_events: Any = None

    @dataclass
    class _SchedulerOutput:
        scheduled_new_reqs: list[Any] = field(default_factory=list)
        scheduled_cached_reqs: Any = field(
            default_factory=lambda: SimpleNamespace(
                req_ids=[],
                new_block_ids=[],
                resumed_req_ids=set(),
                num_computed_tokens=[],
            )
        )
        num_scheduled_tokens: dict[str, int] = field(default_factory=dict)
        total_num_scheduled_tokens: int = 0

    class _ConstantList(list):
        pass

    @dataclass
    class _KVConnectorStats:
        data: dict[str, Any] = field(default_factory=dict)

    class _KVConnectorPromMetrics:
        pass

    class _KVCacheSpecKind(Enum):
        FULL_ATTENTION = "full_attention"
        SLIDING_WINDOW = "sliding_window"
        CHUNKED_LOCAL_ATTENTION = "chunked_local_attention"
        SINK_FULL_ATTENTION = "sink_full_attention"
        CROSS_ATTENTION = "cross_attention"
        MAMBA = "mamba"
        MLA_ATTENTION = "mla_attention"

    _install_stub_module(installed, "vllm.config", {"VllmConfig": object})
    _install_stub_module(
        installed,
        "vllm.distributed.kv_events",
        {
            "BlockRemoved": object,
            "BlockStored": object,
            "KVCacheEvent": object,
        },
    )
    _install_stub_module(
        installed,
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
        {
            "KVConnectorBase_V1": _KVConnectorBaseV1,
            "KVConnectorMetadata": _KVConnectorMetadata,
            "KVConnectorWorkerMetadata": _KVConnectorWorkerMetadata,
            "KVConnectorRole": _KVConnectorRole,
            "SupportsHMA": _SupportsHMA,
        },
    )
    _install_stub_module(
        installed,
        "vllm.distributed.kv_transfer.kv_connector.v1.metrics",
        {
            "KVConnectorPromMetrics": _KVConnectorPromMetrics,
            "KVConnectorStats": _KVConnectorStats,
            "PromMetric": object,
            "PromMetricT": Any,
        },
    )
    _install_stub_module(
        installed,
        "vllm.v1.attention.backend",
        {"AttentionMetadata": object},
    )
    _install_stub_module(
        installed,
        "vllm.v1.kv_cache_interface",
        {
            "KVCacheConfig": object,
            "KVCacheSpec": object,
            "KVCacheSpecKind": _KVCacheSpecKind,
            "get_kv_cache_spec_kind": lambda spec: getattr(spec, "kind", None),
        },
    )
    _install_stub_module(
        installed,
        "vllm.v1.core.kv_cache_utils",
        {"BlockHash": bytes, "maybe_convert_block_hash": lambda h: h},
    )
    _install_stub_module(
        installed,
        "vllm.v1.core.sched.output",
        {"SchedulerOutput": _SchedulerOutput},
    )
    _install_stub_module(
        installed,
        "vllm.v1.outputs",
        {"KVConnectorOutput": _KVConnectorOutput},
    )
    _install_stub_module(
        installed,
        "vllm.v1.request",
        {"RequestStatus": _RequestStatus},
    )
    _install_stub_module(
        installed,
        "vllm.v1.utils",
        {"ConstantList": _ConstantList},
    )


_CONNECTOR_MODULES = (
    "lmcache.integration.vllm.lmcache_mp_connector",
    "lmcache.integration.vllm.lmcache_mp_metadata",
    "lmcache.integration.vllm.lmcache_mp_metrics",
    "lmcache.integration.vllm.kv_cache_group_edits",
    "lmcache.integration.vllm.lazy_offload_manager",
    "lmcache.integration.vllm.vllm_multi_process_adapter",
)


@pytest.fixture(scope="module")
def mp_mods() -> Any:
    """Import MP connector/adapter modules, stubbing native/vLLM only if absent."""
    installed: dict[str, ModuleType | None] = {}
    saved_lmcache: dict[str, ModuleType | None] = {}
    _build_native_stub(installed)
    _build_vllm_stubs(installed)
    if installed:
        for mod_name in _CONNECTOR_MODULES:
            saved_lmcache[mod_name] = sys.modules.pop(mod_name, None)
    try:
        adapter_mod = importlib.import_module(
            "lmcache.integration.vllm.vllm_multi_process_adapter"
        )
        metadata_mod = importlib.import_module(
            "lmcache.integration.vllm.lmcache_mp_metadata"
        )
        connector_mod = importlib.import_module(
            "lmcache.integration.vllm.lmcache_mp_connector"
        )
        vllm_base = importlib.import_module(
            "vllm.distributed.kv_transfer.kv_connector.v1.base"
        )
        vllm_outputs = importlib.import_module("vllm.v1.outputs")
        vllm_request = importlib.import_module("vllm.v1.request")
        token_codec = importlib.import_module("lmcache.v1.common.token_codec")
        yield SimpleNamespace(
            adapter_mod=adapter_mod,
            metadata_mod=metadata_mod,
            connector_mod=connector_mod,
            KVConnectorRole=vllm_base.KVConnectorRole,
            KVConnectorOutput=vllm_outputs.KVConnectorOutput,
            RequestStatus=vllm_request.RequestStatus,
            pack_token_ids=token_codec.pack_token_ids,
        )
    finally:
        if installed:
            for mod_name in _CONNECTOR_MODULES:
                sys.modules.pop(mod_name, None)
                prev = saved_lmcache.get(mod_name)
                if prev is not None:
                    sys.modules[mod_name] = prev
            for name in reversed(list(installed)):
                prev = installed[name]
                if prev is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = prev


class _FakeFuture:
    """Controllable store/retrieve future for deterministic polling tests."""

    def __init__(self, *, done: bool = False, result: Any = True) -> None:
        self.done = done
        self.result_value = result
        self.wait_calls: list[float] = []

    def query(self) -> bool:
        return self.done

    def result(self, timeout: float | None = None) -> Any:
        del timeout
        return self.result_value

    def wait(self, timeout: float | None = None) -> bool:
        self.wait_calls.append(0.0 if timeout is None else timeout)
        return True


class _FakeIpcEvent:
    """Weak-referenceable stand-in for an exported CUDA IPC event."""

    def wait(self, stream: Any = None) -> None:
        del stream


def _make_worker_adapter(
    mp_mods: Any,
    *,
    lazy_offload: bool = False,
) -> tuple[Any, MagicMock, MagicMock]:
    """Construct an ``LMCacheMPWorkerAdapter`` with stubbed transport/telemetry."""
    adapter_cls = mp_mods.adapter_mod.LMCacheMPWorkerAdapter
    adapter = adapter_cls.__new__(adapter_cls)
    adapter.model_name = "test-model"
    adapter.parallel_strategy = mp_mods.adapter_mod.ParallelStrategy(
        vllm_world_size=1,
        vllm_worker_id=0,
        tp_size=1,
        pp_size=1,
        n_servers=1,
    )
    adapter.vllm_block_size = 16
    adapter.lmcache_tokens_per_chunk = 256
    adapter.blocks_in_chunk = 16
    adapter._mq_timeout = 5.0
    adapter.kv_caches = {}
    adapter.engine_group_infos = []
    adapter._health_event = threading.Event()
    adapter._health_event.set()
    adapter._heartbeat = object()
    adapter.dispatcher = None
    adapter.lazy_offload = lazy_offload
    adapter.store_futures = {}
    adapter._pinned_store_futures = {}
    adapter._ended_pins = []
    adapter.retrieve_futures = {}
    adapter.store_events = {}
    adapter.retrieve_events = {}
    adapter.error_block_ids = set()
    adapter._failed_request_ids = set()
    adapter._dropped_retrieves = set()
    adapter.engine_finished_reqs = set()
    adapter.finished_stores = set()
    adapter.previously_finished = set()
    adapter._returned_finished = set()
    adapter._completed_store_requests = {}
    adapter._failed_store_requests = set()

    transfer_ctx = MagicMock(name="transfer_ctx")
    adapter.transfer_ctx = transfer_ctx
    telemetry = MagicMock(name="request_telemetry")
    adapter.request_telemetry = telemetry
    return adapter, transfer_ctx, telemetry


def _make_op(
    mp_mods: Any,
    block_ids: list[list[int]],
    start: int = 0,
    end: int = 256,
) -> Any:
    return mp_mods.adapter_mod.LoadStoreOp(
        token_bytes=mp_mods.pack_token_ids(range(max(end, 16))),
        block_ids=block_ids,
        start=start,
        end=end,
    )


def _make_request(
    mp_mods: Any,
    request_id: str = "req-1",
    num_tokens: int = 768,
    status: Any = None,
) -> Any:
    return SimpleNamespace(
        request_id=request_id,
        cache_salt="",
        lora_request=None,
        prompt_token_ids=list(range(num_tokens)),
        all_token_ids=list(range(num_tokens)),
        num_prompt_tokens=num_tokens,
        mm_features=[],
        status=mp_mods.RequestStatus.WAITING if status is None else status,
        priority=0,
        arrival_time=1.0,
        resumable=False,
        num_computed_tokens=0,
        kv_transfer_params=None,
        sampling_params=SimpleNamespace(extra_args=None, max_tokens=16),
    )


def _make_scheduler_and_worker(
    mp_mods: Any,
    *,
    lazy_offload: bool = False,
    chunk_size: int = 256,
    block_size: int = 16,
) -> tuple[Any, Any, MagicMock, MagicMock]:
    """Build scheduler + worker ``LMCacheMPConnector`` pair with mocked I/O."""
    connector_cls = mp_mods.connector_mod.LMCacheMPConnector
    store_pins_cls = mp_mods.metadata_mod.StorePins

    scheduler_adapter = MagicMock(name="scheduler_adapter")
    scheduler_adapter.lmcache_tokens_per_chunk = chunk_size
    scheduler_adapter.maybe_submit_lookup_request.return_value = True
    scheduler_adapter.check_lookup_result.return_value = 0

    scheduler = connector_cls.__new__(connector_cls)
    scheduler._role = mp_mods.KVConnectorRole.SCHEDULER
    scheduler._vllm_config = SimpleNamespace(
        kv_transfer_config=None,
        scheduler_config=SimpleNamespace(policy="fcfs"),
    )
    scheduler.lazy_offload = lazy_offload
    scheduler._can_store = True
    scheduler._save_decode_cache = False
    scheduler._save_unfull_chunk = False
    scheduler._enable_kv_events = False
    scheduler._eager_prefetch = False
    scheduler._request_snapshot_enabled = False
    scheduler._observed_requests = {}
    scheduler._prefix_replay_tokens = 0
    scheduler._full_hit_holds_back_last_token = False
    scheduler._reserve_last_token_for_lookup = False
    scheduler._revision_tag = ""
    scheduler._kv_dtype_tag = ""
    scheduler._group_tokens_per_block = [block_size]
    scheduler._hit_alignment_tokens = block_size
    scheduler._mamba_relocation_window = 0
    scheduler._boundary_state_groups = []
    scheduler._unfull_chunk_grid = block_size
    scheduler._gpu_block_pool = None
    scheduler._connector_stats = MagicMock()
    scheduler._store_pins = store_pins_cls(num_workers=1)
    scheduler._delay_free_req_ids = set()
    scheduler._aborted_load_req_ids = set()
    scheduler._inflight_retrieve_req_ids = set()
    scheduler._deferred_end_sessions_recving = set()
    scheduler.request_trackers = {}
    scheduler.scheduler_adapter = scheduler_adapter
    if lazy_offload:
        lazy_mgr = MagicMock(name="lazy_offload_manager")
        lazy_mgr.on_scheduler_step.return_value = SimpleNamespace(
            stores_to_submit=[], sessions_to_end=[]
        )
        lazy_mgr.on_request_finished.side_effect = lambda req_id: SimpleNamespace(
            stores_to_submit=[], sessions_to_end=[req_id]
        )
        lazy_mgr.on_store_results.return_value = SimpleNamespace(
            stores_to_submit=[], sessions_to_end=[]
        )
        scheduler._lazy_offload_manager = lazy_mgr

    worker_adapter, transfer_ctx, _telemetry = _make_worker_adapter(
        mp_mods, lazy_offload=lazy_offload
    )
    worker = connector_cls.__new__(connector_cls)
    worker._role = mp_mods.KVConnectorRole.WORKER
    worker._vllm_config = SimpleNamespace(kv_transfer_config=None)
    worker.lazy_offload = lazy_offload
    worker._can_store = True
    worker._connector_metadata = None
    worker._bound_load_event = None
    worker._delay_free_req_ids = set()
    worker._aborted_load_req_ids = set()
    worker.dispatcher = None
    worker.worker_adapter = worker_adapter
    return scheduler, worker, scheduler_adapter, transfer_ctx


def _empty_scheduler_output() -> Any:
    return SimpleNamespace(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            resumed_req_ids=set(),
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
    )


# =============================================================================
# (a) Unsubmitted load abort & lookup read-lock cleanup
# =============================================================================


def test_cancel_unsubmitted_load_in_waiting_for_load_releases_remaining_locks(
    mp_mods: Any,
) -> None:
    """Cancelling in WAITING_FOR_LOAD frees remaining locks and emits no retrieve."""
    scheduler, _worker, sched_adapter, _ctx = _make_scheduler_and_worker(mp_mods)
    request = _make_request(mp_mods, "req-cancel", num_tokens=1024)
    sched_adapter.check_lookup_result.return_value = 768

    # vLLM hit=300 floors to 288 (block_size=16), which falls inside chunk 1
    # [256, 512). update_state_after_alloc frees [0, 288) (chunk 0 only),
    # leaving [256, 768) locked until RETRIEVE or cancellation.
    assert scheduler.get_num_new_matched_tokens(request, 300) == (468, True)
    blocks = MagicMock(get_block_ids=lambda: (list(range(1, 49)),))
    scheduler.update_state_after_alloc(request, blocks, 468)
    sched_adapter.free_lookup_locks.reset_mock()
    sched_adapter.cleanup_lookup_result.reset_mock()

    assert scheduler.cancel_unsubmitted_load("req-cancel") is True

    sched_adapter.free_lookup_locks.assert_called_once()
    kwargs = sched_adapter.free_lookup_locks.call_args.kwargs
    assert (kwargs["start"], kwargs["end"]) == (256, 768)
    assert kwargs["request_id"] == "req-cancel"
    assert kwargs["extra_ranges"] == ()
    assert "req-cancel" not in scheduler.request_trackers
    sched_adapter.cleanup_lookup_result.assert_called_once_with("req-cancel")
    sched_adapter.end_session.assert_called_once_with("req-cancel")

    metadata = scheduler.build_connector_meta(_empty_scheduler_output())
    assert metadata.requests == []
    assert metadata.aborted_load_req_ids == set()
    assert scheduler.cancel_unsubmitted_load("req-cancel") is False


def test_cancel_unsubmitted_load_in_prefetching_releases_locks_and_pending_ranges(
    mp_mods: Any,
) -> None:
    """Cancelling in PREFETCHING frees both current lookup and pending ranges."""
    scheduler, _worker, sched_adapter, _ctx = _make_scheduler_and_worker(mp_mods)
    request = _make_request(mp_mods, "req-prefetch", num_tokens=1024)
    sched_adapter.check_lookup_result.return_value = 512

    assert scheduler.get_num_new_matched_tokens(request, 0) == (512, True)
    tracker = scheduler.request_trackers["req-prefetch"]
    tracker.pending_free_ranges.append((512, 768))

    assert scheduler.cancel_unsubmitted_load("req-prefetch") is True

    sched_adapter.free_lookup_locks.assert_called_once()
    kwargs = sched_adapter.free_lookup_locks.call_args.kwargs
    assert (kwargs["start"], kwargs["end"]) == (0, 512)
    assert kwargs["extra_ranges"] == ((512, 768),)
    assert "req-prefetch" not in scheduler.request_trackers
    sched_adapter.cleanup_lookup_result.assert_called_once_with("req-prefetch")
    sched_adapter.end_session.assert_called_once_with("req-prefetch")


def test_cancel_unsubmitted_load_returns_false_after_retrieve_emitted(
    mp_mods: Any,
) -> None:
    """Once build_connector_meta emits RETRIEVE, cancel_unsubmitted_load is False."""
    scheduler, _worker, sched_adapter, _ctx = _make_scheduler_and_worker(mp_mods)
    request = _make_request(mp_mods, "req-submitted", num_tokens=1024)
    sched_adapter.check_lookup_result.return_value = 512

    assert scheduler.get_num_new_matched_tokens(request, 0) == (512, True)
    blocks = MagicMock(get_block_ids=lambda: (list(range(1, 33)),))
    scheduler.update_state_after_alloc(request, blocks, 512)
    metadata = scheduler.build_connector_meta(_empty_scheduler_output())
    assert [(m.request_id, m.direction) for m in metadata.requests] == [
        ("req-submitted", "RETRIEVE")
    ]
    sched_adapter.free_lookup_locks.reset_mock()

    assert scheduler.cancel_unsubmitted_load("req-submitted") is False
    assert "req-submitted" in scheduler.request_trackers
    sched_adapter.free_lookup_locks.assert_not_called()
    sched_adapter.end_session.assert_not_called()


@pytest.mark.parametrize("lazy_offload", [False, True])
def test_request_finished_in_waiting_for_load_frees_locks_and_reports_recving(
    mp_mods: Any,
    lazy_offload: bool,
) -> None:
    """Aborting in WAITING_FOR_LOAD frees locks and unblocks vLLM via finished_recving.

    Without reporting the aborted unsubmitted load through ``finished_recving``,
    vLLM keeps the request in ``WAITING_FOR_REMOTE_KVS`` waiting for a receive
    completion that never arrives, leaking GPU blocks and spinning EngineCore.
    """
    scheduler, worker, sched_adapter, transfer_ctx = _make_scheduler_and_worker(
        mp_mods, lazy_offload=lazy_offload
    )
    request = _make_request(mp_mods, "req-abort-wait", num_tokens=1024)
    sched_adapter.check_lookup_result.return_value = 768

    assert scheduler.get_num_new_matched_tokens(request, 256) == (512, True)
    blocks = MagicMock(get_block_ids=lambda: (list(range(1, 49)),))
    scheduler.update_state_after_alloc(request, blocks, 512)
    sched_adapter.free_lookup_locks.reset_mock()

    request.status = mp_mods.RequestStatus.FINISHED_ABORTED
    delay_free, params = scheduler.request_finished(request, list(range(1, 49)))
    assert (delay_free, params) == (False, None)
    assert "req-abort-wait" not in scheduler.request_trackers

    sched_adapter.free_lookup_locks.assert_called_once()
    kwargs = sched_adapter.free_lookup_locks.call_args.kwargs
    assert (kwargs["start"], kwargs["end"]) == (256, 768)
    sched_adapter.end_session.assert_called_once_with("req-abort-wait")

    metadata = scheduler.build_connector_meta(_empty_scheduler_output())
    assert metadata.requests == []
    assert metadata.aborted_load_req_ids == {"req-abort-wait"}

    # Worker does not record a CUDA load event or submit a RETRIEVE RPC,
    # and reports the aborted load once in finished_recving (never sending).
    worker.bind_connector_metadata(metadata)
    transfer_ctx.create_recorded_event.assert_not_called()
    worker.start_load_kv(MagicMock())
    transfer_ctx.submit_retrieve.assert_not_called()

    sending, recving = worker.get_finished({"req-abort-wait"})
    assert not sending
    assert recving == {"req-abort-wait"}

    # Reported exactly once.
    sending2, recving2 = worker.get_finished({"req-abort-wait"})
    assert not sending2
    assert not recving2


def test_request_finished_in_prefetching_frees_locks_without_aborted_load_report(
    mp_mods: Any,
) -> None:
    """Aborting before update_state_after_alloc frees locks without finished_recving."""
    scheduler, _worker, sched_adapter, _ctx = _make_scheduler_and_worker(mp_mods)
    request = _make_request(mp_mods, "req-abort-prefetch", num_tokens=1024)
    sched_adapter.check_lookup_result.return_value = 512

    assert scheduler.get_num_new_matched_tokens(request, 0) == (512, True)
    request.status = mp_mods.RequestStatus.FINISHED_ABORTED
    assert scheduler.request_finished(request, []) == (False, None)

    sched_adapter.free_lookup_locks.assert_called_once()
    kwargs = sched_adapter.free_lookup_locks.call_args.kwargs
    assert (kwargs["start"], kwargs["end"]) == (0, 512)
    sched_adapter.end_session.assert_called_once_with("req-abort-prefetch")

    metadata = scheduler.build_connector_meta(_empty_scheduler_output())
    assert metadata.aborted_load_req_ids == set()


@pytest.mark.parametrize("lazy_offload", [False, True])
def test_request_finished_mid_retrieve_defers_end_session_until_finished_recving(
    mp_mods: Any,
    lazy_offload: bool,
) -> None:
    """Aborting while RETRIEVE is in flight defers end_session until recving ends."""
    scheduler, _worker, sched_adapter, _ctx = _make_scheduler_and_worker(
        mp_mods, lazy_offload=lazy_offload
    )
    request = _make_request(mp_mods, "req-mid-retrieve", num_tokens=1024)
    sched_adapter.check_lookup_result.return_value = 512

    assert scheduler.get_num_new_matched_tokens(request, 0) == (512, True)
    blocks = MagicMock(get_block_ids=lambda: (list(range(1, 33)),))
    scheduler.update_state_after_alloc(request, blocks, 512)
    metadata = scheduler.build_connector_meta(_empty_scheduler_output())
    assert [(m.request_id, m.direction) for m in metadata.requests] == [
        ("req-mid-retrieve", "RETRIEVE")
    ]
    sched_adapter.free_lookup_locks.reset_mock()

    request.status = mp_mods.RequestStatus.FINISHED_ABORTED
    assert scheduler.request_finished(request, list(range(1, 33))) == (False, None)
    # Worker already owns the RETRIEVE, so no lock release, no synthetic abort
    # report, and end_session waits for finished_recving.
    sched_adapter.free_lookup_locks.assert_not_called()
    sched_adapter.end_session.assert_not_called()
    next_meta = scheduler.build_connector_meta(_empty_scheduler_output())
    assert next_meta.aborted_load_req_ids == set()

    scheduler.update_connector_output(
        mp_mods.KVConnectorOutput(finished_recving={"req-mid-retrieve"})
    )
    sched_adapter.end_session.assert_called_once_with("req-mid-retrieve")


def test_worker_skips_retrieve_rpc_if_request_also_aborted_in_metadata(
    mp_mods: Any,
) -> None:
    """A retrieve entry paired with aborted_load_req_ids submits no RPC."""
    _scheduler, worker, _sched_adapter, transfer_ctx = _make_scheduler_and_worker(
        mp_mods
    )
    metadata = mp_mods.metadata_mod.LMCacheMPConnectorMetadata()
    metadata.add_request_metadata(
        mp_mods.metadata_mod.LMCacheMPRequestMetadata(
            request_id="req-race",
            direction="RETRIEVE",
            op=_make_op(mp_mods, [list(range(16))], start=0, end=256),
        )
    )
    metadata.aborted_load_req_ids.add("req-race")

    worker.bind_connector_metadata(metadata)
    transfer_ctx.create_recorded_event.assert_not_called()
    worker.start_load_kv(MagicMock())
    transfer_ctx.submit_retrieve.assert_not_called()

    sending, recving = worker.get_finished({"req-race"})
    assert sending == set()
    assert recving == {"req-race"}


# =============================================================================
# (b) Multi-chunk per-request store_futures / store_events tracking
# =============================================================================


def test_multi_chunk_store_preserves_all_futures_and_events_until_all_complete(
    mp_mods: Any,
) -> None:
    """Later chunk stores must not overwrite earlier in-flight futures or events."""
    adapter, transfer_ctx, telemetry = _make_worker_adapter(mp_mods)
    f1 = _FakeFuture(done=False, result=True)
    f2 = _FakeFuture(done=False, result=True)
    transfer_ctx.submit_store.side_effect = [f1, f2]

    ev1 = _FakeIpcEvent()
    ev2 = _FakeIpcEvent()
    ev1_ref = weakref.ref(ev1)
    ev2_ref = weakref.ref(ev2)

    adapter.submit_store_request("req-1", _make_op(mp_mods, [[1]], 0, 256), ev1)
    adapter.submit_store_request("req-1", _make_op(mp_mods, [[2]], 256, 512), ev2)
    del ev1, ev2
    gc.collect()

    assert adapter.store_futures["req-1"] == [f1, f2]
    assert ev1_ref() is not None
    assert ev2_ref() is not None

    # Second chunk finishes BEFORE first chunk while engine finishes req-1.
    # req-1 must NOT be reported finished while f1 is still reading GPU blocks.
    f2.done = True
    sending, recving = adapter.get_finished({"req-1"})
    assert sending == set()
    assert recving == set()
    assert adapter.store_futures["req-1"] == [f1]
    telemetry.on_request_store_finished.assert_not_called()

    # Completed chunk's event is released while pending chunk's event stays alive.
    transfer_ctx.reset_mock()
    gc.collect()
    assert ev1_ref() is not None
    assert ev2_ref() is None

    # Once f1 also finishes, req-1 is reported finished exactly once.
    f1.done = True
    sending, recving = adapter.get_finished(set())
    assert sending == {"req-1"}
    assert recving == set()
    assert adapter.store_futures == {}
    assert adapter.store_events == {}
    telemetry.on_request_store_finished.assert_called_once()

    gc.collect()
    assert ev1_ref() is None

    # Duplicate engine-finished notification (async scheduling) is deduplicated.
    sending, recving = adapter.get_finished({"req-1"})
    assert sending == set()
    assert recving == set()


def test_sequential_chunk_store_does_not_prematurely_finish_second_chunk(
    mp_mods: Any,
) -> None:
    """Completing chunk 1 earlier must not finish req while chunk 2 is in flight."""
    adapter, transfer_ctx, _telemetry = _make_worker_adapter(mp_mods)
    f1 = _FakeFuture(done=True, result=True)
    f2 = _FakeFuture(done=False, result=True)
    transfer_ctx.submit_store.side_effect = [f1, f2]

    # Step 1: chunk 1 is submitted and completes before the request finishes.
    adapter.submit_store_request("req-1", _make_op(mp_mods, [[1]], 0, 256), None)
    assert adapter.get_finished(set()) == (set(), set())
    assert adapter.store_futures == {}

    # Step 2: chunk 2 is submitted (still running) and engine finishes req-1.
    adapter.submit_store_request("req-1", _make_op(mp_mods, [[2]], 256, 512), None)
    assert adapter.get_finished({"req-1"}) == (set(), set())
    assert "req-1" in adapter.store_futures

    # Step 3: chunk 2 finishes -> now safe to report req-1.
    f2.done = True
    assert adapter.get_finished(set()) == ({"req-1"}, set())
    assert adapter.get_finished({"req-1"}) == (set(), set())


def test_multi_chunk_store_lazy_offload_waits_for_all_chunks_and_records_failure(
    mp_mods: Any,
) -> None:
    """Lazy offload withholds completion receipt until all chunk stores finish."""
    adapter, transfer_ctx, _telemetry = _make_worker_adapter(mp_mods, lazy_offload=True)
    f1 = _FakeFuture(done=False, result=False)
    f2 = _FakeFuture(done=False, result=True)
    transfer_ctx.submit_store.side_effect = [f1, f2]

    adapter.submit_store_request("req-lazy", _make_op(mp_mods, [[1]], 0, 256), None)
    adapter.submit_store_request("req-lazy", _make_op(mp_mods, [[2]], 256, 512), None)

    f1.done = True
    assert adapter.get_finished_with_lazy_offload() == (None, set())
    assert adapter.get_completed_store_requests() is None
    assert adapter.get_failed_store_requests() == {"req-lazy"}
    assert adapter.store_futures["req-lazy"] == [f2]

    f2.done = True
    assert adapter.get_finished_with_lazy_offload() == (None, set())
    assert adapter.get_completed_store_requests() == {"req-lazy": 1}
    assert adapter.store_futures == {}


def test_wait_for_inflight_transfers_waits_for_every_chunk_future(
    mp_mods: Any,
) -> None:
    """Unregister wait must drain every in-flight chunk store future per request."""
    adapter, transfer_ctx, _telemetry = _make_worker_adapter(mp_mods)
    f1 = _FakeFuture(done=False)
    f2 = _FakeFuture(done=False)
    r1 = _FakeFuture(done=False)
    transfer_ctx.submit_store.side_effect = [f1, f2]
    transfer_ctx.submit_retrieve.return_value = r1

    adapter.submit_store_request("req-1", _make_op(mp_mods, [[1]], 0, 256), None)
    adapter.submit_store_request("req-1", _make_op(mp_mods, [[2]], 256, 512), None)
    adapter.submit_retrieve_request("req-2", _make_op(mp_mods, [[3]], 0, 256), None)

    adapter._wait_for_inflight_transfers()

    assert len(f1.wait_calls) == 1
    assert len(f2.wait_calls) == 1
    assert len(r1.wait_calls) == 1


# =============================================================================
# (c) Healthy-path finished_sending / finished_recving deduplication
# =============================================================================


@pytest.mark.parametrize("dropped_retrieve", [False, True])
def test_healthy_get_finished_dedups_sending_against_recving(
    mp_mods: Any,
    dropped_retrieve: bool,
) -> None:
    """get_finished must never return the same req_id in both sending and recving."""
    adapter, transfer_ctx, telemetry = _make_worker_adapter(mp_mods)
    if dropped_retrieve:
        adapter._dropped_retrieves.add("req-dup")
    else:
        r_future = _FakeFuture(done=True, result=True)
        transfer_ctx.submit_retrieve.return_value = r_future
        adapter.submit_retrieve_request(
            "req-dup", _make_op(mp_mods, [[1]], 0, 256), None
        )

    sending, recving = adapter.get_finished({"req-dup"})
    assert sending == set()
    assert recving == {"req-dup"}
    telemetry.on_request_store_finished.assert_not_called()

    # Follow-up duplicate engine-finished notice must remain empty.
    assert adapter.get_finished({"req-dup"}) == (set(), set())


def test_connector_get_finished_dedups_sending_against_recving_and_clears_delay_free(
    mp_mods: Any,
) -> None:
    """Connector-level get_finished never overlaps sending/recving and clears delay."""
    _scheduler, worker, _sched_adapter, transfer_ctx = _make_scheduler_and_worker(
        mp_mods
    )
    r_future = _FakeFuture(done=True, result=True)
    transfer_ctx.submit_retrieve.return_value = r_future
    worker.worker_adapter.submit_retrieve_request(
        "req-both", _make_op(mp_mods, [[1]], 0, 256), None
    )
    worker._delay_free_req_ids.add("req-both")

    sending, recving = worker.get_finished({"req-both"})
    assert sending == set()
    assert recving == {"req-both"}
    assert "req-both" not in worker._delay_free_req_ids


# =============================================================================
# (d) Lazy-offload END_SESSION deferral & in-flight PREFETCHING lock cleanup
# =============================================================================


@pytest.mark.parametrize(
    "emit_from", ["update_connector_output", "build_connector_meta"]
)
def test_lazy_offload_defers_end_session_while_retrieve_inflight_after_request_finished(
    mp_mods: Any,
    emit_from: str,
) -> None:
    """With lazy_offload=True and both an in-flight RETRIEVE and lazy store,
    end_session must still defer when the lazy store finishes or is dropped
    before finished_recving arrives."""
    scheduler, _worker, sched_adapter, _ctx = _make_scheduler_and_worker(
        mp_mods, lazy_offload=True
    )
    request = _make_request(mp_mods, "req-lazy-both", num_tokens=1024)
    sched_adapter.check_lookup_result.return_value = 512

    assert scheduler.get_num_new_matched_tokens(request, 0) == (512, True)
    blocks = MagicMock(get_block_ids=lambda: (list(range(1, 33)),))
    scheduler.update_state_after_alloc(request, blocks, 512)
    meta = scheduler.build_connector_meta(_empty_scheduler_output())
    assert [(m.request_id, m.direction) for m in meta.requests] == [
        ("req-lazy-both", "RETRIEVE")
    ]
    assert "req-lazy-both" in scheduler._inflight_retrieve_req_ids

    # Simulate an active lazy store: on_request_finished does not emit
    # sessions_to_end yet, and request_finished deletes the request tracker.
    scheduler._lazy_offload_manager.on_request_finished.side_effect = None
    scheduler._lazy_offload_manager.on_request_finished.return_value = SimpleNamespace(
        stores_to_submit=[], sessions_to_end=[]
    )
    assert scheduler.request_finished(request, list(range(1, 33))) == (False, None)
    assert "req-lazy-both" not in scheduler.request_trackers
    sched_adapter.end_session.assert_not_called()

    # Later, the lazy store completes (update_connector_output) or is dropped
    # (build_connector_meta) before finished_recving arrives.
    if emit_from == "update_connector_output":
        scheduler._lazy_offload_manager.on_store_results.return_value = SimpleNamespace(
            stores_to_submit=[], sessions_to_end=["req-lazy-both"]
        )
        worker_meta = mp_mods.metadata_mod.LMCacheMPWorkerMetadata(
            completed_store_requests={"req-lazy-both"},
            failed_store_requests=set(),
        )
        scheduler.update_connector_output(
            mp_mods.KVConnectorOutput(kv_connector_worker_meta=worker_meta)
        )
    else:
        scheduler._lazy_offload_manager.on_scheduler_step.return_value = (
            SimpleNamespace(stores_to_submit=[], sessions_to_end=["req-lazy-both"])
        )
        scheduler.build_connector_meta(_empty_scheduler_output())

    # END_SESSION must stay deferred while RETRIEVE is still in flight.
    sched_adapter.end_session.assert_not_called()
    assert "req-lazy-both" in scheduler._deferred_end_sessions_recving

    # Once finished_recving arrives, END_SESSION fires exactly once.
    scheduler._lazy_offload_manager.on_store_results.return_value = SimpleNamespace(
        stores_to_submit=[], sessions_to_end=[]
    )
    scheduler.update_connector_output(
        mp_mods.KVConnectorOutput(finished_recving={"req-lazy-both"})
    )
    sched_adapter.end_session.assert_called_once_with("req-lazy-both")
    assert "req-lazy-both" not in scheduler._inflight_retrieve_req_ids
    assert "req-lazy-both" not in scheduler._deferred_end_sessions_recving


def test_lazy_offload_defers_end_session_from_on_request_arrived(
    mp_mods: Any,
) -> None:
    """on_request_arrived sessions_to_end also defers while RETRIEVE is in flight."""
    scheduler, _worker, sched_adapter, _ctx = _make_scheduler_and_worker(
        mp_mods, lazy_offload=True
    )
    req1 = _make_request(mp_mods, "req-old", num_tokens=1024)
    sched_adapter.check_lookup_result.return_value = 512
    assert scheduler.get_num_new_matched_tokens(req1, 0) == (512, True)
    scheduler.update_state_after_alloc(
        req1, MagicMock(get_block_ids=lambda: (list(range(1, 33)),)), 512
    )
    scheduler.build_connector_meta(_empty_scheduler_output())
    assert "req-old" in scheduler._inflight_retrieve_req_ids

    scheduler._lazy_offload_manager.on_request_arrived.return_value = SimpleNamespace(
        stores_to_submit=[], sessions_to_end=["req-old"]
    )
    req2 = _make_request(mp_mods, "req-new", num_tokens=512)
    scheduler._get_or_create_request_tracker(req2)

    sched_adapter.end_session.assert_not_called()
    scheduler.update_connector_output(
        mp_mods.KVConnectorOutput(finished_recving={"req-old"})
    )
    sched_adapter.end_session.assert_called_once_with("req-old")


@pytest.mark.parametrize("via", ["eager_prefetch", "deferred_lookup"])
@pytest.mark.parametrize("abort_api", ["cancel_unsubmitted_load", "request_finished"])
def test_abort_in_prefetching_with_inflight_lookup_frees_locks(
    mp_mods: Any,
    via: str,
    abort_api: str,
) -> None:
    """Cancelling while LOOKUP is in flight (num_lmcache_hit_tokens == 0) still
    releases lookup read locks across the submitted range."""
    scheduler, _worker, sched_adapter, _ctx = _make_scheduler_and_worker(mp_mods)
    request = _make_request(mp_mods, "req-inflight-lookup", num_tokens=1024)

    if via == "eager_prefetch":
        scheduler._eager_prefetch = True
        request.resumable = False
        scheduler.on_new_request(request)
        expected_start = 0
    else:
        sched_adapter.check_lookup_result.return_value = None
        assert scheduler.get_num_new_matched_tokens(request, 256) == (None, True)
        expected_start = 256

    tracker = scheduler.request_trackers["req-inflight-lookup"]
    assert tracker.num_lmcache_hit_tokens == 0
    assert tracker.lookup_started_at is not None

    if abort_api == "cancel_unsubmitted_load":
        assert scheduler.cancel_unsubmitted_load("req-inflight-lookup") is True
    else:
        request.status = mp_mods.RequestStatus.FINISHED_ABORTED
        assert scheduler.request_finished(request, []) == (False, None)

    sched_adapter.free_lookup_locks.assert_called_once()
    kwargs = sched_adapter.free_lookup_locks.call_args.kwargs
    assert (kwargs["start"], kwargs["end"]) == (expected_start, 1024)
    assert kwargs["request_id"] == "req-inflight-lookup"
    sched_adapter.end_session.assert_called_once_with("req-inflight-lookup")


def test_scheduler_adapter_cancel_pending_lookup_drains_and_returns_bounds(
    mp_mods: Any,
) -> None:
    """LMCacheMPSchedulerAdapter.cancel_pending_lookup drains in-flight RPCs
    and distinguishes resolved hits, confirmed misses, and drain timeouts."""
    adapter_cls = mp_mods.adapter_mod.LMCacheMPSchedulerAdapter
    adapter = adapter_cls.__new__(adapter_cls)
    adapter._lookups = {}
    health_ev = MagicMock()
    health_ev.is_set.return_value = True
    adapter._health_events = {"grpc://localhost:5555": health_ev}
    adapter._server_urls = ["grpc://localhost:5555"]
    adapter._mark_lookup_timed_out = MagicMock()

    # 1. In-flight lookup: drain runs and submitted (start, end) is returned.
    inflight_lookup = MagicMock()
    inflight_lookup.get_result.return_value = None
    inflight_lookup.drain.return_value = None
    inflight_lookup._key = SimpleNamespace(start=256, end=1024)
    adapter._lookups["req-inflight"] = inflight_lookup
    assert adapter.cancel_pending_lookup("req-inflight") == (256, 1024)
    inflight_lookup.drain.assert_called_once_with()
    assert "req-inflight" not in adapter._lookups

    # 2. Already-resolved hit: exact hit returned without draining.
    hit_lookup = MagicMock()
    hit_lookup.get_result.return_value = 768
    hit_lookup._key = SimpleNamespace(start=256, end=1024)
    adapter._lookups["req-hit"] = hit_lookup
    assert adapter.cancel_pending_lookup("req-hit") == (256, 768)
    hit_lookup.drain.assert_not_called()

    # 3. Confirmed 0-token miss: returns (0, 0) so caller skips FREE_LOOKUP_LOCKS.
    miss_lookup = MagicMock()
    miss_lookup.get_result.return_value = 0
    miss_lookup._key = SimpleNamespace(start=0, end=1024)
    adapter._lookups["req-miss"] = miss_lookup
    assert adapter.cancel_pending_lookup("req-miss") == (0, 0)
    miss_lookup.drain.assert_not_called()

    # 4. Drain timeout marks server unhealthy and returns None.
    timeout_lookup = MagicMock()
    timeout_lookup.get_result.return_value = None
    timeout_lookup.drain.return_value = "grpc://localhost:5555"
    timeout_lookup._key = SimpleNamespace(start=0, end=1024)
    adapter._lookups["req-timeout"] = timeout_lookup
    assert adapter.cancel_pending_lookup("req-timeout") is None
    adapter._mark_lookup_timed_out.assert_called_once_with("grpc://localhost:5555")
