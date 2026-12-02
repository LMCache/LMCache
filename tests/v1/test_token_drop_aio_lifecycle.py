# SPDX-License-Identifier: Apache-2.0
"""Scheduler/worker token-drop metadata and output barrier contracts."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import Mock

# Third Party
import pytest
import torch

pytest.importorskip("vllm")
# Third Party
from vllm.config import KVTransferConfig, set_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVQuantMode,
    SinkFullAttentionSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
import vllm as _vllm

# First Party
from lmcache.integration.vllm import lmcache_mp_connector as connector_module
from lmcache.integration.vllm.experimental import token_drop_worker
from lmcache.integration.vllm.experimental.token_drop import (
    LMCacheMPTokenDropRequestState,
    TokenDropSpec,
)
from lmcache.integration.vllm.experimental.token_drop_scheduler import (
    TokenDropScheduler,
    get_resident_kv_state,
)
from lmcache.integration.vllm.lmcache_mp_connector import (
    LMCacheMPConnector,
    admit_token_drop_request,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (
    LMCacheMPConnectorMetadata,
    LMCacheMPRequestMetadata,
    LMCacheMPWorkerMetadata,
)
from tests.v1.test_token_drop_store_bypass import make_connector, make_request


def _worker_connector(
    monkeypatch: pytest.MonkeyPatch,
    metadata: LMCacheMPConnectorMetadata,
    *,
    lazy: bool = False,
    **operations: Callable[..., object],
) -> LMCacheMPConnector:
    """Bind scheduler metadata to a real worker with isolated collaborators."""
    connector, _ = make_connector(
        monkeypatch,
        role=KVConnectorRole.WORKER,
        lazy=lazy,
    )
    for name, operation in operations.items():
        monkeypatch.setattr(
            token_drop_worker.TokenDropWorker,
            name,
            lambda self, *args, op=operation, **kwargs: op(*args, **kwargs),
        )
    connector.bind_connector_metadata(metadata)
    return connector


def _scheduler(
    *, logical: int = 65, prompt: int = 64
) -> tuple[SimpleNamespace, SimpleNamespace]:
    tracker = SimpleNamespace(
        token_drop_spec=TokenDropSpec("rkv", {"budget": 32}),
        num_scheduled_tokens=logical,
        num_prompt_tokens=prompt,
        store_scheduled=False,
    )
    blocks = [
        SimpleNamespace(block_id=7, ref_cnt=1, block_hash=None),
        SimpleNamespace(block_id=9, ref_cnt=1, block_hash=None),
    ]
    token_drop_scheduler = TokenDropScheduler()
    pool = Mock()
    token_drop_scheduler.bind_block_pool(pool)
    token_drop_scheduler.register_allocation("td", SimpleNamespace(blocks=[blocks]))
    scheduler = SimpleNamespace(
        request_trackers={
            "td": tracker,
            "normal": SimpleNamespace(token_drop_spec=None),
        },
        token_drop_scheduler=token_drop_scheduler,
        pool=pool,
        native_blocks=blocks,
        resident_state=get_resident_kv_state(pool),
    )
    output = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(req_ids=["normal", "td"]),
        num_scheduled_tokens={"normal": 1, "td": 1},
    )
    return scheduler, output


def _admission_connector(
    *, block_stride: bool = False
) -> tuple[SimpleNamespace, SimpleNamespace]:
    if _vllm.__version__.split("+", 1)[0] != "0.25.1":
        pytest.skip("Admission fixtures require vLLM 0.25.1")
    cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(
            enable_chunked_prefill=False, async_scheduling=False
        ),
        speculative_config=None,
        parallel_config=SimpleNamespace(world_size=1, use_ubatching=False),
        use_v2_model_runner=False,
        attention_config=SimpleNamespace(backend=None),
        compilation_config=SimpleNamespace(cudagraph_mode=CUDAGraphMode.PIECEWISE),
    )
    admission = SimpleNamespace(
        config=cfg,
        group_tokens_per_block=[16],
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[
                SimpleNamespace(
                    kv_cache_spec=UniformTypeKVCacheSpecs.from_specs(
                        {
                            "layer.0": FullAttentionSpec(
                                block_size=16,
                                num_kv_heads=2,
                                head_size=64,
                                dtype=torch.bfloat16,
                                indexes_kv_by_block_stride=block_stride,
                            )
                        }
                    )
                )
            ]
        ),
    )
    request = SimpleNamespace(skip_reading_prefix_cache=False)
    return admission, request


@pytest.mark.parametrize(
    ("kind", "error"),
    [
        ("chunked", "chunked prefill"),
        ("speculative", "speculative decoding"),
        ("async", "synchronous scheduling"),
        ("parallel", "single GPU"),
        ("groups", "one KV cache group"),
    ],
)
def test_unsupported_token_drop_is_rejected_before_installing_adapters(
    kind: str, error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    admission, request = _admission_connector()
    cfg = admission.config
    if kind == "chunked":
        cfg.scheduler_config.enable_chunked_prefill = True
    elif kind == "speculative":
        cfg.speculative_config = object()
    elif kind == "async":
        cfg.scheduler_config.async_scheduling = True
    elif kind == "parallel":
        cfg.parallel_config.world_size = 2
    else:
        admission.group_tokens_per_block = [16, 16]

    def forbidden() -> None:
        raise AssertionError("Adaptor installed before admission validated")

    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_prefix_caching_publication_guard",
        forbidden,
    )
    with pytest.raises(ValueError, match=error):
        admit_token_drop_request(
            request,
            admission.config,
            admission.kv_cache_config,
            admission.group_tokens_per_block,
        )
    assert request.skip_reading_prefix_cache is False


@pytest.mark.parametrize("block_stride", [False, True])
def test_supported_token_drop_admission_installs_both_adapters(
    monkeypatch: pytest.MonkeyPatch, block_stride: bool
) -> None:
    admission, request = _admission_connector(block_stride=block_stride)
    called = []
    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_prefix_caching_publication_guard",
        lambda: called.append("apc"),
    )
    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_allocator_adapter",
        lambda: called.append("allocator"),
    )
    admit_token_drop_request(
        request,
        admission.config,
        admission.kv_cache_config,
        admission.group_tokens_per_block,
    )
    assert called == ["apc", "allocator"]
    assert request.skip_reading_prefix_cache is True


def test_disabled_normal_request_preserves_original_eager_prefetch_early_return(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector, _ = make_connector(
        monkeypatch, token_drop_enabled=False, eager=False, lazy=False
    )
    request = make_request()
    request.sampling_params.extra_args = None
    connector.on_new_request(request)
    assert not connector.request_trackers
    connector.scheduler_adapter.maybe_submit_lookup_request.assert_not_called()


def test_disabled_token_drop_opt_in_fails_before_any_hook_or_tracker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector, _ = make_connector(
        monkeypatch, token_drop_enabled=False, eager=False, lazy=False
    )
    request = make_request()
    with pytest.raises(ValueError, match="lmcache.experimental.token_dropping"):
        connector.on_new_request(request)
    assert not connector.request_trackers
    connector.scheduler_adapter.maybe_submit_lookup_request.assert_not_called()


def test_publish_private_resident_frontier_and_decode_facts() -> None:
    scheduler, output = _scheduler()
    scheduler.resident_state.set("td", 33)
    metadata = LMCacheMPConnectorMetadata()

    scheduler.token_drop_scheduler.populate_request_states(
        output, scheduler.request_trackers, metadata
    )

    assert len(metadata.token_drop_requests) == 1
    state = metadata.token_drop_requests[0]
    assert state.request_id == "td"
    assert state.resident_kv_tokens == 33
    assert state.physical_block_ids == [7, 9]
    assert state.phase == "decode"
    assert state.num_decoded_tokens == 0
    assert state.num_new_tokens == 1
    assert len(metadata) == 1


def test_first_prefill_keeps_vanilla_physical_addressing() -> None:
    scheduler, output = _scheduler(logical=64, prompt=64)
    output.scheduled_cached_reqs.req_ids = []
    output.scheduled_new_reqs = [SimpleNamespace(req_id="td")]
    output.num_scheduled_tokens["td"] = 64
    metadata = LMCacheMPConnectorMetadata()

    scheduler.token_drop_scheduler.populate_request_states(
        output, scheduler.request_trackers, metadata
    )

    state = metadata.token_drop_requests[0]
    assert state.physical_block_ids is None
    assert state.resident_kv_tokens == 64
    assert state.phase == "prefill"


def test_preemption_clears_only_token_drop_physical_state() -> None:
    scheduler, output = _scheduler()
    scheduler.resident_state.set("td", 33)
    output.preempted_req_ids = {"normal", "td"}
    output.num_scheduled_tokens.pop("td")
    metadata = LMCacheMPConnectorMetadata()

    scheduler.token_drop_scheduler.prepare_step(output, metadata)

    assert metadata.token_drop_reset_ids == {"td"}
    assert scheduler.resident_state.get("td") is None
    # A preempted request cannot publish state without a new native allocation.
    output.num_scheduled_tokens["td"] = 1
    with pytest.raises(RuntimeError, match="registered KV group"):
        scheduler.token_drop_scheduler.populate_request_states(
            output, scheduler.request_trackers, LMCacheMPConnectorMetadata()
        )


def test_preempted_and_rescheduled_same_step_preserves_new_allocation() -> None:
    scheduler, output = _scheduler()
    scheduler.resident_state.set("td", 33)
    output.preempted_req_ids = {"td"}
    new_blocks = scheduler.native_blocks
    metadata = LMCacheMPConnectorMetadata()

    scheduler.token_drop_scheduler.prepare_step(output, metadata)

    assert metadata.token_drop_reset_ids == {"td"}
    assert scheduler.resident_state.get("td") is None
    new_metadata = LMCacheMPConnectorMetadata()
    scheduler.token_drop_scheduler.populate_request_states(
        output, scheduler.request_trackers, new_metadata
    )
    assert new_metadata.token_drop_requests[0].physical_block_ids is None
    assert scheduler.native_blocks is new_blocks


def test_finished_request_report_cannot_reclaim_blocks() -> None:
    scheduler, _ = _scheduler()
    scheduler.token_drop_scheduler.finish_request("td")
    scheduler.request_trackers.pop("td")
    metadata = LMCacheMPWorkerMetadata(
        completed_store_requests={}, resident_kv_updates={"td": 16}
    )

    scheduler.token_drop_scheduler.commit_completed_updates(
        metadata, scheduler.request_trackers, scheduler.pool, 16
    )

    assert scheduler.resident_state.get("td") is None
    assert len(scheduler.native_blocks) == 2
    scheduler.pool.free_blocks.assert_not_called()


def test_worker_meta_publishes_updates_without_lazy_offload_or_kv_events(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _worker_connector(
        monkeypatch, LMCacheMPConnectorMetadata(), compact=lambda: {"td": 21}
    )
    worker.wait_for_save()
    metadata = worker.build_connector_worker_meta()
    assert isinstance(metadata, LMCacheMPWorkerMetadata)
    assert metadata.resident_kv_updates == {"td": 21}
    assert worker.build_connector_worker_meta() is None


def test_worker_meta_combines_store_and_compaction_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    worker = _worker_connector(
        monkeypatch,
        LMCacheMPConnectorMetadata(),
        lazy=True,
        compact=lambda: {"td": 12},
    )
    monkeypatch.setattr(
        worker.worker_adapter,
        "get_completed_store_requests",
        Mock(side_effect=[{"normal": 1, "failed": 1}, {}]),
    )
    monkeypatch.setattr(
        worker.worker_adapter,
        "get_failed_store_requests",
        Mock(side_effect=[{"failed"}, set()]),
    )
    worker.wait_for_save()
    report = worker.build_connector_worker_meta()
    assert report is not None
    assert report.completed_store_requests == {"normal": 1, "failed": 1}
    assert report.failed_store_requests == {"failed"}
    assert report.resident_kv_updates == {"td": 12}
    assert worker.build_connector_worker_meta() is None


def test_worker_does_not_publish_partial_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail() -> None:
        raise RuntimeError("compaction failed after partial write")

    worker = _worker_connector(monkeypatch, LMCacheMPConnectorMetadata(), compact=fail)
    with pytest.raises(RuntimeError, match="partial write"):
        worker.wait_for_save()
    assert worker.build_connector_worker_meta() is None


def test_reset_only_meta_counts_as_nonempty() -> None:
    metadata = LMCacheMPConnectorMetadata()
    assert len(metadata) == 0
    metadata.token_drop_reset_ids.add("td")
    assert len(metadata) == 1
    metadata.token_drop_finished_ids.add("finished")
    assert len(metadata) == 2


@pytest.mark.parametrize(
    ("finished", "expected_stores"),
    [
        ({"normal", "td"}, {"normal"}),
        ({"td"}, set()),
        ({"normal"}, {"normal"}),
    ],
)
def test_worker_completion_excludes_token_drop_without_hiding_normal_store(
    finished: set[str], expected_stores: set[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = LMCacheMPConnectorMetadata()
    metadata.delay_free_req_ids.add("normal")
    cleaned: list[str] = []

    def finish_requests(ids: set[str]) -> set[str]:
        cleaned.extend(ids)
        return ids & {"td"}

    worker = _worker_connector(
        monkeypatch,
        metadata,
        finish_requests=finish_requests,
        prepare_forward=lambda *args: None,
    )
    worker.worker_adapter.get_finished.side_effect = lambda ids: (set(ids), set())
    worker.start_load_kv(SimpleNamespace())
    assert worker.get_finished(finished) == (expected_stores, set())
    worker.worker_adapter.get_finished.assert_called_once_with(expected_stores)
    assert set(cleaned) == finished


@pytest.mark.parametrize("deferred", [False, True])
@pytest.mark.parametrize("token_drop_enabled", [False, True])
def test_worker_registration_installs_token_drop_hooks_after_native_registration(
    monkeypatch: pytest.MonkeyPatch, deferred: bool, token_drop_enabled: bool
) -> None:
    """Preserve native readiness and the feature gate on either API version."""
    if deferred:
        monkeypatch.setattr(
            KVConnectorBase_V1, "on_kv_cache_ready", Mock(), raising=False
        )
    else:
        monkeypatch.delattr(KVConnectorBase_V1, "on_kv_cache_ready", raising=False)
    connector, _ = make_connector(
        monkeypatch,
        role=KVConnectorRole.WORKER,
        token_drop_enabled=token_drop_enabled,
        lazy=False,
    )
    events: list[str] = []
    caches = {"layer": torch.empty(1)}
    monkeypatch.setattr(connector_module, "vllm_layout_hints", lambda config: {})
    monkeypatch.setattr(
        connector_module,
        "apply_kv_cache_group_edits",
        lambda cfg, tensors, **kwargs: tensors,
    )
    monkeypatch.setattr(
        connector_module,
        "create_engine_group_infos_from_vllm",
        lambda *args, **kwargs: [],
    )
    monkeypatch.setattr(
        connector.worker_adapter,
        "register_kv_caches",
        lambda *args, **kwargs: events.append("native"),
    )
    monkeypatch.setattr(
        connector.worker_adapter,
        "start_heartbeat",
        lambda: events.append("heartbeat"),
    )

    def register_token_drop(
        self: token_drop_worker.TokenDropWorker, tensors: dict[str, torch.Tensor]
    ) -> None:
        assert tensors["layer"] is caches["layer"]
        events.append("td")

    monkeypatch.setattr(
        token_drop_worker.TokenDropWorker, "register_kv_caches", register_token_drop
    )
    monkeypatch.setattr(
        token_drop_worker.TokenDropWorker,
        "install_addressing_hooks",
        lambda self: events.append("hooks"),
    )
    connector.register_kv_caches(caches)
    expected = ["native", "td", "hooks"] if token_drop_enabled else ["native"]
    if deferred:
        assert events == []
        connector.on_kv_cache_ready()
        connector.on_kv_cache_ready()
        expected.append("heartbeat")
    assert events == expected
    connector.shutdown()


@pytest.mark.parametrize("old_used_token_dropping", [False, True])
def test_same_step_finish_preserves_new_token_drop_algorithm(
    old_used_token_dropping: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = LMCacheMPConnectorMetadata()
    state = LMCacheMPTokenDropRequestState(
        request_id="reused",
        algorithm="rkv",
        config={},
        resident_kv_tokens=16,
        physical_block_ids=None,
        phase="decode",
        num_decoded_tokens=1,
        num_new_tokens=1,
        worker_row=0,
    )
    metadata.token_drop_requests.append(state)
    connector = _worker_connector(monkeypatch, metadata)
    monkeypatch.setattr(
        token_drop_worker.TokenDropWorker, "install_addressing_hooks", lambda self: None
    )
    monkeypatch.setattr(connector_module, "vllm_layout_hints", lambda config: {})
    monkeypatch.setattr(
        connector_module,
        "apply_kv_cache_group_edits",
        lambda cfg, caches, **kwargs: caches,
    )
    monkeypatch.setattr(
        connector_module,
        "create_engine_group_infos_from_vllm",
        lambda *args, **kwargs: [],
    )
    connector.register_kv_caches(
        {
            "layer": SimpleNamespace(
                ndim=5,
                shape=(4, 2, 16, 1, 8),
                device=SimpleNamespace(type="cuda"),
                dtype=torch.bfloat16,
            )
        }
    )
    if hasattr(KVConnectorBase_V1, "on_kv_cache_ready"):
        connector.on_kv_cache_ready()
    old_algorithm, new_algorithm = Mock(), Mock()
    for algorithm in (old_algorithm, new_algorithm):
        algorithm.should_observe_token_queries.return_value = 0
        algorithm.should_compact_kv.return_value = False
    factory = Mock(
        side_effect=[old_algorithm, new_algorithm]
        if old_used_token_dropping
        else [new_algorithm]
    )
    monkeypatch.setattr(token_drop_worker, "build_token_drop_algorithm", factory)
    context = SimpleNamespace(attn_metadata=None)
    if old_used_token_dropping:
        connector.start_load_kv(context)
        metadata.token_drop_finished_ids.add("reused")
    connector.worker_adapter.get_finished.return_value = (set(), set())
    connector.handle_preemptions(metadata)
    connector.start_load_kv(context)
    assert factory.call_count == (2 if old_used_token_dropping else 1)
    assert connector.get_finished({"reused"}) == (set(), set())
    connector.start_load_kv(context)
    assert factory.call_count == (2 if old_used_token_dropping else 1)
    assert new_algorithm.should_observe_token_queries.call_count == 2
    connector.worker_adapter.get_finished.assert_called_once_with(
        set() if old_used_token_dropping else {"reused"}
    )


def test_resubmitted_request_commits_current_report() -> None:
    scheduler, output = _scheduler(logical=32, prompt=24)
    token_drop_scheduler = scheduler.token_drop_scheduler
    token_drop_scheduler.finish_request("td")
    blocks = scheduler.native_blocks
    token_drop_scheduler.register_allocation("td", SimpleNamespace(blocks=[blocks]))
    scheduler.request_trackers["td"].allocated_block_ids = {0: [7, 9]}
    metadata = LMCacheMPConnectorMetadata()
    token_drop_scheduler.prepare_step(output, metadata)
    assert metadata.token_drop_finished_ids == {"td"}

    token_drop_scheduler.commit_completed_updates(
        LMCacheMPWorkerMetadata({}, resident_kv_updates={"td": 16}),
        scheduler.request_trackers,
        scheduler.pool,
        16,
    )
    assert [block.block_id for block in blocks] == [7]
    assert scheduler.resident_state.get("td") == 16
    scheduler.pool.free_blocks.assert_called_once()


def test_current_report_reclaims_native_tail_once_completed() -> None:
    scheduler, _ = _scheduler(logical=32, prompt=24)
    scheduler.request_trackers["td"].allocated_block_ids = {0: [7, 9]}
    blocks = scheduler.native_blocks
    scheduler.resident_state.set("td", 32)
    metadata = LMCacheMPWorkerMetadata(
        completed_store_requests={}, resident_kv_updates={"td": 16}
    )
    scheduler.token_drop_scheduler.commit_completed_updates(
        metadata, scheduler.request_trackers, scheduler.pool, 16
    )
    assert [b.block_id for b in blocks] == [7]
    assert scheduler.request_trackers["td"].allocated_block_ids[0] == [7]
    assert scheduler.resident_state.get("td") == 16
    assert scheduler.pool.free_blocks.call_count == 1


@pytest.mark.parametrize(
    ("layout", "gate", "rejected"),
    [
        ("direct", "child", False),
        ("direct", "off", False),
        ("multi", "child", True),
        ("multi", "root", True),
        ("multiple", "child", True),
        ("nested", "child", True),
        ("multi", "off", False),
        ("nested", "off", False),
    ],
)
def test_token_dropping_connector_activation_scope(
    layout: str, gate: str, rejected: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    if _vllm.__version__.split("+", 1)[0] != "0.25.1":
        pytest.skip("Activation scope requires vLLM 0.25.1")
    leaf = {
        "kv_connector": "LMCacheMPConnector",
        "kv_connector_module_path": ("lmcache.integration.vllm.lmcache_mp_connector"),
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "lmcache.experimental.token_dropping": gate == "child",
        },
    }
    if layout == "direct":
        root = leaf
    else:
        children = [leaf, leaf] if layout == "multiple" else [leaf]
        if layout == "nested":
            children = [
                {
                    "kv_connector": "MultiConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"connectors": children},
                }
            ]
        root = {
            "kv_connector": "MultiConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "connectors": children,
                "lmcache.experimental.token_dropping": gate == "root",
            },
        }
    config = SimpleNamespace(
        kv_transfer_config=KVTransferConfig(**root),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        cache_config=SimpleNamespace(enable_prefix_caching=True, block_size=16),
        parallel_config=SimpleNamespace(
            world_size=1,
            rank=0,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        ),
        model_config=SimpleNamespace(
            model="test-model", use_mla=False, is_hybrid=False
        ),
    )
    adapter = Mock()
    monkeypatch.setattr(LMCacheMPConnector, "create_lmcache_mp_worker_adapter", adapter)
    # Exercise the native factory under its worker initialization context.
    with set_current_vllm_config(config):
        if rejected:
            with pytest.raises(ValueError, match="direct LMCacheMPConnector"):
                KVConnectorFactory.create_connector(
                    config, KVConnectorRole.WORKER, None
                )
            adapter.assert_not_called()
        else:
            KVConnectorFactory.create_connector(config, KVConnectorRole.WORKER, None)
            adapter.assert_called_once()


def test_empty_native_blocks_rejected_before_compaction() -> None:
    # Compaction requires authoritative native private blocks.
    scheduler, _ = _scheduler()
    with pytest.raises(RuntimeError, match="nonempty native private blocks"):
        scheduler.token_drop_scheduler.register_allocation(
            "td", SimpleNamespace(blocks=[[]])
        )


@pytest.mark.parametrize(
    "mode",
    [
        CUDAGraphMode.NONE,
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL,
        CUDAGraphMode.FULL_DECODE_ONLY,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ],
)
def test_token_drop_admission_preserves_engine_cudagraph_config(
    mode: CUDAGraphMode, monkeypatch: pytest.MonkeyPatch
) -> None:
    admission, request = _admission_connector()
    admission.config.compilation_config.cudagraph_mode = mode
    seen = []
    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_prefix_caching_publication_guard",
        lambda: seen.append("apc"),
    )
    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_allocator_adapter",
        lambda: seen.append("allocator"),
    )
    admit_token_drop_request(
        request,
        admission.config,
        admission.kv_cache_config,
        admission.group_tokens_per_block,
    )
    assert request.skip_reading_prefix_cache
    assert seen == ["apc", "allocator"]
    assert admission.config.compilation_config.cudagraph_mode is mode


def test_retrieve_failure_prevents_query_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    metadata = LMCacheMPConnectorMetadata()
    metadata.requests = [
        LMCacheMPRequestMetadata(
            direction="RETRIEVE",
            request_id="normal",
            op=Mock(),
            cache_salt="",
            request_configs={},
        )
    ]

    metadata.token_drop_requests.append(
        LMCacheMPTokenDropRequestState(
            request_id="td",
            algorithm="fake",
            config={},
            resident_kv_tokens=1,
            physical_block_ids=None,
            phase="prefill",
            num_decoded_tokens=0,
            num_new_tokens=1,
        )
    )

    def submit(*args: object, **kwargs: object) -> None:
        events.append("retrieve")
        raise RuntimeError("retrieve submit failed")

    worker = _worker_connector(
        monkeypatch, metadata, prepare_forward=lambda *args: events.append("query_hook")
    )
    worker.worker_adapter.batched_submit_retrieve_requests.side_effect = submit
    with pytest.raises(RuntimeError, match="retrieve submit failed"):
        worker.start_load_kv(object())
    assert events == ["retrieve"]


def test_mixed_retrieve_is_submitted_before_query_hook_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events = []
    metadata = LMCacheMPConnectorMetadata()
    metadata.requests = [
        LMCacheMPRequestMetadata(
            direction="RETRIEVE",
            request_id="normal",
            op=Mock(),
            cache_salt="",
            request_configs={},
        )
    ]
    metadata.token_drop_requests.append(
        LMCacheMPTokenDropRequestState(
            request_id="td",
            algorithm="fake",
            config={},
            resident_kv_tokens=1,
            physical_block_ids=None,
            phase="prefill",
            num_decoded_tokens=0,
            num_new_tokens=1,
        )
    )

    def prepare(_ctx: object, states: list[LMCacheMPTokenDropRequestState]) -> None:
        assert states is metadata.token_drop_requests
        events.append("query_hook")

    worker = _worker_connector(monkeypatch, metadata, prepare_forward=prepare)
    worker.worker_adapter.batched_submit_retrieve_requests.side_effect = (
        lambda *args, **kwargs: events.append("retrieve")
    )
    worker.start_load_kv(object())
    assert events == ["retrieve", "query_hook"]


def test_token_drop_only_step_prepares_query_capture_without_retrieve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    observed = []
    metadata = LMCacheMPConnectorMetadata()
    metadata.token_drop_requests.append(
        LMCacheMPTokenDropRequestState(
            request_id="td",
            algorithm="fake",
            config={},
            resident_kv_tokens=1,
            physical_block_ids=None,
            phase="prefill",
            num_decoded_tokens=0,
            num_new_tokens=1,
        )
    )
    worker = _worker_connector(
        monkeypatch,
        metadata,
        prepare_forward=lambda ctx, states: observed.append(states),
    )
    worker.start_load_kv(object())
    assert observed == [metadata.token_drop_requests]
    worker.worker_adapter.batched_submit_retrieve_requests.assert_not_called()


def test_early_abort_finished_id_survives_without_worker_algorithm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scheduler, _ = make_connector(monkeypatch)
    request = make_request()
    request.request_id = "td"
    scheduler.on_new_request(request)
    assert scheduler.request_finished(request, []) == (False, None)
    assert request.request_id not in scheduler.request_trackers

    output = SimpleNamespace(
        preempted_req_ids=set(),
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=[],
            new_block_ids=[],
            resumed_req_ids=[],
            num_computed_tokens=[],
        ),
        num_scheduled_tokens={},
        total_num_scheduled_tokens=0,
    )
    metadata = scheduler.build_connector_meta(output)
    assert metadata.token_drop_finished_ids == {request.request_id}
    assert scheduler.build_connector_meta(output).token_drop_finished_ids == set()

    forwarded = []

    def from_adapter(ids: set[str]) -> tuple[set[str], set[str]]:
        forwarded.append(set(ids))
        return set(ids), set()

    metadata.delay_free_req_ids.add("normal")
    worker = _worker_connector(
        monkeypatch,
        metadata,
        finish_requests=lambda ids: set(),
        prepare_forward=lambda *args: None,
    )
    worker.worker_adapter.get_finished.side_effect = from_adapter
    worker.start_load_kv(object())
    assert worker.get_finished({"td", "normal"}) == ({"normal"}, set())
    assert forwarded == [{"normal"}]


def test_worker_finish_filters_completed_token_drop_and_normal_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    metadata = LMCacheMPConnectorMetadata()
    metadata.token_drop_finished_ids.add("early")
    forwarded = []
    finished_algorithms: list[str] = []

    def finish_algorithms(ids: set[str]) -> set[str]:
        finished_algorithms.extend(ids)
        return {"after-forward"} & ids

    def adapter_finished(ids: set[str]) -> tuple[set[str], set[str]]:
        forwarded.append(set(ids))
        return set(ids), set()

    metadata.delay_free_req_ids.add("normal")
    worker = _worker_connector(
        monkeypatch,
        metadata,
        finish_requests=finish_algorithms,
        prepare_forward=lambda *args: None,
    )
    worker.worker_adapter.get_finished.side_effect = adapter_finished
    worker.start_load_kv(object())
    assert worker.get_finished({"early", "after-forward", "normal"}) == (
        {"normal"},
        set(),
    )
    assert forwarded == [{"normal"}]
    assert set(finished_algorithms) == {"early", "after-forward", "normal"}


def test_preemption_reset_does_not_claim_request_finished() -> None:
    scheduler, output = _scheduler()
    scheduler.resident_state.set("td", 33)
    output.preempted_req_ids = {"td"}
    output.num_scheduled_tokens.pop("td")
    metadata = LMCacheMPConnectorMetadata()

    scheduler.token_drop_scheduler.prepare_step(output, metadata)

    assert metadata.token_drop_reset_ids == {"td"}
    assert metadata.token_drop_finished_ids == set()


@pytest.mark.parametrize(
    "backend", [AttentionBackendEnum.FLASHINFER, AttentionBackendEnum.TRITON_ATTN]
)
def test_explicit_unsupported_attention_backend_rejected_before_hooks(
    backend: AttentionBackendEnum, monkeypatch: pytest.MonkeyPatch
) -> None:
    admission, request = _admission_connector()
    admission.config.attention_config = SimpleNamespace(backend=backend)

    def forbidden() -> None:
        raise AssertionError("token-dropping hooks installed before backend validation")

    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_prefix_caching_publication_guard",
        forbidden,
    )
    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_allocator_adapter",
        forbidden,
    )
    with pytest.raises(ValueError, match="requires FlashAttention backend"):
        admit_token_drop_request(
            request,
            admission.config,
            admission.kv_cache_config,
            admission.group_tokens_per_block,
        )
    assert request.skip_reading_prefix_cache is False


def test_explicit_flash_attention_backend_accepted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    admission, request = _admission_connector()
    admission.config.attention_config = SimpleNamespace(
        backend=AttentionBackendEnum.FLASH_ATTN
    )
    called = []
    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_prefix_caching_publication_guard",
        lambda: called.append("apc"),
    )
    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_allocator_adapter",
        lambda: called.append("allocator"),
    )
    admit_token_drop_request(
        request,
        admission.config,
        admission.kv_cache_config,
        admission.group_tokens_per_block,
    )
    assert called == ["apc", "allocator"]
    assert request.skip_reading_prefix_cache


@pytest.mark.parametrize("kind", ["v2_runner", "microbatching"])
def test_token_drop_admission_rejects_unsupported_runner_before_hooks(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    admission, request = _admission_connector()
    if kind == "v2_runner":
        admission.config.use_v2_model_runner = True
    else:
        admission.config.parallel_config.use_ubatching = True

    def forbidden() -> None:
        raise AssertionError("token-dropping hooks installed before runner validation")

    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_prefix_caching_publication_guard",
        forbidden,
    )
    with pytest.raises(ValueError, match="classic|microbatch"):
        admit_token_drop_request(
            request,
            admission.config,
            admission.kv_cache_config,
            admission.group_tokens_per_block,
        )
    assert request.skip_reading_prefix_cache is False


@pytest.mark.parametrize(
    "kind",
    [
        "sliding_window",
        "sliding_alloc",
        "chunked_local",
        "non_causal",
        "sink",
        "quantized",
        "asymmetric_kv",
        "mixed",
        "missing_config",
        "missing_groups",
    ],
)
def test_token_drop_admission_rejects_unsupported_kv_specs_before_hooks(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    admission, request = _admission_connector()
    base = dict(block_size=16, num_kv_heads=2, head_size=64, dtype=torch.bfloat16)
    if kind == "sliding_window":
        spec = SlidingWindowSpec(**base, sliding_window=64)
    elif kind == "sliding_alloc":
        spec = FullAttentionSpec(**base, sliding_window=64)
    elif kind == "chunked_local":
        spec = FullAttentionSpec(**base, attention_chunk_size=64)
    elif kind == "non_causal":
        spec = FullAttentionSpec(**base, non_causal=True)
    elif kind == "sink":
        spec = SinkFullAttentionSpec(**base, sink_len=4)
    elif kind == "quantized":
        spec = FullAttentionSpec(**base, kv_quant_mode=KVQuantMode.FP8_PER_TENSOR)
    elif kind == "asymmetric_kv":
        spec = FullAttentionSpec(**base, head_size_v=32)
    else:
        spec = FullAttentionSpec(**base)
    if kind == "missing_config":
        admission.kv_cache_config = None
    elif kind == "missing_groups":
        admission.kv_cache_config.kv_cache_groups = []
    elif kind == "mixed":
        admission.kv_cache_config.kv_cache_groups[
            0
        ].kv_cache_spec = UniformTypeKVCacheSpecs(
            block_size=16,
            kv_cache_specs={
                "layer.0": spec,
                "layer.1": SlidingWindowSpec(**base, sliding_window=64),
            },
        )
    else:
        admission.kv_cache_config.kv_cache_groups[
            0
        ].kv_cache_spec = UniformTypeKVCacheSpecs.from_specs({"layer.0": spec})

    def forbidden() -> None:
        raise AssertionError(
            "token-dropping hooks installed before topology validation"
        )

    monkeypatch.setattr(
        "lmcache.integration.vllm.lmcache_mp_connector.install_token_drop_prefix_caching_publication_guard",
        forbidden,
    )
    with pytest.raises(ValueError, match="KV cache group|full-attention"):
        admit_token_drop_request(
            request,
            admission.config,
            admission.kv_cache_config,
            admission.group_tokens_per_block,
        )
    assert request.skip_reading_prefix_cache is False
