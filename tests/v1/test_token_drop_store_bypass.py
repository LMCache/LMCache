# SPDX-License-Identifier: Apache-2.0
"""Keep token-drop requests out of the LMCache STORE and lazy-offload paths."""

# Future
from __future__ import annotations

# Standard
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

# Third Party
import pytest

pytest.importorskip("vllm")

# Third Party
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.request import RequestStatus

# First Party
from lmcache.integration.vllm import lmcache_mp_connector as connector_module
from lmcache.integration.vllm.experimental.token_drop import TokenDropSpec
from lmcache.integration.vllm.lazy_offload_manager import (
    LazyOffloadActions,
    LazyOffloadManager,
)
from lmcache.integration.vllm.lazy_offload_policy import (
    POLICY_CONFIG_KEY,
    LazyOffloadMode,
)
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from lmcache.integration.vllm.lmcache_mp_metadata import (
    LMCacheMPRequestMetadata,
    LMCacheMPRequestState,
    LMCacheMPRequestTracker,
)
from lmcache.integration.vllm.vllm_multi_process_adapter import LoadStoreOp
from lmcache.v1.common.token_codec import pack_token_ids
from tests.v1.lazy_offload.block_pool_fake import FakeBlockPool


def make_request() -> SimpleNamespace:
    return SimpleNamespace(
        request_id="req",
        status=RequestStatus.WAITING,
        cache_salt=None,
        lora_request=None,
        all_token_ids=[1, 2, 3],
        num_prompt_tokens=3,
        mm_features=[],
        resumable=False,
        sampling_params=SimpleNamespace(
            max_tokens=16,
            extra_args={
                "kv_transfer_params": {
                    "lmcache.token_drop": {"algorithm": "rkv", "config": {}}
                }
            },
        ),
    )


def make_connector(
    monkeypatch: pytest.MonkeyPatch,
    manager: LazyOffloadManager | MagicMock | None = None,
    *,
    role: KVConnectorRole = KVConnectorRole.SCHEDULER,
    token_drop_enabled: bool = True,
    lazy: bool = True,
    eager: bool = True,
) -> tuple[LMCacheMPConnector, LazyOffloadManager | MagicMock]:
    """Construct the real connector while replacing only external dependencies."""
    extra = {
        "lmcache.mp.lazy_offload": lazy,
        "lmcache.experimental.token_dropping": token_drop_enabled,
        "lmcache.mp.eager_prefetch": eager,
        "lmcache.mp.transfer_intermediate_tensors": role == KVConnectorRole.SCHEDULER,
    }
    config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config=extra,
            is_kv_producer=True,
            get_from_extra_config=lambda key, default=None: extra.get(key, default),
        ),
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
    adapter = MagicMock(lmcache_tokens_per_chunk=16)
    monkeypatch.setattr(
        connector_module, "LMCacheMPSchedulerAdapter", lambda **kwargs: adapter
    )
    monkeypatch.setattr(
        connector_module.LMCacheMPConnector,
        "create_lmcache_mp_worker_adapter",
        lambda self, **kwargs: adapter,
    )
    # Admission and native hook installation have separate dedicated tests.
    monkeypatch.setattr(
        connector_module, "admit_token_drop_request", lambda *args: None
    )
    if manager is None:
        manager = MagicMock()
        manager.on_request_arrived.return_value = LazyOffloadActions()
        manager.on_request_finished.return_value = LazyOffloadActions()
        manager.on_scheduler_step.return_value = LazyOffloadActions()
    monkeypatch.setattr(
        connector_module, "LazyOffloadManager", lambda *args, **kwargs: manager
    )
    connector = LMCacheMPConnector(config, role)
    return connector, manager


def schedule(phase: str) -> SimpleNamespace:
    return SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req", num_computed_tokens=0)]
        if phase == "new"
        else [],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["req"] if phase == "cached" else [],
            new_block_ids=[None] if phase == "cached" else [],
            resumed_req_ids=set(),
            num_computed_tokens=[0] if phase == "cached" else [],
        ),
        preempted_req_ids=set(),
        num_scheduled_tokens={"req": 2},
        total_num_scheduled_tokens=2,
    )


@pytest.mark.parametrize("phase", ["new", "cached"])
def test_token_drop_does_not_generate_store_metadata(
    phase: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    connector, manager = make_connector(monkeypatch)
    request = make_request()
    connector.on_new_request(request)
    blocks = [SimpleNamespace(block_id=3, ref_cnt=1, block_hash=None)]
    connector.update_state_after_alloc(
        request, SimpleNamespace(blocks=[blocks], get_block_ids=lambda: ([3],)), 0
    )
    store_builder = MagicMock()
    monkeypatch.setattr(LMCacheMPRequestMetadata, "GetStoreMetadata", store_builder)
    metadata = connector.build_connector_meta(schedule(phase))
    assert connector.request_trackers["req"].num_scheduled_tokens == 2
    assert [state.request_id for state in metadata.token_drop_requests] == ["req"]
    assert metadata.requests == []
    assert metadata.q_requests == []
    store_builder.assert_not_called()
    cast(MagicMock, manager.add_store_candidate).assert_not_called()


def test_token_drop_registers_for_lazy_offload_lifecycle_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector, manager = make_connector(monkeypatch)
    connector.on_new_request(make_request())
    tracker = connector.request_trackers["req"]
    assert isinstance(tracker, LMCacheMPRequestTracker)
    assert tracker.token_drop_spec == TokenDropSpec("rkv", {})
    cast(MagicMock, manager.on_request_arrived).assert_called_once_with("req")
    cast(
        MagicMock, connector.scheduler_adapter.maybe_submit_lookup_request
    ).assert_not_called()


def test_token_drop_finish_runs_lazy_registry_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector, manager = make_connector(monkeypatch)
    request = make_request()
    connector.on_new_request(request)
    assert connector.request_finished(request, []) == (False, None)
    assert "req" not in connector.request_trackers
    cast(MagicMock, manager.on_request_finished).assert_called_once_with("req")
    cast(MagicMock, connector.scheduler_adapter.end_session).assert_not_called()


def test_normal_request_still_enters_lazy_offload_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector, manager = make_connector(monkeypatch)
    request = make_request()
    request.sampling_params.extra_args = None
    connector.on_new_request(request)
    assert connector.request_trackers["req"].token_drop_spec is None
    cast(MagicMock, manager.on_request_arrived).assert_called_once_with("req")
    cast(
        MagicMock, connector.scheduler_adapter.maybe_submit_lookup_request
    ).assert_called_once()


def test_token_drop_preemption_resets_lazy_offload_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connector, manager = make_connector(monkeypatch)
    request = make_request()
    connector.on_new_request(request)
    connector.request_trackers["req"].state = LMCacheMPRequestState.READY
    request.status = RequestStatus.PREEMPTED
    connector.on_new_request(request)
    cast(MagicMock, manager.on_request_reset).assert_called_once_with("req")
    assert cast(MagicMock, manager.on_request_arrived).call_count == 2


def make_bound_manager() -> tuple[LazyOffloadManager, FakeBlockPool]:
    completion = MagicMock()
    completion.update_pending_store_count.return_value = True
    manager = LazyOffloadManager(
        {POLICY_CONFIG_KEY: LazyOffloadMode.EVICTION_AWARE.value},
        [16],
        completion,
    )
    pool = FakeBlockPool(16)
    pool.set_hash(7, b"old-request")
    manager.bind_block_pool(pool)
    return manager, pool


def add_store(manager: LazyOffloadManager) -> None:
    manager.add_store_candidate(
        LMCacheMPRequestMetadata(
            request_id="req",
            direction="STORE",
            cache_salt="",
            op=LoadStoreOp(
                token_bytes=pack_token_ids(range(16)), block_ids=[[7]], start=0, end=16
            ),
        )
    )


def drain(manager: LazyOffloadManager) -> LazyOffloadActions:
    return manager.on_scheduler_step(
        SimpleNamespace(
            total_num_scheduled_tokens=32,
            scheduled_new_reqs=[],
            scheduled_cached_reqs=SimpleNamespace(new_block_ids=[]),
        )
    )


def test_normal_pending_store_is_discarded_when_token_drop_reuses_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, pool = make_bound_manager()
    connector, _ = make_connector(monkeypatch, manager)
    normal = make_request()
    normal.sampling_params.extra_args = None
    connector.on_new_request(normal)
    add_store(manager)
    assert connector.request_finished(normal, []) == (False, None)
    cast(MagicMock, connector.scheduler_adapter.end_session).assert_not_called()

    token_drop = make_request()
    connector.on_new_request(token_drop)
    cast(MagicMock, connector.scheduler_adapter.end_session).assert_called_once_with(
        "req"
    )
    pool.make_free([7])
    assert drain(manager).stores_to_submit == []
    assert pool.touched == []
    assert connector.request_finished(token_drop, []) == (False, None)
    assert cast(MagicMock, connector.scheduler_adapter.end_session).call_count == 2


def test_inflight_normal_store_is_orphaned_when_token_drop_reuses_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager, pool = make_bound_manager()
    connector, _ = make_connector(monkeypatch, manager)
    normal = make_request()
    normal.sampling_params.extra_args = None
    connector.on_new_request(normal)
    add_store(manager)
    pool.make_free([7])
    assert len(drain(manager).stores_to_submit) == 1
    assert manager.has_inflight_store_work()
    assert connector.request_finished(normal, []) == (False, None)
    cast(MagicMock, connector.scheduler_adapter.end_session).assert_not_called()

    token_drop = make_request()
    connector.on_new_request(token_drop)
    cast(MagicMock, connector.scheduler_adapter.end_session).assert_not_called()
    assert manager.on_store_results(set(), {"req": 1}).sessions_to_end == []
    assert pool.freed == [[7]]
    assert not manager.has_inflight_store_work()
    assert connector.request_finished(token_drop, []) == (False, None)
    cast(MagicMock, connector.scheduler_adapter.end_session).assert_called_once_with(
        "req"
    )
