# SPDX-License-Identifier: Apache-2.0
"""Native scheduler ownership across token-dropping reclaim, reuse and teardown."""

# Future
from __future__ import annotations

# Standard
from types import SimpleNamespace

# Third Party
import pytest
import torch

pytest.importorskip("vllm")


# Third Party
from vllm import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.request import Request
import vllm

# First Party
from lmcache.integration.vllm.experimental.token_drop_scheduler import (
    get_resident_kv_state,
)
from lmcache.integration.vllm.lmcache_mp_metadata import (
    LMCacheMPWorkerMetadata,
)
from tests.v1.test_token_drop_store_bypass import make_connector


def test_native_token_drop_reclaim_preserves_reallocated_block_ownership(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if vllm.__version__.split("+", 1)[0] != "0.25.1":
        pytest.skip("Native ownership contract requires vLLM 0.25.1")

    manager = KVCacheManager(
        kv_cache_config=KVCacheConfig(
            num_blocks=4,
            kv_cache_tensors=[],
            kv_cache_groups=[
                KVCacheGroupSpec(
                    layer_names=["layer0"],
                    kv_cache_spec=FullAttentionSpec(
                        block_size=16,
                        num_kv_heads=1,
                        head_size=8,
                        dtype=torch.float16,
                    ),
                )
            ],
        ),
        max_model_len=64,
        scheduler_block_size=16,
        hash_block_size=16,
        enable_caching=False,
    )
    pool = manager.block_pool
    baseline = pool.get_num_free_blocks()
    assert baseline == 3  # One native null block is reserved.
    a = Request(
        request_id="native-ownership-td",
        prompt_token_ids=list(range(48)),
        sampling_params=SamplingParams(
            max_tokens=1,
            extra_args={
                "kv_transfer_params": {
                    "lmcache.token_drop": {"algorithm": "rkv", "config": {}}
                }
            },
        ),
        pooling_params=None,
    )
    b = Request(
        request_id="native-ownership-normal",
        prompt_token_ids=list(range(32)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
    )
    connector, _ = make_connector(monkeypatch, lazy=False)
    connector.bind_gpu_block_pool(pool)
    connector.on_new_request(a)
    assert connector.get_num_new_matched_tokens(a, 0) == (0, False)
    tracker = connector.request_trackers[a.request_id]
    tracker.num_scheduled_tokens = 48
    resident_state = get_resident_kv_state(pool)
    assert resident_state is not None
    resident_state.clear(a.request_id)
    try:
        assert manager.allocate_slots(a, 48) is not None
        assert pool.get_num_free_blocks() == 0
        native_list = manager.get_blocks(a.request_id).blocks[0]
        connector.update_state_after_alloc(a, manager.get_blocks(a.request_id), 0)
        retained, *tail = native_list
        assert len(tail) == 2

        connector.update_connector_output(
            SimpleNamespace(
                finished_sending=set(),
                kv_connector_worker_meta=LMCacheMPWorkerMetadata(
                    completed_store_requests={},
                    resident_kv_updates={a.request_id: 16},
                ),
            )
        )
        assert manager.get_blocks(a.request_id).blocks[0] is native_list
        assert native_list == [retained]
        assert tracker.allocated_block_ids[0] == [retained.block_id]
        assert resident_state.get(a.request_id) == 16
        assert all(block.ref_cnt == 0 for block in tail)
        assert pool.get_num_free_blocks() == 2

        assert manager.allocate_slots(b, 32) is not None
        b_blocks = manager.get_blocks(b.request_id).blocks[0]
        assert {block.block_id for block in b_blocks} == {
            block.block_id for block in tail
        }
        assert all(block.ref_cnt == 1 for block in b_blocks)
        assert pool.get_num_free_blocks() == 0

        manager.free(a)
        assert not manager.get_blocks(a.request_id).blocks[0]
        assert all(block.ref_cnt == 1 for block in b_blocks)
        assert pool.get_num_free_blocks() == 1
        manager.free(b)
        assert not manager.get_blocks(b.request_id).blocks[0]
        assert all(block.ref_cnt == 0 for block in b_blocks)
        assert pool.get_num_free_blocks() == baseline
    finally:
        resident_state.clear(a.request_id)
