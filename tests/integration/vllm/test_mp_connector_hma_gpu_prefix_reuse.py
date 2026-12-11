# SPDX-License-Identifier: Apache-2.0
"""Verify HMA sliding-window prompts loaded via LMCache reuse GPU prefix cache."""

# Standard
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

# Third Party
import pytest
import torch

pytest.importorskip("vllm", reason="MP connector imports vLLM at module top")

# Third Party
from vllm.config import KVTransferConfig  # noqa: E402
from vllm.distributed.kv_transfer.kv_connector.v1.base import (  # noqa: E402
    KVConnectorRole,
)
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import get_hash_fn_by_name  # noqa: E402
from vllm.v1 import kv_cache_interface  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.core.kv_cache_utils import (  # noqa: E402
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import KVCacheConfig  # noqa: E402
from vllm.v1.request import Request  # noqa: E402

# First Party
from lmcache.integration.vllm import lmcache_mp_connector as connector_mod  # noqa: E402
from lmcache.integration.vllm.lmcache_mp_connector import (  # noqa: E402
    LMCacheMPConnector,
)
from lmcache.v1.common.token_codec import num_packed_tokens  # noqa: E402


def _make_hma_kv_cache_config(
    block_size: int, sliding_window: int, num_blocks: int = 2048
) -> KVCacheConfig:
    """Build a hybrid FullAttention + SlidingWindow KVCacheConfig."""
    if hasattr(kv_cache_interface, "KVCacheGroup"):
        # Third Party
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            SlidingWindowManager,
        )

        spec = kv_cache_interface.AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
        )
        groups: list[Any] = [
            kv_cache_interface.KVCacheGroup(
                kv_cache_specs={"fa.0": spec},
                manager_config=kv_cache_interface.ManagerConfig(
                    FullAttentionManager, FullAttentionManager.Params()
                ),
                block_size=block_size,
            ),
            kv_cache_interface.KVCacheGroup(
                kv_cache_specs={"sw.0": spec},
                manager_config=kv_cache_interface.ManagerConfig(
                    SlidingWindowManager,
                    SlidingWindowManager.Params(sliding_window=sliding_window),
                ),
                block_size=block_size,
            ),
        ]
    else:
        fa_spec = kv_cache_interface.FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
        )
        sw_spec = kv_cache_interface.SlidingWindowSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
            sliding_window=sliding_window,
        )
        groups = [
            kv_cache_interface.KVCacheGroupSpec(
                layer_names=["fa.0"], kv_cache_spec=fa_spec
            ),
            kv_cache_interface.KVCacheGroupSpec(
                layer_names=["sw.0"], kv_cache_spec=sw_spec
            ),
        ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


def _make_full_attn_kv_cache_config(
    block_size: int, num_blocks: int = 2048
) -> KVCacheConfig:
    if hasattr(kv_cache_interface, "KVCacheGroup"):
        # Third Party
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        fa_spec = kv_cache_interface.AttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
        )
        groups: list[Any] = [
            kv_cache_interface.KVCacheGroup(
                kv_cache_specs={"fa.0": fa_spec},
                manager_config=kv_cache_interface.ManagerConfig(
                    FullAttentionManager, FullAttentionManager.Params()
                ),
                block_size=block_size,
            ),
        ]
    else:
        fa_spec = kv_cache_interface.FullAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=64,
            dtype=torch.bfloat16,
        )
        groups = [
            kv_cache_interface.KVCacheGroupSpec(
                layer_names=["fa.0"], kv_cache_spec=fa_spec
            ),
        ]
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=groups,
    )


def _make_vllm_config(
    block_size: int,
    *,
    save_unfull_chunk: bool = False,
    eager_prefetch: bool = False,
) -> SimpleNamespace:
    extra: dict[str, object] = {}
    if save_unfull_chunk:
        extra["lmcache.mp.save_unfull_chunk"] = True
    if eager_prefetch:
        extra["lmcache.mp.eager_prefetch"] = True
    return SimpleNamespace(
        model_config=SimpleNamespace(model="test-hma-model", use_mla=False),
        parallel_config=SimpleNamespace(
            world_size=1,
            rank=0,
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        cache_config=SimpleNamespace(
            block_size=block_size,
            enable_prefix_caching=True,
            cache_dtype="auto",
        ),
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False,
            max_num_batched_tokens=8192,
            policy="fcfs",
        ),
        speculative_config=None,
        kv_events_config=None,
        kv_transfer_config=KVTransferConfig(
            kv_connector="LMCacheMPConnector",
            kv_role="kv_both",
            kv_connector_extra_config=extra,
        ),
    )


class _FakeBackingSchedulerAdapter:
    """Simulates LMCacheMPSchedulerAdapter lookup alignment against a warm cache.

    Mirrors ``LMCacheMPSchedulerAdapter.maybe_submit_lookup_request`` exactly:
    ``lookup_tokens = max(0, num_tokens - int(reserve_last_token))``,
    ``aligned_end = lookup_tokens // chunk_size * chunk_size``, and
    ``end = lookup_tokens if include_unfull_chunk else aligned_end``.
    """

    def __init__(
        self,
        chunk_size: int,
        stored_full_tokens: int,
        stored_unfull_boundaries: set[int] | None = None,
    ) -> None:
        self.lmcache_tokens_per_chunk = chunk_size
        self._stored_full_tokens = stored_full_tokens
        self._stored_unfull_boundaries = set(stored_unfull_boundaries or ())
        self._results: dict[str, int] = {}
        self.submitted_calls: list[dict[str, object]] = []
        self.free_calls: list[dict[str, object]] = []

    def maybe_submit_lookup_request(
        self,
        request_id: str,
        packed_token_ids: bytes,
        cache_salt: str = "",
        request_configs: dict[str, object] | None = None,
        reserve_last_token: bool = False,
        include_unfull_chunk: bool = False,
        start: int = 0,
    ) -> bool:
        if request_id in self._results:
            return False
        self.submitted_calls.append(
            {
                "request_id": request_id,
                "reserve_last_token": reserve_last_token,
                "include_unfull_chunk": include_unfull_chunk,
                "start": start,
            }
        )
        total = num_packed_tokens(packed_token_ids)
        lookup_tokens = max(0, total - int(reserve_last_token))
        aligned_end = (
            lookup_tokens // self.lmcache_tokens_per_chunk
        ) * self.lmcache_tokens_per_chunk
        end = lookup_tokens if include_unfull_chunk else aligned_end

        full_hit = min(aligned_end, self._stored_full_tokens)
        hit = full_hit
        if include_unfull_chunk and end > full_hit:
            # Mirror LookupModule._lock_unfull_chunk: probe key.end, then
            # grid points below it inside the next chunk, longest first.
            grid = int((request_configs or {}).get("lmcache.hint.unfull_chunk_grid", 0))
            last_boundary = min(end, full_hit + self.lmcache_tokens_per_chunk - 1)
            candidates: list[int] = [end] if full_hit < end == last_boundary else []
            if grid:
                candidates.extend(
                    b
                    for b in range(last_boundary // grid * grid, full_hit, -grid)
                    if b != end
                )
            for boundary in candidates:
                if boundary in self._stored_unfull_boundaries:
                    hit = boundary
                    break
        self._results[request_id] = hit
        return True

    def check_lookup_result(self, request_id: str) -> int | None:
        return self._results.get(request_id, 0)

    def cleanup_lookup_result(self, request_id: str) -> None:
        self._results.pop(request_id, None)

    def free_lookup_locks(self, **kwargs: object) -> None:
        self.free_calls.append(kwargs)

    def end_session(self, request_id: str) -> None:
        pass

    def report_block_allocations(self, records: object) -> None:
        pass

    def close(self) -> None:
        pass


def _build_connector(
    kv_cache_config: KVCacheConfig,
    adapter: _FakeBackingSchedulerAdapter,
    *,
    block_size: int,
    save_unfull_chunk: bool = False,
    eager_prefetch: bool = False,
) -> LMCacheMPConnector:
    vllm_config = _make_vllm_config(
        block_size,
        save_unfull_chunk=save_unfull_chunk,
        eager_prefetch=eager_prefetch,
    )
    with patch.object(connector_mod, "LMCacheMPSchedulerAdapter", return_value=adapter):
        connector = LMCacheMPConnector(
            vllm_config,  # type: ignore[arg-type]
            KVConnectorRole.SCHEDULER,
            kv_cache_config,
        )
    return connector


def _make_request(request_id: str, token_ids: list[int], block_size: int) -> Request:
    hash_fn = get_hash_fn_by_name("sha256")
    init_none_hash(hash_fn)
    hasher = get_request_block_hasher(block_size, hash_fn)
    return Request(
        request_id=request_id,
        prompt_token_ids=token_ids,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=hasher,
    )


def test_sliding_window_connector_reserves_last_token_for_lookup() -> None:
    """Sliding-window groups must reserve the last token before lookup alignment;
    full-attention-only models must keep reserving disabled."""
    hma_cfg = _make_hma_kv_cache_config(block_size=64, sliding_window=512)
    hma_adapter = _FakeBackingSchedulerAdapter(chunk_size=256, stored_full_tokens=2048)
    hma_connector = _build_connector(hma_cfg, hma_adapter, block_size=64)

    fa_cfg = _make_full_attn_kv_cache_config(block_size=64)
    fa_adapter = _FakeBackingSchedulerAdapter(chunk_size=256, stored_full_tokens=2048)
    fa_connector = _build_connector(fa_cfg, fa_adapter, block_size=64)

    req_hma = _make_request("req-hma", list(range(2048)), block_size=64)
    req_fa = _make_request("req-fa", list(range(2048)), block_size=64)

    hma_connector.get_num_new_matched_tokens(req_hma, 0)
    fa_connector.get_num_new_matched_tokens(req_fa, 0)

    assert hma_adapter.submitted_calls[0]["reserve_last_token"] is True
    assert fa_adapter.submitted_calls[0]["reserve_last_token"] is False


@pytest.mark.parametrize(
    "prompt_len,block_size,chunk_size,sliding_window",
    [
        # Exact #7341 geometry (B=64, C=256, P % C == 0, W % B == 0).
        (2048, 64, 256, 512),
        # Gemma-3 HMA geometry (B=16, C=256, W=512).
        (2048, 16, 256, 512),
        # Non-block-aligned sliding window (W % B == 2).
        (2048, 16, 256, 514),
        # Non-chunk-aligned prompt (P % C == 1).
        (2049, 64, 256, 512),
    ],
)
def test_hma_repeat_reuses_gpu_prefix_cache_after_lmcache_load(
    prompt_len: int,
    block_size: int,
    chunk_size: int,
    sliding_window: int,
) -> None:
    """Regression test for LMCache#7341: after loading a prompt through
    LMCache on an HMA sliding-window model, an identical repeat must hit
    vLLM's GPU prefix cache rather than reloading from LMCache."""
    kv_cfg = _make_hma_kv_cache_config(block_size, sliding_window)
    mgr = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=prompt_len + 128,
        enable_caching=True,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )
    stored_full_tokens = prompt_len // chunk_size * chunk_size
    adapter = _FakeBackingSchedulerAdapter(
        chunk_size=chunk_size, stored_full_tokens=stored_full_tokens
    )
    connector = _build_connector(kv_cfg, adapter, block_size=block_size)
    connector.bind_gpu_block_pool(mgr.block_pool)

    tokens = list(range(prompt_len))

    # --- Request 1: cold GPU, warm LMCache -> async load from LMCache ---
    r1 = _make_request("req-1", tokens, block_size)
    local_blocks_1, local_hit_1, _ = mgr.get_computed_blocks(r1)
    assert local_hit_1 == 0
    need_1, async_1 = connector.get_num_new_matched_tokens(r1, local_hit_1)
    assert need_1 is not None and need_1 > 0 and async_1 is True

    blks_1 = mgr.allocate_slots(
        r1,
        num_new_tokens=0,
        num_new_computed_tokens=local_hit_1,
        new_computed_blocks=local_blocks_1,
        num_external_computed_tokens=need_1,
        delay_cache_blocks=True,
    )
    assert blks_1 is not None
    connector.update_state_after_alloc(r1, mgr.get_blocks(r1.request_id), need_1)
    r1.num_computed_tokens = local_hit_1 + need_1

    # Async load finishes: vLLM caches loaded blocks and computes remainder.
    mgr.cache_blocks(r1, r1.num_computed_tokens)
    if r1.num_computed_tokens == r1.num_tokens:
        r1.num_computed_tokens = r1.num_tokens - 1
    rem_1 = r1.num_tokens - r1.num_computed_tokens
    blks_1_tail = mgr.allocate_slots(r1, num_new_tokens=rem_1)
    assert blks_1_tail is not None
    r1.num_computed_tokens += rem_1
    connector.request_finished_all_groups(r1, mgr.get_block_ids(r1.request_id))
    mgr.free(r1)

    # --- Request 2: identical repeat -> MUST reuse vLLM GPU prefix cache ---
    r2 = _make_request("req-2", tokens, block_size)
    _, local_hit_2, _ = mgr.get_computed_blocks(r2)
    expected_gpu_hit = ((prompt_len - 1) // block_size) * block_size
    assert local_hit_2 == expected_gpu_hit

    need_2, async_2 = connector.get_num_new_matched_tokens(r2, local_hit_2)
    assert (need_2, async_2) == (0, False)


def test_hma_repeat_after_normal_recompute_does_not_reload_from_lmcache() -> None:
    """After a normal recompute caches blocks in GPU memory, an identical
    chunk-aligned repeat must not trigger a spurious LMCache load."""
    prompt_len, block_size, chunk_size, sliding_window = 2048, 64, 256, 512
    kv_cfg = _make_hma_kv_cache_config(block_size, sliding_window)
    mgr = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=prompt_len + 128,
        enable_caching=True,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )
    adapter = _FakeBackingSchedulerAdapter(
        chunk_size=chunk_size, stored_full_tokens=prompt_len
    )
    connector = _build_connector(kv_cfg, adapter, block_size=block_size)
    connector.bind_gpu_block_pool(mgr.block_pool)

    tokens = list(range(prompt_len))

    # Normal recompute of Request 1.
    r1 = _make_request("req-1", tokens, block_size)
    assert mgr.allocate_slots(r1, num_new_tokens=prompt_len) is not None
    r1.num_computed_tokens = prompt_len
    mgr.free(r1)

    # Identical repeat hits GPU prefix cache (2048 - 64 = 1984 tokens).
    r2 = _make_request("req-2", tokens, block_size)
    _, local_hit_2, _ = mgr.get_computed_blocks(r2)
    assert local_hit_2 == prompt_len - block_size

    # LMCache must report 0 extra tokens to load.
    need_2, async_2 = connector.get_num_new_matched_tokens(r2, local_hit_2)
    assert (need_2, async_2) == (0, False)


def test_hma_unfull_chunk_repeat_reuses_gpu_prefix_cache() -> None:
    """With save_unfull_chunk enabled, a chunk-aligned prompt loads the
    block-aligned grid tail (P - B) and its identical repeat reuses GPU memory."""
    prompt_len, block_size, chunk_size, sliding_window = 2048, 64, 256, 512
    grid_tail = ((prompt_len - 1) // block_size) * block_size  # 1984
    kv_cfg = _make_hma_kv_cache_config(block_size, sliding_window)
    mgr = KVCacheManager(
        kv_cache_config=kv_cfg,
        max_model_len=prompt_len + 128,
        enable_caching=True,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
    )
    adapter = _FakeBackingSchedulerAdapter(
        chunk_size=chunk_size,
        stored_full_tokens=prompt_len,
        stored_unfull_boundaries={grid_tail},
    )
    connector = _build_connector(
        kv_cfg, adapter, block_size=block_size, save_unfull_chunk=True
    )
    connector.bind_gpu_block_pool(mgr.block_pool)

    tokens = list(range(prompt_len))

    r1 = _make_request("req-1", tokens, block_size)
    local_blocks_1, local_hit_1, _ = mgr.get_computed_blocks(r1)
    assert local_hit_1 == 0
    need_1, async_1 = connector.get_num_new_matched_tokens(r1, local_hit_1)
    assert (need_1, async_1) == (grid_tail, True)

    assert (
        mgr.allocate_slots(
            r1,
            num_new_tokens=0,
            num_new_computed_tokens=0,
            new_computed_blocks=local_blocks_1,
            num_external_computed_tokens=need_1,
            delay_cache_blocks=True,
        )
        is not None
    )
    connector.update_state_after_alloc(r1, mgr.get_blocks(r1.request_id), need_1)
    r1.num_computed_tokens = need_1
    mgr.cache_blocks(r1, r1.num_computed_tokens)
    rem_1 = r1.num_tokens - r1.num_computed_tokens
    assert mgr.allocate_slots(r1, num_new_tokens=rem_1) is not None
    r1.num_computed_tokens += rem_1
    connector.request_finished_all_groups(r1, mgr.get_block_ids(r1.request_id))
    mgr.free(r1)

    r2 = _make_request("req-2", tokens, block_size)
    _, local_hit_2, _ = mgr.get_computed_blocks(r2)
    assert local_hit_2 == grid_tail
    assert connector.get_num_new_matched_tokens(r2, local_hit_2) == (0, False)
