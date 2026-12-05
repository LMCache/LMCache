# SPDX-License-Identifier: Apache-2.0
# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import EngineType
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.kv_format.types import LayoutHints
from lmcache.v1.common.memory_management import MemoryObjMetadata
from lmcache.v1.memory_management import TensorMemoryObj
from lmcache.v1.multiprocess.object_group_transfer.dispatch import (
    transfer_kv_per_object_group,
)
from lmcache.v1.multiprocess.object_group_transfer.planning import (
    downsample_and_stage_block_ids,
)
from lmcache.v1.multiprocess.object_group_transfer.staged import (
    native_plan_available,
)
from lmcache.v1.platform.devices.cpu.cache_context import CPUCacheContext
from lmcache.v1.platform.devices.cpu.shm import migrate_to_shm_and_wrap
from lmcache.v1.platform.posix_shm import shm_unlink
import lmcache.lmcache_native as lmcache_native

F = lmcache_native.EngineKVFormat


@pytest.mark.parametrize(
    ("hints", "expected"),
    [
        (None, F.NL_X_TWO_NB_NH_BS_HS),
        ({}, F.NL_X_TWO_NB_NH_BS_HS),
        ({"kv_layout": "NHD"}, F.NL_X_TWO_NB_BS_NH_HS),
    ],
    ids=["none", "empty", "nhd"],
)
def test_vllm_layout_defaults_to_hnd_without_a_hint(hints, expected):
    tensors = [torch.zeros((2, 4, 16, 2, 8), dtype=torch.float16) for _ in range(2)]
    wrappers = [migrate_to_shm_and_wrap(t) for t in tensors]
    try:
        ctx = CPUCacheContext(
            wrappers,
            lmcache_tokens_per_chunk=16,
            layout_hints=hints,
            engine_type=EngineType.VLLM,
        )
        try:
            assert ctx.engine_kv_format_per_layer() == [expected, expected]
        finally:
            ctx.close()
    finally:
        for wrapper in wrappers:
            shm_unlink(wrapper.shm_name)


# ----------------------------------------------- vLLM CPU attention (#6748)
# vLLM's CPU attention registers [NB, NH, BS, 2 * HS] but stores each
# (block, head) region as K transposed then V; the connector declares it with
# head_packing="kt_v". In LMCache-driven mode the server copies the KV, so the
# hint must reach this context and its copies must convert.

KT_V_HINTS: LayoutHints = {"kv_layout": "HND", "head_packing": "kt_v"}
NL, NB, NH, BS, HS, CHUNK = 2, 4, 2, 16, 64, 32
# Shuffled, so a mix-up between request and physical block order shows.
BLOCK_IDS = [2, 0, 3, 1]


def _kv() -> tuple[torch.Tensor, torch.Tensor]:
    """Known K and V per physical block: ``[NL, NB, BS, NH, HS]`` each."""
    torch.manual_seed(0)
    return (
        torch.randn(NL, NB, BS, NH, HS).to(torch.bfloat16),
        torch.randn(NL, NB, BS, NH, HS).to(torch.bfloat16),
    )


def _kt_v_caches(k: torch.Tensor, v: torch.Tensor) -> list[torch.Tensor]:
    """Per-layer ``[NB, NH, BS, 2 * HS]`` as vLLM's CPU kernel writes them."""
    k_t = k.permute(0, 1, 3, 4, 2).reshape(NL, NB, NH, HS * BS)
    v_rows = v.permute(0, 1, 3, 2, 4).reshape(NL, NB, NH, BS * HS)
    regions = torch.cat([k_t, v_rows], dim=-1).view(NL, NB, NH, BS, 2 * HS)
    return [regions[layer].clone() for layer in range(NL)]


def _row_chunks(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """What LMCache stores: ``[K | V]`` per (token, head), ``BLOCK_IDS`` order,
    as ``[NL, tokens, NH * 2 * HS]``."""
    rows = torch.cat([k, v], dim=-1)[:, BLOCK_IDS]
    return rows.reshape(NL, len(BLOCK_IDS) * BS, NH * 2 * HS)


def _memory_objs(ctx: CPUCacheContext) -> list[TensorMemoryObj]:
    """One host object per chunk, sized like the context's staging buffer."""
    staging = ctx.get_temp_object_group_buffer(0, 0)
    objs = []
    for _ in range(len(BLOCK_IDS) * BS // CHUNK):
        raw = torch.zeros(staging.numel(), dtype=staging.dtype)
        meta = MemoryObjMetadata(
            shape=staging.shape,
            dtype=staging.dtype,
            address=0,
            phy_size=raw.numel() * raw.element_size(),
            ref_count=1,
        )
        objs.append(TensorMemoryObj(raw, meta, None))
    return objs


def _transfer(
    ctx: CPUCacheContext,
    objs: list[TensorMemoryObj],
    direction: "lmcache_native.TransferDirection",
) -> None:
    ctx.transfer_object_group(
        downsample_and_stage_block_ids(ctx, [BLOCK_IDS]),
        objs,
        object_group_id=0,
        batch_size=len(objs),
        skip_first_n_tokens=0,
        direction=direction,
        transfer_key="test",
    )


@pytest.mark.parametrize(
    ("hints", "expected"),
    [
        ({"kv_layout": "HND"}, F.NL_X_NB_NH_BS_CS),
        (KT_V_HINTS, F.NL_X_NB_NH_KT_V),
    ],
    ids=["no_packing", "kt_v"],
)
def test_vllm_cpu_head_packing_hint_selects_format(hints, expected):
    shape = (NB, NH, BS, 2 * HS)
    tensors = [torch.zeros(shape, dtype=torch.bfloat16) for _ in range(NL)]
    wrappers = [migrate_to_shm_and_wrap(t) for t in tensors]
    try:
        ctx = CPUCacheContext(
            wrappers,
            lmcache_tokens_per_chunk=CHUNK,
            layout_hints=hints,
            engine_type=EngineType.VLLM,
        )
        try:
            assert ctx.engine_kv_format_per_layer() == [expected] * NL
        finally:
            ctx.close()
    finally:
        for wrapper in wrappers:
            shm_unlink(wrapper.shm_name)


@pytest.mark.skipif(
    native_plan_available(),
    reason="transfer_kv_per_object_group sends host-memory runs to the native "
    "plan, which on a CUDA build cannot copy CPU tensors (for any format)",
)
def test_vllm_cpu_kt_v_store_and_load_through_cache_context():
    """LMCache-driven copies of vLLM CPU KV store [K | V] rows and load the
    K-transposed packing back, bit-exact."""
    k, v = _kv()
    tensors = _kt_v_caches(k, v)
    wrappers = [migrate_to_shm_and_wrap(t) for t in tensors]
    try:
        ctx = CPUCacheContext(
            wrappers,
            lmcache_tokens_per_chunk=CHUNK,
            layout_hints=KT_V_HINTS,
            engine_type=EngineType.VLLM,
            object_group_transfer=transfer_kv_per_object_group,
        )
        try:
            objs = _memory_objs(ctx)
            _transfer(ctx, objs, lmcache_native.TransferDirection.D2H)
            stored = torch.cat(
                [o.tensor.view(torch.bfloat16).view(NL, CHUNK, -1) for o in objs],
                dim=1,
            )
            assert torch.equal(stored, _row_chunks(k, v))

            for cache in ctx.kv_tensors:
                cache.zero_()
            _transfer(ctx, objs, lmcache_native.TransferDirection.H2D)
            for got, want in zip(ctx.kv_tensors, _kt_v_caches(k, v), strict=True):
                assert torch.equal(got, want)
        finally:
            ctx.close()
    finally:
        for wrapper in wrappers:
            shm_unlink(wrapper.shm_name)


@pytest.mark.parametrize(
    "other_group",
    [
        EngineGroupInfo(1, (1,), tokens_per_block=BS, recurrent_state=True),
        EngineGroupInfo(1, (1,), tokens_per_block=BS, extra_object_group_tag=1),
    ],
    ids=["recurrent_state", "aux_pool"],
)
def test_vllm_cpu_kt_v_applies_only_to_attention_groups(other_group):
    """head_packing describes vLLM's CPU attention caches. A hybrid model's
    state pages can be re-viewed with the same 4-D shape, but they are plain
    rows and must keep the unpacked format."""
    shape = (NB, NH, BS, 2 * HS)
    tensors = [torch.zeros(shape, dtype=torch.bfloat16) for _ in range(2)]
    wrappers = [migrate_to_shm_and_wrap(t) for t in tensors]
    try:
        ctx = CPUCacheContext(
            wrappers,
            lmcache_tokens_per_chunk=CHUNK,
            layout_hints=KT_V_HINTS,
            engine_group_infos=[
                EngineGroupInfo(0, (0,), tokens_per_block=BS),
                other_group,
            ],
            engine_type=EngineType.VLLM,
        )
        try:
            assert ctx.engine_kv_format_per_layer() == [
                F.NL_X_NB_NH_KT_V,
                F.NL_X_NB_NH_BS_CS,
            ]
        finally:
            ctx.close()
    finally:
        for wrapper in wrappers:
            shm_unlink(wrapper.shm_name)
