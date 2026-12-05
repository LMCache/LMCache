# SPDX-License-Identifier: Apache-2.0
"""Head mapping across TP sizes checked against contiguous KV head sharding."""

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.kv_layer_groups import KernelGroupInfo
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.multiprocess.tp_reshard import (
    is_valid_tp,
    plan_head_reshard,
    reshard_layout_desc,
    rows_split_by_head,
)
import lmcache.lmcache_native as lmcache_native

TP_SIZES = [1, 2, 4, 8, 16]
HEAD_COUNTS = [1, 2, 8]
HEAD_ELEMS = 4


def _full_kv(h: int) -> torch.Tensor:
    # [kv_size, layers, tokens, heads * head_elems] with unique values
    return torch.arange(2 * 3 * 5 * h * HEAD_ELEMS, dtype=torch.float32).reshape(
        2, 3, 5, h * HEAD_ELEMS
    )


def _shard(full: torch.Tensor, h: int, tp: int, rank: int) -> torch.Tensor:
    # vLLM shards KV heads contiguously: rank r holds the r-th block of h // tp.
    n = h // tp
    return full[..., rank * n * HEAD_ELEMS : (rank + 1) * n * HEAD_ELEMS].clone()


@pytest.mark.parametrize(
    "h, src_tp, dst_tp, dst_rank",
    [
        (2, 4, 1, 0),  # more ranks than heads
        (8, 3, 1, 0),  # TP does not divide the heads
        (8, 1, 3, 0),
        (8, 2, 2, 2),  # rank out of range
    ],
)
def test_invalid_tp_rejected(h: int, src_tp: int, dst_tp: int, dst_rank: int) -> None:
    """TP sizes vLLM cannot shard the heads over, and bad ranks, are rejected."""
    with pytest.raises(ValueError):
        plan_head_reshard(h, src_tp, dst_tp, dst_rank)


def test_is_valid_tp() -> None:
    """Valid iff the TP size divides a positive head count."""
    assert is_valid_tp(8, 2) and is_valid_tp(8, 8)
    assert not is_valid_tp(2, 4)
    assert not is_valid_tp(8, 3)
    assert not is_valid_tp(0, 1)


@pytest.mark.parametrize("h", HEAD_COUNTS)
@pytest.mark.parametrize("src_tp", TP_SIZES)
@pytest.mark.parametrize("dst_tp", TP_SIZES)
def test_plan_rebuilds_destination_shards(h: int, src_tp: int, dst_tp: int) -> None:
    """Applying each copy as a head slice rebuilds every destination rank."""
    if not (is_valid_tp(h, src_tp) and is_valid_tp(h, dst_tp)):
        pytest.skip("TP size does not divide the head count")
    full = _full_kv(h)
    src_by_rank = {r: _shard(full, h, src_tp, r) for r in range(src_tp)}
    for dst_rank in range(dst_tp):
        expected = _shard(full, h, dst_tp, dst_rank)
        out = torch.full_like(expected, -1.0)
        for c in plan_head_reshard(h, src_tp, dst_tp, dst_rank):
            s, d, n = (x * HEAD_ELEMS for x in (c.src_head, c.dst_head, c.num_heads))
            out[..., d : d + n] = src_by_rank[c.src_rank][..., s : s + n]
        assert torch.equal(out, expected)


def test_layout_desc_scales_last_dim() -> None:
    """Only the head dimension of a layout changes with the TP size."""
    desc = MemoryLayoutDesc(
        shapes=[torch.Size((2, 28, 256, 4 * 128))], dtypes=[torch.bfloat16]
    )
    at_tp1 = reshard_layout_desc(desc, num_kv_heads=8, from_tp=2, to_tp=1)
    assert at_tp1.shapes == [torch.Size((2, 28, 256, 8 * 128))]
    assert at_tp1.dtypes == [torch.bfloat16]
    back = reshard_layout_desc(at_tp1, num_kv_heads=8, from_tp=1, to_tp=2)
    assert back.shapes == desc.shapes


_FMT = lmcache_native.EngineKVFormat
# Formats whose rows hold no per-head split: MLA latents, with or without
# per-block scales.
_NO_HEAD_ROWS = {
    int(_FMT.NL_X_NB_BS_HS),
    int(_FMT.NL_X_NB_BSV_BSS),
    int(_FMT.NL_X_NP_X_NB_BS_ONE_HS),
}
_ALL_FORMATS = [
    getattr(_FMT, name) for name in dir(_FMT) if name.startswith(("NL_", "NB_"))
]


def _kernel_group(
    fmt: "lmcache_native.EngineKVFormat",
    nh: int = 4,
    bs: int = 16,
    tokens_per_block: int = 16,
    **kwargs: object,
) -> KernelGroupInfo:
    shape_desc = lmcache_native.PageBufferShapeDesc()
    shape_desc.kv_size = 2
    shape_desc.nl = 2
    shape_desc.nb = 8
    shape_desc.bs = bs
    shape_desc.nh = nh
    shape_desc.hs = 128
    shape_desc.element_size = 2
    return KernelGroupInfo(
        layer_indices=[0, 1],
        shape_desc=shape_desc,
        dtype=torch.bfloat16,
        engine_kv_format=fmt,
        tokens_per_block=tokens_per_block,
        **kwargs,  # type: ignore[arg-type]
    )


@pytest.mark.parametrize("fmt", _ALL_FORMATS, ids=lambda f: f.name)
def test_rows_split_by_head_per_format(fmt: "lmcache_native.EngineKVFormat") -> None:
    """Every attention format with per-head rows qualifies; MLA formats do not."""
    expected = int(fmt) not in _NO_HEAD_ROWS
    assert rows_split_by_head([_kernel_group(fmt)], 8, 2) is expected


@pytest.mark.parametrize(
    "group, num_kv_heads, tp",
    [
        (_kernel_group(_FMT.NL_X_TWO_NB_BS_NH_HS, nh=8), 8, 2),  # replicated heads
        (_kernel_group(_FMT.NL_X_TWO_NB_BS_NH_HS), 8, 3),  # TP does not divide
        (_kernel_group(_FMT.NL_X_TWO_NB_BS_NH_HS, tokens_per_block=64), 8, 2),
        (_kernel_group(_FMT.NL_X_TWO_NB_BS_NH_HS, recurrent_state=True), 8, 2),
        (_kernel_group(_FMT.NL_X_TWO_NB_BS_NH_HS, extra_object_group_tag=1), 8, 2),
        (_kernel_group(None), 8, 2),  # type: ignore[arg-type]
    ],
    ids=["head_count", "tp", "compressed", "recurrent", "extra_group", "no_format"],
)
def test_rows_not_split_by_head(
    group: KernelGroupInfo, num_kv_heads: int, tp: int
) -> None:
    """A group whose rows are not this rank's heads, one per slot, disqualifies."""
    assert not rows_split_by_head([group], num_kv_heads, tp)


def test_one_bad_group_disqualifies_the_registration() -> None:
    """All kernel groups must qualify, not just the first."""
    good = _kernel_group(_FMT.NL_X_TWO_NB_BS_NH_HS)
    bad = _kernel_group(_FMT.NL_X_NB_BS_HS)
    assert rows_split_by_head([good, good], 8, 2)
    assert not rows_split_by_head([good, bad], 8, 2)
