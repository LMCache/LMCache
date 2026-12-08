# SPDX-License-Identifier: Apache-2.0
"""Head mapping across TP sizes checked against contiguous KV head sharding."""

# Standard
from collections import Counter
from dataclasses import replace

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.kv_layer_groups import KernelGroupInfo
from lmcache.v1.common.utils import get_size_bytes
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    AttnWindowDesc,
    MemoryLayoutDesc,
    MemoryTags,
    ObjectKey,
    PrefetchPriority,
    PrefetchResult,
    PrefetchTaskSpec,
    ipc_key_to_grouped_object_keys,
    read_plan_source_keys,
)
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.tp_reshard import (
    HeadCopy,
    HeteroTPPlanner,
    head_row_spans,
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
    """A two-layer bf16 kernel group with ``nh`` heads in format ``fmt``."""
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


MODEL = "hetero-model"
CHUNK = 4
# Layers per kernel group; two kernel groups exercise the per-group layouts.
KERNEL_GROUP_LAYERS = (1, 2)


def _layout(num_heads: int, tp: int) -> MemoryLayoutDesc:
    """One rank's object layout: ``[kv, L, T, local_heads * head_elems]``."""
    width = max(1, num_heads // tp) * HEAD_ELEMS
    return MemoryLayoutDesc(
        shapes=[torch.Size([2, n, CHUNK, width]) for n in KERNEL_GROUP_LAYERS],
        dtypes=[torch.float32] * len(KERNEL_GROUP_LAYERS),
    )


def _registry(
    *registrations: tuple[int, MemoryLayoutDesc, int | None],
) -> LayoutDescRegistry:
    """A registry of ``(world size, layout, reported KV heads)`` entries."""
    registry = LayoutDescRegistry()
    for world_size, layout, heads in registrations:
        registry.register(
            MODEL,
            world_size,
            layout,
            chunk_size=CHUNK,
            hash_algorithm="blake3",
            total_num_kv_heads=heads,
        )
    return registry


def _lookup_spec(
    windows: list[int], world_size: int = 4, num_heads: int = 4, **kwargs: object
) -> PrefetchTaskSpec:
    """A lookup's prefetch at ``world_size`` over chunk hashes ``a`` and ``b``."""
    key = IPCCacheServerKey.from_token_ids(
        model_name=MODEL,
        world_size=world_size,
        worker_id=None,
        token_ids=tuple(range(2 * CHUNK)),
        start=0,
        end=2 * CHUNK,
        request_id="req",
    )
    rows = ipc_key_to_grouped_object_keys(
        key,
        [b"a", b"b"],
        list(range(len(windows))),
        {g: _layout(num_heads, world_size) for g in range(len(windows))},
        AttnWindowDesc(windows, world_size=world_size),
        DEFAULT_SHARD_REPLICATION_DESC,
    )
    return PrefetchTaskSpec(key_groups=rows, **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("heads", [(8, None, 8), (None, 8), (8, 4)])
def test_head_count_is_kept_only_while_every_registration_agrees(
    heads: tuple[int | None, ...],
) -> None:
    """A registration that reports no or another head count clears it until
    the pair is dropped, whatever the order."""
    registry = _registry(*((2, _layout(8, 2), h) for h in heads))

    assert registry.find_total_num_kv_heads(MODEL, 2) is None


def test_cross_tp_spec_covers_the_rest_at_the_source_tp() -> None:
    """The cross-TP prefetch starts after the first hit, keyed and shaped for
    the source, locks each source object once per reading rank, keeps the
    spec's policy, tier filters and key tags (a LoRA adapter's prefix finds
    only its own objects), and, as a later leg of an admitted lookup, waits
    ahead of new lookups without being charged for the first stage's locks."""
    planner = HeteroTPPlanner(_registry((4, _layout(4, 4), 4)), 2)
    tags = frozenset[MemoryTags]()
    spec = _lookup_spec([-1], allowed_l2_memory_tags=tags)
    tagged = replace(
        spec,
        key_groups=[
            replace(
                row,
                keys=[
                    ObjectKey(
                        identity=k.identity,
                        tags={"lora": "adapter"},
                        extra_attributes={"lmcache.tag.lora": "adapter"},
                    )
                    for k in row.keys
                ],
            )
            for row in spec.key_groups
        ],
    )
    plan = planner.plan(tagged)
    assert plan is not None
    hits = []
    for _row in range(4):
        hit = Bitmap(2)
        hit.set(0)
        hits.append(hit)

    cross = plan.cross_tp_spec(1, hits)

    assert len(cross.key_groups) == 2
    assert [row.keys[0].kv_rank for row in cross.key_groups] == [
        ObjectKey.ComputeKVRank(2, r, 2, r) for r in range(2)
    ]
    assert all([k.chunk_hash for k in row.keys] == [b"b"] for row in cross.key_groups)
    assert all(row.layout_desc == _layout(4, 2) for row in cross.key_groups)
    # Each TP2 rank holds the heads of two TP4 ranks.
    assert [row.num_kv_readers for row in cross.key_groups] == [2, 2]
    assert cross.allowed_l2_memory_tags == tags
    keys = [k for row in cross.key_groups for k in row.keys]
    assert all(k.identity.tags == {"lora": "adapter"} for k in keys)
    assert all(k.extra_attributes == {"lmcache.tag.lora": "adapter"} for k in keys)
    assert cross.priority is PrefetchPriority.HIGH
    layout = _layout(4, 4)
    assert cross.held_bytes == 4 * get_size_bytes(layout.shapes, layout.dtypes)


@pytest.mark.parametrize(
    "windows,source,heads,lookup_tp,one_rank,qualifies",
    [
        ([-1, -1], 2, 4, 4, False, True),
        ([-1, 2], 2, 4, 4, False, False),  # a sliding window
        ([-1], 2, 4, 4, True, False),  # one worker's shard: not a lookup
        ([-1], None, 4, 4, False, False),  # no source TP configured
        ([-1], 4, 4, 4, False, False),  # the lookup's own TP
        ([-1], 3, 4, 4, False, False),  # a source TP not dividing the heads
        ([-1], 8, 4, 4, False, False),
        ([-1], 2, None, 4, False, False),  # the engine reported no head count
        ([-1], 1, 2, 4, False, False),  # a lookup TP above the head count
    ],
)
def test_planner_takes_only_a_valid_lookup(
    windows: list[int],
    source: int | None,
    heads: int | None,
    lookup_tp: int,
    one_rank: bool,
    qualifies: bool,
) -> None:
    """A plan needs a full-attention lookup over every rank, a source TP other
    than the lookup's, and a reported head count both TP sizes divide."""
    num_heads = heads or 4
    planner = HeteroTPPlanner(
        _registry((lookup_tp, _layout(num_heads, lookup_tp), heads)), source
    )
    spec = _lookup_spec(windows, lookup_tp, num_heads)
    if one_rank:
        spec = PrefetchTaskSpec(key_groups=spec.key_groups[:1])
    assert (planner.plan(spec) is not None) == qualifies


@pytest.mark.parametrize(
    "source_registration,qualifies",
    [
        ("same", True),
        ("no_heads", False),  # not plain TP: its objects hold another split
        ("other_heads", False),
        ("dtype", False),  # not the layout the reader's spans are derived from
        ("head_size", False),
    ],
)
def test_a_source_registered_here_must_match_the_reader(
    source_registration: str, qualifies: bool
) -> None:
    """When the source TP size is registered on this server too, its objects
    are read only if it reported the same KV head count and has the layout
    derived from the reader's (same dtype and head size); otherwise the
    retrieve would read the wrong heads or fail after a hit."""
    layout = _layout(4, 2)
    heads: int | None = 4
    if source_registration == "no_heads":
        heads = None
    elif source_registration == "other_heads":
        heads = 8
    elif source_registration == "dtype":
        layout = MemoryLayoutDesc(
            shapes=layout.shapes, dtypes=[torch.float16] * len(layout.dtypes)
        )
    elif source_registration == "head_size":
        layout = MemoryLayoutDesc(
            shapes=[torch.Size((*s[:-1], s[-1] * 2)) for s in layout.shapes],
            dtypes=layout.dtypes,
        )
    planner = HeteroTPPlanner(_registry((4, _layout(4, 4), 4), (2, layout, heads)), 2)
    assert (planner.plan(_lookup_spec([-1])) is not None) == qualifies


def test_head_row_spans_follow_each_kernel_group_width() -> None:
    """One span per kernel group, each in that group's own head bytes."""
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([2, 1, CHUNK, 4 * 8]), torch.Size([2, 2, CHUNK, 4 * 16])],
        dtypes=[torch.float32, torch.bfloat16],
    )

    spans = head_row_spans(HeadCopy(1, 2, 1, 2), layout, local_heads=4)

    # Head bytes: 8 * 4 = 32 in group 0, 16 * 2 = 32 in group 1.
    assert [(s.src_offset, s.dst_offset, s.width) for s in spans] == [
        (64, 32, 64),
        (64, 32, 64),
    ]
    other = MemoryLayoutDesc(
        shapes=[torch.Size([2, 1, CHUNK, 4 * 8]), torch.Size([2, 1, CHUNK, 4 * 4])],
        dtypes=[torch.float32, torch.float16],
    )
    spans = head_row_spans(HeadCopy(0, 0, 3, 1), other, local_heads=4)
    assert [(s.src_offset, s.dst_offset, s.width) for s in spans] == [
        (0, 96, 32),
        (0, 24, 8),
    ]


def _one_chunk_hit(spec: PrefetchTaskSpec) -> list[Bitmap]:
    """Per spec row, a hit of the first of its two chunks."""
    hits = []
    for _row in spec.key_groups:
        hit = Bitmap(2)
        hit.set(0)
        hits.append(hit)
    return hits


@pytest.mark.parametrize(
    "source,lookup_tp,readers",
    [(2, 4, 2), (4, 2, 1)],  # a source TP below, and above, the lookup's
)
def test_merge_reads_the_added_chunks_from_the_source(
    source: int, lookup_tp: int, readers: int
) -> None:
    """The merged result hits the added chunk as L2, reads every destination
    key of it, and only those, from source segments tiling its rows, names
    each source key once per reader the cross-TP prefetch locked, and keeps
    both stages' owners."""
    planner = HeteroTPPlanner(_registry((lookup_tp, _layout(4, lookup_tp), 4)), source)
    spec = _lookup_spec([-1, -1], world_size=lookup_tp)
    plan = planner.plan(spec)
    assert plan is not None
    held = _one_chunk_hit(spec)
    cross = plan.cross_tp_spec(1, held)
    first_owners = {row.keys[0]: 1 for row in spec.key_groups}
    cross_owners = {row.keys[0]: 2 for row in cross.key_groups}
    first = PrefetchResult(
        hit_cells=held,
        l1_hit_cells=[row.copy() for row in held],
        l2_hit_cells=[Bitmap(2) for _ in held],
        l1_owners=first_owners,
    )
    cross_result = PrefetchResult(
        hit_cells=[], l1_hit_cells=[], l2_hit_cells=[], l1_owners=cross_owners
    )

    merged = plan.merge(first, 1, cross_result)

    assert all(row.popcount() == 2 for row in merged.hit_cells)
    assert all(row.test(0) and not row.test(1) for row in merged.l1_hit_cells)
    assert all(row.test(1) and not row.test(0) for row in merged.l2_hit_cells)
    assert merged.l1_owners == {**first_owners, **cross_owners}
    added = [row.keys[1] for row in spec.key_groups]
    assert set(merged.read_plan) == set(added)
    for row in spec.key_groups:
        segments = merged.read_plan[row.keys[1]]
        for group, (shape, dtype) in enumerate(
            zip(row.layout_desc.shapes, row.layout_desc.dtypes, strict=True)
        ):
            covered = sorted(
                (seg.spans[group].dst_offset, seg.spans[group].width)
                for seg in segments
            )
            end = 0
            for offset, width in covered:
                assert offset == end
                end += width
            assert end == shape[-1] * dtype.itemsize
    sources = Counter(read_plan_source_keys(added, merged.read_plan))
    assert set(sources) == {row.keys[0] for row in cross.key_groups}
    assert all(row.num_kv_readers == readers for row in cross.key_groups)
    assert set(sources.values()) == {readers}
