# SPDX-License-Identifier: Apache-2.0
"""Head-sharded KV read across tensor-parallel sizes.

A head-sharded object stores, per kernel group, a dense tensor whose last
dimension is one token row of ``local_heads * head_elems`` elements, heads
outermost within the row, so the heads a rank needs are one byte range of
every row. :func:`rows_split_by_head` checks that a registration's kernel
groups have such rows; a registration without them reports no head count, so
no plan reads or serves it. This module maps the heads of a destination rank at one TP
size onto the source ranks at another TP size and describes them as a
:data:`~lmcache.v1.distributed.api.ReadPlan`; the retrieve copies the ranges
straight into the KV cache.

The TP size must divide the KV head count, so rank ``r`` holds the
contiguous heads ``[r * n, (r + 1) * n)`` with ``n = num_kv_heads // tp``.
A TP size larger than the head count replicates heads across ranks by an
engine-specific rule, so it is not supported.

:class:`HeteroTPPlanner` decides which prefetches may complete their hit from
another TP size, and :class:`HeteroTPPlan` says how: which source keys to
prefetch for the miss, and the read plan of that hit. Nothing calls the
planner yet: the lookup's view that runs it comes with the server flag that
turns the feature on.
"""

# Standard
from collections import Counter
from dataclasses import dataclass, replace

# Third Party
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.kv_format.specs.registry import get_spec_class
from lmcache.v1.common.kv_layer_groups import KernelGroupInfo
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.utils import get_size_bytes
from lmcache.v1.distributed.api import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchPriority,
    PrefetchResult,
    PrefetchTaskSpec,
    ReadPlan,
    RowSegment,
    RowSpan,
)
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry

logger = init_logger(__name__)


def _group_rows(rows: list[GroupedObjectKeys]) -> list[list[GroupedObjectKeys]]:
    """Split prefetch rows into one list per object group, keeping row order."""
    groups: list[list[GroupedObjectKeys]] = []
    for row in rows:
        if groups and groups[-1][0].object_group_id == row.object_group_id:
            groups[-1].append(row)
        else:
            groups.append([row])
    return groups


def _kv_ranks(world_size: int) -> list[int]:
    """The kv ranks a lookup at ``world_size`` fans out to, in rank order."""
    return [
        ObjectKey.ComputeKVRank(world_size, rank, world_size, rank)
        for rank in range(world_size)
    ]


def _at_kv_rank(key: ObjectKey, kv_rank: int) -> ObjectKey:
    """The same chunk's key at another kv rank.

    Keeps every other identity field, including the matching tags, and the
    request-scoped ``extra_attributes`` the L2 adapters read.
    """
    return ObjectKey(
        identity=key.identity,
        kv_rank=kv_rank,
        extra_attributes=key.extra_attributes,
    )


def is_valid_tp(num_kv_heads: int, tp: int) -> bool:
    """Return whether ``num_kv_heads`` KV heads split evenly over ``tp`` ranks.

    Args:
        num_kv_heads: Total KV heads of the model.
        tp: Tensor-parallel size.

    Returns:
        True if both are positive and ``tp`` divides ``num_kv_heads``.
    """
    return num_kv_heads >= 1 and tp >= 1 and num_kv_heads % tp == 0


def local_kv_heads(num_kv_heads: int, tp: int) -> int:
    """Return the number of KV heads one rank holds at a TP size.

    Args:
        num_kv_heads: Total KV heads of the model.
        tp: Tensor-parallel size.

    Returns:
        ``num_kv_heads // tp``.

    Raises:
        ValueError: If ``tp`` does not divide ``num_kv_heads``.
    """
    if not is_valid_tp(num_kv_heads, tp):
        raise ValueError(f"tp={tp} must divide num_kv_heads={num_kv_heads}")
    return num_kv_heads // tp


def rows_split_by_head(
    kernel_groups: list[KernelGroupInfo], num_kv_heads: int, tp: int
) -> bool:
    """Return whether every kernel group's object row is whole heads of one rank.

    A cross-TP read slices each row by head, so a row must be the rank's
    ``num_kv_heads // tp`` heads one after another, each of the same width:
    a per-layer attention KV format (split, fused-packed or single K/V), one
    token per slot, with the rank's head count. MLA latents, rows that carry
    per-block scales, folded block axes, compressed tokens, recurrent state
    and connector-private extra groups have rows that are not, or not only,
    heads.

    Args:
        kernel_groups: The registration's kernel groups.
        num_kv_heads: KV heads of the whole model.
        tp: The registration's TP size.

    Returns:
        True if a plan may slice these rows by head.
    """
    if not is_valid_tp(num_kv_heads, tp):
        return False
    local_heads = num_kv_heads // tp
    for group in kernel_groups:
        if (
            group.engine_kv_format is None
            or group.recurrent_state
            or group.extra_object_group_tag != 0
            or group.tokens_per_block not in (0, group.slots_per_block)
            or group.shape_desc.nh != local_heads
        ):
            return False
        spec = get_spec_class(group.engine_kv_format)
        if spec.is_mla or spec.is_pbs_fused or spec.requires_blocked_scale_repacking:
            return False
    return True


@dataclass(frozen=True)
class HeadCopy:
    """Copy ``num_heads`` heads from a source rank into a destination rank.

    Attributes:
        src_rank: Source rank holding the heads.
        src_head: First head to copy, local to the source rank.
        dst_head: First head to write, local to the destination rank.
        num_heads: Number of contiguous heads.
    """

    src_rank: int
    src_head: int
    dst_head: int
    num_heads: int


def plan_head_reshard(
    num_kv_heads: int, src_tp: int, dst_tp: int, dst_rank: int
) -> list[HeadCopy]:
    """Plan the copies that build one destination rank's heads.

    Every destination head is covered exactly once.

    Args:
        num_kv_heads: Total KV heads of the model.
        src_tp: TP size the objects were stored with.
        dst_tp: TP size of the reader.
        dst_rank: Destination rank in ``[0, dst_tp)``.

    Returns:
        Copies ordered by destination head.

    Raises:
        ValueError: If either TP size is invalid for ``num_kv_heads`` or
            ``dst_rank`` is out of range.
    """
    dst_n = local_kv_heads(num_kv_heads, dst_tp)
    src_n = local_kv_heads(num_kv_heads, src_tp)
    if not 0 <= dst_rank < dst_tp:
        raise ValueError(f"rank={dst_rank} out of range for tp={dst_tp}")
    dst_first = dst_rank * dst_n
    copies = []
    head = dst_first
    while head < dst_first + dst_n:
        src_rank, src_head = divmod(head, src_n)
        n = min(src_n - src_head, dst_first + dst_n - head)
        copies.append(HeadCopy(src_rank, src_head, head - dst_first, n))
        head += n
    return copies


def head_row_spans(
    copy: HeadCopy, layout: MemoryLayoutDesc, local_heads: int
) -> tuple[RowSpan, ...]:
    """Return the byte spans of one head copy, one per kernel group.

    Args:
        copy: The heads to copy.
        layout: Layout of the destination object, whose rows hold
            ``local_heads`` heads of equal width.
        local_heads: Heads per destination row.

    Returns:
        One :class:`RowSpan` per kernel group, in kernel-group order.
    """
    spans = []
    for shape, dtype in zip(layout.shapes, layout.dtypes, strict=True):
        head_bytes = shape[-1] // local_heads * dtype.itemsize
        spans.append(
            RowSpan(
                copy.src_head * head_bytes,
                copy.dst_head * head_bytes,
                copy.num_heads * head_bytes,
            )
        )
    return tuple(spans)


def reshard_layout_desc(
    layout_desc: MemoryLayoutDesc, num_kv_heads: int, from_tp: int, to_tp: int
) -> MemoryLayoutDesc:
    """Derive the layout one rank's object has at another TP size.

    Only the last (``local_heads * head_elems``) dimension of each kernel
    group changes.

    Args:
        layout_desc: Layout at ``from_tp``.
        num_kv_heads: Total KV heads of the model.
        from_tp: TP size ``layout_desc`` describes.
        to_tp: TP size to derive the layout for.

    Returns:
        The layout at ``to_tp``.

    Raises:
        ValueError: If a TP size is invalid for ``num_kv_heads`` or a shape's
            last dimension is not a multiple of the local head count.
    """
    from_n = local_kv_heads(num_kv_heads, from_tp)
    to_n = local_kv_heads(num_kv_heads, to_tp)
    shapes = []
    for shape in layout_desc.shapes:
        if shape[-1] % from_n != 0:
            raise ValueError(
                f"last dim {shape[-1]} of {tuple(shape)} is not a multiple of "
                f"{from_n} local heads"
            )
        shapes.append(torch.Size((*shape[:-1], shape[-1] // from_n * to_n)))
    return MemoryLayoutDesc(shapes=shapes, dtypes=list(layout_desc.dtypes))


class HeteroTPPlan:
    """How one prefetch completes its hit from objects stored at another TP size.

    Created by :meth:`HeteroTPPlanner.plan` from the prefetch's spec. After the
    spec's own prefetch hits its first ``k`` chunks, the caller submits
    :meth:`cross_tp_spec` for the rest; if that hits, :meth:`merge` appends
    the hit to the first prefetch's result with the read plan of the added
    chunks. Call them in that order, at most once each.

    Args:
        spec: The prefetch's spec, with every row at the destination TP size.
        num_kv_heads: KV heads of the whole model.
        source_tp: TP size the source objects are stored with.
    """

    def __init__(
        self, spec: PrefetchTaskSpec, num_kv_heads: int, source_tp: int
    ) -> None:
        self._spec = spec
        self._groups = _group_rows(spec.key_groups)
        self._num_kv_heads = num_kv_heads
        self._dst_tp = len(self._groups[0])
        self._source_tp = source_tp
        # Per destination rank, the source ranks and heads it reads.
        self._copies = [
            plan_head_reshard(num_kv_heads, source_tp, self._dst_tp, rank)
            for rank in range(self._dst_tp)
        ]
        self._start = 0
        self._cross_tp_groups: list[list[GroupedObjectKeys]] = []

    @property
    def num_chunks(self) -> int:
        """Chunks the spec prefetches."""
        return self._spec.group_size

    def cross_tp_spec(self, start: int, held: list[Bitmap]) -> PrefetchTaskSpec:
        """Describe the prefetch of the spec's chunks from ``start`` on.

        Args:
            start: Chunks the spec's own prefetch hit; the cross-TP prefetch
                covers the rest.
            held: The spec's own prefetch's hit cells, one per spec row; those
                objects stay read-locked until the cross-TP prefetch has run.

        Returns:
            The spec's rows rewritten to the source TP size's ranks and
            layouts. Each source row is read-locked once per destination rank
            that reads it, times the spec's own locks per object, so every
            read of the read plan holds a lock. Policy and tier filters are
            the spec's own. As a later leg of an admitted lookup it has
            ``HIGH`` priority, and ``held`` counts as its ``held_bytes``, so
            new lookups and its own first stage cannot hold it back.
        """
        self._start = start
        readers = Counter(c.src_rank for copies in self._copies for c in copies)
        self._cross_tp_groups = [
            [
                GroupedObjectKeys(
                    keys=[_at_kv_rank(k, kv_rank) for k in rows[0].keys[start:]],
                    object_group_id=rows[0].object_group_id,
                    layout_desc=reshard_layout_desc(
                        rows[0].layout_desc,
                        self._num_kv_heads,
                        self._dst_tp,
                        self._source_tp,
                    ),
                    sliding_window_size=rows[0].sliding_window_size,
                    num_kv_readers=readers[src_rank] * rows[0].num_kv_readers,
                )
                for src_rank, kv_rank in enumerate(_kv_ranks(self._source_tp))
            ]
            for rows in self._groups
        ]
        return replace(
            self._spec,
            key_groups=[row for rows in self._cross_tp_groups for row in rows],
            priority=PrefetchPriority.HIGH,
            held_bytes=sum(
                hits.popcount()
                * get_size_bytes(row.layout_desc.shapes, row.layout_desc.dtypes)
                for hits, row in zip(held, self._spec.key_groups, strict=True)
            ),
        )

    def merge(
        self, first: PrefetchResult, found: int, cross_tp: PrefetchResult
    ) -> PrefetchResult:
        """Append the cross-TP prefetch's hit to the spec's own result.

        Args:
            first: The spec's own prefetch result; it hit the chunks before
                the cross-TP prefetch's start.
            found: Leading chunks the cross-TP prefetch hit.
            cross_tp: The cross-TP prefetch's result.

        Returns:
            One result over the spec's rows, as if the spec's own prefetch
            had hit ``found`` more chunks. The added chunks count as L2 hits:
            the spec's TP size did not have them in L1. Its ``read_plan``
            maps every destination key of the added chunks to the source
            segments that build it; its ``l1_owners`` include the source
            objects'.
        """
        start, end = self._start, self._start + found
        dst_heads = local_kv_heads(self._num_kv_heads, self._dst_tp)
        read_plan: ReadPlan = {}
        for rows, source_rows in zip(self._groups, self._cross_tp_groups, strict=True):
            layout = rows[0].layout_desc
            for chunk in range(found):
                for rank, row in enumerate(rows):
                    read_plan[row.keys[start + chunk]] = tuple(
                        RowSegment(
                            source_rows[c.src_rank].keys[chunk],
                            head_row_spans(c, layout, dst_heads),
                        )
                        for c in self._copies[rank]
                    )

        def extend(cells: list[Bitmap]) -> list[Bitmap]:
            out = [row.copy() for row in cells]
            for row in out:
                row.set_range(start, end)
            return out

        return PrefetchResult(
            hit_cells=extend(first.hit_cells),
            l1_hit_cells=[row.copy() for row in first.l1_hit_cells],
            l2_hit_cells=extend(first.l2_hit_cells),
            l1_owners={**first.l1_owners, **cross_tp.l1_owners},
            read_plan=read_plan,
        )


class HeteroTPPlanner:
    """Decides which prefetches complete their hit from another TP size.

    Args:
        registry: Layout registry holding the KV head count engines report.
        source_world_size: TP size other engines of the same model store
            with; ``None`` turns cross-TP plans off.
    """

    def __init__(
        self, registry: LayoutDescRegistry, source_world_size: int | None
    ) -> None:
        self._registry = registry
        self._source_world_size = source_world_size
        # KV head counts the source world size was already warned about.
        self._warned_heads: set[int] = set()
        # Models whose source registration was already warned about.
        self._warned_sources: set[str] = set()

    def plan(self, spec: PrefetchTaskSpec) -> HeteroTPPlan | None:
        """Build the cross-TP plan of a prefetch, or ``None`` if it has none.

        A prefetch qualifies when its rows fan out to every rank of one world
        size (a lookup), a source world size other than that one is
        configured, the engine reported the model-wide KV head count (it does
        so only for attention-only models whose world size equals their TP
        size), both world sizes divide that head count, and no row has a
        sliding window. If an engine of the source world size registered on
        this server too, it must have reported the same head count and, per
        object group, the layout derived from this one: one that reported no
        head count is not plain TP, so its objects hold another split, and one
        with its own KV dtype or head size has objects the derived spans do
        not fit. A
        source world size that does not divide the head count, or a source
        registration that does not match, is warned about once.

        Args:
            spec: The prefetch's spec, with at least one chunk.

        Returns:
            The plan, or ``None`` if the prefetch does not qualify.
        """
        source = self._source_world_size
        if source is None or any(
            row.sliding_window_size != FULL_ATTENTION_WINDOW_CHUNKS
            for row in spec.key_groups
        ):
            return None
        first = spec.key_groups[0].keys[0]
        world_size = ObjectKey.WorldSizeFromKVRank(first.kv_rank)
        if world_size == source:
            return None
        ranks = _kv_ranks(world_size)
        if any(
            [row.keys[0].kv_rank for row in rows] != ranks
            for rows in _group_rows(spec.key_groups)
        ):
            return None
        num_heads = self._registry.find_total_num_kv_heads(first.model_name, world_size)
        if num_heads is None or not is_valid_tp(num_heads, world_size):
            return None
        if not is_valid_tp(num_heads, source):
            if num_heads not in self._warned_heads:
                self._warned_heads.add(num_heads)
                logger.warning(
                    "Skipping hetero TP source world size %d: %d KV heads",
                    source,
                    num_heads,
                )
            return None
        model = first.model_name
        source_layouts = self._registry.find_group_layout_descs(model, source)
        if source_layouts is not None and not (
            self._registry.find_total_num_kv_heads(model, source) == num_heads
            and all(
                source_layouts.get(rows[0].object_group_id)
                == reshard_layout_desc(
                    rows[0].layout_desc, num_heads, world_size, source
                )
                for rows in _group_rows(spec.key_groups)
            )
        ):
            if model not in self._warned_sources:
                self._warned_sources.add(model)
                logger.warning(
                    "Skipping hetero TP source world size %d of %s: its engine "
                    "did not report %d KV heads and the layouts derived from "
                    "this one, so it is not plain TP",
                    source,
                    model,
                    num_heads,
                )
            return None
        return HeteroTPPlan(spec, num_heads, source)
