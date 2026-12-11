# SPDX-License-Identifier: Apache-2.0
"""Assembled DMA engine: chunks built from row spans of other objects.

A chunk not stored in the reader's form arrives as an
:class:`~lmcache.v1.common.assembled_chunk.AssembledChunk` of the source
objects that hold its rows; this
engine stages it by copying each span of every source row straight into the
destination rows of the staging region, so the region holds an ordinary
chunk for the kernel.

A run of chunks whose sources are all pinned local host memory is queued by
one native plan
(:func:`staging_copies` for its staging): copying and launching per step
would release and re-take the GIL a few times per chunk, and every re-take
waits while other server threads hold it.
"""

# Standard
from typing import Iterator, Sequence, cast

# Third Party
import torch

# First Party
from lmcache import device_ops
from lmcache.v1.common.api import MemoryLayoutDesc, RowSpan
from lmcache.v1.common.assembled_chunk import AssembledChunk
from lmcache.v1.common.ops_types import StagingCopy
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
from lmcache.v1.multiprocess.object_group_transfer.staged_copy import (
    native_plan_available,
    run_object_group_transfer_plan,
)
from lmcache.v1.server_common.memory.allocators.lazy_memory_allocator import (
    LazyMemoryAllocator,
)
import lmcache.lmcache_native as lmcache_native


def staging_copies(
    chunks: Sequence[AssembledChunk],
    buffers: Sequence[torch.Tensor],
    is_h2d: bool,
) -> list[StagingCopy]:
    """Build the native plan's staging copies of one batch of chunks.

    Each span of a source, merged with the spans next to it, becomes one 2-D
    ``StagingCopy`` per kernel group. A lazy source's copies start at its
    allocator offset, so the plan splits them at pin chunks; a source pinned
    on its own starts at offset 0, so a source larger than a pin chunk takes
    extra splits, which cost copies but not correctness. Call only when
    ``device_ops.has_strided_copy()`` is True: a backend without a strided
    copy has no 2-D ``StagingCopy``.

    Args:
        chunks: Chunks of the batch.
        buffers: One flat staging region per chunk.
        is_h2d: Must be True: an assembled chunk is only read.

    Returns:
        The copies, chunk by chunk.

    Raises:
        ValueError: If ``is_h2d`` is False, a region's size differs from its
            chunk's, a chunk's spans fail :func:`_check_spans`, or a source
            is not pinned (see :func:`is_pinned_source`).
    """
    if not is_h2d:
        raise ValueError("Assembled chunks are only staged host to device")
    _check_chunks(chunks, buffers)
    copies: list[StagingCopy] = []
    for chunk, buffer in zip(chunks, buffers, strict=True):
        for obj, spans in _coalesce(chunk.parts):
            if not is_pinned_source(obj):
                raise ValueError("A native plan copies pinned host sources only")
            lazy = isinstance(obj.parent(), LazyMemoryAllocator)
            host_base = obj.meta.address if lazy else 0
            for copy in _group_copies(obj, spans, chunk.layout):
                src_offset, dst_offset, src_pitch, dst_pitch, width, rows = copy
                copies.append(
                    device_ops.StagingCopy(
                        buffer.data_ptr() + dst_offset,
                        obj.data_ptr + src_offset,
                        width,
                        host_base + src_offset,
                        height=rows,
                        src_pitch=src_pitch,
                        dest_pitch=dst_pitch,
                    )
                )
    return copies


def is_pinned_source(obj: MemoryObj) -> bool:
    """Whether a source can be copied by pointer: it comes from the lazy
    allocator or its host tensor is pinned.

    Args:
        obj: A source of an assembled chunk.

    Returns:
        False also when the source has no host tensor.
    """
    raw = obj.raw_tensor
    if raw is None:
        return False
    return isinstance(obj.parent(), LazyMemoryAllocator) or raw.is_pinned()


class AssembledDmaEngine:
    """Stages assembled chunks with strided host-to-GPU copies."""

    def stage(
        self,
        chunks: Sequence[AssembledChunk],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Queue the span copies of each chunk into its staging region.

        Args:
            chunks: Chunks to build.
            buffers: One flat staging region per chunk, holding the chunk's
                kernel groups back to back in its layout.
            direction: Must be H2D: an assembled chunk is only read.

        Raises:
            ValueError: If the direction is not H2D, a region's size differs
                from its chunk's, or a chunk's spans fail
                :func:`_check_spans`. Nothing is queued then.
        """
        if direction != lmcache_native.TransferDirection.H2D:
            raise ValueError("Assembled chunks are only staged host to device")
        _check_chunks(chunks, buffers)
        for chunk, buffer in zip(chunks, buffers, strict=True):
            for obj, spans in _coalesce(chunk.parts):
                _copy_spans(obj, spans, chunk.layout, buffer)


def _check_chunks(
    chunks: Sequence[AssembledChunk], buffers: Sequence[torch.Tensor]
) -> None:
    """Check every chunk of a batch before any of it is copied.

    Raises:
        ValueError: If a region's size differs from its chunk's or a chunk's
            spans fail :func:`_check_spans`.
    """
    for chunk, buffer in zip(chunks, buffers, strict=True):
        if buffer.nbytes != chunk.get_size():
            raise ValueError(
                f"Size mismatch: chunk {chunk.get_size()} B, "
                f"staging region {buffer.nbytes} B"
            )
        _check_spans(chunk)


def _group_copies(
    obj: MemoryObj, spans: tuple[RowSpan, ...], layout: MemoryLayoutDesc
) -> Iterator[tuple[int, int, int, int, int, int]]:
    """Yield the strided copy of each kernel group of one source.

    Kernel groups lie back to back in both the source and the chunk.

    Args:
        obj: The source.
        spans: One span per kernel group.
        layout: Layout of the chunk being built.

    Yields:
        ``(src_offset, dst_offset, src_pitch, dst_pitch, width, rows)``, the
        offsets in bytes from the start of the source and of the chunk.
    """
    src_group_offset = 0
    dst_group_offset = 0
    for span, src_shape, src_dtype, shape, dtype in zip(
        spans,
        obj.get_shapes(),
        obj.get_dtypes(),
        layout.shapes,
        layout.dtypes,
        strict=True,
    ):
        yield (
            src_group_offset + span.src_offset,
            dst_group_offset + span.dst_offset,
            src_shape[-1] * src_dtype.itemsize,
            shape[-1] * dtype.itemsize,
            span.width,
            shape[:-1].numel(),
        )
        src_group_offset += src_shape.numel() * src_dtype.itemsize
        dst_group_offset += shape.numel() * dtype.itemsize


def _coalesce(
    parts: tuple[tuple[MemoryObj, tuple[RowSpan, ...]], ...],
) -> list[tuple[MemoryObj, tuple[RowSpan, ...]]]:
    """Merge parts of one source whose spans continue each other.

    A plan may name a source once per head it reads; two parts whose spans,
    in every kernel group, are adjacent in both the source and the
    destination row are one wider span, so the copy moves wider rows.

    Args:
        parts: A chunk's ``(source, spans)`` parts, already checked.

    Returns:
        The parts with each run of adjacent spans of one source merged.
    """
    merged: list[tuple[MemoryObj, tuple[RowSpan, ...]]] = []
    for obj, spans in sorted(parts, key=lambda p: (id(p[0]), p[1][0].src_offset)):
        if merged and merged[-1][0] is obj:
            last = merged[-1][1]
            if all(
                a.src_offset + a.width == b.src_offset
                and a.dst_offset + a.width == b.dst_offset
                for a, b in zip(last, spans, strict=True)
            ):
                merged[-1] = (
                    obj,
                    tuple(
                        RowSpan(a.src_offset, a.dst_offset, a.width + b.width)
                        for a, b in zip(last, spans, strict=True)
                    ),
                )
                continue
        merged.append((obj, spans))
    return merged


def _check_spans(chunk: AssembledChunk) -> None:
    """Check that the spans of ``chunk`` stay inside their rows and write
    every destination byte exactly once.

    Raises:
        ValueError: If a source has no host tensor or differs from the
            chunk in kernel-group count, dtype or rows, a span leaves its
            source or destination row, or a kernel group's spans do not tile
            its destination row.
    """
    layout = chunk.layout
    groups = len(layout.shapes)
    covered: list[list[tuple[int, int]]] = [[] for _ in layout.shapes]
    for obj, spans in chunk.parts:
        if obj.raw_tensor is None:
            raise ValueError(
                f"Source {type(obj).__name__} has no host tensor (invalidated, "
                "or not local bytes)"
            )
        src_shapes = obj.get_shapes()
        src_dtypes = obj.get_dtypes()
        if len(src_shapes) != groups or len(spans) != groups:
            raise ValueError(
                f"Source has {len(src_shapes)} kernel groups and {len(spans)} "
                f"spans, destination {groups}"
            )
        for group, (span, src_shape, src_dtype, shape, dtype) in enumerate(
            zip(
                spans,
                src_shapes,
                src_dtypes,
                layout.shapes,
                layout.dtypes,
                strict=True,
            )
        ):
            if src_dtype != dtype or src_shape[:-1] != shape[:-1]:
                raise ValueError(
                    f"Group {group}: source {src_dtype} {tuple(src_shape)} does "
                    f"not match destination {dtype} {tuple(shape)} by rows"
                )
            src_row = src_shape[-1] * src_dtype.itemsize
            dst_row = shape[-1] * dtype.itemsize
            if (
                span.width <= 0
                or span.src_offset < 0
                or span.dst_offset < 0
                or span.src_offset + span.width > src_row
                or span.dst_offset + span.width > dst_row
            ):
                raise ValueError(
                    f"Group {group}: {span} leaves a {src_row} B source row "
                    f"or a {dst_row} B destination row"
                )
            covered[group].append((span.dst_offset, span.width))
    for group, (spans_at, shape, dtype) in enumerate(
        zip(covered, layout.shapes, layout.dtypes, strict=True)
    ):
        not_tiled = (
            f"Group {group}: spans do not cover each destination row exactly once"
        )
        end = 0
        for dst_offset, width in sorted(spans_at):
            if dst_offset != end:
                raise ValueError(not_tiled)
            end += width
        if end != shape[-1] * dtype.itemsize:
            raise ValueError(not_tiled)


def _copy_spans(
    obj: MemoryObj,
    spans: tuple[RowSpan, ...],
    layout: MemoryLayoutDesc,
    buffer: torch.Tensor,
) -> None:
    """Queue one strided copy per kernel group of ``obj`` into ``buffer``.

    When the backend has a strided copy (:meth:`DeviceOps.has_strided_copy`),
    a pinned object is copied by pointer with
    :meth:`~lmcache.v1.platform.base.device_ops.DeviceOps.lmcache_memcpy_2d_async`:
    an object of the lazy allocator split at its pin chunks, like
    :func:`~lmcache.v1.gpu_connector.gpu_ops.lmcache_memcpy_async_h2d`, any
    other in one piece. A tensor copy of strided columns would first gather
    them on the CPU into pageable memory. Every other case takes a
    non-blocking tensor copy, which every device supports: without a strided
    copy the pointer copy would go row by row, one call per row.

    Args:
        obj: Host-memory source object.
        spans: One span per kernel group: the source columns to copy and
            where they land in the destination rows.
        layout: Layout of the chunk being built in ``buffer``.
        buffer: The chunk's flat staging region.

    The spans were checked by :func:`_check_spans`.
    """
    raw = cast(torch.Tensor, obj.raw_tensor)
    lazy = isinstance(obj.parent(), LazyMemoryAllocator)
    by_pointer = device_ops.has_strided_copy() and is_pinned_source(obj)
    if lazy:
        host_offset = obj.meta.address
        host_alignment = LazyMemoryAllocator.PIN_CHUNK_SIZE
    else:
        # Offsets relative to the object, under an alignment no smaller than
        # the object: no copy is split.
        obj_bytes = sum(
            shape.numel() * dtype.itemsize
            for shape, dtype in zip(obj.get_shapes(), obj.get_dtypes(), strict=True)
        )
        host_offset = 0
        host_alignment = 1 << (obj_bytes - 1).bit_length()
    if not by_pointer:
        src_bytes = raw.view(torch.uint8).reshape(-1)
        dst_bytes = buffer.view(torch.uint8).reshape(-1)
    for src_offset, dst_offset, src_pitch, dst_pitch, width, rows in _group_copies(
        obj, spans, layout
    ):
        if by_pointer:
            device_ops.lmcache_memcpy_2d_async(
                buffer.data_ptr() + dst_offset,
                dst_pitch,
                obj.data_ptr + src_offset,
                src_pitch,
                width,
                rows,
                lmcache_native.TransferDirection.H2D,
                host_offset + src_offset,
                host_alignment,
            )
        else:
            dst_bytes.as_strided(
                (rows, width),
                (dst_pitch, 1),
                dst_bytes.storage_offset() + dst_offset,
            ).copy_(
                src_bytes.as_strided(
                    (rows, width),
                    (src_pitch, 1),
                    src_bytes.storage_offset() + src_offset,
                ),
                non_blocking=True,
            )


class AssembledDmaContext(DMAContext):
    """Assembled chunks on the cache context's stream.

    A run is queued as one native plan when it can be, else staged per batch.
    """

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Queue the run as one native plan when every source is pinned
        local host memory.

        The plan stages each batch with :func:`staging_copies` and launches
        its kernels within one GIL release. The direct path stays unused: it
        would need one entry per source column span.

        Args:
            transfer: A run of assembled chunks.

        Returns:
            False if the build has no native plan or strided copy, or a
            source is not pinned local host memory: every batch then goes
            through run_step, which raises on a batch it stages whose source
            is not local host memory.

        Raises:
            ValueError: On a None entry once the plan is taken, or as
                :func:`staging_copies`; nothing is queued then.
            LookupError: If a source's L1 is unknown to the storage manager.
        """
        start, end = transfer.chunk_range
        chunks = [
            cast(AssembledChunk, chunk)
            for chunk in transfer.memory_objs[start:end]
            if chunk is not None
        ]
        if not (
            native_plan_available()
            and device_ops.has_strided_copy()
            and all(is_pinned_source(obj) for c in chunks for obj, _ in c.parts)
            and self._reads_local_host_memory(chunks)
        ):
            return False
        run_object_group_transfer_plan(
            self._cache_context,
            transfer.block_ids_gpu,
            transfer.memory_objs,
            transfer.object_group_id,
            transfer.batch_size,
            transfer.skip_first_n_tokens,
            transfer.direction,
            transfer_key=transfer.transfer_key,
            chunk_range=transfer.chunk_range,
            build_staging=staging_copies,
        )
        return True

    def close(self) -> None:
        """Nothing to release: it uses the cache context's stream and slots."""

    def _stage(self, step: StepTransfer) -> None:
        """Refuse the step unless every source is local host memory, then
        stage it.

        A source qualifies when its L1's tags say local host memory
        (:func:`~lmcache.v1.multiprocess.object_group_transfer.engines.has_local_host_bytes`):
        a borrow from shared CXL memory, a GDS object and a peer's object do
        not.

        Raises:
            ValueError: If a source is not local host memory; nothing is
                staged.
        """
        chunks = [cast(AssembledChunk, chunk) for chunk in step.memory_objs]
        if not self._reads_local_host_memory(chunks):
            raise ValueError(
                "An assembled chunk reads local host memory only; a source's "
                "L1 has none"
            )
        super()._stage(step)

    def _reads_local_host_memory(self, chunks: Sequence[AssembledChunk]) -> bool:
        """Whether every source of ``chunks`` is local host memory."""
        # engines imports this module.
        # First Party
        from lmcache.v1.multiprocess.object_group_transfer.engines import (
            can_assemble_from,
        )

        return all(
            can_assemble_from(self._cache_context, obj)
            for chunk in chunks
            for obj, _ in chunk.parts
        )
