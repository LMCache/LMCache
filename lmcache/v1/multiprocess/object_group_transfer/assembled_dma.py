# SPDX-License-Identifier: Apache-2.0
"""Assembled DMA engine: chunks built from row spans of other objects.

A chunk not stored in the reader's form arrives as an
:class:`~lmcache.v1.common.assembled_chunk.AssembledChunk` of the source
objects that hold its rows; this
engine stages it by copying each span of every source row straight into the
destination rows of the staging region, so the region holds an ordinary
chunk for the kernel.
"""

# Standard
from typing import Iterator, Sequence, cast

# Third Party
import torch

# First Party
from lmcache.v1.common.api import MemoryLayoutDesc, RowSpan
from lmcache.v1.common.assembled_chunk import AssembledChunk
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
import lmcache.lmcache_native as lmcache_native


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

    Each copy is a strided tensor copy, which every device supports. It is
    not a 2-D DMA: PyTorch first gathers the columns on the host into a
    temporary pageable buffer, so on CUDA each copy also costs a host copy
    of its bytes and waits for the stream before it starts.

    Args:
        obj: Host-memory source object.
        spans: One span per kernel group: the source columns to copy and
            where they land in the destination rows.
        layout: Layout of the chunk being built in ``buffer``.
        buffer: The chunk's flat staging region.

    The spans were checked by :func:`_check_spans`.
    """
    raw = cast(torch.Tensor, obj.raw_tensor)
    src_bytes = raw.view(torch.uint8).reshape(-1)
    dst_bytes = buffer.view(torch.uint8).reshape(-1)
    for src_offset, dst_offset, src_pitch, dst_pitch, width, rows in _group_copies(
        obj, spans, layout
    ):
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
    """Assembled chunks on the cache context's stream, staged per batch."""

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Take no whole-run path: the direct path would need one entry per
        source column span.

        Args:
            transfer: A run of assembled chunks.

        Returns:
            False: every batch goes through run_step.
        """
        return False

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
