# SPDX-License-Identifier: Apache-2.0
"""Assembled DMA engine: chunks built from row spans of other objects.

A chunk not stored in the reader's form arrives as an
:class:`~lmcache.v1.common.assembled_chunk.AssembledChunk` of the source
objects that hold its rows; this
engine stages it by copying each span of every source row straight into the
destination rows of the staging region, so the region holds an ordinary
chunk for the kernel and no host copy is made.
"""

# Standard
from typing import Sequence

# Third Party
import torch

# First Party
from lmcache import device_ops
from lmcache.v1.common.api import MemoryLayoutDesc, RowSpan
from lmcache.v1.common.assembled_chunk import AssembledChunk
from lmcache.v1.memory_allocators.lazy_memory_allocator import LazyMemoryAllocator
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import BulkyTransfer
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
import lmcache.lmcache_native as lmcache_native

# Alignment for host buffers that are not registered in pin chunks: larger
# than any buffer, so no copy is split.
_UNSPLIT_ALIGNMENT = 1 << 62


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
                from its chunk's, or a source has a different kernel-group
                count.
        """
        if direction != lmcache_native.TransferDirection.H2D:
            raise ValueError("Assembled chunks are only staged host to device")
        for chunk, buffer in zip(chunks, buffers, strict=True):
            if buffer.nbytes != chunk.get_size():
                raise ValueError(
                    f"Size mismatch: chunk {chunk.get_size()} B, "
                    f"staging region {buffer.nbytes} B"
                )
            for obj, spans in chunk.parts:
                _copy_spans(obj, spans, chunk.layout, buffer.data_ptr())


def _copy_spans(
    obj: MemoryObj,
    spans: tuple[RowSpan, ...],
    layout: MemoryLayoutDesc,
    dst_base: int,
) -> None:
    """Queue one strided copy per kernel group of ``obj`` into ``dst_base``.

    Args:
        obj: Host-memory source object.
        spans: One span per kernel group: the source columns to copy and
            where they land in the destination rows.
        layout: Layout of the chunk being built at ``dst_base``.
        dst_base: Device address of the chunk's staging region.

    Raises:
        ValueError: If ``obj`` and ``layout`` differ in kernel-group count.
    """
    src_shapes = obj.get_shapes()
    src_dtypes = obj.get_dtypes()
    if len(src_shapes) != len(layout.shapes) or len(spans) != len(layout.shapes):
        raise ValueError(
            f"Source has {len(src_shapes)} kernel groups and {len(spans)} spans, "
            f"destination {len(layout.shapes)}"
        )
    lazy = isinstance(obj.parent(), LazyMemoryAllocator)
    # Kernel groups lie back to back in both the object and the region.
    src_group_offset = 0
    dst_group_offset = 0
    for span, src_shape, src_dtype, shape, dtype in zip(
        spans, src_shapes, src_dtypes, layout.shapes, layout.dtypes, strict=True
    ):
        src_offset = src_group_offset + span.src_offset
        device_ops.lmcache_memcpy_2d_async(
            dst_base + dst_group_offset + span.dst_offset,
            shape[-1] * dtype.itemsize,
            obj.data_ptr + src_offset,
            src_shape[-1] * src_dtype.itemsize,
            span.width,
            shape[:-1].numel(),
            lmcache_native.TransferDirection.H2D,
            obj.meta.address + src_offset if lazy else 0,
            LazyMemoryAllocator.PIN_CHUNK_SIZE if lazy else _UNSPLIT_ALIGNMENT,
        )
        src_group_offset += src_shape.numel() * src_dtype.itemsize
        dst_group_offset += shape.numel() * dtype.itemsize


class AssembledDmaContext(DMAContext):
    """Assembled chunks: staged per batch on the cache context's stream."""

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Take no run as a whole: on the direct path each entry would become
        one entry per source, so every batch goes through run_step."""
        return False

    def close(self) -> None:
        """Nothing to release: it uses the cache context's stream and slots."""
