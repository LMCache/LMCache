# SPDX-License-Identifier: Apache-2.0
"""Assembled DMA engine on host memory, without a GPU: span checks and the
copy of non-lazy sources."""

# Standard
from typing import cast
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.api import MemoryLayoutDesc, RowSpan
from lmcache.v1.common.assembled_chunk import AssembledChunk
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer import assembled_dma
from lmcache.v1.multiprocess.object_group_transfer.staged_copy import (
    native_plan_available,
)
from lmcache.v1.server_common.memory.allocators.lazy_memory_allocator import (
    LazyMemoryAllocator,
)
import lmcache.lmcache_native as lmcache_native

H2D = lmcache_native.TransferDirection.H2D
ROWS = (2, 3, 4)  # kv_size, num_layers, num_tokens
NUM_ROWS = 2 * 3 * 4
# The plan types come from the device backend; the torch fallback has none.
_NATIVE_PLAN = pytest.mark.skipif(
    not native_plan_available(), reason="Requires the native transfer plan"
)


def _source(
    row: int,
    dtype: torch.dtype = torch.bfloat16,
    rows: tuple[int, ...] = ROWS,
    seed: int = 0,
    lazy: bool = False,
) -> MemoryObj:
    """A host object of one kernel group of ``rows`` rows of ``row`` elements,
    holding distinct bytes; from the lazy allocator if ``lazy``."""
    shape = torch.Size((*rows, row))
    data = (torch.arange(shape.numel() * dtype.itemsize) + seed) % 251
    obj = MagicMock(spec=MemoryObj)
    obj.get_shapes.return_value = [shape]
    obj.get_dtypes.return_value = [dtype]
    obj.raw_tensor = data.to(torch.uint8)
    obj.parent.return_value = MagicMock(spec=LazyMemoryAllocator) if lazy else None
    obj.data_ptr = 0x1000
    obj.meta = MagicMock(address=0)
    return obj


def _chunk(*parts: tuple[MemoryObj, RowSpan], row: int = 8) -> AssembledChunk:
    layout = MemoryLayoutDesc([torch.Size((*ROWS, row))], [torch.bfloat16])
    return AssembledChunk(tuple((obj, (span,)) for obj, span in parts), layout)


def _stage(chunk: AssembledChunk) -> torch.Tensor:
    """Stage ``chunk`` into a zeroed host region; return the region."""
    buffer = torch.zeros(chunk.get_size(), dtype=torch.uint8)
    assembled_dma.AssembledDmaEngine().stage([chunk], [buffer], H2D)
    return buffer


def _rows(obj: MemoryObj, row_bytes: int) -> torch.Tensor:
    tensor = obj.raw_tensor
    assert tensor is not None
    return tensor.view(NUM_ROWS, row_bytes)


def test_two_halves_fill_each_destination_row() -> None:
    """Two TP-2 sources of 4 elements (8 B rows) build one 16 B row."""
    low, high = _source(4, seed=0), _source(4, seed=7)

    out = _stage(_chunk((low, RowSpan(0, 0, 8)), (high, RowSpan(0, 8, 8))))

    expected = torch.cat([_rows(low, 8), _rows(high, 8)], dim=1)
    assert torch.equal(out.view(NUM_ROWS, 16), expected)


def test_a_span_inside_a_wider_source_row() -> None:
    """A span taken from the middle of each source row lands at its offset."""
    src = _source(16)

    out = _stage(_chunk((src, RowSpan(8, 0, 16))))

    assert torch.equal(out.view(NUM_ROWS, 16), _rows(src, 32)[:, 8:24])


@pytest.mark.parametrize(
    "parts",
    [
        # Span reads past the end of a source row.
        ((_source(4), RowSpan(4, 0, 8)), (_source(4), RowSpan(0, 8, 8))),
        # Span writes past the end of a destination row.
        ((_source(8), RowSpan(0, 8, 16)),),
        # Negative offset.
        ((_source(4), RowSpan(-2, 0, 8)), (_source(4), RowSpan(0, 8, 8))),
        # A gap: bytes 8..16 of each destination row are never written.
        ((_source(4), RowSpan(0, 0, 8)),),
        # An overlap: bytes 4..8 written twice, 12..16 never.
        ((_source(4), RowSpan(0, 0, 8)), (_source(4), RowSpan(0, 4, 8))),
        # A span inside another: bytes 4..8 written twice, none left out.
        ((_source(8), RowSpan(0, 0, 16)), (_source(4), RowSpan(0, 4, 4))),
        # Source rows of another dtype.
        ((_source(8, torch.float16), RowSpan(0, 0, 16)),),
        # A source with another number of token rows.
        ((_source(8, rows=(2, 3, 5)), RowSpan(0, 0, 16)),),
    ],
    ids=[
        "src-overrun",
        "dst-overrun",
        "negative",
        "gap",
        "overlap",
        "nested",
        "dtype",
        "rows",
    ],
)
def test_a_bad_plan_is_refused_before_any_copy(
    parts: tuple[tuple[MemoryObj, RowSpan], ...],
) -> None:
    """A plan that would read or write out of bounds or leave bytes of the
    chunk unwritten raises before any byte is copied, even when an earlier
    chunk of the batch is valid."""
    good = _chunk((_source(8), RowSpan(0, 0, 16)))
    bad = _chunk(*parts)
    buffers = [torch.zeros(c.get_size(), dtype=torch.uint8) for c in (good, bad)]

    with pytest.raises(ValueError):
        assembled_dma.AssembledDmaEngine().stage([good, bad], buffers, H2D)

    assert not any(b.any() for b in buffers)


def test_a_source_without_host_bytes_is_refused_before_any_copy() -> None:
    """A source whose host tensor is gone (an invalidated object) raises
    before any byte of the batch is copied."""
    gone = _source(8)
    cast(MagicMock, gone).raw_tensor = None
    good = _chunk((_source(8), RowSpan(0, 0, 16)))
    bad = _chunk((gone, RowSpan(0, 0, 16)))
    buffers = [torch.zeros(c.get_size(), dtype=torch.uint8) for c in (good, bad)]

    with pytest.raises(ValueError):
        assembled_dma.AssembledDmaEngine().stage([good, bad], buffers, H2D)

    assert not any(b.any() for b in buffers)


def test_adjacent_parts_of_one_source_are_one_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parts that read adjacent columns of one source into adjacent columns
    of the chunk (one per head, say) are copied as one span."""
    copies: list[tuple] = []
    monkeypatch.setattr(
        assembled_dma.device_ops,
        "lmcache_memcpy_2d_async",
        lambda *args: copies.append(args),
    )
    monkeypatch.setattr(assembled_dma.device_ops, "has_strided_copy", lambda: True)
    lazy, other = _source(8, lazy=True), _source(8, lazy=True)
    chunk = AssembledChunk(
        (
            (lazy, (RowSpan(4, 4, 4),)),
            (other, (RowSpan(0, 8, 8),)),
            (lazy, (RowSpan(0, 0, 4),)),
        ),
        MemoryLayoutDesc([torch.Size((*ROWS, 8))], [torch.bfloat16]),
    )
    buffer = MagicMock(spec=torch.Tensor)
    buffer.nbytes = chunk.get_size()
    buffer.data_ptr.return_value = 0

    assembled_dma.AssembledDmaEngine().stage([chunk], [buffer], H2D)

    # (dest, dest_pitch, src, src_pitch, width, height, ...)
    assert sorted((c[0], c[2], c[4]) for c in copies) == [
        (0, 0x1000, 8),
        (8, 0x1000, 8),
    ]


def test_pinned_sources_are_copied_by_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pinned source outside the lazy allocator (a shared L1, say) is
    copied with one strided copy per span, never split, instead of a tensor
    copy that gathers the columns on the CPU first."""
    copies: list[tuple] = []
    monkeypatch.setattr(
        assembled_dma.device_ops,
        "lmcache_memcpy_2d_async",
        lambda *args: copies.append(args),
    )
    monkeypatch.setattr(assembled_dma.device_ops, "has_strided_copy", lambda: True)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    low, high = _source(4), _source(4)
    chunk = _chunk((low, RowSpan(0, 0, 8)), (high, RowSpan(0, 8, 8)))
    buffer = MagicMock(spec=torch.Tensor)
    buffer.nbytes = chunk.get_size()
    buffer.data_ptr.return_value = 0

    assembled_dma.AssembledDmaEngine().stage([chunk], [buffer], H2D)

    # (dest, dest_pitch, src, src_pitch, width, height, direction,
    #  host_buffer_offset, host_buffer_alignment)
    assert sorted(c[:6] for c in copies) == [
        (0, 16, 0x1000, 8, 8, NUM_ROWS),
        (8, 16, 0x1000, 8, 8, NUM_ROWS),
    ]
    for c in copies:
        offset, alignment = c[7], c[8]
        assert alignment & (alignment - 1) == 0
        # No alignment boundary inside the rows: the copy is never split.
        assert offset // alignment == (offset + c[3] * c[5] - 1) // alignment


def test_pinned_sources_take_a_tensor_copy_without_a_strided_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a backend without a strided copy, a pinned source outside the lazy
    allocator takes the tensor copy, which every device supports, not the
    portable pointer copy."""
    copies: list[tuple] = []
    monkeypatch.setattr(
        assembled_dma.device_ops,
        "lmcache_memcpy_2d_async",
        lambda *args: copies.append(args),
    )
    monkeypatch.setattr(assembled_dma.device_ops, "has_strided_copy", lambda: False)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    low, high = _source(4, seed=0), _source(4, seed=7)

    out = _stage(_chunk((low, RowSpan(0, 0, 8)), (high, RowSpan(0, 8, 8))))

    assert copies == []
    expected = torch.cat([_rows(low, 8), _rows(high, 8)], dim=1)
    assert torch.equal(out.view(NUM_ROWS, 16), expected)


def test_lazy_sources_take_a_tensor_copy_without_a_strided_copy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a backend without a strided copy, even a lazy-allocator source
    takes the tensor copy instead of the portable row-by-row pointer copy."""
    copies: list[tuple] = []
    monkeypatch.setattr(
        assembled_dma.device_ops,
        "lmcache_memcpy_2d_async",
        lambda *args: copies.append(args),
    )
    monkeypatch.setattr(assembled_dma.device_ops, "has_strided_copy", lambda: False)
    low, high = _source(4, seed=0, lazy=True), _source(4, seed=7, lazy=True)

    out = _stage(_chunk((low, RowSpan(0, 0, 8)), (high, RowSpan(0, 8, 8))))

    assert copies == []
    expected = torch.cat([_rows(low, 8), _rows(high, 8)], dim=1)
    assert torch.equal(out.view(NUM_ROWS, 16), expected)


def test_each_kernel_group_lands_at_its_own_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With two kernel groups of different row widths, each group's spans
    read from that group's bytes of the source and write that group's bytes
    of the chunk."""
    monkeypatch.setattr(assembled_dma.device_ops, "has_strided_copy", lambda: False)
    dtype = torch.bfloat16
    src_shapes = [torch.Size((*ROWS, 4)), torch.Size((*ROWS, 2))]
    dst_shapes = [torch.Size((*ROWS, 8)), torch.Size((*ROWS, 4))]

    def two_group_source(seed: int) -> MemoryObj:
        size = sum(s.numel() for s in src_shapes) * dtype.itemsize
        obj = MagicMock(spec=MemoryObj)
        obj.get_shapes.return_value = src_shapes
        obj.get_dtypes.return_value = [dtype, dtype]
        obj.raw_tensor = ((torch.arange(size) + seed) % 251).to(torch.uint8)
        obj.parent.return_value = None
        return obj

    low, high = two_group_source(0), two_group_source(101)
    chunk = AssembledChunk(
        (
            (low, (RowSpan(0, 0, 8), RowSpan(0, 0, 4))),
            (high, (RowSpan(0, 8, 8), RowSpan(0, 4, 4))),
        ),
        MemoryLayoutDesc(dst_shapes, [dtype, dtype]),
    )

    out = _stage(chunk)

    def group(raw: torch.Tensor, offset: int, row: int) -> torch.Tensor:
        return raw[offset : offset + NUM_ROWS * row].view(NUM_ROWS, row)

    src0 = NUM_ROWS * 8  # bytes of a source's group 0
    dst0 = NUM_ROWS * 16  # bytes of the chunk's group 0
    lo, hi = cast(torch.Tensor, low.raw_tensor), cast(torch.Tensor, high.raw_tensor)
    assert torch.equal(
        group(out, 0, 16), torch.cat([group(lo, 0, 8), group(hi, 0, 8)], dim=1)
    )
    assert torch.equal(
        group(out, dst0, 8),
        torch.cat([group(lo, src0, 4), group(hi, src0, 4)], dim=1),
    )


@_NATIVE_PLAN
def test_a_staging_plan_has_one_strided_copy_per_span() -> None:
    """For the native transfer plan, each span of a lazy source becomes one
    2-D staging copy that starts at the source's allocator offset."""
    low, high = _source(4, lazy=True), _source(4, lazy=True)
    cast(MagicMock, low).meta = MagicMock(address=0x40)
    cast(MagicMock, high).data_ptr = 0x2000
    cast(MagicMock, high).meta = MagicMock(address=0x80)
    chunk = _chunk((low, RowSpan(0, 0, 8)), (high, RowSpan(0, 8, 8)))
    buffer = MagicMock(spec=torch.Tensor)
    buffer.nbytes = chunk.get_size()
    buffer.data_ptr.return_value = 0x9000

    copies = assembled_dma.staging_copies([chunk], [buffer], True)

    assert sorted(
        (c.dest, c.dest_pitch, c.src, c.src_pitch, c.nbytes, c.height, c.host_offset)
        for c in copies
    ) == [
        (0x9000, 16, 0x1000, 8, 8, NUM_ROWS, 0x40),
        (0x9008, 16, 0x2000, 8, 8, NUM_ROWS, 0x80),
    ]


@_NATIVE_PLAN
def test_a_staging_plan_refuses_a_pageable_source() -> None:
    """A source that is neither lazy nor pinned cannot be copied by pointer,
    so it has no place in a native plan."""
    chunk = _chunk((_source(8), RowSpan(0, 0, 16)))
    buffer = torch.zeros(chunk.get_size(), dtype=torch.uint8)

    with pytest.raises(ValueError):
        assembled_dma.staging_copies([chunk], [buffer], True)
