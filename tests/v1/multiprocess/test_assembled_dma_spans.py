# SPDX-License-Identifier: Apache-2.0
"""Span checks of the assembled DMA engine, without a GPU."""

# Standard
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.api import MemoryLayoutDesc, RowSpan
from lmcache.v1.common.assembled_chunk import AssembledChunk
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer import assembled_dma
import lmcache.lmcache_native as lmcache_native

H2D = lmcache_native.TransferDirection.H2D
ROWS = (2, 3, 4)  # kv_size, num_layers, num_tokens


def _source(
    row: int, dtype: torch.dtype = torch.bfloat16, rows: tuple[int, ...] = ROWS
) -> MemoryObj:
    """A host object of one kernel group of ``rows`` rows of ``row`` elements."""
    obj = MagicMock(spec=MemoryObj)
    obj.get_shapes.return_value = [torch.Size((*rows, row))]
    obj.get_dtypes.return_value = [dtype]
    obj.data_ptr = 0x1000
    obj.parent.return_value = None
    return obj


def _chunk(*parts: tuple[MemoryObj, RowSpan], row: int = 8) -> AssembledChunk:
    layout = MemoryLayoutDesc([torch.Size((*ROWS, row))], [torch.bfloat16])
    return AssembledChunk(tuple((obj, (span,)) for obj, span in parts), layout)


def _stage(chunk: AssembledChunk) -> None:
    buffer = MagicMock(spec=torch.Tensor)
    buffer.nbytes = chunk.get_size()
    buffer.data_ptr.return_value = 0
    assembled_dma.AssembledDmaEngine().stage([chunk], [buffer], H2D)


@pytest.fixture
def copies(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Records the strided copies the engine queues."""
    queued: list[tuple] = []
    monkeypatch.setattr(
        assembled_dma.device_ops,
        "lmcache_memcpy_2d_async",
        lambda *args: queued.append(args),
    )
    return queued


def test_two_halves_fill_each_destination_row(copies: list[tuple]) -> None:
    """Two TP-2 sources of 4 elements build one 8-element row (16 B)."""
    _stage(_chunk((_source(4), RowSpan(0, 0, 8)), (_source(4), RowSpan(0, 8, 8))))
    assert len(copies) == 2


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
        # Source rows of another dtype.
        ((_source(8, torch.float16), RowSpan(0, 0, 16)),),
    ],
    ids=["src-overrun", "dst-overrun", "negative", "gap", "overlap", "dtype"],
)
def test_a_bad_plan_is_refused_before_any_copy(
    copies: list[tuple], parts: tuple[tuple[MemoryObj, RowSpan], ...]
) -> None:
    """A plan that would read or write out of bounds, or leave bytes of the
    chunk unwritten, raises before any copy is queued."""
    with pytest.raises(ValueError):
        _stage(_chunk(*parts))
    assert copies == []


def test_a_source_with_other_rows_is_refused(copies: list[tuple]) -> None:
    """A source with a different number of token rows is refused."""
    src = _source(8, rows=(2, 3, 5))
    with pytest.raises(ValueError):
        _stage(_chunk((src, RowSpan(0, 0, 16))))
    assert copies == []
