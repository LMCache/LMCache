# SPDX-License-Identifier: Apache-2.0
"""Defines the data structures shared by the client and server APIs."""

# Standard
from dataclasses import dataclass

# Third Party
import torch


@dataclass(frozen=True)
class MemoryLayoutDesc:
    """
    Describes the layout of a memory object
    """

    shapes: list[torch.Size]
    dtypes: list[torch.dtype]

    def __post_init__(self):
        if len(self.shapes) != len(self.dtypes):
            raise ValueError(
                "MemoryLayoutDesc: shapes and dtype must have the same length"
            )


@dataclass(frozen=True)
class RowSpan:
    """One byte range of every token row of one kernel group, source to
    destination.

    A kernel-group object is ``[kv_size, num_layers, num_tokens, row]``; the
    span copies bytes ``[src_offset, src_offset + width)`` of each source row
    to ``[dst_offset, dst_offset + width)`` of the matching destination row.
    Source and destination have the same number of rows; their row widths
    follow from their own layouts.

    Attributes:
        src_offset: Byte offset of the span inside a source row.
        dst_offset: Byte offset of the span inside a destination row.
        width: Bytes copied per row.
    """

    src_offset: int
    dst_offset: int
    width: int
