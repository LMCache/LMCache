# SPDX-License-Identifier: Apache-2.0
"""A chunk to build from row spans of other objects.

A transfer reads one source per chunk: an L1 object, or an
:class:`AssembledChunk` when the chunk is not stored in the reader's form and
is built from row spans of other objects instead (for example, one TP
rank's heads taken from objects stored at another TP size).
"""

# Standard
from dataclasses import dataclass

# First Party
from lmcache.v1.common.api import MemoryLayoutDesc, RowSpan
from lmcache.v1.common.memory_management import MemoryObj


@dataclass(frozen=True)
class AssembledChunk:
    """One chunk to build from row spans of read-locked source objects.

    Attributes:
        parts: ``(source object, spans)`` per source, with one
            :class:`RowSpan` per kernel group, in kernel-group order.
        layout: Layout of the chunk being built.
    """

    parts: tuple[tuple[MemoryObj, tuple[RowSpan, ...]], ...]
    layout: MemoryLayoutDesc

    def get_size(self) -> int:
        """Bytes of the chunk being built.

        Returns:
            The size of the chunk in ``layout``, all kernel groups included.
        """
        return sum(
            shape.numel() * dtype.itemsize
            for shape, dtype in zip(self.layout.shapes, self.layout.dtypes, strict=True)
        )


ChunkSource = MemoryObj | AssembledChunk
"""What one chunk is transferred from: an L1 object, or spans of several."""
