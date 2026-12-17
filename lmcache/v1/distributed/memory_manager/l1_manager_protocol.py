# SPDX-License-Identifier: Apache-2.0
"""Structural interface shared by the L1 memory manager tiers."""

# Standard
from typing import Optional, Protocol, runtime_checkable

# First Party
from lmcache.v1.common.frozen_interface import frozen_interface
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.memory_management import MemoryObj


@frozen_interface
@runtime_checkable
class L1MemoryManagerProtocol(Protocol):
    """Structural interface for an L1 memory manager.

    Both :class:`L1MemoryManager` (CPU pinned-DRAM tier) and
    :class:`GDSL1MemoryManager` (GDS slab-file tier) satisfy this protocol, so
    ``BaseL1Manager`` can hold any of them behind one type.
    """

    def allocate(
        self, layout_desc: MemoryLayoutDesc, count: int
    ) -> tuple[L1Error, list[MemoryObj]]:
        """Allocate ``count`` memory objects for the given layout."""
        ...

    def free(self, mem_objs: list[MemoryObj]) -> L1Error:
        """Free the given memory objects."""
        ...

    def get_memory_usage(self) -> tuple[int, int]:
        """Return ``(used_bytes, total_bytes)``."""
        ...

    def get_fragmentation_stats(self) -> tuple[int, int]:
        """Return ``(largest_free_block_bytes, free_block_count)``.

        Together with ``get_memory_usage`` this separates a byte deficit
        from external fragmentation. Tiers without an address space
        report ``(0, 0)``.
        """
        ...

    def get_l1_memory_desc(self) -> Optional[L1MemoryDesc]:
        """Describe the underlying L1 buffer for L2-adapter registration.

        Returns ``None`` for tiers with no registerable L1 buffer (e.g. GDS).
        """
        ...

    def close(self) -> None:
        """Release all resources."""
        ...

    def memcheck(self) -> bool:
        """Verify allocator bookkeeping consistency."""
        ...
