# SPDX-License-Identifier: Apache-2.0
"""Pinned-DRAM L1 manager."""

# First Party
from lmcache.v1.distributed.api import (
    L1BackendType,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import L1ManagerConfig
from lmcache.v1.distributed.internal_api import L1PrefetchProbe
from lmcache.v1.distributed.l1_manager.base import (
    BaseL1Manager,
    L1ObjectState,
    l1_mgr_synchronized,
    validate_read_locks,
)
from lmcache.v1.distributed.memory_manager import L1MemoryManager


class DramL1Manager(BaseL1Manager, L1PrefetchProbe):
    """L1 manager backed by a pinned host-DRAM pool.

    The default medium: a single registerable buffer, so every L2 adapter
    and transfer channel can register it.
    """

    def __init__(self, config: L1ManagerConfig) -> None:
        """Create the DRAM pool described by ``config.memory_config``.

        Args:
            config: L1 settings; ``gds_l1_config`` and ``devdax_path`` must be
                unset (the factory picks another medium for those).
        """
        super().__init__(config, L1MemoryManager(config.memory_config))

    @l1_mgr_synchronized
    def reserve_prefetch_hits(
        self, keys: list[ObjectKey], read_locks: int
    ) -> list[int]:
        """Reserve a prefetch row and record its hits for admission accounting.

        Args:
            keys: Keys in one request row, in chunk order.
            read_locks: Number of read locks to acquire for each hit.

        Returns:
            Input positions whose objects were found and read-locked.

        Note:
            As in ``reserve_read()``, only resident objects are readable.
            A staged write becomes visible when it is admitted.
        """
        count = validate_read_locks(read_locks)
        positions: list[int] = []
        reserved: list[ObjectKey] = []
        entries: list[L1ObjectState] = []
        for position, key in enumerate(keys):
            entry = self._objects.get(key)
            if entry is None:
                continue
            for _ in range(count):
                entry.read_lock.lock()
            positions.append(position)
            reserved.append(key)
            entries.append(entry)

        try:
            self._report_read_reserved(reserved)
        except Exception:
            # The controller can release only rows that have returned hits.
            for entry in entries:
                for _ in range(count):
                    entry.read_lock.unlock()
            raise
        self._prefetch_locked.update(zip(reserved, entries, strict=True))
        return positions

    @property
    def backend_type(self) -> L1BackendType:
        """Return ``L1BackendType.DRAM``."""
        return L1BackendType.DRAM

    def get_memory_tags(self) -> MemoryTags:
        """Return ``(DRAM, LOCAL)``."""
        return MemoryTags(segment=MemorySegment.DRAM, residency=MemoryResidency.LOCAL)
