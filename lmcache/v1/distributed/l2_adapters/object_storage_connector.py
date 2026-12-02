# SPDX-License-Identifier: Apache-2.0

"""Object-aware Python connector interface for the MP native connector bridge."""

# Standard
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.memory_management import MemoryObj


@dataclass(frozen=True)
class ConnectorInventory:
    """Occupied bytes by key and usable storage capacity at startup."""

    key_sizes: dict[ObjectKey, int]
    capacity_bytes: int


@dataclass(frozen=True)
class ConnectorInventoryChange:
    """A change committed by the connector before task completion."""

    keys: list[ObjectKey]
    occupied_bytes_per_key: int  # Zero removes the keys.
    capacity_bytes: int | None = None


@dataclass(frozen=True)
class ConnectorTaskCompletion:
    """Results in submit order, with byte count for successful writes."""

    future_id: int
    results: list[bool]
    bytes_transferred: int = 0


class ObjectStorageConnector(ABC):
    """A connector that accepts MP objects and owns its eviction pins."""

    @abstractmethod
    def initial_inventory(self) -> ConnectorInventory:
        """Return the recovered inventory before accepting work."""

    @abstractmethod
    def event_fd(self) -> int:
        """Return the fd that signals pending records."""

    @abstractmethod
    def drain_completions(
        self,
    ) -> list[ConnectorInventoryChange | ConnectorTaskCompletion]:
        """Drain task completions and index changes in their published order."""

    @abstractmethod
    def submit_batch_set(self, keys: list[ObjectKey], objs: list[MemoryObj]) -> int:
        """Queue a store and return its future ID."""

    @abstractmethod
    def submit_batch_get(self, keys: list[ObjectKey], objs: list[MemoryObj]) -> int:
        """Queue a load into the provided buffers and return its future ID."""

    @abstractmethod
    def submit_batch_lookup_and_lock(self, keys: list[ObjectKey]) -> int:
        """Queue a lookup that pins each hit before making it visible."""

    @abstractmethod
    def unlock_many(self, keys: list[ObjectKey]) -> None:
        """Release one pin for each supplied key."""

    @abstractmethod
    def submit_batch_delete(self, keys: list[ObjectKey]) -> int:
        """Queue a deletion that skips pinned keys and return its future ID."""

    @abstractmethod
    def report_status(self) -> dict[str, Any]:
        """Return connector health and live backend status."""

    @abstractmethod
    def close(self) -> None:
        """Drain I/O before releasing connector resources."""
