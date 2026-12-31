# SPDX-License-Identifier: Apache-2.0
"""How a server and its P2P peers reach each other's L1."""

# Standard
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from functools import cached_property

# First Party
from lmcache.v1.distributed.api import L1ManagerId, MemoryTags
from lmcache.v1.distributed.internal_api import L1MemoryInfo
from lmcache.v1.distributed.l2_adapters.config import L2AdapterConfigBase
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.memory_management import MemoryObj


@dataclass(frozen=True)
class PeerInstance:
    """A server's P2P-relevant connection info, as the coordinator lists it.

    Two are equal when a connection to one also serves the other.
    """

    instance_id: str
    ip: str
    p2p_advertised_url: str
    mq_port: int
    metadata: dict[str, str] = field(default_factory=dict)
    """What the server registered for its peers to read."""
    registration_time: float = field(default=0.0, compare=False)
    """The coordinator's clock when the server last registered."""


class PeerLink(ABC):
    """What the P2P controller has to know about the way peers are linked.

    Args:
        storage_manager: The storage manager that holds this server's L1s.
        l1_tags: The memory tags of the L1 that peers read and write.
    """

    def __init__(self, storage_manager: StorageManager, l1_tags: MemoryTags) -> None:
        self._storage_manager = storage_manager
        self._l1_tags = l1_tags

    @property
    def l1_tags(self) -> MemoryTags:
        """The memory tags of the L1 that peers read and write."""
        return self._l1_tags

    @property
    def l1_id(self) -> L1ManagerId:
        """The owner id of the L1 that peers read and write.

        Raises:
            ValueError: There is not exactly one L1 with l1_tags.
        """
        return self._l1[0]

    @cached_property
    def _l1(self) -> tuple[L1ManagerId, L1MemoryInfo]:
        """The owner id and description of that L1, read once: the id and
        read TTL are fixed, and describing an L1 that grew can log a warning
        each time."""
        matches = [
            (owner, info)
            for owner, info in self._storage_manager.describe_l1_memory().items()
            if info.memory_tags == self._l1_tags
        ]
        if len(matches) != 1:
            raise ValueError(
                f"P2P requires exactly one local {self._l1_tags.segment.name} L1, "
                f"found {len(matches)}"
            )
        return matches[0]

    @abstractmethod
    def start(self) -> None:
        """Start what peers need to reach this server's L1.

        Raises:
            ValueError: The L1 cannot be offered to peers.
        """

    @abstractmethod
    def select_peers(self, instances: list[PeerInstance]) -> list[PeerInstance]:
        """Return the instances this link can connect.

        Args:
            instances: Every listed instance, this server included.
        """

    @abstractmethod
    def memory_key(self, peer: PeerInstance) -> str:
        """Return a name for the memory a peer offers.

        A new adapter for some memory waits until the old one is removed.
        """

    @abstractmethod
    def takes_over(self, new: PeerInstance, old: PeerInstance) -> bool:
        """Return whether new now owns the memory old offered, so an adapter
        for old must close at once instead of after missed polls."""

    @abstractmethod
    def adapter_config(self, peer: PeerInstance) -> L2AdapterConfigBase:
        """Return the config of the L2 adapter that connects a peer."""

    @abstractmethod
    def can_serve(self, obj: MemoryObj) -> bool:
        """Return whether peers can reach an object of the L1."""
