# SPDX-License-Identifier: Apache-2.0
"""The view a cache policy reads.

One read-only, always current description of a server's L1 managers and L2
adapters. A server's policy reads it in each decision instead of keeping its
own copy of the topology. The coordinator has no ``CacheView``: what its
policy reads is built from the events servers send.
"""

# Standard
from abc import ABC, abstractmethod
from dataclasses import dataclass

# First Party
from lmcache.v1.distributed.api import MemoryTags, Tier
from lmcache.v1.distributed.config import L1ManagerConfig
from lmcache.v1.distributed.l2_adapters.config import L2AdapterConfigBase


@dataclass(frozen=True)
class LocationInfo:
    """What a location is.

    Attributes:
        lmcache_server_id: The LMCache server the location belongs to.
        tags: The location's tags. ``tags.id`` names it within its server.
        config: The configuration the location was built from.
    """

    lmcache_server_id: str
    tags: MemoryTags
    config: L1ManagerConfig | L2AdapterConfigBase


@dataclass(frozen=True)
class LocationStatus:
    """How full a location is, and whether it still takes work.

    Attributes:
        used_bytes: Bytes in use.
        capacity_bytes: Usable bytes. ``0`` when unknown or unlimited.
        draining: ``True`` while the location is being removed; it takes no
            new work.
    """

    used_bytes: int
    capacity_bytes: int
    draining: bool


class CacheView(ABC):
    """The L1 managers and L2 adapters of one server, as a policy sees them.

    The view knows nothing about single keys: not where a key is, and not
    whether it is locked. The serving engine's own KV cache (``L0``) is not
    listed.
    """

    @abstractmethod
    def locations(self, tier: Tier = Tier.ALL) -> list[LocationInfo]:
        """List the locations of a tier.

        Args:
            tier: ``Tier.L1`` for L1 managers, ``Tier.L2`` for L2 adapters,
                ``Tier.ALL`` for both.

        Returns:
            The locations attached now, L1 managers before L2 adapters, each
            tier in the order the server uses.
        """

    @abstractmethod
    def info(self, location: MemoryTags) -> LocationInfo:
        """Describe one location.

        Args:
            location: Tags whose ``id`` names the location.

        Returns:
            The location's description.

        Raises:
            KeyError: If no attached location has that id.
        """

    @abstractmethod
    def status(self, location: MemoryTags) -> LocationStatus:
        """Read one location's current usage.

        Args:
            location: Tags whose ``id`` names the location.

        Returns:
            The location's status at the time of the call.

        Raises:
            KeyError: If no attached location has that id.
        """
