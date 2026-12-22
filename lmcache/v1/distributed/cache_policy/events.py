# SPDX-License-Identifier: Apache-2.0
"""Events a cache policy receives.

An event reports what happened to some keys at one location. A policy keeps
its history of keys from events (recency order, counts); an event is not the
input of a decision.
"""

# Standard
from dataclasses import dataclass
import enum

# First Party
from lmcache.v1.distributed.api import MemoryTags, ObjectKey


class CacheEventType(str, enum.Enum):
    """What a ``CacheEvent`` reports.

    ``STORE``, ``DELETE``, ``ACCESS`` and ``CONFIG`` have the values of the
    event types a server already reports to the coordinator.
    """

    RESERVE = "reserve"
    """Keys got a write reservation at the location."""

    STORE = "store"
    """Keys became readable at the location."""

    ACCESS = "access"
    """Keys were used at the location."""

    DELETE = "delete"
    """Keys left the location."""

    CONFIG = "config"
    """The location was attached, started draining or was removed, or its
    capacity or a setting changed. The event does not say what changed: the
    current values are read from the ``CacheView``."""


@dataclass(frozen=True)
class CacheEvent:
    """One event delivered to a cache policy.

    Attributes:
        type: What happened.
        location: Where it happened.
        keys: The keys it happened to. Empty for ``CONFIG``.
        sizes: Bytes of each key, in the order of ``keys``; ``0`` where the
            size is not reported.

    Raises:
        ValueError: If ``sizes`` and ``keys`` differ in length, or a
            ``CONFIG`` event carries keys.
    """

    type: CacheEventType
    location: MemoryTags
    keys: list[ObjectKey]
    sizes: list[int]

    def __post_init__(self) -> None:
        if len(self.sizes) != len(self.keys):
            raise ValueError(
                f"CacheEvent has {len(self.keys)} keys and {len(self.sizes)} sizes"
            )
        if self.type is CacheEventType.CONFIG and self.keys:
            raise ValueError("A CONFIG event is about a location and carries no keys")
