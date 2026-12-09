# SPDX-License-Identifier: Apache-2.0
"""Events a cache policy receives.

Events are a policy's only input. Every event has the same shape: something
happened to, or is asked for, some keys at some location. An event mirrors a
``Move``: an action says where keys should go, an event says where they are or
what is wanted.
"""

# Standard
from dataclasses import dataclass
import enum

# First Party
from lmcache.v1.distributed.cache_policy.actions import KeySet, Location


class EventKind(enum.Enum):
    """What a ``CacheEvent`` reports or asks.

    Lists the kinds the write, store, load and eviction decisions need. A
    further kind is added together with the code that delivers it.
    """

    WRITE_REQUESTED = enum.auto()
    """The engine is about to write new keys."""

    WRITTEN = enum.auto()
    """Keys are now held at a location."""

    FOUND = enum.auto()
    """A lookup found and read-locked keys at a location."""

    LOOKUP_PROBED = enum.auto()
    """A lookup has probed every location for the requested keys."""

    PRESSURE = enum.auto()
    """A location is over its eviction watermark."""

    ACCESSED = enum.auto()
    """Keys were read at a location."""

    REMOVED = enum.auto()
    """Keys left a location."""


@dataclass(frozen=True)
class CacheEvent:
    """One event delivered to a cache policy.

    Attributes:
        kind: What happened, or what is asked.
        keys: The keys the event is about, if any.
        location: Where it happened, if anywhere.
    """

    kind: EventKind
    keys: KeySet | None = None
    location: Location | None = None
