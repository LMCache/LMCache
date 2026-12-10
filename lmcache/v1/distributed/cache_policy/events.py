# SPDX-License-Identifier: Apache-2.0
"""Events a cache policy receives.

Events are a policy's only input. Every event has the same shape: something
happened to, or is asked for, some keys at some location. An event mirrors a
``Move``: an action says where keys should go, an event says where they are or
what is wanted. A configuration change is the one event without keys: it
carries the new settings of a location.
"""

# Standard
from collections.abc import Mapping
from dataclasses import dataclass, field
import enum

# First Party
from lmcache.v1.distributed.cache_policy.actions import KeySet, Location


class EventKind(enum.Enum):
    """What a ``CacheEvent`` reports or asks.

    Lists the kinds the write, store, load and eviction decisions need, and
    the configuration change the store decision needs. A further kind is
    added together with the code that delivers it.
    """

    WRITE_STARTED = enum.auto()
    """The engine is about to write new keys; no location is reserved yet."""

    KEYS_STORED = enum.auto()
    """Keys are now held at a location."""

    READ_RESERVED = enum.auto()
    """A lookup found keys at a location and holds read locks on them."""

    LOOKUP_COMPLETED = enum.auto()
    """A lookup has probed every location for the requested keys."""

    WATERMARK_EXCEEDED = enum.auto()
    """A location's usage is over its eviction watermark."""

    KEYS_ACCESSED = enum.auto()
    """Keys were read at a location."""

    KEYS_EVICTED = enum.auto()
    """Keys left a location because an eviction removed them."""

    KEYS_DELETED = enum.auto()
    """Keys left a location because a delete request or a move removed them."""

    CONFIG_CHANGED = enum.auto()
    """A location was added, changed or is going away; ``attrs`` hold its
    new settings."""


@dataclass(frozen=True)
class CacheEvent:
    """One event delivered to a cache policy.

    Attributes:
        kind: What happened, or what is asked.
        keys: The keys the event is about, if any.
        location: Where it happened, if anywhere.
        attrs: The settings of ``location``. Only a ``CONFIG_CHANGED`` event
            has any.
    """

    kind: EventKind
    keys: KeySet | None = None
    location: Location | None = None
    attrs: Mapping[str, int | float | str] = field(default_factory=dict)
