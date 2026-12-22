# SPDX-License-Identifier: Apache-2.0
"""Actions a cache policy returns.

A policy decides; a controller executes. Every decision is expressed with
four action types: ``Lookup`` probes keys at a location, ``Move`` carries
keys from one location to another, ``Delete`` removes them from a location,
and ``Pin`` keeps them resident. A key that no action names is left alone.

An action names a location by its ``MemoryTags``; the tags' ``id`` says which
location is meant.
"""

# Standard
from dataclasses import dataclass
import math

# First Party
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)

L0 = MemoryTags(MemorySegment.VRAM, MemoryResidency.LOCAL, id="L0")
"""The serving engine's own KV cache. The id ``"L0"`` is reserved for it."""


@dataclass(frozen=True)
class Move:
    """Carry keys from ``src`` to ``dst``.

    The source copy is dropped only after the destination holds the keys, and
    only for the keys that arrived.

    Attributes:
        keys: The keys to move.
        src: Where the keys are read from.
        dst: Where the keys are written to.
        keep_src: ``True`` leaves the source copy in place (a copy); ``False``
            drops it once ``dst`` holds the keys.

    Raises:
        ValueError: If ``src`` is ``L0`` while ``keep_src`` is ``False`` (the
            engine owns its KV cache).
    """

    keys: list[ObjectKey]
    src: MemoryTags
    dst: MemoryTags
    keep_src: bool

    def __post_init__(self) -> None:
        if self.src.id == L0.id and not self.keep_src:
            raise ValueError("Move out of L0 must keep its source")


@dataclass(frozen=True)
class Delete:
    """Remove keys from a location.

    Attributes:
        keys: The keys to delete.
        location: Where the keys are deleted.

    Raises:
        ValueError: If ``location`` is ``L0`` (the engine owns its KV cache).
    """

    keys: list[ObjectKey]
    location: MemoryTags

    def __post_init__(self) -> None:
        if self.location.id == L0.id:
            raise ValueError("Delete cannot target L0")


@dataclass(frozen=True)
class Pin:
    """Keep keys resident at a location, or release them.

    Attributes:
        keys: The keys to pin or unpin.
        location: Where the keys are held.
        pinned: ``True`` pins the keys, ``False`` unpins them.
        ttl_s: Seconds after which a pin expires. ``math.inf`` never expires.
    """

    keys: list[ObjectKey]
    location: MemoryTags
    pinned: bool = True
    ttl_s: float = math.inf


@dataclass(frozen=True)
class Lookup:
    """Probe keys at a location.

    Returned before anything is known about where the keys are. A location
    that no ``Lookup`` names is not probed, and a key that no ``Lookup``
    names is not looked up.

    Attributes:
        keys: The keys to probe.
        location: Where to probe them.
    """

    keys: list[ObjectKey]
    location: MemoryTags


PolicyAction = Move | Delete | Pin | Lookup
