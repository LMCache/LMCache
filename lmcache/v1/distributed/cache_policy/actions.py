# SPDX-License-Identifier: Apache-2.0
"""Actions a cache policy returns.

A policy decides; a controller executes. Every decision is expressed with
three action types: ``Move`` carries keys from one location to another (or
deletes them when it has no destination), ``Delete`` removes them from a
location, and ``Pin`` keeps them resident. ``Copy`` and ``Unpin`` are
shorthand constructors for a ``Move`` and a ``Pin``.
"""

# Standard
from dataclasses import dataclass, field
from typing import NewType
import enum
import itertools

# First Party
from lmcache.v1.distributed.api import GroupedObjectKeys, ObjectKey, Tier

ActionId = NewType("ActionId", int)
"""Identifies one action, so its ``ActionResult`` can be matched to it."""

KeySet = list[ObjectKey] | list[GroupedObjectKeys]
"""The keys an action or event is about: a flat list, or the key groups of a
lookup (one row per object group, one column per chunk)."""


@dataclass(frozen=True)
class Location:
    """One place that holds KV cache objects.

    Attributes:
        tier: ``Tier.L0`` (the engine's own memory), ``Tier.L1`` (host memory
            behind an L1 manager) or ``Tier.L2`` (an L2 adapter: disk, a
            remote store, or a peer).
        index: The L1 manager id or L2 adapter index within the tier. Unused
            for ``L0``.
        instance: The server that owns the location. ``None`` is the server
            that runs the policy.

    Raises:
        ValueError: If ``tier`` is ``Tier.ALL``; a location is one tier.
    """

    tier: Tier
    index: int = 0
    instance: str | None = None

    def __post_init__(self) -> None:
        if self.tier is Tier.ALL:
            raise ValueError("Location must name one tier, not Tier.ALL")


@dataclass(frozen=True)
class Move:
    """Carry keys from ``src`` to ``dst``, or delete them at ``src``.

    The source copy is dropped only after the destination holds the keys, and
    only for the keys that arrived.

    Attributes:
        keys: The keys to move.
        src: Where the keys are read from.
        dst: Where the keys are written to. ``None`` deletes the keys at
            ``src``, the same as a ``Delete``.
        keep_src: ``True`` leaves the source copy in place (a copy); ``False``
            drops it once ``dst`` holds the keys.
        id: Identifier of this action. A new one is assigned when omitted.

    Raises:
        ValueError: If ``dst`` is ``None`` while ``keep_src`` is ``True`` (the
            action would do nothing), or if ``src`` is in ``L0`` while
            ``keep_src`` is ``False`` (the engine owns its KV cache).
    """

    keys: KeySet
    src: Location
    dst: Location | None
    keep_src: bool
    id: ActionId = field(default_factory=lambda: new_action_id())

    def __post_init__(self) -> None:
        if self.dst is None and self.keep_src:
            raise ValueError("Move without a destination must drop its source")
        if self.src.tier is Tier.L0 and not self.keep_src:
            raise ValueError("Move out of L0 must keep its source")


@dataclass(frozen=True)
class Delete:
    """Remove keys from a location.

    Attributes:
        keys: The keys to delete.
        location: Where the keys are deleted.
        id: Identifier of this action. A new one is assigned when omitted.

    Raises:
        ValueError: If ``location`` is in ``L0`` (the engine owns its KV
            cache).
    """

    keys: KeySet
    location: Location
    id: ActionId = field(default_factory=lambda: new_action_id())

    def __post_init__(self) -> None:
        if self.location.tier is Tier.L0:
            raise ValueError("Delete cannot target L0")


@dataclass(frozen=True)
class Pin:
    """Keep keys resident at a location, or release them.

    Attributes:
        keys: The keys to pin or unpin.
        location: Where the keys are held.
        pinned: ``True`` pins the keys, ``False`` unpins them.
        ttl_s: Seconds after which a pin expires. ``None`` never expires.
        id: Identifier of this action. A new one is assigned when omitted.
    """

    keys: KeySet
    location: Location
    pinned: bool = True
    ttl_s: float | None = None
    id: ActionId = field(default_factory=lambda: new_action_id())


PolicyAction = Move | Delete | Pin


class ActionStatus(enum.Enum):
    """Where an action stands."""

    ACCEPTED = enum.auto()
    """Taken by an executor; the final status follows later."""

    REJECTED = enum.auto()
    """Refused before it ran."""

    SUCCEEDED = enum.auto()
    """Ran to completion."""

    FAILED = enum.auto()
    """Ran and did not complete."""

    CANCELLED = enum.auto()
    """Dropped before it ran."""


@dataclass(frozen=True)
class ActionResult:
    """The outcome of one action.

    Attributes:
        id: Identifier of the action this result belongs to.
        status: Where the action stands.
        reason: Why the action was rejected, failed or was cancelled.
    """

    id: ActionId
    status: ActionStatus
    reason: str = ""


def new_action_id() -> ActionId:
    """Return an action id not returned before in this process.

    Returns:
        A new ``ActionId``.
    """
    return ActionId(next(_action_ids))


def Copy(keys: KeySet, src: Location, dst: Location) -> Move:
    """Build a ``Move`` that leaves the source copy in place.

    Args:
        keys: The keys to copy.
        src: Where the keys are read from.
        dst: Where the keys are written to.

    Returns:
        A ``Move`` with ``keep_src=True`` and a new id.
    """
    return Move(keys, src, dst, keep_src=True)


def Unpin(keys: KeySet, location: Location) -> Pin:
    """Build a ``Pin`` that releases keys.

    Args:
        keys: The keys to unpin.
        location: Where the keys are held.

    Returns:
        A ``Pin`` with ``pinned=False`` and a new id.
    """
    return Pin(keys, location, pinned=False)


# ``next`` on ``itertools.count`` is atomic, so ids stay unique when
# controllers build actions from several threads.
_action_ids = itertools.count(1)
