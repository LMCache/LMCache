# SPDX-License-Identifier: Apache-2.0
"""HTTP wire models for the MP server's ``/cache/*`` endpoints.

These describe request bodies only -- the HTTP boundary. FastAPI validates them
(field types -> 422) before a handler runs; semantic validation and responses
belong to the ``cache_control`` services. ``Tier`` is imported from the domain
(it is cache vocabulary, not an HTTP type).
"""

# Standard
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal
import math

# First Party
from lmcache.v1.common.frozen_dict import freeze_dict
from lmcache.v1.distributed.api import (
    EncodedObjectKey,
    ObjectKey,
    Tier,
    validate_identity_tags,
)
from lmcache.v1.distributed.cache_policy.actions import Delete, Location, Move, Pin
from lmcache.v1.multiprocess.cache_control.key_resolver import MAX_KEYS_PER_REQUEST


@dataclass(frozen=True)
class DeleteObjectsRequest:
    """Wire body for ``DELETE /cache/objects``.

    Key-addressed delete for L1, L2, or both. ``keys`` field types are validated
    by FastAPI (422); their ``ObjectKey`` invariants and the batch cap are
    enforced by the service. ``tier`` selects the tier(s) -- ``l1`` / ``l2`` /
    ``all`` (default ``l2`` for backward compatibility with the eviction loop).
    ``force`` deletes L1 keys even if read/write-locked. ``adapter`` selects an
    L2 adapter, else the primary (ignored when ``tier`` is ``l1``).
    """

    keys: list[EncodedObjectKey]
    tier: Tier = Tier.L2
    force: bool = False
    adapter: str | None = None


@dataclass(frozen=True)
class ActionLocation:
    """Wire form of a cache policy ``Location``: ``index`` is the L1 manager id or
    the L2 adapter id on server ``instance``.

    Raises:
        ValueError: ``tier`` is not ``l1`` or ``l2`` (surfaced as 422).
    """

    tier: Tier
    index: int
    instance: str

    def __post_init__(self) -> None:
        if self.tier not in (Tier.L1, Tier.L2):
            raise ValueError(f"cache actions address l1 or l2, not {self.tier.value}")

    def to_location(self) -> Location:
        """Return the cache policy ``Location``."""
        return Location(self.tier, self.index, self.instance)


def _object_keys(keys: list[EncodedObjectKey]) -> list[ObjectKey]:
    """Convert a cache action's keys, of which it needs at least one."""
    if not keys:
        raise ValueError("a cache action needs at least one key")
    return [encoded.to_object_key() for encoded in keys]


@dataclass(frozen=True)
class MoveActionEntry:
    """``move`` entry of ``POST /cache/actions``: store L1 keys in the same
    server's L2, then drop the L1 copies unless ``keep_src``. Without ``dst``,
    delete the keys at ``src``.

    Raises:
        ValueError: no keys, a key that cannot convert into an ``ObjectKey``, a
            bad location, or a move without ``dst`` that keeps its source
            (surfaced as 422).
    """

    kind: Literal["move"]
    keys: list[EncodedObjectKey]
    src: ActionLocation
    dst: ActionLocation | None
    keep_src: bool

    def __post_init__(self) -> None:
        self.to_action()

    def to_action(self) -> Move:
        """Return the cache policy action."""
        dst = None if self.dst is None else self.dst.to_location()
        return Move(_object_keys(self.keys), self.src.to_location(), dst, self.keep_src)


@dataclass(frozen=True)
class DeleteActionEntry:
    """``delete`` entry of ``POST /cache/actions``: remove keys from one L1
    manager or L2 adapter; pinned keys stay.

    Raises:
        ValueError: no keys, a key that cannot convert into an ``ObjectKey``, or
            a bad location (surfaced as 422).
    """

    kind: Literal["delete"]
    keys: list[EncodedObjectKey]
    location: ActionLocation

    def __post_init__(self) -> None:
        self.to_action()

    def to_action(self) -> Delete:
        """Return the cache policy action."""
        return Delete(_object_keys(self.keys), self.location.to_location())


@dataclass(frozen=True)
class PinActionEntry:
    """``pin`` entry of ``POST /cache/actions``: set (``pinned``) or clear
    eviction protection for keys in one L1 manager or L2 adapter, for ``ttl_s``
    seconds if given. In L1 only resident keys can be pinned.

    Raises:
        ValueError: no keys, a key that cannot convert into an ``ObjectKey``, a
            bad location, or a ``ttl_s`` that is not finite and positive or comes
            with an unpin (surfaced as 422).
    """

    kind: Literal["pin"]
    keys: list[EncodedObjectKey]
    location: ActionLocation
    pinned: bool
    ttl_s: float | None = None

    def __post_init__(self) -> None:
        if self.ttl_s is not None and (
            not self.pinned or not math.isfinite(self.ttl_s) or self.ttl_s <= 0
        ):
            raise ValueError("'ttl_s' requires 'pinned' and a finite positive value")
        self.to_action()

    def to_action(self) -> Pin:
        """Return the cache policy action."""
        return Pin(
            _object_keys(self.keys),
            self.location.to_location(),
            self.pinned,
            self.ttl_s,
        )


@dataclass(frozen=True)
class ApplyActionsRequest:
    """Wire body for ``POST /cache/actions``: cache actions to run in order."""

    actions: list[MoveActionEntry | DeleteActionEntry | PinActionEntry]


@dataclass(frozen=True)
class PrefetchRequest:
    """Wire body for ``POST /cache/prefetches``.

    Supply exactly one form. ``token_ids`` (with ``model_name`` /
    ``world_size``): the server resolves the per-rank keys of the sequence's
    whole chunks itself. ``keys``: each key names a chunk, which is warmed in
    every object group and rank; this reaches a chunk in the middle of a
    prompt without its prefix chunks. ``source_tier`` / ``target_tier`` are
    request data (today only ``l2`` -> ``l1``).

    Raises:
        ValueError: both or neither of ``keys`` / ``token_ids`` is supplied,
            ``token_ids`` comes without ``model_name`` or a ``world_size`` of
            at least 1, there are more than ``MAX_KEYS_PER_REQUEST`` keys, a
            key cannot convert into an ``ObjectKey``, or a tag is invalid
            (surfaced as 422).
    """

    model_name: str = ""
    world_size: int = 0
    token_ids: list[int] = field(default_factory=list)
    cache_salt: str = ""
    source_tier: Tier = Tier.L2
    target_tier: Tier = Tier.L1
    tags: Mapping[str, str] = field(default_factory=dict)
    keys: list[EncodedObjectKey] = field(default_factory=list)

    def __post_init__(self) -> None:
        if bool(self.keys) == bool(self.token_ids):
            raise ValueError("supply exactly one of 'keys' or 'token_ids'")
        if self.token_ids and not self.model_name:
            raise ValueError("'model_name' is required with 'token_ids'")
        if self.token_ids and self.world_size < 1:
            raise ValueError("'world_size' (>= 1) is required with 'token_ids'")
        if len(self.keys) > MAX_KEYS_PER_REQUEST:
            raise ValueError(
                f"too many keys in a single request "
                f"(limit={MAX_KEYS_PER_REQUEST}, got={len(self.keys)})"
            )
        for encoded in self.keys:
            encoded.to_object_key()
        validate_identity_tags(self.tags)
        object.__setattr__(self, "tags", freeze_dict(self.tags, sort_keys=True))


@dataclass(frozen=True)
class ClearRequest:
    """Wire body for ``POST /cache/clear``.

    ``tier`` is request data (today only ``l1``). ``force=true`` means active
    locks may be ignored if the implementation supports forced cleanup.
    """

    tier: Tier = Tier.L1
    force: bool = False


@dataclass(frozen=True)
class ChecksumRequest:
    """Wire body for ``POST /cache/checksums``.

    ``block_ids`` are the target GPU block IDs; ``chunk_size`` blocks are hashed
    per chunk. ``instance_id`` selects the GPU context; ``layerwise`` returns
    per-layer digests.
    """

    block_ids: list[int] = field(default_factory=list)
    chunk_size: int = 0
    instance_id: int = 0
    layerwise: bool = False
