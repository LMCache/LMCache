# SPDX-License-Identifier: Apache-2.0
"""The coordinator's L2 pins: keys its own deletes must skip.

Operators take them through ``POST /cache/pins``. Fleet eviction and
``/cache/delete`` read the table; it decides nothing itself.
Operator and policy pins are separate, so neither can release the other's.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from typing import cast
import threading
import time

# Third Party
import msgspec

# First Party
from lmcache.v1.distributed.api import EncodedObjectKey, ObjectKey
from lmcache.v1.mp_coordinator.views.base import View


@dataclass(frozen=True)
class PinnedKey:
    """One L2-pinned key and how many pins hold it.

    Attributes:
        key: The pinned key.
        pin_count: Active pins on the key. ``unpin`` lowers it by one per
            call; ``drop_pins`` removes the key outright.
    """

    key: ObjectKey
    pin_count: int


class PinTable(View):
    """Operator and policy pins on L2 keys.

    Args:
        clock: current time (in seconds), to set cache policy's pin TTL
               deadlines.
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._pin_counts: dict[ObjectKey, int] = {}
        self._policy_pin_deadlines: dict[ObjectKey, float | None] = {}

    # -- operator pins ---------------------------------------------------------

    def pin(self, keys: list[ObjectKey]) -> None:
        """Increment the pin count of each chunk ``keys`` name, excluding it
        from eviction.

        A pin covers the key's chunk in every object group and on every rank
        of its world size (see :func:`_pinned_chunk_key`). Each chunk counts
        once per call, however many of its keys the call names: a tokens-form
        pin names a chunk once per rank, and one unpin must release it.
        """
        with self._lock:
            for chunk_key in dict.fromkeys(map(_pinned_chunk_key, keys)):
                self._pin_counts[chunk_key] = self._pin_counts.get(chunk_key, 0) + 1

    def unpin(self, keys: list[ObjectKey]) -> None:
        """Decrement the pin count of each chunk ``keys`` name, once per call,
        floored at 0."""
        with self._lock:
            for chunk_key in dict.fromkeys(map(_pinned_chunk_key, keys)):
                count = self._pin_counts.get(chunk_key, 0)
                if count <= 1:
                    self._pin_counts.pop(chunk_key, None)
                else:
                    self._pin_counts[chunk_key] = count - 1

    def list_pins(
        self, cache_salt: str, model_name: str, offset: int, limit: int
    ) -> tuple[int, list[PinnedKey]]:
        """Page through the L2 pin table.

        Keys come back in the order they were first pinned. Pins taken
        between two page reads can shift later pages by one.

        Args:
            cache_salt: Keep keys with this salt. Empty keeps every salt.
            model_name: Keep keys for this model. Empty keeps every model.
            offset: Matching keys to skip.
            limit: Maximum keys to return.

        Returns:
            The number of keys matching the filters, and the requested page.
        """
        with self._lock:
            matching = [
                PinnedKey(key=key, pin_count=count)
                for key, count in self._pin_counts.items()
                if (not cache_salt or key.cache_salt == cache_salt)
                and (not model_name or key.model_name == model_name)
            ]
        return len(matching), matching[offset : offset + limit]

    def capture(self) -> Mapping[str, object]:
        """Return the pin table in its durable form.

        Returns:
            ``{"entries": [{"key": <EncodedObjectKey fields>, "count":
            int}]}``.
        """
        with self._lock:
            return {
                "entries": [
                    {"key": asdict(key.to_encoded_object_key()), "count": count}
                    for key, count in self._pin_counts.items()
                ]
            }

    def restore(self, state: Mapping[str, object]) -> None:
        """Replace the pin table with a captured one.

        The document is the coordinator's own, so values are taken as
        written.

        A document saved while pins were per group or per rank can hold
        several entries for one chunk. Entries for different groups were
        separate pin calls, so their counts add up; entries for different
        ranks were written by the same calls (one key per rank), so they
        load as the largest of their counts, not the sum.

        Args:
            state: A :meth:`capture` value, as decoded from the
                metadata document — see there for the shape; non-positive
                counts are dropped.
        """
        entries = cast("list[Mapping[str, object]]", state["entries"])
        counts_per_group: dict[tuple[ObjectKey, int], int] = {}
        for key, count in (_decode_pin(entry) for entry in entries):
            if count > 0:
                group = (_pinned_chunk_key(key), key.object_group_id)
                counts_per_group[group] = max(counts_per_group.get(group, 0), count)
        pin_counts: dict[ObjectKey, int] = {}
        for (chunk_key, _), count in counts_per_group.items():
            pin_counts[chunk_key] = pin_counts.get(chunk_key, 0) + count
        with self._lock:
            self._pin_counts = pin_counts

    # -- policy pins -----------------------------------------------------------

    def set_policy_pins(
        self, keys: Iterable[ObjectKey], pinned: bool, ttl_s: float | None = None
    ) -> None:
        """Pin or unpin ``keys``, not their chunks. Pin again renews the TTL.
        Unpin removes it regardless of TTL. Pin with ``ttl_s=None`` is kept
        until released.

        Args:
            keys: The keys to pin or unpin.
            pinned: True means pin, unpin otherwise.
            ttl_s: Seconds until the pin expires (unpinned).
        """
        with self._lock:
            now = self._clock()
            self._delete_expired_policy_pins(now)
            if not pinned:
                for key in keys:
                    self._policy_pin_deadlines.pop(key, None)
                return
            deadline = None if ttl_s is None else now + ttl_s
            for key in keys:
                self._policy_pin_deadlines[key] = deadline

    def policy_pins(self) -> dict[ObjectKey, float | None]:
        """Return the live policy pins and their deadlines on ``clock``."""
        with self._lock:
            self._delete_expired_policy_pins(self._clock())
            return dict(self._policy_pin_deadlines)

    # -- shared ----------------------------------------------------------------

    def is_pinned(self, key: ObjectKey) -> bool:
        """Whether a pin on ``key``'s chunk holds it."""
        with self._lock:
            return self._is_pinned(key, self._clock())

    def filter_unpinned(self, keys: list[ObjectKey]) -> list[ObjectKey]:
        """Return the subset of ``keys`` with no active L2 pin, in input order.

        Used by non-force delete to skip L2-pinned keys.
        """
        with self._lock:
            now = self._clock()
            return [key for key in keys if not self._is_pinned(key, now)]

    def drop_pins(self, keys: list[ObjectKey]) -> None:
        """Remove each key from the L2 pin set (used by force delete; idempotent)."""
        with self._lock:
            for key in keys:
                self._pin_counts.pop(_pinned_chunk_key(key), None)
                self._policy_pin_deadlines.pop(key, None)

    def _is_pinned(self, key: ObjectKey, now: float) -> bool:
        if _pinned_chunk_key(key) in self._pin_counts:
            return True
        if key not in self._policy_pin_deadlines:
            return False
        deadline = self._policy_pin_deadlines[key]
        return deadline is None or deadline > now

    def _delete_expired_policy_pins(self, now: float) -> None:
        """Drop the policy pins whose deadline has passed; caller holds the lock."""
        self._policy_pin_deadlines = {
            key: deadline
            for key, deadline in self._policy_pin_deadlines.items()
            if deadline is None or deadline > now
        }


def _decode_pin(entry: Mapping[str, object]) -> tuple[ObjectKey, int]:
    """Rebuild one pin from the form :meth:`capture` produced.

    Args:
        entry: One ``entries`` element of the pin section.

    Returns:
        The key and its pin count.
    """
    fields = cast("Mapping[str, object]", entry["key"])
    encoded = msgspec.convert(fields, type=EncodedObjectKey)
    return encoded.to_object_key(), cast(int, entry["count"])


def _pinned_chunk_key(key: ObjectKey) -> ObjectKey:
    """Return the key the pin table stores for ``key``'s chunk: its rank-0
    key in object group 0.

    A pin is on a chunk, which is stored once per rank and, with
    ``--separate-object-groups``, once per object group; one pin must cover
    them all, or eviction could take one share and leave the pinned chunk
    unusable. Keys of one world size are the same chunk, as the directory
    treats them for a delete; another world size is a different parallel
    setup's object and keeps its own pins.
    """
    world_size = ObjectKey.WorldSizeFromKVRank(key.kv_rank)
    kv_rank = ObjectKey.ComputeKVRank(world_size, 0, world_size, 0)
    if key.object_group_id == 0 and key.kv_rank == kv_rank:
        return key
    return replace(
        key, identity=replace(key.identity, object_group_id=0, kv_rank=kv_rank)
    )
