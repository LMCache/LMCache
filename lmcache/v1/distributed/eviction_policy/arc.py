# SPDX-License-Identifier: Apache-2.0
"""Adaptive Replacement Cache eviction policy for MP mode."""

# Standard
from collections.abc import Callable, Iterator
import itertools
import threading

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.eviction import EvictionPolicy
from lmcache.v1.distributed.internal_api import (
    EvictionAction,
    EvictionDestination,
)

_MISSING = object()


class ARCEvictionPolicy(EvictionPolicy):
    """Adaptive Replacement Cache policy for MP L1 and L2 eviction.

    Resident keys are split between ``T1`` (recent) and ``T2`` (frequent).
    ``B1`` and ``B2`` retain key-only history for policy-selected removals from
    ``T1`` and ``T2``. Recreating a key from ``B1`` grows the target size of
    ``T1``; recreating one from ``B2`` shrinks it.

    The MP eviction API requests a fraction of the currently tracked keys and
    does not expose a fixed entry capacity. The policy therefore uses the
    largest observed resident-key count as its entry capacity. This matches
    fixed-size KV chunks and fixed-slot adapters; it is not byte-weighted for
    adapters whose objects have different sizes.

    Unlike the request-coupled ``REPLACE(x)`` operation in the original ARC
    paper, MP asks the policy for pressure-driven eviction batches after writes
    have completed. Following vLLM's CPU-offload ARC variant, an equality at
    the adaptive boundary selects from ``T1`` (``len(T1) >= int(p)``). This
    gives MP a deterministic replacement rule without pretending that an
    eviction action is associated with one particular incoming key.

    Thread Safety:
        Every state transition is protected by one lock.
    """

    def __init__(
        self,
        default_destination: EvictionDestination = EvictionDestination.DISCARD,
    ) -> None:
        """Initialize an empty ARC policy.

        Args:
            default_destination: Destination used when no destination has been
                registered by an eviction controller.
        """
        self._lock = threading.Lock()
        self._t1: dict[ObjectKey, None] = {}
        self._t2: dict[ObjectKey, None] = {}
        self._b1: dict[ObjectKey, None] = {}
        self._b2: dict[ObjectKey, None] = {}
        self._resident_count = 0
        self._tracked_count = 0
        self._pending_admissions: set[ObjectKey] = set()
        self._pending_evictions: set[ObjectKey] = set()
        self._target_t1_size = 0.0
        self._capacity = 0
        self._destinations: list[EvictionDestination] = []
        self._default_destination = default_destination

    def register_eviction_destination(self, destination: EvictionDestination) -> None:
        """Register an eviction destination.

        Args:
            destination: Destination to use for returned eviction actions.
        """
        with self._lock:
            if destination not in self._destinations:
                self._destinations.append(destination)

    def on_keys_created(self, keys: list[ObjectKey]) -> None:
        """Track newly resident keys and apply ghost-history feedback.

        Existing resident keys are treated as accesses. Keys are processed in
        reverse request order so later suffix chunks remain earlier eviction
        candidates, matching the MP LRU policy.

        Args:
            keys: Keys that became resident after a completed write.
        """
        if not keys:
            return
        with self._lock:
            t1 = self._t1
            t2 = self._t2
            b1 = self._b1
            b2 = self._b2
            pending_evictions = self._pending_evictions
            pending_admissions = self._pending_admissions
            has_pending_evictions = bool(pending_evictions)
            has_pending_admissions = bool(pending_admissions)
            cap = self._capacity
            res = self._resident_count
            trk = self._tracked_count

            for key in reversed(keys):
                if has_pending_evictions:
                    pending_evictions.discard(key)
                if has_pending_admissions and key in pending_admissions:
                    pending_admissions.remove(key)
                    continue
                if key in t1:
                    del t1[key]
                    t2[key] = None
                elif key in t2:
                    del t2[key]
                    t2[key] = None
                elif key in b1:
                    self._target_t1_size = min(
                        cap,
                        self._target_t1_size + max(1.0, len(b2) / len(b1)),
                    )
                    del b1[key]
                    t2[key] = None
                    res += 1
                    if res > cap:
                        cap = res
                elif key in b2:
                    self._target_t1_size = max(
                        0.0,
                        self._target_t1_size - max(1.0, len(b1) / len(b2)),
                    )
                    del b2[key]
                    t2[key] = None
                    res += 1
                    if res > cap:
                        cap = res
                else:
                    t1[key] = None
                    res += 1
                    trk += 1
                    if res > cap:
                        cap = res

                if cap > 0 and ((b1 and len(t1) + len(b1) > cap) or trk > 2 * cap):
                    trk = self._trim_ghost_lists_inline(t1, b1, b2, cap, trk)

            self._capacity = cap
            self._resident_count = res
            self._tracked_count = trk

    def on_keys_reserved(self, keys: list[ObjectKey]) -> None:
        """Track reserved keys while preserving ARC ghost-hit promotion.

        Fresh reservations are placed in ``T1`` immediately so abandoned writes
        remain eligible for eviction, and a matching admission leaves them in
        ``T1``. Ghost hits from ``B1`` or ``B2`` apply target adaptation and
        promote to ``T2`` immediately; explicit touches also promote ``T1`` keys
        to ``T2``.

        Args:
            keys: Keys reserved for creation.
        """
        if not keys:
            return
        with self._lock:
            t1 = self._t1
            t2 = self._t2
            b1 = self._b1
            b2 = self._b2
            pending_evictions = self._pending_evictions
            pending_admissions = self._pending_admissions
            has_pending_evictions = bool(pending_evictions)
            cap = self._capacity
            res = self._resident_count
            trk = self._tracked_count

            for key in reversed(keys):
                if has_pending_evictions:
                    pending_evictions.discard(key)
                pending_admissions.add(key)
                if key in t2:
                    del t2[key]
                    t2[key] = None
                elif key in b1:
                    self._target_t1_size = min(
                        cap,
                        self._target_t1_size + max(1.0, len(b2) / len(b1)),
                    )
                    del b1[key]
                    t2[key] = None
                    res += 1
                    if res > cap:
                        cap = res
                elif key in b2:
                    self._target_t1_size = max(
                        0.0,
                        self._target_t1_size - max(1.0, len(b1) / len(b2)),
                    )
                    del b2[key]
                    t2[key] = None
                    res += 1
                    if res > cap:
                        cap = res
                else:
                    if t1.pop(key, _MISSING) is _MISSING:
                        res += 1
                        trk += 1
                        if res > cap:
                            cap = res
                    t1[key] = None

                if cap > 0 and ((b1 and len(t1) + len(b1) > cap) or trk > 2 * cap):
                    trk = self._trim_ghost_lists_inline(t1, b1, b2, cap, trk)

            self._capacity = cap
            self._resident_count = res
            self._tracked_count = trk

    def on_keys_touched(self, keys: list[ObjectKey]) -> None:
        """Promote touched resident keys to the frequent list.

        Args:
            keys: Resident keys that were accessed.
        """
        if not keys:
            return
        with self._lock:
            t1 = self._t1
            t2 = self._t2
            for key in reversed(keys):
                if key in t2:
                    del t2[key]
                    t2[key] = None
                elif key in t1:
                    del t1[key]
                    t2[key] = None

    def on_keys_removed(self, keys: list[ObjectKey]) -> None:
        """Apply completed removals to resident and ghost state.

        A key returned by the most recent eviction decision enters the ghost
        list corresponding to its resident list. Other removals are explicit
        lifecycle operations and are forgotten without creating ARC feedback.

        Args:
            keys: Keys confirmed deleted by the L1 manager or L2 adapter.
        """
        if not keys:
            return
        with self._lock:
            t1 = self._t1
            t2 = self._t2
            b1 = self._b1
            b2 = self._b2
            pending_evictions = self._pending_evictions
            pending_admissions = self._pending_admissions
            has_pending_evictions = bool(pending_evictions)
            has_pending_admissions = bool(pending_admissions)
            res = self._resident_count
            trk = self._tracked_count

            for key in keys:
                if has_pending_evictions and key in pending_evictions:
                    pending_evictions.remove(key)
                    if key in t1:
                        del t1[key]
                        b1[key] = None
                        res -= 1
                    elif key in t2:
                        del t2[key]
                        b2[key] = None
                        res -= 1
                elif key in t1:
                    del t1[key]
                    res -= 1
                    trk -= 1
                elif key in t2:
                    del t2[key]
                    res -= 1
                    trk -= 1
                elif key in b1:
                    del b1[key]
                    trk -= 1
                elif key in b2:
                    del b2[key]
                    trk -= 1
                if has_pending_admissions:
                    pending_admissions.discard(key)

            cap = self._capacity
            if cap > 0 and ((b1 and len(t1) + len(b1) > cap) or trk > 2 * cap):
                trk = self._trim_ghost_lists_inline(t1, b1, b2, cap, trk)
            self._resident_count = res
            self._tracked_count = trk

    def get_eviction_actions(
        self,
        expected_ratio: float,
        key_eligible_filter: Callable[[ObjectKey], bool] | None = None,
        cache_salt: str | None = None,
    ) -> list[EvictionAction]:
        """Choose ARC victims for a pressure-driven MP eviction cycle.

        Args:
            expected_ratio: Approximate fraction of resident keys to evict,
                clamped to ``[0.0, 1.0]``.
            key_eligible_filter: Optional predicate used to skip locked or
                otherwise ineligible keys.
            cache_salt: Ignored because ARC is a global, non-isolated policy.

        Returns:
            Zero or one eviction action containing eligible keys in ARC victim
            order. A positive ratio selects at least one key when possible.
        """
        del cache_salt
        with self._lock:
            resident_size = self._resident_count
            if resident_size == 0:
                return []

            expected_ratio = max(0.0, min(1.0, expected_ratio))
            target_count = int(resident_size * expected_ratio)
            if expected_ratio > 0 and target_count == 0:
                target_count = 1
            if target_count == 0:
                return []

            self._capacity = max(self._capacity, resident_size)
            self._target_t1_size = min(self._target_t1_size, self._capacity)
            if self._tracked_count > 2 * self._capacity:
                self._tracked_count = self._trim_ghost_lists_inline(
                    self._t1, self._b1, self._b2, self._capacity, self._tracked_count
                )

            virtual_t1_size = len(self._t1)
            t1_iter = iter(self._t1)
            t2_iter = iter(self._t2)
            t2_empty = not self._t2

            if key_eligible_filter is None:
                victims = self._select_unfiltered(
                    t1_iter, t2_iter, t2_empty, virtual_t1_size, target_count
                )
            else:
                victims = self._select_filtered(
                    t1_iter,
                    t2_iter,
                    t2_empty,
                    virtual_t1_size,
                    target_count,
                    key_eligible_filter,
                )

            if not victims:
                return []

            # A later on_keys_removed callback confirms which requested
            # deletions succeeded before those keys enter ghost history.
            self._pending_evictions.update(victims)
            destination = (
                self._destinations[0]
                if self._destinations
                else self._default_destination
            )
            return [EvictionAction(keys=victims, destination=destination)]

    def get_num_tracked_keys(self) -> int:
        """Return the number of resident keys, excluding ghost history."""
        with self._lock:
            return self._resident_count

    def get_debug_state(self) -> dict[str, object]:
        """Return a copy of ARC state for tests and diagnostics."""
        with self._lock:
            return {
                "t1": list(self._t1),
                "t2": list(self._t2),
                "b1": list(self._b1),
                "b2": list(self._b2),
                "capacity": self._capacity,
                "target_t1_size": self._target_t1_size,
            }

    def _select_unfiltered(
        self,
        t1_iter: Iterator[ObjectKey],
        t2_iter: Iterator[ObjectKey],
        t2_empty: bool,
        virtual_t1_size: int,
        target_count: int,
    ) -> list[ObjectKey]:
        """Select up to ``target_count`` victims in bulk when no filter is set."""
        victims: list[ObjectKey] = []
        need = target_count
        target_t1 = int(self._target_t1_size)
        if virtual_t1_size > 0 and virtual_t1_size >= target_t1 and need > 0:
            take = min(need, virtual_t1_size - target_t1 + 1)
            victims.extend(itertools.islice(t1_iter, take))
            need = target_count - len(victims)
        if need > 0 and not t2_empty:
            victims.extend(itertools.islice(t2_iter, need))
            need = target_count - len(victims)
        if need > 0 and virtual_t1_size > 0:
            victims.extend(itertools.islice(t1_iter, need))
        return victims

    def _select_filtered(
        self,
        t1_iter: Iterator[ObjectKey],
        t2_iter: Iterator[ObjectKey],
        t2_empty: bool,
        virtual_t1_size: int,
        target_count: int,
        key_eligible_filter: Callable[[ObjectKey], bool],
    ) -> list[ObjectKey]:
        """Select eligible victims while preserving the T1/T2 adaptive boundary."""
        victims: list[ObjectKey] = []
        target_t1 = int(self._target_t1_size)
        while len(victims) < target_count:
            candidate: ObjectKey | None = None
            if virtual_t1_size >= target_t1:
                for key in t1_iter:
                    if key_eligible_filter(key):
                        candidate = key
                        break
                if candidate is not None:
                    virtual_t1_size -= 1
            if candidate is None and not t2_empty:
                for key in t2_iter:
                    if key_eligible_filter(key):
                        candidate = key
                        break
            if candidate is None:
                for key in t1_iter:
                    if key_eligible_filter(key):
                        candidate = key
                        break
                if candidate is not None:
                    virtual_t1_size -= 1
            if candidate is None:
                break
            victims.append(candidate)
        return victims

    @staticmethod
    def _trim_ghost_lists_inline(
        t1: dict[ObjectKey, None],
        b1: dict[ObjectKey, None],
        b2: dict[ObjectKey, None],
        capacity: int,
        tracked_count: int,
    ) -> int:
        """Pop oldest ghost entries until ARC ghost bounds hold."""
        if capacity <= 0:
            return tracked_count

        while b1 and len(t1) + len(b1) > capacity:
            del b1[next(iter(b1))]
            tracked_count -= 1

        limit = 2 * capacity
        while tracked_count > limit:
            if b2:
                del b2[next(iter(b2))]
                tracked_count -= 1
            elif b1:
                del b1[next(iter(b1))]
                tracked_count -= 1
            else:
                break
        return tracked_count
