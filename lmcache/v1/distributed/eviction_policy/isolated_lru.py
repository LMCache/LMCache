# SPDX-License-Identifier: Apache-2.0
"""
IsolatedLRU (per-``cache_salt`` LRU) eviction policy.

Unlike :class:`LRUEvictionPolicy` which maintains a single global LRU
list, this policy keeps one LRU list per ``cache_salt`` and uses
``support_isolation=True`` so the L2 eviction controller can scope
eviction to a specific salt via the ``cache_salt`` argument to
``get_eviction_actions``.

Combined with :class:`QuotaManager`, this lets the controller evict
only the over-quota ``cache_salt``'s keys while leaving other salts'
cached data untouched.
"""

# Future
from __future__ import annotations

# Standard
from collections import OrderedDict
from collections.abc import Callable, Mapping
from numbers import Real
import math
import threading

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.eviction import EvictionPolicy
from lmcache.v1.distributed.internal_api import (
    EvictionAction,
    EvictionDestination,
)
from lmcache.v1.mp_coordinator.persistence.durable_component import (
    DurableComponent,
    PersistenceType,
)
from lmcache.v1.mp_coordinator.utils.encoding import decode_key, encode_key


def _clamp_expected_ratio(expected_ratio: float) -> float:
    """Validate ``expected_ratio`` as a finite real number and clamp to [0, 1]."""
    if isinstance(expected_ratio, bool) or not isinstance(expected_ratio, Real):
        raise ValueError(
            f"expected_ratio must be a finite real number, got {expected_ratio!r}"
        )
    if not isinstance(expected_ratio, int):
        try:
            is_finite = math.isfinite(expected_ratio)
        except OverflowError:
            is_finite = True
        if not is_finite:
            raise ValueError(
                f"expected_ratio must be a finite real number, got {expected_ratio!r}"
            )
    return float(max(0.0, min(1.0, expected_ratio)))


class IsolatedLRUEvictionPolicy(EvictionPolicy, DurableComponent):
    """Per-``cache_salt`` LRU eviction policy.

    Maintains one ``OrderedDict`` per ``cache_salt`` (keyed by
    ``ObjectKey``). New and touched keys move to the end of their
    bucket's ordering; least-recently-used keys stay at the front and
    are evicted first.

    Thread-safety: every public method holds a single lock so bucket
    dicts cannot be mutated concurrently.
    """

    @property
    def support_isolation(self) -> bool:
        return True

    def __init__(
        self,
        default_destination: EvictionDestination = EvictionDestination.DISCARD,
        section_name: str = "lru_order",
    ):
        """Args:
        default_destination: Where victims go when no destination is
            registered.
        section_name: Name of this policy's section in a durable
            checkpoint. A coordinator keeps one ordering per enforced
            tier, and two sections cannot share a name.
        """
        self._section_name = section_name
        self._lock = threading.Lock()
        # cache_salt -> ordered {ObjectKey: None} (oldest first).
        self._per_salt_order: dict[str, OrderedDict[ObjectKey, None]] = {}
        # Registered destinations (first one wins if any are registered,
        # matching LRUEvictionPolicy semantics).
        self._destinations: list[EvictionDestination] = []
        self._default_destination = default_destination

    def register_eviction_destination(self, destination: EvictionDestination) -> None:
        with self._lock:
            if destination not in self._destinations:
                self._destinations.append(destination)

    def on_keys_created(self, keys: list[ObjectKey]) -> None:
        if not keys:
            return
        with self._lock:
            # Same prefix-match ordering rationale as ``LRUEvictionPolicy``:
            # later keys in a request should be evicted first, so we
            # insert in reverse to place the final key at the LRU head.
            for key in reversed(keys):
                order = self._per_salt_order.get(key.cache_salt)
                if order is None:
                    order = OrderedDict()
                    self._per_salt_order[key.cache_salt] = order
                if key in order:
                    order.move_to_end(key)
                else:
                    order[key] = None

    def on_keys_touched(self, keys: list[ObjectKey]) -> None:
        if not keys:
            return
        with self._lock:
            for key in reversed(keys):
                order = self._per_salt_order.get(key.cache_salt)
                if order is not None and key in order:
                    order.move_to_end(key)

    def on_keys_removed(self, keys: list[ObjectKey]) -> None:
        if not keys:
            return
        with self._lock:
            for key in keys:
                order = self._per_salt_order.get(key.cache_salt)
                if order is None:
                    continue
                order.pop(key, None)
                if not order:
                    # Drop the empty bucket so ``list``/iteration
                    # snapshots stay compact.
                    del self._per_salt_order[key.cache_salt]

    def get_eviction_actions(
        self,
        expected_ratio: float,
        key_eligible_filter: Callable[[ObjectKey], bool] | None = None,
        cache_salt: str | None = None,
    ) -> list[EvictionAction]:
        """Select victims in LRU order, scoped to a single ``cache_salt``.

        IsolatedLRU is "isolated only" by contract — callers must pass a
        concrete ``cache_salt``. The base interface keeps ``cache_salt``
        optional for compatibility with non-isolated policies; passing
        ``None`` here raises ``ValueError`` rather than silently
        falling back to a global pool.

        Args:
            expected_ratio: Fraction of the candidate pool to evict,
                clamped to ``[0.0, 1.0]``. If the ratio rounds down to
                zero and the pool is non-empty, at least one key is
                returned (matches ``LRUEvictionPolicy``).
            key_eligible_filter: Optional predicate — keys failing the
                filter (e.g. locked) are skipped.
            cache_salt: The salt whose bucket to evict from. Required.

        Returns:
            A list with at most one ``EvictionAction`` (one per
            destination — IsolatedLRU has a single destination, so the
            list is either empty or length 1). Empty when nothing is
            available to evict under the current filter / ratio.

        Raises:
            ValueError: If ``cache_salt`` is ``None``, or if ``expected_ratio``
                is boolean, non-finite (``NaN`` / ``Inf``), or not a real number.

        Notes:
            Selection holds the policy lock and scans only until enough
            eligible keys are found. Temporary storage is proportional to
            the returned victims, rather than the entire salt's bucket.
        """
        if cache_salt is None:
            raise ValueError(
                "IsolatedLRUEvictionPolicy.get_eviction_actions requires "
                "cache_salt; this policy is per-bucket and has no global "
                "eviction path."
            )
        clamped_ratio = _clamp_expected_ratio(expected_ratio)
        with self._lock:
            order = self._per_salt_order.get(cache_salt)

            if not order:
                return []

            target_count = int(len(order) * clamped_ratio)
            if clamped_ratio > 0 and target_count == 0:
                target_count = 1
            if target_count == 0:
                return []

            keys_to_evict: list[ObjectKey] = []
            # Every bucket mutation takes this lock, so iteration needs no snapshot.
            for key in order:
                if key_eligible_filter is not None and not key_eligible_filter(key):
                    continue
                keys_to_evict.append(key)
                if len(keys_to_evict) >= target_count:
                    break

            if not keys_to_evict:
                return []

            destination = self._default_destination
            if self._destinations:
                destination = self._destinations[0]

            return [EvictionAction(keys=keys_to_evict, destination=destination)]

    # =========================================================================
    # Methods below are NOT part of the EvictionPolicy interface.
    # They are provided for testing and debugging purposes only.
    # =========================================================================

    def get_num_tracked_keys(self, cache_salt: str | None = None) -> int:
        """Number of tracked keys, optionally scoped to one bucket."""
        with self._lock:
            if cache_salt is not None:
                order = self._per_salt_order.get(cache_salt)
                return len(order) if order is not None else 0
            return sum(len(o) for o in self._per_salt_order.values())

    def get_tracked_salts(self) -> list[str]:
        """Return the set of cache_salts with at least one tracked key."""
        with self._lock:
            return list(self._per_salt_order.keys())

    @property
    def persistence_type(self) -> PersistenceType:
        """The ordering is derived from the event stream, so it rides with
        the directory checkpoint."""
        return PersistenceType.CHECKPOINT

    @property
    def name(self) -> str:
        """Name of this policy's section in a durable checkpoint."""
        return self._section_name

    def capture(self) -> Mapping[str, object]:
        """Return each bucket's eviction order, least-recently-used first.

        The ordering *is* the state: recency lives in position, not in a
        timestamp, so nothing outside this policy can reconstruct it.

        Returns:
            ``{"buckets": {cache_salt: [key, ...]}}``, each list in
            eviction order.
        """
        with self._lock:
            return {
                "buckets": {
                    cache_salt: [encode_key(key) for key in order]
                    for cache_salt, order in self._per_salt_order.items()
                }
            }

    def restore(self, state: Mapping[str, object]) -> None:
        """Replace every bucket's ordering with a captured one.

        Call once at startup, after whatever rebuilt the keys themselves —
        this replaces their ordering rather than merging into it.

        Args:
            state: A :meth:`capture` value, as decoded from the
                checkpoint holding it.

        Raises:
            ValueError: If ``state`` does not have the expected checkpoint
                structure.
        """
        if not isinstance(state, Mapping):
            raise ValueError("IsolatedLRU checkpoint state must be a mapping")
        buckets = state.get("buckets")
        if not isinstance(buckets, Mapping):
            raise ValueError("IsolatedLRU checkpoint 'buckets' must be a mapping")
        restored: dict[str, OrderedDict[ObjectKey, None]] = {}
        for cache_salt, ordered in buckets.items():
            if not isinstance(cache_salt, str):
                raise ValueError("IsolatedLRU checkpoint bucket key must be a string")
            if not isinstance(ordered, list):
                raise ValueError("IsolatedLRU checkpoint bucket entries must be a list")
            if not ordered:
                continue
            restored[cache_salt] = OrderedDict(
                (decode_key(encoded), None) for encoded in ordered
            )
        with self._lock:
            self._per_salt_order = restored


# -- Internals ----------------------------------------------------------------
