# SPDX-License-Identifier: Apache-2.0
"""S3-FIFO (Simple, Scalable, Scan-resistant FIFO) eviction policy for MP mode."""

# Future
from __future__ import annotations

# Standard
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator, Mapping
import math
import threading

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.eviction import EvictionPolicy
from lmcache.v1.distributed.internal_api import (
    EvictionAction,
    EvictionDestination,
)
from lmcache.v1.mp_coordinator.persistence.durable_component import PersistenceType
from lmcache.v1.mp_coordinator.utils.encoding import decode_key, encode_key

_MAX_FREQ = 3


def _validate_small_queue_ratio(ratio: float) -> float:
    """Validate that ``small_queue_ratio`` is a finite float in ``(0.0, 1.0)``."""
    if (
        isinstance(ratio, bool)
        or not isinstance(ratio, (int, float))
        or not math.isfinite(ratio)
        or not (0.0 < float(ratio) < 1.0)
    ):
        raise ValueError(
            "small_queue_ratio must be a finite number strictly between 0.0 and 1.0, "
            f"got {ratio!r}"
        )
    return float(ratio)


def _decode_queue_entries(
    raw: object,
    queue_name: str,
) -> OrderedDict[ObjectKey, int]:
    """Decode serialized ``[[encoded_key, freq], ...]`` entries into an OrderedDict."""
    if not isinstance(raw, list):
        raise ValueError(f"{queue_name} must be a list of [key, freq] pairs")
    queue: OrderedDict[ObjectKey, int] = OrderedDict()
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(
                f"Each entry in {queue_name} must be a [key, freq] pair, got {item!r}"
            )
        encoded_key, freq = item
        if isinstance(freq, bool) or not isinstance(freq, int) or freq < 0:
            raise ValueError(
                f"Frequency in {queue_name} must be a non-negative int, got {freq!r}"
            )
        queue[decode_key(encoded_key)] = min(_MAX_FREQ, freq)
    return queue


class S3FIFOEvictionPolicy(EvictionPolicy):
    """S3-FIFO eviction policy for MP L1 and L2 caches.

    Follows the SOSP'23 S3-FIFO algorithm (Yang et al., *FIFO Queues are All
    You Need for Cache Eviction*) adapted to LMCache MP's pressure-driven
    batch eviction contract.

    Resident keys are partitioned across two FIFO queues with 2-bit saturating
    access-frequency counters (``0..3``):

    - ``small`` (probation queue, default 10% of observed capacity): receives
      newly inserted cold keys. During eviction, keys with ``freq > 0`` are
      promoted to the tail of ``main`` with ``freq = 0``, while keys with
      ``freq == 0`` are selected as victims and—once removal is confirmed via
      :meth:`on_keys_removed`—recorded in the key-only ``ghost`` FIFO queue.
    - ``main`` (protected queue, remaining ~90%): receives keys promoted from
      ``small`` or readmitted on a ``ghost`` hit. During eviction, keys with
      ``freq > 0`` receive a second chance (``freq`` decremented by 1 and
      re-queued at the tail of ``main``), while keys with ``freq == 0`` are
      selected as victims without entering ``ghost``.
    - ``ghost`` (key-only FIFO history, bounded to the ``main`` capacity
      share): remembers keys recently evicted from ``small`` so recurring
      prefixes bypass probation and enter ``main`` directly. No KV tensor data
      is retained in ``ghost``.

    Hit-path updates (:meth:`on_keys_touched`) only increment a saturating
    integer counter in O(1) without reordering queues.

    This is a global, non-isolated policy (``support_isolation`` is ``False``).

    Thread Safety:
        Every public method acquires a single lock to keep all internal queues
        and lifecycle sets consistent under concurrent access.
    """

    def __init__(
        self,
        default_destination: EvictionDestination = EvictionDestination.DISCARD,
        small_queue_ratio: float = 0.1,
        section_name: str = "s3fifo_state",
    ) -> None:
        """Initialize an empty S3-FIFO eviction policy.

        Args:
            default_destination: Destination used when no destination has been
                registered by an eviction controller.
            small_queue_ratio: Target fraction of observed resident capacity
                allocated to the small probation queue. Must be strictly
                between ``0.0`` and ``1.0`` (default ``0.1``).
            section_name: Name of this policy's section in a durable
                checkpoint.

        Raises:
            ValueError: If ``small_queue_ratio`` is not a finite number
                strictly between ``0.0`` and ``1.0``.
        """
        self._small_queue_ratio = _validate_small_queue_ratio(small_queue_ratio)
        self._section_name = section_name
        self._lock = threading.Lock()
        self._small: OrderedDict[ObjectKey, int] = OrderedDict()
        self._main: OrderedDict[ObjectKey, int] = OrderedDict()
        self._ghost: OrderedDict[ObjectKey, None] = OrderedDict()
        self._pending_admissions: set[ObjectKey] = set()
        self._pending_evictions: set[ObjectKey] = set()
        self._capacity = 0
        self._destinations: list[EvictionDestination] = []
        self._default_destination = default_destination

    @property
    def persistence_type(self) -> PersistenceType:
        """The queue ordering and counters ride with the durable checkpoint."""
        return PersistenceType.CHECKPOINT

    @property
    def name(self) -> str:
        """Name of this policy's section in a durable checkpoint."""
        return self._section_name

    def register_eviction_destination(self, destination: EvictionDestination) -> None:
        """Register an eviction destination.

        Args:
            destination: Destination to use for returned eviction actions.
        """
        with self._lock:
            if destination not in self._destinations:
                self._destinations.append(destination)

    def on_keys_reserved(self, keys: list[ObjectKey]) -> None:
        """Track reserved keys without counting write completion as a hit.

        Keys are processed in reverse request order so later suffix chunks sit
        closer to the eviction head than earlier prefix chunks. A key present
        in ``ghost`` is admitted directly into ``main``; otherwise a new key
        enters ``small`` with frequency ``0``. A subsequent
        :meth:`on_keys_created` notification for the same key consumes the
        pending-admission marker without incrementing its frequency counter.

        Args:
            keys: Keys reserved for creation.
        """
        if not keys:
            return
        with self._lock:
            for key in reversed(keys):
                self._pending_evictions.discard(key)
                self._pending_admissions.add(key)
                if key in self._small or key in self._main:
                    continue
                if key in self._ghost:
                    del self._ghost[key]
                    self._main[key] = 0
                else:
                    self._small[key] = 0
                self._capacity = max(self._capacity, self._resident_size())
            self._trim_ghost()

    def on_keys_created(self, keys: list[ObjectKey]) -> None:
        """Track newly resident keys or confirm prior reservations.

        Keys are processed in reverse request order so later suffix chunks are
        evicted before earlier prefix chunks. A key with a pending reservation
        marker from :meth:`on_keys_reserved` is confirmed without incrementing
        its frequency. Already-resident keys without a pending marker increment
        their saturating frequency counter. Keys present in ``ghost`` are
        admitted directly into ``main``; brand-new keys enter ``small``.

        Args:
            keys: Keys that became resident after a completed write or store.
        """
        if not keys:
            return
        with self._lock:
            for key in reversed(keys):
                self._pending_evictions.discard(key)
                if key in self._pending_admissions:
                    self._pending_admissions.remove(key)
                    continue
                if key in self._small:
                    self._small[key] = min(_MAX_FREQ, self._small[key] + 1)
                elif key in self._main:
                    self._main[key] = min(_MAX_FREQ, self._main[key] + 1)
                elif key in self._ghost:
                    del self._ghost[key]
                    self._main[key] = 0
                else:
                    self._small[key] = 0
                self._capacity = max(self._capacity, self._resident_size())
            self._trim_ghost()

    def on_keys_touched(self, keys: list[ObjectKey]) -> None:
        """Increment the saturating frequency counter for accessed keys.

        Unknown keys are ignored safely. Does not reorder queues.

        Args:
            keys: Resident keys that were accessed.
        """
        if not keys:
            return
        with self._lock:
            for key in keys:
                if key in self._small:
                    self._small[key] = min(_MAX_FREQ, self._small[key] + 1)
                elif key in self._main:
                    self._main[key] = min(_MAX_FREQ, self._main[key] + 1)

    def on_keys_removed(self, keys: list[ObjectKey]) -> None:
        """Apply confirmed removals to resident and ghost state.

        A key removed from ``small`` that was previously selected by
        :meth:`get_eviction_actions` is recorded in ``ghost``. Keys evicted
        from ``main`` and explicit non-eviction removals are removed without
        entering ``ghost``.

        Args:
            keys: Keys confirmed deleted by the L1 manager or L2 adapter.
        """
        if not keys:
            return
        with self._lock:
            for key in keys:
                was_pending_eviction = key in self._pending_evictions
                self._pending_evictions.discard(key)
                self._pending_admissions.discard(key)
                if key in self._small:
                    del self._small[key]
                    if was_pending_eviction:
                        self._ghost[key] = None
                elif key in self._main:
                    del self._main[key]
                elif not was_pending_eviction:
                    self._ghost.pop(key, None)
            self._trim_ghost()

    def get_eviction_actions(
        self,
        expected_ratio: float,
        key_eligible_filter: Callable[[ObjectKey], bool] | None = None,
        cache_salt: str | None = None,
    ) -> list[EvictionAction]:
        """Select S3-FIFO victims for a pressure-driven MP eviction cycle.

        Args:
            expected_ratio: Approximate fraction of resident keys to evict,
                clamped to ``[0.0, 1.0]``. A positive ratio selects at least
                one eligible key when available.
            key_eligible_filter: Optional predicate returning ``True`` for
                evictable keys and ``False`` for locked or pinned keys that
                must be skipped.
            cache_salt: Ignored because S3-FIFO is a global, non-isolated
                policy.

        Returns:
            Zero or one :class:`EvictionAction` containing eligible victims in
            S3-FIFO selection order. Selected keys remain tracked as resident
            until :meth:`on_keys_removed` confirms deletion.
        """
        del cache_salt
        with self._lock:
            resident_size = self._resident_size()
            if resident_size == 0:
                return []

            expected_ratio = max(0.0, min(1.0, expected_ratio))
            target_count = int(resident_size * expected_ratio)
            if expected_ratio > 0 and target_count == 0:
                target_count = 1
            if target_count == 0:
                return []

            self._capacity = max(self._capacity, resident_size)
            self._trim_ghost()

            small_target = self._small_target_size()
            small_iter = iter(tuple(self._small))
            main_candidates: deque[ObjectKey] = deque(self._main)
            selected: set[ObjectKey] = set()
            victims: list[ObjectKey] = []
            virtual_small = len(self._small)
            virtual_main = len(self._main)

            while len(victims) < target_count:
                candidate: ObjectKey | None = None
                if virtual_small >= small_target or virtual_main == 0:
                    candidate, promoted = self._select_from_small(
                        small_iter,
                        main_candidates,
                        selected,
                        key_eligible_filter,
                    )
                    virtual_small -= promoted
                    virtual_main += promoted
                    if candidate is not None:
                        virtual_small -= 1

                if candidate is None:
                    candidate = self._select_from_main(
                        main_candidates, selected, key_eligible_filter
                    )
                    if candidate is not None:
                        virtual_main -= 1

                if candidate is None:
                    candidate, promoted = self._select_from_small(
                        small_iter,
                        main_candidates,
                        selected,
                        key_eligible_filter,
                    )
                    virtual_small -= promoted
                    virtual_main += promoted
                    if candidate is not None:
                        virtual_small -= 1

                if candidate is None:
                    break

                selected.add(candidate)
                victims.append(candidate)

            if not victims:
                return []

            # A later on_keys_removed callback confirms which requested
            # deletions succeeded before small-queue victims enter ghost.
            self._pending_evictions.update(victims)
            destination = (
                self._destinations[0]
                if self._destinations
                else self._default_destination
            )
            return [EvictionAction(keys=victims, destination=destination)]

    def capture(self) -> Mapping[str, object]:
        """Serialize queue orderings, frequency counters, ghost keys, and capacity.

        Returns:
            Checkpoint-serializable mapping (compatible with ``msgspec.msgpack``).
        """
        with self._lock:
            return {
                "small": [[encode_key(key), freq] for key, freq in self._small.items()],
                "main": [[encode_key(key), freq] for key, freq in self._main.items()],
                "ghost": [encode_key(key) for key in self._ghost],
                "capacity": self._capacity,
            }

    def restore(self, state: Mapping[str, object]) -> None:
        """Restore queue orderings, frequency counters, ghost keys, and capacity.

        Args:
            state: A mapping previously returned by :meth:`capture`.

        Raises:
            KeyError: If required keys are missing from ``state``.
            ValueError: If ``state`` contains malformed entries.
        """
        raw_small = state["small"]
        raw_main = state["main"]
        raw_ghost = state["ghost"]
        raw_capacity = state["capacity"]

        if (
            isinstance(raw_capacity, bool)
            or not isinstance(raw_capacity, int)
            or raw_capacity < 0
        ):
            raise ValueError(
                f"capacity must be a non-negative integer, got {raw_capacity!r}"
            )
        if not isinstance(raw_ghost, list):
            raise ValueError("ghost must be a list of encoded keys")

        small = _decode_queue_entries(raw_small, "small")
        main = _decode_queue_entries(raw_main, "main")
        ghost: OrderedDict[ObjectKey, None] = OrderedDict(
            (decode_key(encoded), None) for encoded in raw_ghost
        )

        # Ensure queues remain pairwise disjoint if a checkpoint has duplicates.
        for key in main:
            small.pop(key, None)
            ghost.pop(key, None)
        for key in small:
            ghost.pop(key, None)

        with self._lock:
            self._small = small
            self._main = main
            self._ghost = ghost
            self._pending_admissions.clear()
            self._pending_evictions.clear()
            self._capacity = max(raw_capacity, self._resident_size())
            self._trim_ghost()

    def get_num_tracked_keys(self) -> int:
        """Return the number of resident keys across ``small`` and ``main``."""
        with self._lock:
            return self._resident_size()

    def get_debug_state(self) -> dict[str, object]:
        """Return a snapshot copy of S3-FIFO state for tests and diagnostics."""
        with self._lock:
            return {
                "small": list(self._small),
                "small_freqs": dict(self._small),
                "main": list(self._main),
                "main_freqs": dict(self._main),
                "ghost": list(self._ghost),
                "capacity": self._capacity,
                "small_queue_ratio": self._small_queue_ratio,
            }

    def _select_from_small(
        self,
        small_iter: Iterator[ObjectKey],
        main_candidates: deque[ObjectKey],
        selected: set[ObjectKey],
        key_eligible_filter: Callable[[ObjectKey], bool] | None,
    ) -> tuple[ObjectKey | None, int]:
        """Advance through ``small``, promoting hot keys and returning a victim."""
        promoted = 0
        for key in small_iter:
            if key in selected or key not in self._small:
                continue
            freq = self._small[key]
            if freq > 0:
                del self._small[key]
                self._main[key] = 0
                main_candidates.append(key)
                promoted += 1
                continue
            if key_eligible_filter is not None and not key_eligible_filter(key):
                continue
            return key, promoted
        return None, promoted

    def _select_from_main(
        self,
        main_candidates: deque[ObjectKey],
        selected: set[ObjectKey],
        key_eligible_filter: Callable[[ObjectKey], bool] | None,
    ) -> ObjectKey | None:
        """Advance through ``main``, applying second chances and returning a victim."""
        while main_candidates:
            key = main_candidates.popleft()
            if key in selected or key not in self._main:
                continue
            freq = self._main[key]
            if freq > 0:
                self._main[key] = freq - 1
                self._main.move_to_end(key)
                main_candidates.append(key)
                continue
            if key_eligible_filter is not None and not key_eligible_filter(key):
                continue
            return key
        return None

    def _resident_size(self) -> int:
        return len(self._small) + len(self._main)

    def _small_target_size(self) -> int:
        if self._capacity <= 0:
            return 0
        return max(1, int(self._capacity * self._small_queue_ratio))

    def _ghost_limit(self) -> int:
        if self._capacity <= 0:
            return 0
        return max(1, self._capacity - self._small_target_size())

    def _trim_ghost(self) -> None:
        limit = self._ghost_limit()
        while len(self._ghost) > limit:
            self._ghost.popitem(last=False)
