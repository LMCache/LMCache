# SPDX-License-Identifier: Apache-2.0
"""Bounded, load-free lookup attempts while prefetch admission is blocked."""

# Standard
from collections import deque
from collections.abc import Iterable
import threading
import time

# First Party
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryResidency,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.internal_api import L1ManagerInterface

_Item = tuple[int, PrefetchTaskSpec]


class _PrefetchAdmission:
    """Give each blocked normal request one chance to finish without a load.

    The loop owns the queue and the single probe slot. The checked prefix
    stays in FIFO order and is never probed again on timer wakeups. L1
    notifications and inline L1-only requests can arrive on other threads.
    """

    def __init__(
        self, pending: deque[_Item], managers: Iterable[L1ManagerInterface]
    ) -> None:
        self._pending = pending
        self._checked = 0
        self._probe: _Item | None = None
        self._managers = {
            m.l1_manager_id: m
            for m in managers
            if m.get_memory_tags().residency is not MemoryResidency.SHADOW
        }
        # A store also reserves reads. Only a prefetch charge proves that
        # sharing a read will not consume more of the watermark.
        self._pins: dict[ObjectKey, tuple[L1ManagerId, float]] = {}
        self._pins_lock = threading.Lock()

    def take(self, queue: deque[_Item], admitted: bool, idle: bool) -> _Item | None:
        """Preserve HIGH priority and the order of requests needing a budget."""
        if queue is not self._pending:
            return queue.popleft() if admitted else None
        if self._probe is not None:
            return None
        if admitted:
            self._checked = max(0, self._checked - 1)
            return queue.popleft()
        if not idle:
            return None

        # An evictable resident would need a new pin. Recheck ownership
        # after reservation because store readers also prevent eviction.
        while self._checked < len(queue):
            item = queue[self._checked]
            spec = item[1]
            if any(
                manager.is_key_evictable(key)
                for manager in self._managers.values()
                if spec.allowed_l1_memory_tags is None
                or manager.get_memory_tags() in spec.allowed_l1_memory_tags
                for row in spec.key_groups
                for key in row.keys
            ):
                self._checked += 1
                continue
            del queue[self._checked]
            self._probe = item
            return item
        return None

    def probing(self, request_id: int) -> bool:
        """Return whether this request must finish without a new charge."""
        return self._probe is not None and self._probe[0] == request_id

    def track(
        self,
        request_id: int,
        manager: L1ManagerInterface,
        keys: list[ObjectKey],
        started: float,
    ) -> bool:
        """Charge regular reads. Probes may only renew an existing charge.

        A read TTL can lapse without notifying the listener. Use the time
        before reservation, rounded down like the native lock's millisecond
        clock, as a conservative lower bound for the renewed deadline.
        """
        probe = self.probing(request_id)
        if not probe:
            manager.track_prefetch_locked(keys)
        owner = manager.l1_manager_id
        if owner not in self._managers:
            return True
        deadline = int(started * 1000) / 1000 + manager.config.read_ttl_seconds
        with self._pins_lock:
            if probe:
                now = time.monotonic()
                for key in keys:
                    pin = self._pins.get(key)
                    if pin is None or pin[0] != owner or pin[1] <= now:
                        return False
            for key in keys:
                self._pins[key] = (owner, deadline)
        return True

    def read_finished(self, keys: list[ObjectKey]) -> None:
        """Keep shared pins until the last reader releases the object.

        Called by L1 under its lock. The eviction predicate is lock-free.
        """
        with self._pins_lock:
            for key in keys:
                pin = self._pins.get(key)
                if pin and self._managers[pin[0]].is_key_evictable(key):
                    del self._pins[key]

    def forget(self, keys: list[ObjectKey]) -> None:
        """Invalidate pins on L1 deletion, including concurrent eviction."""
        with self._pins_lock:
            for key in keys:
                self._pins.pop(key, None)

    def defer(self) -> None:
        """Restore the current probe's FIFO position for a budgeted retry."""
        assert self._probe is not None
        self._pending.insert(self._checked, self._probe)
        self._checked += 1
        self._probe = None

    def retire(self, request_id: int) -> None:
        """Forget a probe that completed or aborted."""
        if self.probing(request_id):
            self._probe = None
