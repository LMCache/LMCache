# SPDX-License-Identifier: Apache-2.0
"""Optional, deployment-driven placement of one spare private DAX L1 range."""

# Standard
from collections.abc import Mapping
from uuid import uuid4
import threading

# Third Party
import httpx

# First Party
from lmcache.v1.distributed.api import Tier
from lmcache.v1.memory_orchestrator.pooling import (
    MemoryAllocation,
    MemoryPoolController,
    MemoryPoolProvider,
    ShrinkResult,
)


class _L1Worker(MemoryPoolController):
    def usage(self) -> tuple[int, int]:
        """Read used and active bytes under the controller's instance fence."""
        arenas = self._request("GET", "status").get("arenas")
        if not isinstance(arenas, list) or not arenas:
            raise RuntimeError("missing DAX L1 arenas")
        used = capacity = 0
        for arena in arenas:
            if not isinstance(arena, dict) or arena.get("state") != "active":
                raise RuntimeError("unexpected DAX L1 arena state")
            live, size = arena.get("used_bytes"), arena.get("size_in_bytes")
            if (
                type(live) is not int
                or type(size) is not int
                or not 0 <= live <= size
                or not size
            ):
                raise RuntimeError("invalid DAX L1 occupancy")
            used += live
            capacity += size
        return used, capacity


class _L1PressurePolicy:
    """Let one worker at a time grow its private L1 for a burst.

    The deployment owns the polling loop, provider and HTTP clients. Keep
    one policy for the group's lifetime and serialize samples in time order.
    """

    def __init__(
        self,
        pool: MemoryPoolProvider,
        workers: Mapping[str, httpx.Client],
        size_bytes: int,
    ) -> None:
        """Bind worker IDs to clients and request size for one extra range."""
        if not workers or type(size_bytes) is not int or size_bytes <= 0:
            raise ValueError("provide workers and a positive range size")
        self._workers = {
            name: _L1Worker(pool, client, name, Tier.L1)
            for name, client in workers.items()
        }
        self._size = size_bytes
        self._lock = threading.Lock()
        self._previous: dict[str, int] = {}
        self._hot: set[str] = set()
        self._quiet = 0
        # Claim the only slot before acquire. Keep its identity across errors.
        self._owner: str | None = None
        self._request_id = ""
        self._grant: MemoryAllocation | None = None
        self._draining = False

    def __call__(self, failures: Mapping[str, int]) -> None:
        """Poll with cumulative failed allocations keyed by worker ID.

        A missing or invalid sample breaks the streak. Provider and HTTP
        failures propagate. An unresolved operation keeps the same request ID
        and goes back through the controller's retry and fencing rules.
        """
        with self._lock:
            counts = dict(failures)
            previous, self._previous = self._previous, {}
            hot, self._hot = self._hot, set()
            quiet, self._quiet = self._quiet, 0
            if counts.keys() != self._workers.keys() or any(
                type(n) is not int or n < 0 for n in counts.values()
            ):
                raise ValueError("expected a nonnegative failure count for each worker")
            if self._owner is None:
                # A full cache alone is healthy. Require new failures in two
                # consecutive intervals. Prefer the largest increase.
                pressure = {}
                for name, worker in self._workers.items():
                    delta = counts[name] - previous.get(name, counts[name])
                    if delta > 0:
                        used, capacity = worker.usage()
                        if used == capacity:
                            pressure[name] = delta
                self._previous = counts
                self._hot = set(pressure)
                eligible = [name for name in pressure if name in hot]
                if not eligible:
                    return
                self._owner = max(eligible, key=pressure.__getitem__)
                self._request_id = uuid4().hex
                self._hot.clear()

            name = self._owner
            controller = self._workers[name]
            if self._grant is None:
                self._grant = controller.grow(self._request_id, self._size)
                self._previous = counts
                return

            if not self._draining:
                used, capacity = controller.usage()
                if (
                    counts[name] == previous.get(name)
                    and used <= capacity - self._grant.size_bytes
                ):
                    self._quiet = quiet + 1
                self._previous = counts
                if self._quiet < 3:
                    return
                self._draining = True

            if controller.shrink(self._request_id) is ShrinkResult.RELEASED:
                self._owner = None
                self._grant = None
                self._draining = False
                self._previous = counts
