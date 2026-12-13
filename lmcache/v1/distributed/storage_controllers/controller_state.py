# SPDX-License-Identifier: Apache-2.0
"""Scheduling state of the store and prefetch controllers.

Each has a Python implementation and a Rust one with the same contract
(see ``docs/design/v1/distributed/storage_controllers/controller_state.md``).
The controllers use only these interfaces, so ``--storage-controllers``
changes which implementation they get and nothing else.
"""

# Standard
from collections import OrderedDict, deque
from collections.abc import Sequence
from types import ModuleType
from typing import Protocol
import importlib
import threading

# First Party
from lmcache.v1.distributed.api import ObjectKey, PrefetchTaskSpec
from lmcache.v1.distributed.config import ControllerImplementation

PrefetchItem = tuple[int, PrefetchTaskSpec]
StoreTaskKey = tuple[int, int]


class PrefetchQueue(Protocol):
    """Request ids and admission order of the prefetch controller.

    ``next_id``, ``submit`` and ``sizes`` are thread-safe. The other methods
    are called by the controller loop.
    """

    def next_id(self) -> int:
        """Return a new request id, increasing from 0."""
        ...

    def submit(self, request_id: int, spec: PrefetchTaskSpec, high: bool) -> None:
        """Add a request to the submission list.

        Args:
            request_id: Id returned by ``next_id``.
            spec: The request, returned unchanged by ``peek`` and ``pop``.
            high: Whether the request has ``HIGH`` priority.
        """
        ...

    def drain_submissions(self) -> None:
        """Move submitted requests, in submission order, to their priority
        queues."""
        ...

    def peek(self) -> PrefetchItem | None:
        """Return the next request to admit without removing it: the oldest
        ``HIGH`` one if any, else the oldest ``NORMAL`` one."""
        ...

    def pop(self) -> PrefetchItem | None:
        """Remove and return the request ``peek`` returns."""
        ...

    def sizes(self) -> tuple[int, int, int]:
        """Return the submission, ``NORMAL`` and ``HIGH`` queue lengths."""
        ...


class StoreBudget(Protocol):
    """Bytes that in-flight L2 stores hold read-locked in L1.

    A key held by several stores counts once, at the size its first store
    recorded. A store stops counting when it finishes or when its read locks
    lapse, whichever comes first. Used only by the store controller loop.
    """

    def record(
        self,
        task: StoreTaskKey,
        deadline_ns: int,
        keys: Sequence[ObjectKey],
        sizes: Sequence[int],
    ) -> None:
        """Count a submitted store.

        Args:
            task: ``(adapter index, task id)`` of the store.
            deadline_ns: ``time.monotonic_ns()`` at which its read locks lapse.
            keys: The read-locked keys.
            sizes: Physical L1 size of each key, in bytes.

        Raises:
            ValueError: If ``task`` is already counted or the lengths differ.
        """
        ...

    def expire(self, now_ns: int) -> None:
        """Stop counting stores whose deadline is at or before ``now_ns``."""
        ...

    def finish(self, task: StoreTaskKey) -> None:
        """Stop counting ``task``. A store no longer counted is ignored."""
        ...

    def bytes(self) -> int:
        """Return the bytes currently counted."""
        ...

    def clear(self) -> None:
        """Stop counting every store."""
        ...


class _PythonPrefetchQueue(PrefetchQueue):
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 0
        self._submissions: list[tuple[PrefetchItem, bool]] = []
        self._normal: deque[PrefetchItem] = deque()
        self._high: deque[PrefetchItem] = deque()

    def next_id(self) -> int:
        with self._lock:
            request_id = self._next_id
            self._next_id += 1
        return request_id

    def submit(self, request_id: int, spec: PrefetchTaskSpec, high: bool) -> None:
        with self._lock:
            self._submissions.append(((request_id, spec), high))

    def drain_submissions(self) -> None:
        with self._lock:
            submissions, self._submissions = self._submissions, []
        for item, high in submissions:
            (self._high if high else self._normal).append(item)

    def peek(self) -> PrefetchItem | None:
        queue = self._high or self._normal
        return queue[0] if queue else None

    def pop(self) -> PrefetchItem | None:
        queue = self._high or self._normal
        return queue.popleft() if queue else None

    def sizes(self) -> tuple[int, int, int]:
        with self._lock:
            return len(self._submissions), len(self._normal), len(self._high)


class _PythonStoreBudget(StoreBudget):
    def __init__(self) -> None:
        # Deadlines ascend in insertion order: every store gets the same TTL.
        self._tasks: OrderedDict[StoreTaskKey, tuple[int, Sequence[ObjectKey]]] = (
            OrderedDict()
        )
        self._holders: dict[ObjectKey, tuple[int, int]] = {}
        self._bytes = 0

    def record(
        self,
        task: StoreTaskKey,
        deadline_ns: int,
        keys: Sequence[ObjectKey],
        sizes: Sequence[int],
    ) -> None:
        if task in self._tasks:
            raise ValueError(f"store task {task} already recorded")
        if len(keys) != len(sizes):
            raise ValueError("one size per key is required")
        for key, size in zip(keys, sizes, strict=True):
            holders, first_size = self._holders.get(key, (0, size))
            if holders == 0:
                self._bytes += size
            self._holders[key] = (holders + 1, first_size)
        self._tasks[task] = (deadline_ns, list(keys))

    def expire(self, now_ns: int) -> None:
        while self._tasks:
            task, (deadline_ns, _) = next(iter(self._tasks.items()))
            if deadline_ns > now_ns:
                return
            self.finish(task)

    def finish(self, task: StoreTaskKey) -> None:
        entry = self._tasks.pop(task, None)
        if entry is None:
            return
        for key in entry[1]:
            holders, size = self._holders.pop(key)
            if holders > 1:
                self._holders[key] = (holders - 1, size)
            else:
                self._bytes -= size

    def bytes(self) -> int:
        return self._bytes

    def clear(self) -> None:
        self._tasks.clear()
        self._holders.clear()
        self._bytes = 0


def _rust_core() -> ModuleType:
    try:
        return importlib.import_module("lmcache.v1.distributed._rust_core")
    except ImportError as exc:
        raise RuntimeError(
            "--storage-controllers rust-state requires the LMCache Rust core extension"
        ) from exc


def create_prefetch_queue(implementation: ControllerImplementation) -> PrefetchQueue:
    """Return the prefetch queue for ``implementation``.

    Raises:
        RuntimeError: If a Rust implementation is selected but the extension
            is not installed.
    """
    if implementation == "python":
        return _PythonPrefetchQueue()
    return _rust_core().PrefetchQueue()


def create_store_budget(implementation: ControllerImplementation) -> StoreBudget:
    """Return the store budget for ``implementation``.

    Raises:
        RuntimeError: If a Rust implementation is selected but the extension
            is not installed.
    """
    if implementation == "python":
        return _PythonStoreBudget()
    return _rust_core().StoreBudget()
