# SPDX-License-Identifier: Apache-2.0
"""Scheduling state and loop scheduling of the store and prefetch controllers.

Each interface has a Python implementation and a Rust one with the same
contract
(see ``docs/design/v1/distributed/storage_controllers/controller_state.md``).
The controllers use only these interfaces, so ``--storage-controllers``
changes which implementation they get and nothing else.
"""

# Standard
from collections import OrderedDict, deque
from collections.abc import Sequence
from types import ModuleType
from typing import Protocol
import enum
import importlib
import select
import threading

# First Party
from lmcache.v1.distributed.api import ObjectKey, PrefetchTaskSpec
from lmcache.v1.distributed.config import ControllerImplementation
from lmcache.v1.platform.event_notifier import HAS_EVENTFD, consume_fd

PrefetchItem = tuple[int, PrefetchTaskSpec]
StoreTaskKey = tuple[int, int]


class StoreStep(enum.IntEnum):
    """Work of one store loop round, in the order it runs."""

    CONTROL = 0
    """Apply queued adapter adds and removes."""
    WRITES = 1
    """Queue keys newly written to L1 and drop deleted ones."""
    COMPLETE = 2
    """Collect finished stores of the signaled adapters."""
    SUBMIT = 3
    """Submit the queued stores the budget allows."""
    DETACH = 4
    """Detach drained adapters."""
    RETRY = 5
    """Retry L1 deletions a reader refused."""


class PrefetchStep(enum.IntEnum):
    """Work of one prefetch loop round, in the order it runs."""

    CONTROL = 0
    """Apply queued adapter adds and removes."""
    SUBMISSIONS = 1
    """Move submitted requests to the admission queues."""
    ADVANCE = 2
    """Collect lookup and load results of the signaled adapters."""
    ADMIT = 3
    """Start the queued requests L1 can admit."""
    DETACH = 4
    """Detach drained adapters."""


class PrefetchTransition(enum.IntEnum):
    """Phase change of a prefetch request after its results are collected."""

    PLAN = 0
    """Every lookup finished: plan and start the loads."""
    FINISH = 1
    """Every load finished: publish the result."""


LoopTick = tuple[list[int], set[int], set[int]]
"""``(steps, completed, loaded)`` of one loop round: the step values to run
in order, the adapters whose store or lookup notifier fired, and the adapters
whose load notifier fired."""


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


class StoreLoop(Protocol):
    """Waits for the store loop's notifiers and schedules its round."""

    def watch_control(self, fd: int) -> None:
        """Watch the adapter control notifier."""
        ...

    def watch_writes(self, fd: int) -> None:
        """Watch the notifier of L1 write events."""
        ...

    def watch_completions(self, fd: int, adapter: int) -> None:
        """Watch the store completion notifier of ``adapter``."""
        ...

    def unwatch(self, fd: int) -> None:
        """Stop watching ``fd``.

        Raises:
            KeyError: If ``fd`` is not watched.
        """
        ...

    def poll(self, timeout_ms: int) -> LoopTick:
        """Wait up to ``timeout_ms`` for a notifier, consume the ready ones
        and return the round. Every round runs ``CONTROL``, ``WRITES``,
        ``SUBMIT``, ``DETACH`` and ``RETRY``; ``COMPLETE`` runs after
        ``WRITES`` when a completion notifier fired. ``loaded`` is empty."""
        ...


class PrefetchLoop(Protocol):
    """Waits for the prefetch loop's notifiers and schedules its round and
    the phase transitions of its requests."""

    def watch_control(self, fd: int) -> None:
        """Watch the adapter control notifier."""
        ...

    def watch_submissions(self, fd: int) -> None:
        """Watch the request submission notifier."""
        ...

    def watch_lookups(self, fd: int, adapter: int) -> None:
        """Watch the lookup completion notifier of ``adapter``."""
        ...

    def watch_loads(self, fd: int, adapter: int) -> None:
        """Watch the load completion notifier of ``adapter``."""
        ...

    def unwatch(self, fd: int) -> None:
        """Stop watching ``fd``.

        Raises:
            KeyError: If ``fd`` is not watched.
        """
        ...

    def poll(self, timeout_ms: int) -> LoopTick:
        """Wait up to ``timeout_ms`` for a notifier, consume the ready ones
        and return the round: ``CONTROL``, then ``SUBMISSIONS`` when the
        submission notifier fired, ``ADVANCE`` when a lookup or load notifier
        fired, then ``ADMIT`` and ``DETACH``. ``completed`` holds the adapters
        with finished lookups."""
        ...

    def next_transition(
        self, *, in_lookup: bool, lookups_done: bool, loads_done: bool
    ) -> int | None:
        """Return the ``PrefetchTransition`` of a request whose results were
        just collected, or None while it waits.

        Args:
            in_lookup: Whether the request is in its lookup phase.
            lookups_done: Whether all its lookups finished.
            loads_done: Whether all its loads finished.
        """
        ...


class _Route(enum.Enum):
    CONTROL = enum.auto()
    SUBMISSIONS = enum.auto()
    COMPLETIONS = enum.auto()
    LOADS = enum.auto()


class _PythonLoop:
    """select.poll over the watched notifiers, each with its route and
    adapter."""

    def __init__(self) -> None:
        self._poller = select.poll()
        self._routes: dict[int, tuple[_Route, int]] = {}

    def _watch(self, fd: int, route: _Route, adapter: int = 0) -> None:
        self._poller.register(fd, select.POLLIN)
        self._routes[fd] = (route, adapter)

    def watch_control(self, fd: int) -> None:
        self._watch(fd, _Route.CONTROL)

    def unwatch(self, fd: int) -> None:
        del self._routes[fd]
        self._poller.unregister(fd)

    def _wait(self, timeout_ms: int) -> tuple[bool, set[int], set[int]]:
        submitted = False
        completed: set[int] = set()
        loaded: set[int] = set()
        for fd, events in self._poller.poll(timeout_ms):
            if not events & select.POLLIN:
                continue
            try:
                consume_fd(fd)
            except OSError:
                pass
            route, adapter = self._routes[fd]
            if route is _Route.SUBMISSIONS:
                submitted = True
            elif route is _Route.COMPLETIONS:
                completed.add(adapter)
            elif route is _Route.LOADS:
                loaded.add(adapter)
        return submitted, completed, loaded


class _PythonStoreLoop(_PythonLoop, StoreLoop):
    def watch_writes(self, fd: int) -> None:
        self._watch(fd, _Route.SUBMISSIONS)

    def watch_completions(self, fd: int, adapter: int) -> None:
        self._watch(fd, _Route.COMPLETIONS, adapter)

    def poll(self, timeout_ms: int) -> LoopTick:
        _, completed, loaded = self._wait(timeout_ms)
        steps = [StoreStep.CONTROL, StoreStep.WRITES]
        if completed:
            steps.append(StoreStep.COMPLETE)
        steps += [StoreStep.SUBMIT, StoreStep.DETACH, StoreStep.RETRY]
        return list(steps), completed, loaded


class _PythonPrefetchLoop(_PythonLoop, PrefetchLoop):
    def watch_submissions(self, fd: int) -> None:
        self._watch(fd, _Route.SUBMISSIONS)

    def watch_lookups(self, fd: int, adapter: int) -> None:
        self._watch(fd, _Route.COMPLETIONS, adapter)

    def watch_loads(self, fd: int, adapter: int) -> None:
        self._watch(fd, _Route.LOADS, adapter)

    def poll(self, timeout_ms: int) -> LoopTick:
        submitted, completed, loaded = self._wait(timeout_ms)
        steps = [PrefetchStep.CONTROL]
        if submitted:
            steps.append(PrefetchStep.SUBMISSIONS)
        if completed or loaded:
            steps.append(PrefetchStep.ADVANCE)
        steps += [PrefetchStep.ADMIT, PrefetchStep.DETACH]
        return list(steps), completed, loaded

    def next_transition(
        self, *, in_lookup: bool, lookups_done: bool, loads_done: bool
    ) -> int | None:
        if in_lookup:
            return PrefetchTransition.PLAN if lookups_done else None
        return PrefetchTransition.FINISH if loads_done else None


def _rust_core(implementation: ControllerImplementation) -> ModuleType:
    try:
        return importlib.import_module("lmcache.v1.distributed._rust_core")
    except ImportError as exc:
        raise RuntimeError(
            f"--storage-controllers {implementation} requires the LMCache Rust core "
            "extension"
        ) from exc


def create_prefetch_queue(implementation: ControllerImplementation) -> PrefetchQueue:
    """Return the prefetch queue for ``implementation``.

    Raises:
        RuntimeError: If a Rust implementation is selected but the extension
            is not installed.
    """
    if implementation == "python":
        return _PythonPrefetchQueue()
    return _rust_core(implementation).PrefetchQueue()


def create_store_budget(implementation: ControllerImplementation) -> StoreBudget:
    """Return the store budget for ``implementation``.

    Raises:
        RuntimeError: If a Rust implementation is selected but the extension
            is not installed.
    """
    if implementation == "python":
        return _PythonStoreBudget()
    return _rust_core(implementation).StoreBudget()


def create_store_loop(implementation: ControllerImplementation) -> StoreLoop:
    """Return the store loop scheduler: native only for ``"rust"``.

    Raises:
        RuntimeError: If ``"rust"`` is selected but the extension is not
            installed.
    """
    if implementation != "rust":
        return _PythonStoreLoop()
    return _rust_core(implementation).StoreLoop(HAS_EVENTFD)


def create_prefetch_loop(implementation: ControllerImplementation) -> PrefetchLoop:
    """Return the prefetch loop scheduler: native only for ``"rust"``.

    Raises:
        RuntimeError: If ``"rust"`` is selected but the extension is not
            installed.
    """
    if implementation != "rust":
        return _PythonPrefetchLoop()
    return _rust_core(implementation).PrefetchLoop(HAS_EVENTFD)
