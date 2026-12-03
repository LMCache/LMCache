# SPDX-License-Identifier: Apache-2.0
"""
Thread pool with affinity routing.

Tasks submitted with the same ``affinity_key`` always execute on the same
worker thread.  Within each worker, tasks execute sequentially in FIFO order.

This is used for GPU-bound request handlers (STORE / RETRIEVE) so that all
operations for a given vLLM instance land on one thread, eliminating the need
for per-instance locks on the shared temporary GPU buffer.

A task may return a Deferred: its worker is then free for other keys, and
the submitter's future completes when the Deferred does. Later tasks of the
same key wait for it, so tasks of one key still never overlap.
"""

# Standard
from collections import deque
from concurrent.futures import CancelledError, Future
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar
import queue
import threading

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.transport.futures import Deferred

logger = init_logger(__name__)

T = TypeVar("T")

# Sentinel object to signal worker shutdown
_SHUTDOWN = object()


def _complete_from(target: "Future[T]", source: "Future[T]") -> None:
    """Give target the result or exception source finished with; a cancelled
    source fails target with CancelledError."""
    if source.cancelled():
        target.set_exception(CancelledError())
        return
    exc = source.exception()
    if exc is not None:
        target.set_exception(exc)
    else:
        target.set_result(source.result())


@dataclass
class _Task:
    """One submitted call and the future of its submitter."""

    future: "Future[Any]"
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    key: int


@dataclass
class _HeldKey:
    """A key whose task returned a Deferred that is still pending.

    Attributes:
        future: The future of the task that returned the Deferred.
        waiting: Later tasks of the key, in submission order.
    """

    future: "Future[Any]"
    waiting: "deque[_Task]" = field(default_factory=deque)


@dataclass
class _Resume:
    """Queued when a held key's Deferred completes."""

    key: int
    deferred: "Future[Any]"


@dataclass
class _Call:
    """A callback posted to a worker from any thread."""

    callback: Callable[[], None]


# post, on a pool worker's thread only.
_worker_local = threading.local()


def current_worker_poster() -> Callable[[Callable[[], None]], None] | None:
    """Return a way to run a callback later on the calling pool worker.

    The callback may be posted from any thread. It runs on the worker
    between tasks, also while a key of that worker waits for a Deferred,
    and is dropped once the pool is shut down. It must not raise.

    Returns:
        post(callback), or None if the caller is not a pool worker.
    """
    return getattr(_worker_local, "post", None)


class AffinityThreadPool:
    """Thread pool that routes tasks to workers by affinity key.

    Not thread-safe: the request transport must serialize calls to ``submit()``.
    ZMQ submits from its main loop, while gRPC protects submission with a lock.

    Args:
        max_workers: Number of worker threads.
        thread_name_prefix: Prefix for worker thread names.
    """

    def __init__(
        self,
        max_workers: int,
        thread_name_prefix: str = "affinity",
    ) -> None:
        self._num_workers = max_workers
        self._queues: list[queue.Queue] = [queue.Queue() for _ in range(max_workers)]
        self._threads: list[threading.Thread] = []
        # Maps an affinity_key -> the worker slot (thread index) bound to it.
        self._key_to_slot: dict[int, int] = {}
        self._next_slot = 0
        self._overflow_warned = False
        for i in range(max_workers):
            t = threading.Thread(
                target=self._worker,
                args=(self._queues[i],),
                daemon=True,
                name=f"{thread_name_prefix}-{i}",
            )
            t.start()
            self._threads.append(t)

        logger.info(
            "Created AffinityThreadPool '%s' with %d worker slots: up to %d "
            "distinct affinity keys each bind to their own thread before slots "
            "are shared. Compare this against the number of clients expected to "
            "connect to confirm routing.",
            thread_name_prefix,
            max_workers,
            max_workers,
        )

    # ------------------------------------------------------------------
    # Worker loop
    # ------------------------------------------------------------------

    @staticmethod
    def _worker(q: queue.Queue) -> None:
        # Only this thread touches held, so it needs no lock.
        held: dict[int, _HeldKey] = {}

        def run(task: _Task) -> None:
            """Run one task; hold its key if it returns a pending Deferred."""
            if not task.future.set_running_or_notify_cancel():
                return
            try:
                result = task.fn(*task.args, **task.kwargs)
            except BaseException as exc:
                task.future.set_exception(exc)
                return
            if not isinstance(result, Deferred):
                task.future.set_result(result)
            elif result.done():
                _complete_from(task.future, result)
            else:
                held[task.key] = _HeldKey(task.future)
                key = task.key

                def resume(done: "Future[Any]") -> None:
                    q.put(_Resume(key, done))

                result.add_done_callback(resume)

        def post(callback: Callable[[], None]) -> None:
            q.put(_Call(callback))

        _worker_local.post = post
        while True:
            item = q.get()
            if item is _SHUTDOWN:
                break
            if isinstance(item, _Call):
                item.callback()
            elif isinstance(item, _Resume):
                resumed = held.pop(item.key)
                _complete_from(resumed.future, item.deferred)
                while resumed.waiting and item.key not in held:
                    run(resumed.waiting.popleft())
                if resumed.waiting:
                    held[item.key].waiting.extend(resumed.waiting)
            elif item.key in held:
                held[item.key].waiting.append(item)
            else:
                run(item)
        error = RuntimeError("AffinityThreadPool was shut down")
        for key in held.values():
            key.future.set_exception(error)
            for task in key.waiting:
                task.future.set_exception(error)

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def _slot_for_key(self, affinity_key: int) -> int:
        """Return the worker slot bound to ``affinity_key``, assigning on first use.

        Returns:
            The worker slot (an index in ``[0, _num_workers)``) for the key.
        """
        slot = self._key_to_slot.get(affinity_key)
        if slot is not None:
            return slot

        # First time we see this key -- bind it to the next free slot.
        slot = self._next_slot % self._num_workers
        is_overflow = self._next_slot >= self._num_workers
        self._key_to_slot[affinity_key] = slot
        self._next_slot += 1

        logger.info(
            "AffinityThreadPool: affinity_key=%d assigned to worker "
            "slot %d of %d (thread %s); %d distinct key(s) now bound",
            affinity_key,
            slot,
            self._num_workers,
            self._threads[slot].name,
            len(self._key_to_slot),
        )
        if is_overflow and not self._overflow_warned:
            self._overflow_warned = True
            logger.warning(
                "AffinityThreadPool: affinity_key=%d wrapped onto worker slot "
                "%d (only %d workers), so it shares a thread with an earlier "
                "key and their tasks are serialized. Increase the worker count "
                "to give each client its own thread.",
                affinity_key,
                slot,
                self._num_workers,
            )
        return slot

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def submit(self, fn, *args, affinity_key: int = 0, **kwargs) -> Future:
        """Submit *fn* for execution on the worker bound to *affinity_key*.

        Returns a :class:`concurrent.futures.Future`. If *fn* returns a
        Deferred, the future completes when that does, on the worker, and
        later tasks of *affinity_key* run after it.
        """
        future: Future = Future()
        slot = self._slot_for_key(affinity_key)
        self._queues[slot].put(_Task(future, fn, args, kwargs, affinity_key))
        return future

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the pool.

        Sends a shutdown sentinel to every worker.  If *wait* is true, blocks
        until all workers have exited. A task whose Deferred is still pending
        then, and the tasks waiting behind it, fail with RuntimeError.
        """
        for q in self._queues:
            q.put(_SHUTDOWN)
        if wait:
            for t in self._threads:
                t.join()
