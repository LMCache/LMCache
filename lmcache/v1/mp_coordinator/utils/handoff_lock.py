# SPDX-License-Identifier: Apache-2.0
"""A lock that a long job can hand to the threads waiting for it.

A long job that must not keep readers waiting does its work in parts and
releases the lock after each one. With a plain ``threading.Lock`` that is
not enough: the lock is not fair, so the thread that releases it and takes
it again at once wins against a thread that was already waiting, part
after part, and the waiting thread is served only when the job ends.
:class:`HandoffLock` counts the threads that wait, so the job can stand
aside until each of them has had the lock.
"""

# Standard
from types import TracebackType
import threading


class HandoffLock:
    """A mutual-exclusion lock with a way to let waiting threads go first.

    Use it as a context manager, like ``threading.Lock``. Not reentrant.
    A thread that finds the lock free pays one more method call than with
    a plain lock; only a thread that has to wait is counted.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._waiters = 0
        # Guards the count; never held while waiting for ``_lock``.
        self._no_waiters = threading.Condition()

    def __enter__(self) -> None:
        """Take the lock, waiting for it if another thread holds it."""
        if self._lock.acquire(blocking=False):
            return
        with self._no_waiters:
            self._waiters += 1
        try:
            self._lock.acquire()
        finally:
            with self._no_waiters:
                self._waiters -= 1
                if not self._waiters:
                    self._no_waiters.notify_all()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release the lock."""
        self._lock.release()

    def yield_to_waiters(self) -> None:
        """Return once every thread that was waiting for the lock has taken it.

        Call between two holds, without the lock: the threads that waited
        during the first hold run before the second one starts. Returns at
        once when no thread waits. A thread that starts to wait after this
        returned waits for the next call, so it waits for two holds at most.
        """
        with self._no_waiters:
            self._no_waiters.wait_for(lambda: not self._waiters)
