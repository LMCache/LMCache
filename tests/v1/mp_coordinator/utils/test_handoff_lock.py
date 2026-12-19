# SPDX-License-Identifier: Apache-2.0
"""Tests for the lock a long job hands to the threads that wait for it."""

# Standard
import statistics
import threading
import time

# First Party
from lmcache.v1.mp_coordinator.utils.handoff_lock import HandoffLock


def test_the_lock_excludes_other_threads():
    lock = HandoffLock()
    inside = 0
    overlaps = 0

    def work() -> None:
        nonlocal inside, overlaps
        for _ in range(2_000):
            with lock:
                inside += 1
                overlaps += inside > 1
                inside -= 1

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    assert overlaps == 0
    assert inside == 0


def test_yield_to_waiters_returns_at_once_when_no_thread_waits():
    lock = HandoffLock()
    with lock:
        pass

    lock.yield_to_waiters()

    with lock:
        pass


def test_a_waiting_thread_gets_the_lock_between_two_holds():
    """A job that takes the lock again and again does not starve a thread
    that waits for it, when it yields between its holds."""
    lock = HandoffLock()
    job_holds = 0
    holds_waited: list[int] = []
    job_started = threading.Event()
    stop = threading.Event()

    def job() -> None:
        nonlocal job_holds
        while not stop.is_set():
            with lock:
                job_holds += 1
                job_started.set()
                # Long enough that the other thread finds the lock taken.
                time.sleep(0.001)
            lock.yield_to_waiters()

    def reader() -> None:
        for _ in range(20):
            holds_before = job_holds
            with lock:
                holds_waited.append(job_holds - holds_before)

    job_thread = threading.Thread(target=job, daemon=True)
    job_thread.start()
    assert job_started.wait(timeout=5)
    reader_thread = threading.Thread(target=reader, daemon=True)
    reader_thread.start()
    reader_thread.join(timeout=10)
    stop.set()
    job_thread.join(timeout=5)

    assert len(holds_waited) == 20, "the reader was starved"
    # The reader waits for the hold in progress, and for one more if it
    # came just as the job looked for waiting threads. The median leaves
    # out a reader that the machine kept off the processor for a while.
    assert statistics.median(holds_waited) <= 2
