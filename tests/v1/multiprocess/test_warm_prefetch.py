# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the warm-prefetch job table (:mod:`warm_prefetch`).

Fakes the ``StorageManager``, so no real engine/CUDA/L2 is needed. Verifies the
no-lock contract: ``submit`` uses ``PrefetchLockMode.NO_LOCK`` with ``"full"``
fetching (the no-lock warm path), status is polled reactively, and completion
releases **nothing** (no ``finish_read`` — the warm holds no lock).
"""

# Standard
from dataclasses import dataclass
from typing import Optional
import threading

# First Party
from lmcache.v1.distributed.api import GroupedObjectKeys, ObjectKey, PrefetchLockMode
from lmcache.v1.multiprocess.warm_prefetch import (
    COMPLETED,
    PENDING,
    UNKNOWN,
    WarmPrefetchJobs,
)


def _key(i: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(i),
        model_name="test_model",
        kv_rank=0,
    )


class _FakeHandle:
    def __init__(self, total: int) -> None:
        self.total_requested_keys = total


class _FakeBitmap:
    """Stands in for the found-key ``Bitmap``; ``popcount`` is the found count."""

    def __init__(self, n: int) -> None:
        self._n = n

    def popcount(self) -> int:
        return self._n


@dataclass
class _FakeStorageManager:
    found: int = 0
    delay_polls: int = 0

    submit_args: Optional[dict] = None
    finish_called: bool = False
    _polls: int = 0
    _total: int = 0

    def submit_prefetch_task(self, spec):
        keys = [key for row in spec.key_groups for key in row.keys]
        self._total = len(keys)
        self.submit_args = {
            "keys": keys,
            "lock_mode": spec.lock_mode,
            "fetching_policy": spec.fetching_policy,
        }
        return _FakeHandle(self._total)

    def query_prefetch_status(self, handle):
        if self._polls < self.delay_polls:
            self._polls += 1
            return None
        # First Party
        from lmcache.v1.distributed.api import PrefetchResult

        return PrefetchResult(
            hit_cells=[_FakeBitmap(self.found)],
            l1_hit_cells=[_FakeBitmap(0)],
            l2_hit_cells=[_FakeBitmap(self.found)],
        )

    def finish_read(self, keys, read_locks: int = 1) -> None:
        # Must never be called: the warm holds no lock.
        self.finish_called = True


def test_submit_uses_retain_and_poll_completes_without_release():
    """submit goes through the WARM (no-lock) path; the caller polls
    (pending → completed); completion releases nothing and consumes the job."""
    keys = [_key(0), _key(1)]
    sm = _FakeStorageManager(found=2, delay_polls=2)
    jobs = WarmPrefetchJobs()

    request_id = jobs.submit(
        sm, [GroupedObjectKeys(keys=keys, object_group_id=0, layout_desc=object())]
    )
    assert sm.submit_args is not None
    assert sm.submit_args["keys"] == keys
    assert sm.submit_args["lock_mode"] is PrefetchLockMode.NO_LOCK
    assert sm.submit_args["fetching_policy"] == "full"

    # Pending while the load runs (reactive poll; no background loop).
    assert jobs.poll(sm, request_id).state == PENDING
    assert jobs.poll(sm, request_id).state == PENDING

    status = jobs.poll(sm, request_id)
    assert status.state == COMPLETED
    assert status.found_keys == 2
    assert status.total_keys == 2
    # No lock was held, so nothing is released.
    assert sm.finish_called is False

    # Exactly-once: the completing poll consumed the job.
    assert jobs.poll(sm, request_id).state == UNKNOWN


def test_poll_unknown_request_id():
    """Polling an id that was never submitted returns UNKNOWN."""
    sm = _FakeStorageManager()
    jobs = WarmPrefetchJobs()
    assert jobs.poll(sm, "does-not-exist").state == UNKNOWN
    assert sm.finish_called is False


def test_concurrent_poll_is_exactly_once_for_pop_on_read_storage():
    """Two concurrent polls on a completed job must return (COMPLETED, UNKNOWN),
    never (COMPLETED, PENDING) when query_prefetch_status pops on first read."""
    # First Party
    from lmcache.v1.distributed.api import PrefetchResult

    entered = threading.Event()
    release = threading.Event()
    consumed_lock = threading.Lock()
    consumed = False
    query_calls = 0

    class _PopOnReadSM(_FakeStorageManager):
        def query_prefetch_status(self, handle):
            nonlocal consumed, query_calls
            query_calls += 1
            entered.set()
            release.wait(timeout=2.0)
            with consumed_lock:
                if consumed:
                    return None
                consumed = True
                return PrefetchResult(
                    hit_cells=[_FakeBitmap(self.found)],
                    l1_hit_cells=[_FakeBitmap(0)],
                    l2_hit_cells=[_FakeBitmap(self.found)],
                )

    sm = _PopOnReadSM(found=2)
    jobs = WarmPrefetchJobs()
    request_id = jobs.submit(
        sm,
        [
            GroupedObjectKeys(
                keys=[_key(0), _key(1)], object_group_id=0, layout_desc=object()
            )
        ],
    )

    results: list[str] = []
    results_lock = threading.Lock()
    t2_started = threading.Event()

    def _poll_first():
        status = jobs.poll(sm, request_id)
        with results_lock:
            results.append(status.state)

    def _poll_second():
        t2_started.set()
        status = jobs.poll(sm, request_id)
        with results_lock:
            results.append(status.state)

    t1 = threading.Thread(target=_poll_first)
    t2 = threading.Thread(target=_poll_second)
    t1.start()
    assert entered.wait(timeout=2.0)
    t2.start()
    assert t2_started.wait(timeout=2.0)
    # Give t2 a moment to contend on WarmPrefetchJobs._lock before releasing t1.
    release.wait(timeout=0.05)
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert sorted(results) == [COMPLETED, UNKNOWN]
    assert query_calls == 1


def test_concurrent_poll_is_exactly_once_for_idempotent_result():
    """Even when query_prefetch_status returns a result on every call
    (e.g. prefetch_request_id == -1), concurrent polls observe COMPLETED once."""
    # First Party
    from lmcache.v1.distributed.api import PrefetchResult

    entered = threading.Event()
    release = threading.Event()

    class _IdempotentSM(_FakeStorageManager):
        def query_prefetch_status(self, handle):
            entered.set()
            release.wait(timeout=2.0)
            return PrefetchResult(
                hit_cells=[_FakeBitmap(self.found)],
                l1_hit_cells=[_FakeBitmap(0)],
                l2_hit_cells=[_FakeBitmap(self.found)],
            )

    sm = _IdempotentSM(found=1)
    jobs = WarmPrefetchJobs()
    request_id = jobs.submit(
        sm,
        [GroupedObjectKeys(keys=[_key(0)], object_group_id=0, layout_desc=object())],
    )

    results: list[str] = []
    results_lock = threading.Lock()
    t2_started = threading.Event()

    def _poll(signal_started: bool = False):
        if signal_started:
            t2_started.set()
        status = jobs.poll(sm, request_id)
        with results_lock:
            results.append(status.state)

    t1 = threading.Thread(target=_poll)
    t2 = threading.Thread(target=_poll, args=(True,))
    t1.start()
    assert entered.wait(timeout=2.0)
    t2.start()
    assert t2_started.wait(timeout=2.0)
    release.wait(timeout=0.05)
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)

    assert sorted(results) == [COMPLETED, UNKNOWN]
