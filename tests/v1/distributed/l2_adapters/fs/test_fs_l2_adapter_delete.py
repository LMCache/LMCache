# SPDX-License-Identifier: Apache-2.0
"""Tests for FSL2Adapter delete and listener notifications.

``delete`` unlinks each key's backing file and fires
``on_l2_keys_deleted``; store/load fire ``on_l2_keys_stored`` /
``on_l2_keys_accessed``. Together these drive the base class's byte
accounting and feed the coordinator's cache-event stream.
"""

# Standard
from collections.abc import Iterator
from concurrent.futures import Future
from pathlib import Path
from typing import cast
import asyncio
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj


class _RecordingListener:
    """Captures listener callbacks (duck-typed L2AdapterListener)."""

    def __init__(self) -> None:
        self.stored: list[tuple[ObjectKey, int]] = []
        self.accessed: list[ObjectKey] = []
        self.deleted: list[ObjectKey] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.stored.extend(zip(keys, sizes, strict=True))

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        self.accessed.extend(keys)

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        self.deleted.extend(keys)


class _Buf:
    """Minimal MemoryObj stand-in: just the ``byte_array`` the FS
    adapter's store/load paths read and write."""

    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    def get_size(self) -> int:
        return len(self._data)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._data)


# (adapter, listener) pair produced by the ``adapter`` fixture.
AdapterFixture = tuple[FSL2Adapter, _RecordingListener]


def _key(h: bytes = b"\xde\xad\xbe\xef", salt: str = "alice") -> ObjectKey:
    return ObjectKey(
        chunk_hash=h,
        model_name="llama",
        kv_rank=42,
        cache_salt=salt,
    )


@pytest.fixture
def adapter(
    tmp_path: Path,
) -> Iterator[AdapterFixture]:
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path)))
    listener = _RecordingListener()
    adp.register_listener(listener)  # type: ignore[arg-type]
    try:
        yield adp, listener
    finally:
        adp.close()


def _bufs(payloads: list[bytes]) -> list[MemoryObj]:
    """Wrap raw payloads as MemoryObj-shaped buffers (see ``_Buf``)."""
    return cast("list[MemoryObj]", [_Buf(p) for p in payloads])


def _lookup_and_wait(adp: FSL2Adapter, keys: list[ObjectKey]) -> list[bool]:
    """Submit a lookup and poll until its hit bitmap is available."""
    task_id = adp.submit_lookup_and_lock_task(
        keys, {0: MemoryLayoutDesc(shapes=[], dtypes=[])}
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        bitmap = adp.query_lookup_and_lock_result(task_id)
        if bitmap is not None:
            return [bitmap.test(i) for i in range(len(keys))]
        time.sleep(0.01)
    raise AssertionError("lookup task did not complete within 5s")


def _store_and_wait(
    adp: FSL2Adapter, keys: list[ObjectKey], payloads: list[bytes]
) -> None:
    """Submit a store and poll until its result is available."""
    task_id = adp.submit_store_task(keys, _bufs(payloads))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        completed = adp.pop_completed_store_tasks()
        if task_id in completed:
            # L2StoreResult is an int: >= 0 success, -1 failure.
            assert int(completed[task_id]) >= 0
            return
        time.sleep(0.01)
    pytest.fail("store task did not complete within 5s")


def _delete_and_wait(adp: FSL2Adapter, keys: list[ObjectKey]) -> None:
    """Call ``delete`` and wait until the deletion it submitted has finished.

    ``delete`` returns once the removal is submitted; the removed keys are
    reported from the deletion's done callback, which this wraps to know when
    it has run.
    """
    done = threading.Event()
    report = adp._on_delete_done

    def _report_then_signal(submitted: list[ObjectKey], fut: Future) -> None:
        report(submitted, fut)
        done.set()

    adp._on_delete_done = _report_then_signal  # type: ignore[method-assign]
    try:
        adp.delete(keys)
        assert done.wait(timeout=5.0), "delete did not finish within 5s"
    finally:
        del adp._on_delete_done


class TestDelete:
    def test_delete_removes_keys_and_notifies(self, adapter: AdapterFixture) -> None:
        adp, listener = adapter
        k1, k2 = _key(b"\x01" * 4), _key(b"\x02" * 4)
        _store_and_wait(adp, [k1, k2], [b"x" * 100, b"y" * 40])
        assert dict(listener.stored) == {k1: 100, k2: 40}
        assert adp.get_usage().total_bytes_used == 140

        _delete_and_wait(adp, [k1])

        assert listener.deleted == [k1]
        # Byte accounting shrank by exactly k1's stat'd size.
        assert adp.get_usage().total_bytes_used == 40
        # k1 is gone, k2 survives.
        assert _lookup_and_wait(adp, [k1, k2]) == [False, True]

    def test_delete_missing_key_is_noop(self, adapter: AdapterFixture) -> None:
        adp, listener = adapter
        _delete_and_wait(adp, [_key(b"\xff" * 4)])
        assert listener.deleted == []
        assert adp.get_usage().total_bytes_used == 0

    def test_double_delete_is_idempotent(self, adapter: AdapterFixture) -> None:
        adp, listener = adapter
        k = _key()
        _store_and_wait(adp, [k], [b"z" * 10])
        _delete_and_wait(adp, [k])
        _delete_and_wait(adp, [k])
        assert listener.deleted == [k]
        assert adp.get_usage().total_bytes_used == 0

    def test_large_batch_deletes_all_and_notifies(
        self, adapter: AdapterFixture
    ) -> None:
        """A batch far wider than _DELETE_CONCURRENCY is fully deleted
        with per-key sizes intact — exercises the bounded concurrent
        fan-out (order-preserving gather + semaphore)."""
        adp, listener = adapter
        n = 300
        keys = [_key(i.to_bytes(4, "big")) for i in range(n)]
        payloads = [b"x" * (10 + i % 7) for i in range(n)]
        _store_and_wait(adp, keys, payloads)

        _delete_and_wait(adp, keys)

        assert sorted(listener.deleted, key=str) == sorted(keys, key=str)
        assert adp.get_usage().total_bytes_used == 0
        assert _lookup_and_wait(adp, keys[:8]) == [False] * 8

    def test_delete_after_close_does_not_raise(self, adapter: AdapterFixture) -> None:
        """delete() on a closed adapter is a logged no-op, never a
        crash: run_coroutine_threadsafe raises RuntimeError once the
        background loop is stopped, and delete is best-effort."""
        adp, listener = adapter
        adp.close()
        adp.delete([_key()])
        assert listener.deleted == []

    def test_empty_key_list_is_noop(self, adapter: AdapterFixture) -> None:
        adp, listener = adapter
        adp.delete([])
        assert listener.deleted == []

    def test_delete_returns_before_the_file_is_removed(
        self, adapter: AdapterFixture
    ) -> None:
        """delete() only submits the removal: it returns while the unlink is
        still blocked, and listeners hear of the key once the unlink runs."""
        adp, listener = adapter
        k = _key()
        _store_and_wait(adp, [k], [b"q" * 8])
        release = threading.Event()
        execute_delete = adp._execute_delete

        async def blocked_execute_delete(
            keys: list[ObjectKey],
        ) -> tuple[list[ObjectKey], list[int]]:
            await asyncio.get_running_loop().run_in_executor(None, release.wait)
            return await execute_delete(keys)

        adp._execute_delete = blocked_execute_delete  # type: ignore[method-assign]
        timer = threading.Timer(2.0, release.set)
        timer.start()
        try:
            start = time.monotonic()
            adp.delete([k])
            assert time.monotonic() - start < 1.0
            assert listener.deleted == []
            deadline = time.monotonic() + 5.0
            while listener.deleted != [k] and time.monotonic() < deadline:
                time.sleep(0.01)
            assert listener.deleted == [k]
        finally:
            release.set()
            timer.cancel()

    def test_a_key_is_submitted_once_while_its_deletion_runs(
        self, adapter: AdapterFixture
    ) -> None:
        """The eviction policy offers a key on every pass until it hears of
        the deletion. The key can be deleted again after that."""
        adp, listener = adapter
        k1, k2 = _key(b"\x01" * 4), _key(b"\x02" * 4)
        _store_and_wait(adp, [k1, k2], [b"x" * 8, b"y" * 8])
        release = threading.Event()
        submitted: list[list[ObjectKey]] = []
        execute_delete = adp._execute_delete

        async def blocked_execute_delete(
            keys: list[ObjectKey],
        ) -> tuple[list[ObjectKey], list[int]]:
            submitted.append(keys)
            await asyncio.get_running_loop().run_in_executor(None, release.wait)
            return await execute_delete(keys)

        adp._execute_delete = blocked_execute_delete  # type: ignore[method-assign]
        timer = threading.Timer(0.2, release.set)
        try:
            adp.delete([k1])
            adp.delete([k1])
            timer.start()
            _delete_and_wait(adp, [k1, k2])
        finally:
            release.set()
            timer.cancel()
        assert submitted == [[k1], [k2]]
        assert listener.deleted == [k1, k2]

        _store_and_wait(adp, [k1], [b"x" * 8])
        _delete_and_wait(adp, [k1])
        assert submitted[2:] == [[k1]]

    def test_a_key_can_be_submitted_again_after_its_deletion_failed(
        self, adapter: AdapterFixture
    ) -> None:
        adp, listener = adapter
        k = _key()
        _store_and_wait(adp, [k], [b"x" * 8])
        execute_delete = adp._execute_delete

        async def failing_execute_delete(
            keys: list[ObjectKey],
        ) -> tuple[list[ObjectKey], list[int]]:
            raise OSError("backend is down")

        adp._execute_delete = failing_execute_delete  # type: ignore[method-assign]
        _delete_and_wait(adp, [k])
        assert listener.deleted == []

        adp._execute_delete = execute_delete  # type: ignore[method-assign]
        _delete_and_wait(adp, [k])
        assert listener.deleted == [k]

    def test_load_after_delete_is_miss(self, adapter: AdapterFixture) -> None:
        """The documented race outcome: a load for a deleted key
        degrades to a miss, never an error."""
        adp, listener = adapter
        k = _key()
        _store_and_wait(adp, [k], [b"w" * 16])
        _delete_and_wait(adp, [k])

        task_id = adp.submit_load_task([k], _bufs([b"\x00" * 16]))
        deadline = time.monotonic() + 5.0
        bitmap = None
        while time.monotonic() < deadline:
            bitmap = adp.query_load_result(task_id)
            if bitmap is not None:
                break
            time.sleep(0.01)
        assert bitmap is not None, "load task did not complete within 5s"
        assert bitmap.popcount() == 0
        assert listener.accessed == []


class TestStoreLoadNotifications:
    def test_restore_of_existing_key_does_not_renotify(
        self, adapter: AdapterFixture
    ) -> None:
        """A store that skips (file already on disk) fires no stored
        event, so byte accounting is never double-counted."""
        adp, listener = adapter
        k = _key()
        _store_and_wait(adp, [k], [b"a" * 8])
        _store_and_wait(adp, [k], [b"a" * 8])
        assert listener.stored == [(k, 8)]
        assert adp.get_usage().total_bytes_used == 8

    def test_load_notifies_accessed(self, adapter: AdapterFixture) -> None:
        adp, listener = adapter
        k = _key()
        _store_and_wait(adp, [k], [b"b" * 12])

        task_id = adp.submit_load_task([k], _bufs([b"\x00" * 12]))
        deadline = time.monotonic() + 5.0
        bitmap = None
        while time.monotonic() < deadline:
            bitmap = adp.query_load_result(task_id)
            if bitmap is not None:
                break
            time.sleep(0.01)
        assert bitmap is not None and bitmap.popcount() == 1
        assert listener.accessed == [k]


def _long_key() -> ObjectKey:
    """A key whose legacy name exceeds NAME_MAX, as in the filename tests."""
    return ObjectKey(
        chunk_hash=bytes(range(32)),
        model_name="models--Qwen--Qwen3-1.7B/snapshots/" + "a" * 12,
        kv_rank=1,
        cache_salt="s" * 64,
        tags={"kv_dtype": "f8pth", "revision": "abc123"},
    )


def test_a_long_name_key_stores_and_loads(adapter: AdapterFixture) -> None:
    """The write and read paths must agree on the fallback name."""
    adp, _listener = adapter
    key = _long_key()
    payload = b"z" * 64
    _store_and_wait(adp, [key], [payload])

    assert _lookup_and_wait(adp, [key]) == [True]

    dst = _Buf(b"\x00" * len(payload))
    task_id = adp.submit_load_task([key], cast("list[MemoryObj]", [dst]))
    deadline = time.monotonic() + 5.0
    bitmap = None
    while time.monotonic() < deadline:
        bitmap = adp.query_load_result(task_id)
        if bitmap is not None:
            break
        time.sleep(0.01)
    assert bitmap is not None and bitmap.popcount() == 1
    assert bytes(dst.byte_array) == payload

    _delete_and_wait(adp, [key])
    assert _lookup_and_wait(adp, [key]) == [False]
