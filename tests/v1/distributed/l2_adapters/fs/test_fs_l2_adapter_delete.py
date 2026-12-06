# SPDX-License-Identifier: Apache-2.0
"""Tests for FSL2Adapter delete and listener notifications.

``delete`` unlinks each key's backing file and fires
``on_l2_keys_deleted``; store/load fire ``on_l2_keys_stored`` /
``on_l2_keys_accessed``. Together these drive the base class's byte
accounting and feed the coordinator's cache-event stream.
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
from typing import cast
import asyncio
import threading
import time

# Third Party
import aiofiles.os
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import EvictionConfig
from lmcache.v1.distributed.eviction import L2EvictionPolicy
from lmcache.v1.distributed.eviction_policy.isolated_lru import (
    IsolatedLRUEvictionPolicy,
)
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters import fs_l2_adapter
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.distributed.quota_manager import QuotaManager
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L2AdapterEvictionState,
    L2EvictionController,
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


class TestDelete:
    def test_delete_removes_keys_and_notifies(self, adapter: AdapterFixture) -> None:
        adp, listener = adapter
        k1, k2 = _key(b"\x01" * 4), _key(b"\x02" * 4)
        _store_and_wait(adp, [k1, k2], [b"x" * 100, b"y" * 40])
        assert dict(listener.stored) == {k1: 100, k2: 40}
        assert adp.get_usage().total_bytes_used == 140

        adp.delete([k1])

        assert listener.deleted == [k1]
        # Byte accounting shrank by exactly k1's stat'd size.
        assert adp.get_usage().total_bytes_used == 40
        # k1 is gone, k2 survives.
        assert _lookup_and_wait(adp, [k1, k2]) == [False, True]

    def test_delete_of_never_stored_key_reports_it_with_size_zero(
        self, adapter: AdapterFixture
    ) -> None:
        """A key with no file is no longer in storage, so it is reported;
        it was never counted, so usage is unchanged."""
        adp, listener = adapter
        k = _key(b"\xff" * 4)
        adp.delete([k])
        assert listener.deleted == [k]
        assert adp.get_usage().total_bytes_used == 0

    def test_repeated_delete_releases_bytes_once(self, adapter: AdapterFixture) -> None:
        adp, listener = adapter
        k, other = _key(b"\x01" * 4), _key(b"\x02" * 4)
        _store_and_wait(adp, [k, other], [b"z" * 10, b"o" * 15])
        adp.delete([k])
        adp.delete([k])
        assert listener.deleted == [k, k]
        assert adp.get_usage().total_bytes_used == 15

    def test_drops_key_deleted_by_peer_and_keeps_failed_delete(
        self, adapter: AdapterFixture, tmp_path: Path
    ) -> None:
        """Another adapter on the same directory deleted one key: it is
        reported and its stored bytes released. The other key's file cannot
        be removed: it is not reported and its bytes stay counted."""
        adp, listener = adapter
        gone, stuck = _key(b"\x01" * 4), _key(b"\x02" * 4)
        _store_and_wait(adp, [gone, stuck], [b"g" * 100, b"s" * 40])
        peer = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path)))
        try:
            peer.delete([gone])
        finally:
            peer.close()
        stuck_path = tmp_path / encode_fs_filename(stuck)
        stuck_path.unlink()
        (stuck_path / "child").mkdir(parents=True)  # unlink fails, not ENOENT

        adp.delete([gone, stuck])

        assert listener.deleted == [gone]
        assert adp.get_usage().total_bytes_used == 40
        assert stuck_path.exists()

    def test_delete_that_outlives_its_wait_still_releases_bytes(
        self, adapter: AdapterFixture, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """delete() stops waiting after DELETE_TIMEOUT_S, but the unlink
        carries on. When it finishes, the key is reported with the size it
        was stored with, so a slow delete does not leave its bytes counted."""
        adp, listener = adapter
        k, other = _key(b"\x01" * 4), _key(b"\x02" * 4)
        _store_and_wait(adp, [k, other], [b"k" * 10, b"o" * 15])

        release = threading.Event()
        real_unlink = aiofiles.os.unlink

        async def held_unlink(path: Path) -> None:
            while not release.is_set():
                await asyncio.sleep(0.01)
            await real_unlink(path)

        monkeypatch.setattr(aiofiles.os, "unlink", held_unlink)
        monkeypatch.setattr(fs_l2_adapter, "DELETE_TIMEOUT_S", 0.1)

        adp.delete([k])  # returns once its wait runs out
        assert listener.deleted == []
        release.set()

        deadline = time.monotonic() + 5.0
        while listener.deleted != [k] and time.monotonic() < deadline:
            time.sleep(0.01)
        assert listener.deleted == [k]
        assert adp.get_usage().total_bytes_used == 15

    def test_key_restored_while_its_batch_deletes_stays_counted_and_evictable(
        self, adapter: AdapterFixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """delete([a, b]) finds a's file already gone, and a is stored again
        while b's unlink is still running. The new a must stay counted and
        evictable once the batch finishes."""
        adp, listener = adapter
        lru = IsolatedLRUEvictionPolicy()
        adp.register_listener(L2EvictionPolicy(lru))
        a, b = _key(b"\x01" * 4), _key(b"\x02" * 4)
        _store_and_wait(adp, [a, b], [b"a" * 10, b"b" * 15])
        (tmp_path / encode_fs_filename(a)).unlink()  # removed by an operator

        b_path = tmp_path / encode_fs_filename(b)
        release = threading.Event()
        real_unlink = aiofiles.os.unlink

        async def unlink_holding_b(path: Path) -> None:
            while Path(path) == b_path and not release.is_set():
                await asyncio.sleep(0.01)
            await real_unlink(path)

        monkeypatch.setattr(aiofiles.os, "unlink", unlink_holding_b)
        monkeypatch.setattr(fs_l2_adapter, "DELETE_TIMEOUT_S", 0.1)

        adp.delete([a, b])  # a is done, b is held
        _store_and_wait(adp, [a], [b"A" * 20])
        release.set()

        deadline = time.monotonic() + 5.0
        while b not in listener.deleted and time.monotonic() < deadline:
            time.sleep(0.01)
        assert b in listener.deleted
        assert adp.get_usage().total_bytes_used == 20
        actions = lru.get_eviction_actions(1.0, cache_salt="alice")
        assert [key for action in actions for key in action.keys] == [a]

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

        adp.delete(keys)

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

    def test_load_after_delete_is_miss(self, adapter: AdapterFixture) -> None:
        """The documented race outcome: a load for a deleted key
        degrades to a miss, never an error."""
        adp, listener = adapter
        k = _key()
        _store_and_wait(adp, [k], [b"w" * 16])
        adp.delete([k])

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


def test_quota_eviction_recovers_after_files_are_removed_externally(
    adapter: AdapterFixture, tmp_path: Path
) -> None:
    """Per-tenant quota eviction on the fs tier, with the production
    controller loop. After an operator clears the cache directory, the
    tenant's accounted usage must again match its bytes on disk and stay
    within quota: keys whose files vanished must not stay counted (#7171)."""
    adp, _listener = adapter
    chunk, quota_chunks = 4096, 10
    quota = QuotaManager()
    quota.set_quota("alice", quota_chunks * chunk)
    controller = L2EvictionController(
        [
            L2AdapterEvictionState(
                adapter_id=0,
                adapter=adp,
                eviction_config=EvictionConfig(
                    eviction_policy="IsolatedLRU",
                    trigger_watermark=0.8,
                    eviction_ratio=0.5,
                ),
            )
        ],
        quota_manager=quota,
    )

    def accounted() -> int:
        return adp.get_usage().bytes_by_cache_salt.get("alice", 0)

    def on_disk() -> int:
        total = 0
        for path in tmp_path.glob("*.data"):
            try:
                total += path.stat().st_size
            except FileNotFoundError:  # evicted between glob and stat
                pass
        return total

    def wait_until_settled(timeout: float = 15.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if accounted() == on_disk() <= 0.8 * quota_chunks * chunk:
                return
            time.sleep(0.1)
        pytest.fail(f"accounted={accounted()} on_disk={on_disk()} did not settle")

    controller.start()
    try:
        keys = [_key(i.to_bytes(4, "big")) for i in range(12)]
        _store_and_wait(adp, keys, [b"a" * chunk] * len(keys))
        wait_until_settled()

        for path in tmp_path.glob("*.data"):
            path.unlink()  # operator frees disk space
        more = [_key(i.to_bytes(4, "big")) for i in range(100, 112)]
        _store_and_wait(adp, more, [b"b" * chunk] * len(more))

        wait_until_settled()
    finally:
        controller.stop()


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

    adp.delete([key])
    assert _lookup_and_wait(adp, [key]) == [False]
