# SPDX-License-Identifier: Apache-2.0
"""Concurrency and ordering guarantees for FSL2Adapter load/store/lookup."""

# Standard
from collections.abc import Iterator
from pathlib import Path
from typing import cast
import ctypes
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

_ALIGN = 4096


class _Buf:
    """Page-aligned MemoryObj stand-in for both buffered and O_DIRECT tests."""

    def __init__(self, data: bytes) -> None:
        self._raw = bytearray(len(data) + 2 * _ALIGN)
        base = ctypes.addressof((ctypes.c_byte * 1).from_buffer(self._raw))
        start = (-base) % _ALIGN
        self._view = memoryview(self._raw)[start : start + len(data)]
        self._view[:] = data

    def get_size(self) -> int:
        return len(self._view)

    @property
    def byte_array(self) -> memoryview:
        return self._view


class _Listener:
    def __init__(self) -> None:
        self.stored: list[tuple[ObjectKey, int]] = []
        self.accessed: list[ObjectKey] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.stored.extend(zip(keys, sizes, strict=True))

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        self.accessed.extend(keys)

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        pass


def _key(i: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=i.to_bytes(32, "little"),
        model_name="llama",
        kv_rank=0,
        cache_salt="conc",
    )


def _wait(poll, what: str):  # type: ignore[no-untyped-def]
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        result = poll()
        if result is not None:
            return result
        time.sleep(0.005)
    pytest.fail(f"{what} did not complete within 10s")


def _store(adp: FSL2Adapter, keys: list[ObjectKey], payloads: list[bytes]) -> bool:
    bufs = cast("list[MemoryObj]", [_Buf(p) for p in payloads])
    task_id = adp.submit_store_task(keys, bufs)
    res = _wait(lambda: adp.pop_completed_store_tasks().get(task_id), "store")
    return bool(res.is_successful())


def _lookup(adp: FSL2Adapter, keys: list[ObjectKey]) -> list[bool]:
    task_id = adp.submit_lookup_and_lock_task(
        keys, {0: MemoryLayoutDesc(shapes=[], dtypes=[])}
    )
    bm = _wait(lambda: adp.query_lookup_and_lock_result(task_id), "lookup")
    return [bm.test(i) for i in range(len(keys))]


def _load(
    adp: FSL2Adapter, keys: list[ObjectKey], size: int
) -> tuple[list[bool], list[_Buf]]:
    bufs = [_Buf(b"\x00" * size) for _ in keys]
    task_id = adp.submit_load_task(keys, cast("list[MemoryObj]", bufs))
    bm = _wait(lambda: adp.query_load_result(task_id), "load")
    return [bm.test(i) for i in range(len(keys))], bufs


@pytest.fixture
def adapter(tmp_path: Path) -> Iterator[tuple[FSL2Adapter, _Listener]]:
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path)))
    listener = _Listener()
    adp.register_listener(listener)  # type: ignore[arg-type]
    try:
        yield adp, listener
    finally:
        adp.close()


def test_store_batches_run_concurrently(
    adapter: tuple[FSL2Adapter, _Listener],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple store batches must overlap in flight across executor threads."""
    adp, _ = adapter
    adp._STORE_JOB_MAX_KEYS = 2
    barrier = threading.Barrier(2, timeout=3.0)
    original = adp._store_keys_sync

    def synced(batch):  # type: ignore[no-untyped-def]
        barrier.wait()
        return original(batch)

    monkeypatch.setattr(adp, "_store_keys_sync", synced)
    keys = [_key(i) for i in range(4)]
    assert _store(adp, keys, [b"a" * 64 for _ in keys])


def test_odirect_load_runs_concurrently(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """O_DIRECT loads must overlap in flight across executor threads."""
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path), use_odirect=True))
    try:
        keys = [_key(i) for i in range(4)]
        payloads = [bytes([i + 1]) * _ALIGN for i in range(4)]
        assert _store(adp, keys, payloads)

        barrier = threading.Barrier(2, timeout=3.0)
        entered = 0
        lock = threading.Lock()
        original = adp._read_with_odirect_verified

        def synced(file_path, dst_buf):  # type: ignore[no-untyped-def]
            nonlocal entered
            with lock:
                first_two = entered < 2
                entered += 1
            if first_two:
                barrier.wait()
            return original(file_path, dst_buf)

        monkeypatch.setattr(adp, "_read_with_odirect_verified", synced)
        hits, bufs = _load(adp, keys, _ALIGN)
        assert hits == [True] * 4
        assert [bytes(b.byte_array) for b in bufs] == payloads
    finally:
        adp.close()


def test_store_deduplicates_duplicate_keys_across_batches(
    adapter: tuple[FSL2Adapter, _Listener],
) -> None:
    """Duplicate keys in one store task must not race on the same tmp_path."""
    adp, listener = adapter
    adp._STORE_JOB_MAX_KEYS = 1
    k0, k1 = _key(0), _key(1)
    assert _store(adp, [k0, k1, k0, k1], [b"A" * 32, b"B" * 32, b"C" * 32, b"D" * 32])

    assert dict(listener.stored) == {k0: 32, k1: 32}
    assert adp.get_usage().total_bytes_used == 64
    assert adp._key_to_path(k0).read_bytes() == b"A" * 32
    assert adp._key_to_path(k1).read_bytes() == b"B" * 32


@pytest.mark.parametrize("use_odirect", [False, True], ids=["buffered", "odirect"])
def test_wide_concurrent_lookup_and_load_preserve_indices(
    tmp_path: Path,
    use_odirect: bool,
) -> None:
    """Batches wider than _LOAD_CONCURRENCY/_LOOKUP_CONCURRENCY isolate misses
    and preserve exact index ordering in bitmaps and access notifications."""
    adp = FSL2Adapter(
        FSL2AdapterConfig(base_path=str(tmp_path), use_odirect=use_odirect)
    )
    listener = _Listener()
    adp.register_listener(listener)  # type: ignore[arg-type]
    try:
        adp._LOAD_CONCURRENCY = 4
        adp._LOOKUP_CONCURRENCY = 4
        n = 24
        all_keys = [_key(i) for i in range(n)]
        present_indices = [i for i in range(n) if i % 3 != 1]
        present_keys = [all_keys[i] for i in present_indices]
        payloads = [bytes([(i * 17 + 3) % 251]) * _ALIGN for i in present_indices]

        assert _store(adp, present_keys, payloads)

        expected_hits = [i % 3 != 1 for i in range(n)]
        assert _lookup(adp, all_keys) == expected_hits

        hits, bufs = _load(adp, all_keys, _ALIGN)
        assert hits == expected_hits
        for idx, payload in zip(present_indices, payloads, strict=True):
            assert bytes(bufs[idx].byte_array) == payload
        assert listener.accessed == present_keys
    finally:
        adp.close()
