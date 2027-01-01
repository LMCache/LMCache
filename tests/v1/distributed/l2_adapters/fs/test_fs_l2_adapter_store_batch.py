# SPDX-License-Identifier: Apache-2.0
"""Store batching in the FS L2 adapter.

``_execute_store`` hands a bounded batch to one executor job instead of
submitting every open/write/replace separately. These tests pin the
behaviour that must not change: every key is persisted, a failing key does
not hide the others, and an existing file is not overwritten unless it is empty.
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
from typing import cast
import errno
import mmap
import os
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj


class _Buf:
    """Minimal MemoryObj stand-in exposing ``get_size`` and ``byte_array``."""

    def __init__(self, data: bytes, *, fail_on_byte_array: bool = False) -> None:
        # Page-aligned, so use_odirect takes the O_DIRECT path where it can.
        self._data = mmap.mmap(-1, len(data))
        self._data[: len(data)] = data
        self._fail_on_byte_array = fail_on_byte_array

    def get_size(self) -> int:
        return len(self._data)

    @property
    def byte_array(self) -> memoryview:
        if self._fail_on_byte_array:
            raise AssertionError("byte_array read despite the file existing")
        return memoryview(self._data)


class _Listener:
    def __init__(self) -> None:
        self.stored: list[tuple[ObjectKey, int]] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.stored.extend(zip(keys, sizes, strict=True))

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        pass


def _key(i: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=i.to_bytes(32, "little"),
        model_name="llama",
        kv_rank=0,
        cache_salt="tenant",
    )


def _bufs(payloads: list[bytes]) -> list[MemoryObj]:
    return cast("list[MemoryObj]", [_Buf(p) for p in payloads])


def _store(adp: FSL2Adapter, keys: list[ObjectKey], payloads: list[bytes]) -> bool:
    task_id = adp.submit_store_task(keys, _bufs(payloads))
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        done = adp.pop_completed_store_tasks()
        if task_id in done:
            return int(done[task_id]) >= 0
        time.sleep(0.005)
    raise AssertionError("store task did not complete within 10s")


def _load(adp: FSL2Adapter, key: ObjectKey, size: int) -> bytes | None:
    """Return the *size* bytes loaded for *key*, or None on a miss."""
    buf = _Buf(bytes(size))
    task_id = adp.submit_load_task([key], cast("list[MemoryObj]", [buf]))
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        bitmap = adp.query_load_result(task_id)
        if bitmap is not None:
            return bytes(buf.byte_array) if bitmap.test(0) else None
        time.sleep(0.005)
    raise AssertionError("load task did not complete within 10s")


@pytest.fixture
def adapter(tmp_path: Path) -> Iterator[tuple[FSL2Adapter, _Listener]]:
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path)))
    listener = _Listener()
    adp.register_listener(listener)  # type: ignore[arg-type]
    try:
        yield adp, listener
    finally:
        adp.close()


def test_store_batch_persists_every_key(
    adapter: tuple[FSL2Adapter, _Listener],
) -> None:
    adp, listener = adapter
    keys = [_key(i) for i in range(100)]
    payloads = [bytes([i]) * (32 + i) for i in range(100)]

    assert _store(adp, keys, payloads)

    stored = dict(listener.stored)
    assert stored == {
        key: len(payload) for key, payload in zip(keys, payloads, strict=False)
    }
    assert adp.get_usage().total_bytes_used == sum(len(p) for p in payloads)
    assert len(os.listdir(adp._base_path)) == len(keys)


def test_store_batch_does_not_hide_a_failed_key(
    adapter: tuple[FSL2Adapter, _Listener],
    tmp_path: Path,
) -> None:
    adp, listener = adapter
    keys = [_key(i) for i in range(8)]
    payloads = [b"x" * 64 for _ in keys]
    # Make the temp path of one key unusable: the write fails, but the rest of
    # the batch is still expected to land.
    blocked = adp._key_to_file_and_tmp_path(keys[3])[1]
    blocked.mkdir(parents=True)

    assert not _store(adp, keys, payloads)

    stored = set(dict(listener.stored))
    assert keys[3] not in stored
    assert len(stored) == len(keys) - 1
    data_files = [p for p in Path(adp._base_path).iterdir() if p.suffix == ".data"]
    assert len(data_files) == len(keys) - 1


def test_store_batch_checks_existing_before_byte_array(
    adapter: tuple[FSL2Adapter, _Listener],
) -> None:
    adp, listener = adapter
    key = _key(0)
    adp._key_to_file_and_tmp_path(key)[0].write_bytes(b"already here")

    task_id = adp.submit_store_task(
        [key], cast("list[MemoryObj]", [_Buf(b"new bytes", fail_on_byte_array=True)])
    )
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        done = adp.pop_completed_store_tasks()
        if task_id in done:
            assert int(done[task_id]) >= 0
            break
        time.sleep(0.005)
    else:
        raise AssertionError("store task did not complete within 10s")
    assert listener.stored == []


def test_store_batch_checks_the_byte_limit_before_adding(
    adapter: tuple[FSL2Adapter, _Listener],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adp, _ = adapter
    adp._STORE_JOB_MAX_BYTES = 10
    adp._STORE_JOB_MAX_KEYS = 100
    calls: list[int] = []
    original = adp._store_keys_sync

    def wrapped(batch):  # type: ignore[no-untyped-def]
        calls.append(len(batch))
        return original(batch)

    monkeypatch.setattr(adp, "_store_keys_sync", wrapped)
    keys = [_key(i) for i in range(5)]
    assert _store(adp, keys, [b"x" * 4 for _ in keys])
    assert calls == [2, 2, 1]


def test_store_batch_skips_an_existing_file(
    adapter: tuple[FSL2Adapter, _Listener],
) -> None:
    adp, listener = adapter
    key = _key(0)
    final = adp._key_to_file_and_tmp_path(key)[0]
    final.write_bytes(b"already here")

    assert _store(adp, [key], [b"new bytes"])

    assert final.read_bytes() == b"already here"
    assert listener.stored == []


@pytest.mark.parametrize("checksum", ["none", "crc32"])
@pytest.mark.parametrize("use_odirect", [False, True])
def test_store_replaces_an_empty_file(
    tmp_path: Path, use_odirect: bool, checksum: str
) -> None:
    """A host crash can leave an empty file. The key misses until the next
    store, which writes the object and counts it once."""
    adp = FSL2Adapter(
        FSL2AdapterConfig(
            base_path=str(tmp_path), use_odirect=use_odirect, checksum=checksum
        )
    )
    listener = _Listener()
    adp.register_listener(listener)  # type: ignore[arg-type]
    key, payload = _key(0), bytes(range(256)) * 32
    final = adp._key_to_file_and_tmp_path(key)[0]
    final.touch()

    try:
        assert _load(adp, key, len(payload)) is None
        assert _store(adp, [key], [payload])
        assert _load(adp, key, len(payload)) == payload
        size = final.stat().st_size
        assert listener.stored == [(key, size)]
        assert adp.get_usage().total_bytes_used == size
    finally:
        adp.close()


def test_store_batch_survives_a_failed_size_check(
    adapter: tuple[FSL2Adapter, _Listener],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A file whose size cannot be read is skipped like any existing file, and
    the other keys of the batch are stored and reported."""
    adp, listener = adapter
    keys = [_key(i) for i in range(3)]
    unreadable = adp._key_to_file_and_tmp_path(keys[1])[0]
    unreadable.write_bytes(b"already here")
    real_getsize = os.path.getsize

    def getsize(path: str | Path) -> int:
        if Path(path) == unreadable:
            raise OSError(errno.ESTALE, "Stale file handle")
        return real_getsize(path)

    monkeypatch.setattr(os.path, "getsize", getsize)

    assert _store(adp, keys, [b"new"] * 3)
    assert listener.stored == [(keys[0], 3), (keys[2], 3)]
    assert unreadable.read_bytes() == b"already here"
