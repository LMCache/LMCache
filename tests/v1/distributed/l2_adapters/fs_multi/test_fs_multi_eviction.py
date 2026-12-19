# SPDX-License-Identifier: Apache-2.0
"""Per-disk capacity limits and per-disk LRU eviction of the fs_multi
L2 adapter.

Design doc: docs/design/v1/distributed/l2_adapters/fs_multi.md
(Test plan, items 17-21).
"""

# Standard
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import cast
import random
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters.fs_multi_l2_adapter import (
    FSMultiL2Adapter,
    FSMultiL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj

NUM_DISKS = 4

# 2**-20 GiB = 1024 bytes exactly (both powers of two), so capacity
# arithmetic in these tests stays in exact integers.
KILOBYTES_PER_DISK_GB = 2**-20

# 512-byte objects against a 1024-byte cap: two files per disk fit.
OBJECT_SIZE = 512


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
    """Minimal MemoryObj stand-in exposing ``get_size`` and ``byte_array``."""

    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    def get_size(self) -> int:
        return len(self._data)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._data)


def _key(i: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=i.to_bytes(32, "little"),
        model_name="llama",
        kv_rank=0,
        cache_salt="tenant",
    )


def _bufs(payloads: list[bytes]) -> list[MemoryObj]:
    return cast("list[MemoryObj]", [_Buf(p) for p in payloads])


def _config(
    disk_dirs: list[Path], per_disk_capacity_gb: float = 0.0
) -> FSMultiL2AdapterConfig:
    return FSMultiL2AdapterConfig(
        paths=[str(d) for d in disk_dirs],
        per_disk_capacity_gb=per_disk_capacity_gb,
    )


def _picks(seed: int, n: int, num_disks: int = NUM_DISKS) -> list[int]:
    """The disk sequence a freshly seeded ``uniform_random`` picker draws.

    The design pins one ``rng.randrange(num_disks)`` per *new* key, drawn at
    submit time in submission order, so this mirrors the adapter exactly.
    """
    rng = random.Random(seed)
    return [rng.randrange(num_disks) for _ in range(n)]


def _store_and_wait(
    adp: FSMultiL2Adapter, keys: list[ObjectKey], payloads: list[bytes]
) -> None:
    task_id = adp.submit_store_task(keys, _bufs(payloads))
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        completed = adp.pop_completed_store_tasks()
        if task_id in completed:
            # L2StoreResult is an int: >= 0 success, -1 failure.
            assert int(completed[task_id]) >= 0
            return
        time.sleep(0.01)
    pytest.fail("store task did not complete within 10s")


def _lookup_and_wait(adp: FSMultiL2Adapter, keys: list[ObjectKey]) -> list[bool]:
    task_id = adp.submit_lookup_and_lock_task(
        keys, {0: MemoryLayoutDesc(shapes=[], dtypes=[])}
    )
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        bitmap = adp.query_lookup_and_lock_result(task_id)
        if bitmap is not None:
            return [bitmap.test(i) for i in range(len(keys))]
        time.sleep(0.01)
    pytest.fail("lookup task did not complete within 5s")


def _data_files(disk: Path) -> list[Path]:
    return [p for p in disk.iterdir() if p.suffix == ".data"]


def _anywhere(dirs: list[Path], key: ObjectKey) -> bool:
    return any((d / encode_fs_filename(key)).is_file() for d in dirs)


@pytest.fixture
def disk_dirs(tmp_path: Path) -> Iterator[list[Path]]:
    dirs = [tmp_path / f"d{i}" for i in range(NUM_DISKS)]
    for d in dirs:
        d.mkdir()
    yield dirs


def test_store_past_limit_evicts_oldest_per_disk(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs, KILOBYTES_PER_DISK_GB))
    listener = _RecordingListener()
    adp.register_listener(listener)  # type: ignore[arg-type]
    try:
        adp._rng.seed(0)
        keys = [_key(i) for i in range(24)]
        _store_and_wait(adp, keys, [b"x" * OBJECT_SIZE] * 24)

        picks = _picks(0, 24)

        # Aggregate capacity is declared for get_usage; the capability
        # signal stays false because eviction is internal and per disk.
        assert adp.get_usage().total_capacity_bytes == 4 * 1024
        assert adp.supports_global_eviction is False

        remaining_keys = set()
        evicted_keys = set()
        for disk_index, disk in enumerate(disk_dirs):
            # Usage at or under the cap on every touched disk.
            assert adp._disk_usage[disk_index] <= 1024
            on_disk = [i for i, p in enumerate(picks) if p == disk_index]
            survivors, evicted = on_disk[-2:], on_disk[:-2]
            assert len(_data_files(disk)) == len(survivors)
            for i in survivors:
                assert (disk / encode_fs_filename(keys[i])).is_file()
                remaining_keys.add(keys[i])
            for i in evicted:
                assert not _anywhere(disk_dirs, keys[i])
                evicted_keys.add(keys[i])

        # Evictions were notified and byte accounting dropped accordingly.
        assert set(listener.deleted) == evicted_keys
        assert adp.get_usage().total_bytes_used == len(remaining_keys) * OBJECT_SIZE
    finally:
        adp.close()


def test_eviction_touches_only_the_over_limit_disk(disk_dirs: list[Path]) -> None:
    # Seed 0 over 24 keys: counts {2: 8, 3: 7, 0: 5, 1: 4}. A cap of 7 files
    # leaves only disk 2 (8 files) over the limit; disk 3 sits exactly at it.
    picks = _picks(0, 24)
    counts = Counter(picks)
    over_disk = max(counts, key=lambda d: counts[d])
    assert counts[over_disk] == 8
    assert all(c <= 7 for d, c in counts.items() if d != over_disk)

    adp = FSMultiL2Adapter(_config(disk_dirs, 7 * OBJECT_SIZE / 2**30))
    try:
        adp._rng.seed(0)
        keys = [_key(i) for i in range(24)]
        _store_and_wait(adp, keys, [b"x" * OBJECT_SIZE] * 24)

        for disk_index, disk in enumerate(disk_dirs):
            expected = counts[disk_index] - (1 if disk_index == over_disk else 0)
            assert len(_data_files(disk)) == expected

        # The evicted key is the first pick that landed on the over-limit disk.
        evicted_key = keys[picks.index(over_disk)]
        assert not _anywhere(disk_dirs, evicted_key)
        assert adp.get_usage().total_bytes_used == 23 * OBJECT_SIZE
    finally:
        adp.close()


def test_restored_key_outlives_older_untouched_keys(disk_dirs: list[Path]) -> None:
    # Seed 2 draws [0, 0, 0]: a, b and c all land on disk 0.
    assert _picks(2, 3) == [0, 0, 0]
    adp = FSMultiL2Adapter(_config(disk_dirs, KILOBYTES_PER_DISK_GB))
    try:
        adp._rng.seed(2)
        a, b, c = _key(0), _key(1), _key(2)
        _store_and_wait(adp, [a], [b"a" * OBJECT_SIZE])  # LRU order: [a]
        _store_and_wait(adp, [b], [b"b" * OBJECT_SIZE])  # [a, b]
        # Dedup-skips the write but refreshes a's recency: [b, a]
        _store_and_wait(adp, [a], [b"a" * OBJECT_SIZE])
        # Pushes disk 0 to 3 files > cap of 2: evicts b, not a.
        _store_and_wait(adp, [c], [b"c" * OBJECT_SIZE])
    finally:
        adp.close()

    assert not _anywhere(disk_dirs, b)
    assert (disk_dirs[0] / encode_fs_filename(a)).is_file()
    assert (disk_dirs[0] / encode_fs_filename(c)).is_file()


def test_explicit_delete_updates_structures_and_accounting(
    disk_dirs: list[Path],
) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs))
    listener = _RecordingListener()
    adp.register_listener(listener)  # type: ignore[arg-type]
    try:
        adp._rng.seed(0)
        a, b = _key(0), _key(1)
        _store_and_wait(adp, [a, b], [b"a" * 100, b"b" * 40])
        assert adp.get_usage().total_bytes_used == 140

        adp.delete([a])

        assert listener.deleted == [a]
        assert adp.get_usage().total_bytes_used == 40
        assert sum(adp._disk_usage) == 40
        assert all(a not in lru for lru in adp._disk_lru)
        assert _lookup_and_wait(adp, [a, b]) == [False, True]
        assert not _anywhere(disk_dirs, a)
    finally:
        adp.close()


def test_oversized_object_is_evicted_once_alone(disk_dirs: list[Path]) -> None:
    """The documented edge case: an object larger than the per-disk limit
    is stored successfully and then evicted as the disk's only (oldest)
    entry; the next lookup misses."""
    adp = FSMultiL2Adapter(_config(disk_dirs, KILOBYTES_PER_DISK_GB))
    try:
        adp._rng.seed(0)
        key = _key(0)
        _store_and_wait(adp, [key], [b"x" * 2048])

        assert adp.get_usage().total_bytes_used == 0
        assert all(usage == 0 for usage in adp._disk_usage)
        assert _lookup_and_wait(adp, [key]) == [False]
    finally:
        adp.close()
    assert not [p for d in disk_dirs for p in _data_files(d)]
