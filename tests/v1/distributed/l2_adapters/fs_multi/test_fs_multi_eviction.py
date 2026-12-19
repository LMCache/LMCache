# SPDX-License-Identifier: Apache-2.0
"""Per-disk capacity limits and per-disk LRU eviction of the fs_multi
L2 adapter.

Design doc: docs/design/v1/distributed/l2_adapters/fs_multi.md
(Test plan, items 17-21).

Placement is observed through the files on disk, never through a simulated
rng sequence: any uniform draw (randrange, randint, choice) satisfies these
tests.
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
from typing import cast
import os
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

# A per-disk cap of 1024 bytes, expressed in GiB (1024 / 2**30); both
# numbers are powers of two, so the conversion is exact.
CAP_1024_BYTES_GB = 1024 / 2**30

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
    disk_dirs: list[Path],
    per_disk_capacity_gb: float = 0.0,
    random_seed: int | None = None,
) -> FSMultiL2AdapterConfig:
    return FSMultiL2AdapterConfig(
        paths=[str(d) for d in disk_dirs],
        per_disk_capacity_gb=per_disk_capacity_gb,
        random_seed=random_seed,
    )


def _write_preexisting(
    disk: Path, key: ObjectKey, payload: bytes, *, mtime: float
) -> None:
    """Lay down a canonical file as a previous run or another process."""
    path = disk / encode_fs_filename(key)
    path.write_bytes(payload)
    os.utime(path, (mtime, mtime))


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


def _find_disk(disk_dirs: list[Path], key: ObjectKey) -> int | None:
    """The index of the disk holding *key*'s file, from the filesystem."""
    name = encode_fs_filename(key)
    for i, disk in enumerate(disk_dirs):
        if (disk / name).is_file():
            return i
    return None


def _anywhere(disk_dirs: list[Path], key: ObjectKey) -> bool:
    return _find_disk(disk_dirs, key) is not None


@pytest.fixture
def disk_dirs(tmp_path: Path) -> Iterator[list[Path]]:
    dirs = [tmp_path / f"d{i}" for i in range(NUM_DISKS)]
    for d in dirs:
        d.mkdir()
    yield dirs


def test_store_past_limit_evicts_oldest_per_disk(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs, CAP_1024_BYTES_GB, random_seed=0))
    listener = _RecordingListener()
    adp.register_listener(listener)  # type: ignore[arg-type]
    try:
        keys = [_key(i) for i in range(24)]
        _store_and_wait(adp, keys, [b"x" * OBJECT_SIZE] * 24)

        # Aggregate capacity is declared for get_usage; the capability
        # signal stays false because eviction is internal and per disk.
        assert adp.get_usage().total_capacity_bytes == 4 * 1024
        assert adp.supports_global_eviction is False

        # Every disk is at or under its own cap: at most two 512-byte files.
        for disk in disk_dirs:
            assert len(_data_files(disk)) <= 2

        # Evictions were notified, and the accounting matches the files
        # that actually survived on disk.
        survivors = {key for key in keys if _anywhere(disk_dirs, key)}
        evicted = set(listener.deleted)
        assert evicted | survivors == set(keys)
        assert not evicted & survivors
        assert evicted
        on_disk_bytes = sum(
            p.stat().st_size for disk in disk_dirs for p in _data_files(disk)
        )
        assert adp.get_usage().total_bytes_used == on_disk_bytes == (
            len(survivors) * OBJECT_SIZE
        )
    finally:
        adp.close()


def test_eviction_touches_only_the_over_limit_disk(disk_dirs: list[Path]) -> None:
    # Eight files on disk 0 (one over the 7-file cap), one on each other
    # disk: eleven files in total, far below the aggregate capacity of 28
    # files. An aggregate-capacity rule would evict nothing; the per-disk
    # rule must prune disk 0 as soon as a store lands there.
    cap_files = 7
    disk0_keys = [_key(100 + i) for i in range(8)]
    other_keys = [_key(200 + i) for i in range(3)]
    for i, key in enumerate(disk0_keys):
        _write_preexisting(disk_dirs[0], key, b"o" * OBJECT_SIZE, mtime=1000.0 + i)
    for i, key in enumerate(other_keys):
        _write_preexisting(
            disk_dirs[1 + i], key, b"x" * OBJECT_SIZE, mtime=5000.0 + i
        )

    adp = FSMultiL2Adapter(
        _config(disk_dirs, cap_files * OBJECT_SIZE / 2**30, random_seed=0)
    )
    try:
        # The scan adopted everything; startup itself evicts nothing.
        assert adp.get_usage().total_bytes_used == 11 * OBJECT_SIZE
        assert all(_anywhere(disk_dirs, key) for key in disk0_keys + other_keys)

        # Store one key at a time until an eviction shows up. While the
        # aggregate usage is still below the aggregate capacity, any
        # eviction can only come from the per-disk rule.
        evicted = []
        for i in range(24):
            _store_and_wait(adp, [_key(300 + i)], [b"n" * OBJECT_SIZE])
            evicted = [
                k for k in disk0_keys + other_keys if not _anywhere(disk_dirs, k)
            ]
            if evicted:
                assert adp.get_usage().total_bytes_used <= (
                    NUM_DISKS * cap_files * OBJECT_SIZE
                )
                break
        assert evicted, "no store landed on the over-limit disk within 24 tries"

        # On every disk, the pre-created files missing form its
        # mtime-oldest-first prefix.
        by_disk = [disk0_keys, [other_keys[0]], [other_keys[1]], [other_keys[2]]]
        for keys_on_disk in by_disk:
            missing = [k for k in keys_on_disk if not _anywhere(disk_dirs, k)]
            assert missing == keys_on_disk[: len(missing)]

        # Every disk ends at or under its own cap.
        for disk in disk_dirs:
            assert len(_data_files(disk)) <= cap_files
    finally:
        adp.close()


def test_restored_key_refreshes_recency(disk_dirs: list[Path]) -> None:
    # A three-file cap per disk.
    adp = FSMultiL2Adapter(
        _config(disk_dirs, 3 * OBJECT_SIZE / 2**30, random_seed=0)
    )
    try:
        # Store keys one at a time until two of them share a disk (five
        # keys over four disks guarantee a pair by pigeonhole).
        pair_disk = None
        stored: list[ObjectKey] = []
        for i in range(30):
            key = _key(i)
            _store_and_wait(adp, [key], [b"x" * OBJECT_SIZE])
            stored.append(key)
            counts = [
                sum(1 for k in stored if _find_disk(disk_dirs, k) == d)
                for d in range(NUM_DISKS)
            ]
            if 2 in counts:
                pair_disk = counts.index(2)
                break
        assert pair_disk is not None, "no disk received two keys within 30 stores"

        on_disk = [k for k in stored if _find_disk(disk_dirs, k) == pair_disk]
        first_stored, second_stored = on_disk[0], on_disk[1]

        # White-box: the per-disk LRU is ordered oldest..newest, so the
        # first-stored key is the eviction candidate before the re-store.
        assert list(adp._disk_lru[pair_disk])[-2:] == [first_stored, second_stored]

        # Re-store: the write is dedup-skipped but the recency must refresh.
        _store_and_wait(adp, [first_stored], [b"x" * OBJECT_SIZE])
        assert list(adp._disk_lru[pair_disk])[-2:] == [
            second_stored,
            first_stored,
        ]

        # Black-box: push the pair's disk over its cap by storing more keys;
        # the refreshed key outlives the older untouched one.
        for i in range(30, 70):
            _store_and_wait(adp, [_key(i)], [b"y" * OBJECT_SIZE])
            if not _anywhere(disk_dirs, second_stored):
                break
        assert not _anywhere(disk_dirs, second_stored)
        assert _anywhere(disk_dirs, first_stored)
    finally:
        adp.close()


def test_explicit_delete_updates_structures_and_accounting(
    disk_dirs: list[Path],
) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs, random_seed=0))
    listener = _RecordingListener()
    adp.register_listener(listener)  # type: ignore[arg-type]
    try:
        a, b = _key(0), _key(1)
        _store_and_wait(adp, [a, b], [b"a" * 100, b"b" * 40])
        assert adp.get_usage().total_bytes_used == 140

        adp.delete([a])

        assert listener.deleted == [a]
        assert adp.get_usage().total_bytes_used == 40
        assert _lookup_and_wait(adp, [a, b]) == [False, True]
        assert not _anywhere(disk_dirs, a)
        assert _anywhere(disk_dirs, b)
    finally:
        adp.close()


def test_oversized_object_is_evicted_once_alone(disk_dirs: list[Path]) -> None:
    """The documented edge case: an object larger than the per-disk limit
    is stored successfully and then evicted as the disk's only (oldest)
    entry; the next lookup misses."""
    adp = FSMultiL2Adapter(_config(disk_dirs, CAP_1024_BYTES_GB, random_seed=0))
    try:
        key = _key(0)
        _store_and_wait(adp, [key], [b"x" * 2048])

        assert adp.get_usage().total_bytes_used == 0
        assert _lookup_and_wait(adp, [key]) == [False]
    finally:
        adp.close()
    assert not [p for d in disk_dirs for p in _data_files(d)]
