# SPDX-License-Identifier: Apache-2.0
"""Store/lookup/load round trips and restart recovery of the fs_multi
L2 adapter.

Design doc: docs/design/v1/distributed/l2_adapters/fs_multi.md
(Test plan, items 13-16).
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
from typing import cast
import os
import random
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
)
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters.fs_multi_l2_adapter import (
    FSMultiL2Adapter,
    FSMultiL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj

NUM_DISKS = 4

# 2**-20 GiB = 1024 bytes exactly (both powers of two), so capacity
# arithmetic in the eviction tests stays in exact integers.
KILOBYTES_PER_DISK_GB = 2**-20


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


def _load_and_wait(
    adp: FSMultiL2Adapter, keys: list[ObjectKey], dsts: list[_Buf]
) -> list[bool]:
    task_id = adp.submit_load_task(keys, cast("list[MemoryObj]", dsts))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        bitmap = adp.query_load_result(task_id)
        if bitmap is not None:
            return [bitmap.test(i) for i in range(len(keys))]
        time.sleep(0.01)
    pytest.fail("load task did not complete within 5s")


@pytest.fixture
def disk_dirs(tmp_path: Path) -> Iterator[list[Path]]:
    dirs = [tmp_path / f"d{i}" for i in range(NUM_DISKS)]
    for d in dirs:
        d.mkdir()
    yield dirs


def test_store_lookup_load_roundtrip_including_2d(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs))
    try:
        adp._rng.seed(0)
        keys = [_key(i) for i in range(4)]
        payloads = [bytes([i]) * (16 + i) for i in range(4)]
        _store_and_wait(adp, keys, payloads)

        assert _lookup_and_wait(adp, keys) == [True] * 4

        rows = [
            GroupedObjectKeys(
                keys=keys[:2],
                object_group_id=0,
                layout_desc=MemoryLayoutDesc(shapes=[], dtypes=[]),
            ),
            GroupedObjectKeys(
                keys=keys[2:],
                object_group_id=1,
                layout_desc=MemoryLayoutDesc(shapes=[], dtypes=[]),
            ),
        ]
        task_id = adp.submit_lookup_and_lock_2d_task(rows)
        deadline = time.monotonic() + 5.0
        result = None
        while time.monotonic() < deadline:
            result = adp.query_lookup_and_lock_2d_result(task_id, key_groups=rows)
            if result is not None:
                break
            time.sleep(0.01)
        assert result is not None, "2D lookup task did not complete within 5s"
        assert [row.popcount() for row in result] == [2, 2]

        dsts = [_Buf(b"\x00" * len(p)) for p in payloads]
        assert _load_and_wait(adp, keys, dsts) == [True] * 4
        assert [bytes(dst.byte_array) for dst in dsts] == payloads

        # Fire-and-forget unlock must not raise (no-op for the FS family).
        adp.submit_unlock(keys)
    finally:
        adp.close()


def test_startup_scan_rebuilds_usage_and_mtime_order(disk_dirs: list[Path]) -> None:
    older, newer, other_disk_key = _key(0), _key(1), _key(2)
    _write_preexisting(disk_dirs[0], older, b"o" * 512, mtime=1000.0)
    _write_preexisting(disk_dirs[0], newer, b"n" * 512, mtime=2000.0)
    _write_preexisting(disk_dirs[1], other_disk_key, b"x" * 512, mtime=1000.0)

    adp = FSMultiL2Adapter(_config(disk_dirs, KILOBYTES_PER_DISK_GB))
    try:
        # Usage is rebuilt from the scan, not from this process's writes.
        assert adp._disk_usage == [1024, 512, 0, 0]
        assert _lookup_and_wait(adp, [older, newer, other_disk_key]) == [True] * 3

        dst = _Buf(b"\x00" * 512)
        assert _load_and_wait(adp, [older], [dst]) == [True]
        assert bytes(dst.byte_array) == b"o" * 512

        # Seed 2 draws its first pick on disk 0, pushing it over the limit;
        # the mtime-oldest adopted file is the first eviction candidate.
        assert _picks(2, 1) == [0]
        adp._rng.seed(2)
        fresh = _key(3)
        _store_and_wait(adp, [fresh], [b"f" * 512])

        assert adp._disk_usage == [1024, 512, 0, 0]
        assert _lookup_and_wait(adp, [older, newer, fresh]) == [False, True, True]
        assert not (disk_dirs[0] / encode_fs_filename(older)).is_file()
        assert (disk_dirs[0] / encode_fs_filename(newer)).is_file()
        assert (disk_dirs[0] / encode_fs_filename(fresh)).is_file()
    finally:
        adp.close()


def test_file_created_after_startup_is_found_by_probe(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs))
    try:
        foreign = _key(9)
        (disk_dirs[2] / encode_fs_filename(foreign)).write_bytes(b"late" * 16)

        assert _lookup_and_wait(adp, [foreign]) == [True]
        dst = _Buf(b"\x00" * 64)
        assert _load_and_wait(adp, [foreign], [dst]) == [True]
        assert bytes(dst.byte_array) == b"late" * 16
        # The probe back-fills the index.
        assert adp._key_disk.get(foreign) == 2
    finally:
        adp.close()


def test_load_survives_a_lost_index_entry(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs))
    try:
        adp._rng.seed(0)
        key = _key(0)
        _store_and_wait(adp, [key], [b"z" * 32])

        # The index is only a cache: losing an entry must not lose the data.
        adp._key_disk.pop(key)
        dst = _Buf(b"\x00" * 32)
        assert _load_and_wait(adp, [key], [dst]) == [True]
        assert bytes(dst.byte_array) == b"z" * 32
        assert adp._key_disk.get(key) is not None
    finally:
        adp.close()
