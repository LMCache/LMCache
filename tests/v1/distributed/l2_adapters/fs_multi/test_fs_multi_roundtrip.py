# SPDX-License-Identifier: Apache-2.0
"""Store/lookup/load round trips and restart recovery of the fs_multi
L2 adapter.

Design doc: docs/design/v1/distributed/l2_adapters/fs_multi.md
(Test plan, items 13-16).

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

# A per-disk cap of 1024 bytes, expressed in GiB (1024 / 2**30); both
# numbers are powers of two, so the conversion is exact.
CAP_1024_BYTES_GB = 1024 / 2**30

OLD_PAYLOAD = 512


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


def _find_disk(disk_dirs: list[Path], key: ObjectKey) -> int | None:
    """The index of the disk holding *key*'s file, from the filesystem."""
    name = encode_fs_filename(key)
    for i, disk in enumerate(disk_dirs):
        if (disk / name).is_file():
            return i
    return None


@pytest.fixture
def disk_dirs(tmp_path: Path) -> Iterator[list[Path]]:
    dirs = [tmp_path / f"d{i}" for i in range(NUM_DISKS)]
    for d in dirs:
        d.mkdir()
    yield dirs


def test_store_lookup_load_roundtrip_including_2d(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs, random_seed=0))
    try:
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
    # Two pre-existing files per disk (mtimes 1000 and 2000); the cap of
    # 1024 bytes admits exactly two 512-byte files per disk.
    oldest_keys = [_key(100 + 2 * d) for d in range(NUM_DISKS)]
    newest_keys = [_key(101 + 2 * d) for d in range(NUM_DISKS)]
    for d in range(NUM_DISKS):
        _write_preexisting(
            disk_dirs[d], oldest_keys[d], b"o" * OLD_PAYLOAD, mtime=1000.0
        )
        _write_preexisting(
            disk_dirs[d], newest_keys[d], b"n" * OLD_PAYLOAD, mtime=2000.0
        )

    adp = FSMultiL2Adapter(_config(disk_dirs, CAP_1024_BYTES_GB, random_seed=0))
    try:
        # The scan rebuilt the accounting (public API) and adopted every
        # file; startup itself evicts nothing.
        assert adp.get_usage().total_bytes_used == 8 * OLD_PAYLOAD
        assert _lookup_and_wait(adp, oldest_keys + newest_keys) == [True] * 8

        dst = _Buf(b"\x00" * OLD_PAYLOAD)
        assert _load_and_wait(adp, [newest_keys[0]], [dst]) == [True]
        assert bytes(dst.byte_array) == b"n" * OLD_PAYLOAD

        # One new store lands on a random disk and pushes that disk over
        # the cap; its mtime-oldest file is the one evicted.
        fresh = _key(999)
        _store_and_wait(adp, [fresh], [b"f" * OLD_PAYLOAD])

        fresh_disk = _find_disk(disk_dirs, fresh)
        assert fresh_disk is not None
        assert not _anywhere(disk_dirs, oldest_keys[fresh_disk])
        for d in range(NUM_DISKS):
            if d != fresh_disk:
                assert _anywhere(disk_dirs, oldest_keys[d])
        assert all(_anywhere(disk_dirs, key) for key in newest_keys)
        # One file in, one file out: usage is unchanged.
        assert adp.get_usage().total_bytes_used == 8 * OLD_PAYLOAD
        assert (
            _lookup_and_wait(adp, [oldest_keys[fresh_disk], fresh]) == [False, True]
        )
    finally:
        adp.close()


def test_file_created_after_startup_is_found_by_probe(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs, random_seed=0))
    try:
        foreign = _key(9)
        (disk_dirs[2] / encode_fs_filename(foreign)).write_bytes(b"late" * 16)

        assert _lookup_and_wait(adp, [foreign]) == [True]
        dst = _Buf(b"\x00" * 64)
        assert _load_and_wait(adp, [foreign], [dst]) == [True]
        assert bytes(dst.byte_array) == b"late" * 16
    finally:
        adp.close()


def test_load_survives_a_lost_index_entry(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs, random_seed=0))
    try:
        key = _key(0)
        _store_and_wait(adp, [key], [b"z" * 32])

        # White-box: the index is internal state, and dropping an entry
        # directly is the only way to simulate losing it (a restart would
        # rescan instead). The probe must recover the load.
        adp._key_disk.pop(key)
        dst = _Buf(b"\x00" * 32)
        assert _load_and_wait(adp, [key], [dst]) == [True]
        assert bytes(dst.byte_array) == b"z" * 32
    finally:
        adp.close()


def _anywhere(disk_dirs: list[Path], key: ObjectKey) -> bool:
    return _find_disk(disk_dirs, key) is not None
