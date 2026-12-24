# SPDX-License-Identifier: Apache-2.0
"""fsck compatibility and persist behavior of the fs_multi L2 adapter.

Design doc: docs/design/v1/distributed/l2_adapters/fs_multi.md
(Test plan, items 22-23).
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
from lmcache.v1.distributed.l2_adapters.config import PersistConfig
from lmcache.v1.distributed.l2_adapters.fs_integrity import scan_fs_directory
from lmcache.v1.distributed.l2_adapters.fs_multi_l2_adapter import (
    FSMultiL2Adapter,
    FSMultiL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj

NUM_DISKS = 4

# A per-disk cap of 1024 bytes, expressed in GiB (1024 / 2**30); both
# numbers are powers of two, so the conversion is exact.
CAP_1024_BYTES_GB = 1024 / 2**30

OBJECT_SIZE = 512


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
    raise AssertionError("lookup task did not complete within 5s")


@pytest.fixture
def disk_dirs(tmp_path: Path) -> Iterator[list[Path]]:
    dirs = [tmp_path / f"d{i}" for i in range(NUM_DISKS)]
    for d in dirs:
        d.mkdir()
    yield dirs


def test_fsck_reports_clean_after_stores_and_eviction(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs, CAP_1024_BYTES_GB, random_seed=0))
    try:
        keys = [_key(i) for i in range(24)]
        _store_and_wait(adp, keys, [b"x" * OBJECT_SIZE] * 24)
    finally:
        adp.close()

    scanned = 0
    for disk in disk_dirs:
        report = scan_fs_directory(disk)
        assert report.clean, report.findings
        scanned += report.files_scanned
    assert scanned > 0


def test_close_with_persist_disabled_removes_only_own_writes(
    disk_dirs: list[Path],
) -> None:
    adopted = _key(0)
    _write_preexisting(disk_dirs[0], adopted, b"o" * 64, mtime=1000.0)

    config = _config(disk_dirs, random_seed=0)
    config.persist_config = PersistConfig(persist_enabled=False)
    adp = FSMultiL2Adapter(config)
    try:
        own = _key(1)
        _store_and_wait(adp, [own], [b"w" * 100])
        assert _lookup_and_wait(adp, [adopted, own]) == [True, True]
    finally:
        adp.close()

    # The adopted file (not written by this process) survives the wipe.
    assert (disk_dirs[0] / encode_fs_filename(adopted)).is_file()
    assert not any((d / encode_fs_filename(own)).is_file() for d in disk_dirs)

    # With the default (persist enabled) everything remains.
    adp = FSMultiL2Adapter(_config(disk_dirs, random_seed=0))
    try:
        own = _key(2)
        _store_and_wait(adp, [own], [b"v" * 100])
    finally:
        adp.close()
    assert (disk_dirs[0] / encode_fs_filename(adopted)).is_file()
    assert any((d / encode_fs_filename(own)).is_file() for d in disk_dirs)
