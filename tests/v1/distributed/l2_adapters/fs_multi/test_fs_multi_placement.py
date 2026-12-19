# SPDX-License-Identifier: Apache-2.0
"""Placement and on-disk consistency of the fs_multi L2 adapter.

Design doc: docs/design/v1/distributed/l2_adapters/fs_multi.md
(Test plan, items 10-12).

Placement is observed through the files on disk, never through a simulated
rng sequence: any uniform draw (randrange, randint, choice) satisfies these
tests.
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
from typing import cast
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters.fs_multi_l2_adapter import (
    FSMultiL2Adapter,
    FSMultiL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj

NUM_DISKS = 4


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


def _data_files(disk: Path) -> list[Path]:
    return [p for p in disk.iterdir() if p.suffix == ".data"]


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


def test_keys_spread_across_all_disks(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs, random_seed=0))
    try:
        keys = [_key(i) for i in range(200)]
        payloads = [bytes([i % 251]) * 64 for i in range(200)]
        _store_and_wait(adp, keys, payloads)
    finally:
        adp.close()

    for disk in disk_dirs:
        on_disk = len(_data_files(disk))
        # No disk is left out of the fan-out: at least 5% of the files.
        assert on_disk >= 10
    # Every stored key is on exactly one disk: no losses, no duplicates.
    assert sum(len(_data_files(d)) for d in disk_dirs) == 200


def test_restoring_a_key_never_duplicates_files(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs, random_seed=0))
    try:
        keys = [_key(i) for i in range(8)]
        payloads = [bytes([i]) * 64 for i in range(8)]
        _store_and_wait(adp, keys, payloads)

        locations = {key: _find_disk(disk_dirs, key) for key in keys}
        assert all(disk is not None for disk in locations.values())

        # White-box: drop every index entry (the only way to simulate
        # losing the index; a restart would rescan instead), then re-store.
        # Each re-store picks a disk afresh — the same one or another — and
        # must end with the single existing file, never a second copy.
        for key in keys:
            adp._key_disk.pop(key)
        _store_and_wait(adp, keys, payloads)
    finally:
        adp.close()

    assert sum(len(_data_files(d)) for d in disk_dirs) == 8
    for key, payload in zip(keys, payloads, strict=True):
        # The file stayed on its original disk, unmoved, unchanged.
        assert _find_disk(disk_dirs, key) == locations[key]
        disk = disk_dirs[locations[key]]
        assert (disk / encode_fs_filename(key)).read_bytes() == payload


def test_dedup_hit_backfills_the_index(disk_dirs: list[Path]) -> None:
    # A foreign file: present but never looked up and not seen by the
    # startup scan.  Storing its key must adopt it into the index as
    # well (design: "index + LRU entry"), not only into the per-disk LRU
    # — otherwise every later lookup re-probes every disk and
    # submit_touch cannot find the key.
    adp = FSMultiL2Adapter(_config(disk_dirs, random_seed=0))
    try:
        foreign = _key(9)
        payload = b"x" * 32
        (disk_dirs[2] / encode_fs_filename(foreign)).write_bytes(payload)

        _store_and_wait(adp, [foreign], [b"y" * 32])

        # The dedup skipped the write: the existing file is untouched.
        assert (
            (disk_dirs[2] / encode_fs_filename(foreign)).read_bytes() == payload
        )
        # White-box: the adoption wrote the index entry.
        assert adp._key_disk.get(foreign) == 2
    finally:
        adp.close()


def _long_key() -> ObjectKey:
    """A key whose encoded name exceeds NAME_MAX and falls back to the
    digest form, as in the fs adapter's filename tests."""
    return ObjectKey(
        chunk_hash=bytes(range(32)),
        model_name="models--Qwen--Qwen3-1.7B/snapshots/" + "a" * 12,
        kv_rank=1,
        cache_salt="s" * 64,
        tags={"kv_dtype": "f8pth", "revision": "abc123"},
    )


def test_stored_filenames_are_canonical(disk_dirs: list[Path]) -> None:
    adp = FSMultiL2Adapter(_config(disk_dirs, random_seed=0))
    try:
        keys = [_key(0), _long_key()]
        payloads = [b"a" * 32, b"b" * 33]
        _store_and_wait(adp, keys, payloads)
    finally:
        adp.close()

    for key, payload in zip(keys, payloads, strict=True):
        matches = [
            d / encode_fs_filename(key)
            for d in disk_dirs
            if (d / encode_fs_filename(key)).is_file()
        ]
        assert len(matches) == 1
        assert matches[0].read_bytes() == payload
