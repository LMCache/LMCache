# SPDX-License-Identifier: Apache-2.0
"""Concurrency and temp-file isolation tests for FSL2Adapter.

Verifies that concurrent stores of the same key (from concurrent tasks on one
adapter or from separate adapters sharing a filesystem) use unique temp files
and cannot truncate, unlink, or race each other's staging paths.
"""

# Standard
from pathlib import Path
from typing import cast
import os
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj


class _Buf:
    """Minimal MemoryObj stand-in exposing ``get_size`` and ``byte_array``."""

    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    def get_size(self) -> int:
        """Return the payload size in bytes."""
        return len(self._data)

    @property
    def byte_array(self) -> memoryview:
        """Expose the backing bytes for the adapter's store and load calls."""
        return memoryview(self._data)


def _key(h: bytes = b"\xde\xad\xbe\xef", model_name: str = "llama") -> ObjectKey:
    return ObjectKey(chunk_hash=h, model_name=model_name, kv_rank=0)


def _wait_stores(
    adp: FSL2Adapter, task_ids: set[int], timeout: float = 5.0
) -> dict[int, int]:
    """Wait until all ``task_ids`` complete without dropping sibling results."""
    results: dict[int, int] = {}
    deadline = time.monotonic() + timeout
    while not task_ids.issubset(results) and time.monotonic() < deadline:
        for tid, res in adp.pop_completed_store_tasks().items():
            results[tid] = int(res)
        if not task_ids.issubset(results):
            time.sleep(0.01)
    missing = task_ids - results.keys()
    if missing:
        raise AssertionError(
            f"store tasks {sorted(missing)} did not complete within {timeout}s"
        )
    return results


def _wait_load(adp: FSL2Adapter, task_id: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        bitmap = adp.query_load_result(task_id)
        if bitmap is not None:
            return bitmap.test(0)
        time.sleep(0.01)
    raise AssertionError(f"load task {task_id} did not complete within {timeout}s")


def _all_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


@pytest.mark.parametrize("same_adapter", [False, True])
@pytest.mark.parametrize("relative_tmp_dir", [None, "tmp"])
def test_concurrent_same_key_stores_do_not_collide(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    same_adapter: bool,
    relative_tmp_dir: str | None,
) -> None:
    """Concurrent stores of the same key (across two adapters sharing a
    directory or two tasks on one adapter) must stage to distinct temp files
    and leave only the intact final file on disk."""
    config = FSL2AdapterConfig(
        base_path=str(tmp_path), relative_tmp_dir=relative_tmp_dir
    )
    adp_a = FSL2Adapter(config)
    adp_b = adp_a if same_adapter else FSL2Adapter(config)

    payload_a = b"A" * 65536
    payload_b = b"B" * 65536
    key = _key()

    real_replace = os.replace
    at_barrier = threading.Barrier(2, timeout=5.0)
    staged_paths: list[Path] = []
    staged_lock = threading.Lock()

    def gated_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst) != tmp_path / encode_fs_filename(key):
            real_replace(src, dst)
            return
        with staged_lock:
            staged_paths.append(Path(src))
        # Hold both writers after write() and before replace() so shared
        # temp paths immediately collide via O_TRUNC or ENOENT.
        at_barrier.wait()
        real_replace(src, dst)

    monkeypatch.setattr(os, "replace", gated_replace)

    try:
        tid_a = adp_a.submit_store_task(
            [key], cast("list[MemoryObj]", [_Buf(payload_a)])
        )
        tid_b = adp_b.submit_store_task(
            [key], cast("list[MemoryObj]", [_Buf(payload_b)])
        )

        if same_adapter:
            results = _wait_stores(adp_a, {tid_a, tid_b})
            assert results[tid_a] >= 0
            assert results[tid_b] >= 0
        else:
            assert _wait_stores(adp_a, {tid_a})[tid_a] >= 0
            assert _wait_stores(adp_b, {tid_b})[tid_b] >= 0

        assert len(staged_paths) == 2
        assert staged_paths[0] != staged_paths[1]
        for p in staged_paths:
            assert p.suffix == ".tmp"

        out = _Buf(b"\x00" * len(payload_a))
        load_tid = adp_a.submit_load_task([key], cast("list[MemoryObj]", [out]))
        assert _wait_load(adp_a, load_tid)
        assert bytes(out.byte_array) in (payload_a, payload_b)

        expected_file = tmp_path / encode_fs_filename(key)
        assert _all_files(tmp_path) == [expected_file]
    finally:
        at_barrier.abort()
        adp_a.close()
        if not same_adapter:
            adp_b.close()


def test_failed_store_cleanup_does_not_unlink_peer_tmp_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When one writer fails and cleans up its temp file, a concurrent writer
    for the same key must still complete with intact data."""
    config = FSL2AdapterConfig(base_path=str(tmp_path))
    adp_good = FSL2Adapter(config)
    adp_bad = FSL2Adapter(config)
    key = _key(b"\xaa\xbb\xcc\xdd")
    payload = b"G" * 16384

    real_replace = os.replace
    good_staged = threading.Event()
    bad_done = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def fail_second_replace(
        src: str | os.PathLike[str], dst: str | os.PathLike[str]
    ) -> None:
        nonlocal calls
        if Path(dst) != tmp_path / encode_fs_filename(key):
            real_replace(src, dst)
            return
        with calls_lock:
            calls += 1
            idx = calls
        if idx == 1:
            good_staged.set()
            bad_done.wait(5.0)
            real_replace(src, dst)
            return
        raise OSError("simulated replace failure")

    monkeypatch.setattr(os, "replace", fail_second_replace)

    try:
        tid_good = adp_good.submit_store_task(
            [key], cast("list[MemoryObj]", [_Buf(payload)])
        )
        assert good_staged.wait(timeout=5.0)

        tid_bad = adp_bad.submit_store_task(
            [key], cast("list[MemoryObj]", [_Buf(b"B" * len(payload))])
        )
        assert _wait_stores(adp_bad, {tid_bad})[tid_bad] == -1
        bad_done.set()

        assert _wait_stores(adp_good, {tid_good})[tid_good] >= 0

        out = _Buf(b"\x00" * len(payload))
        load_tid = adp_good.submit_load_task([key], cast("list[MemoryObj]", [out]))
        assert _wait_load(adp_good, load_tid)
        assert bytes(out.byte_array) == payload
        assert _all_files(tmp_path) == [tmp_path / encode_fs_filename(key)]
    finally:
        bad_done.set()
        adp_good.close()
        adp_bad.close()


@pytest.mark.parametrize("collision", ["create", "publish"])
def test_failed_store_cleans_up_only_owned_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, collision: str
) -> None:
    """The same error at create and rename has opposite cleanup requirements."""
    adapter = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path)))
    real_open = os.open

    def reserve_first(path: str | os.PathLike[str], flags: int, mode: int) -> int:
        # Model a peer that claims the chosen path just before exclusive create.
        Path(path).write_bytes(b"peer")
        return real_open(path, flags, mode)

    def refuse_publish(src: Path, dst: Path) -> None:
        raise FileExistsError("publication failed after staging")

    try:
        if collision == "create":
            monkeypatch.setattr(os, "open", reserve_first)
        else:
            monkeypatch.setattr(os, "replace", refuse_publish)
        task = adapter.submit_store_task(
            [_key()], cast("list[MemoryObj]", [_Buf(b"us")])
        )
        assert _wait_stores(adapter, {task})[task] == -1
        assert not (tmp_path / encode_fs_filename(_key())).exists()
        assert [p.read_bytes() for p in _all_files(tmp_path)] == (
            [b"peer"] if collision == "create" else []
        )
    finally:
        adapter.close()
