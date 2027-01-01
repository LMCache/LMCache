# SPDX-License-Identifier: Apache-2.0
"""Staging-directory handling in the FS L2 adapter.

A staging path that equals the final path drops the atomic rename: a partial
file is visible at the committed name, and the next store skips the key
because the path exists. ``relative_tmp_dir`` therefore has to mean the same
thing here as in the native connector and in fsck, where an empty value means
"not configured" and the adapter falls back to a ``.tmp`` suffix.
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
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters import fs_l2_adapter
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)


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


def _store(adp: FSL2Adapter, key: ObjectKey, payload: bytes) -> bool:
    task_id = adp.submit_store_task([key], cast("list", [_Buf(payload)]))
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        done = adp.pop_completed_store_tasks()
        if task_id in done:
            return int(done[task_id]) >= 0
        time.sleep(0.005)
    raise AssertionError("store task did not complete within 10s")


@pytest.fixture
def adapter(tmp_path: Path) -> Iterator[FSL2Adapter]:
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path)))
    try:
        yield adp
    finally:
        adp.close()


def test_empty_relative_tmp_dir_falls_back_to_tmp_suffix(tmp_path: Path) -> None:
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path), relative_tmp_dir=""))
    try:
        final, tmp = adp._key_to_file_and_tmp_path(_key(0))
        assert tmp != final
        assert tmp.name.endswith(".tmp")
    finally:
        adp.close()


def test_store_with_empty_relative_tmp_dir_renames_from_a_staging_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replaced: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def recording_replace(src: object, dst: object) -> None:
        replaced.append((Path(str(src)), Path(str(dst))))
        real_replace(src, dst)  # type: ignore[arg-type]

    monkeypatch.setattr(fs_l2_adapter.os, "replace", recording_replace)

    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path), relative_tmp_dir=""))
    try:
        key = _key(1)
        assert _store(adp, key, b"payload")

        assert len(replaced) == 1
        src, dst = replaced[0]
        assert src != dst, "the staging path must not be the committed path"
        assert src.name.endswith(".tmp")
        assert dst == adp._key_to_path(key)
        assert dst.read_bytes() == b"payload"
    finally:
        adp.close()


@pytest.mark.parametrize("value", [".", "./", ".//"])
def test_tmp_dir_naming_the_base_path_is_rejected(tmp_path: Path, value: str) -> None:
    with pytest.raises(ValueError, match="sub-directory"):
        FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path), relative_tmp_dir=value))


@pytest.mark.parametrize("value", ["/tmp/elsewhere", "../escape"])
def test_absolute_and_escaping_tmp_dirs_stay_rejected(
    tmp_path: Path, value: str
) -> None:
    with pytest.raises(ValueError, match="Invalid relative_tmp_dir"):
        FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path), relative_tmp_dir=value))


def test_a_configured_tmp_dir_is_still_used(tmp_path: Path) -> None:
    adp = FSL2Adapter(
        FSL2AdapterConfig(base_path=str(tmp_path), relative_tmp_dir=".tmp")
    )
    try:
        final, tmp = adp._key_to_file_and_tmp_path(_key(2))
        assert tmp.parent == Path(tmp_path) / ".tmp"
        assert tmp != final
        assert _store(adp, _key(2), b"payload")
        assert final.read_bytes() == b"payload"
    finally:
        adp.close()
