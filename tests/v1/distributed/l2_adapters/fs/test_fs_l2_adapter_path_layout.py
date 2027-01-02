# SPDX-License-Identifier: Apache-2.0
"""End-to-end FS L2 adapter tests for the hierarchical long-name path layout."""

# Standard
from collections.abc import Iterator
from pathlib import Path
from typing import cast
import time
import zlib

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.key_codec import (
    FS_LONG_PATH_DIR,
    encode_fs_filename,
)
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj


class _Buf:
    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    def get_size(self) -> int:
        return len(self._data)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._data)


def _long_key() -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes(range(32)),
        model_name="models--Qwen--Qwen3-1.7B/snapshots/" + "a" * 12,
        kv_rank=1,
        cache_salt="s" * 64,
        tags={"kv_dtype": "f8pth", "revision": "abc123"},
    )


def _bufs(payloads: list[bytes]) -> list[MemoryObj]:
    return cast("list[MemoryObj]", [_Buf(payload) for payload in payloads])


def _wait_for(fn, message: str, timeout: float = 5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = fn()
        if result is not None:
            return result
        time.sleep(0.01)
    raise AssertionError(message)


def _store(adp: FSL2Adapter, keys: list[ObjectKey], payloads: list[bytes]) -> bool:
    task_id = adp.submit_store_task(keys, _bufs(payloads))
    completed = _wait_for(
        lambda: (lambda done: done if task_id in done else None)(
            adp.pop_completed_store_tasks()
        ),
        "store task did not complete within 5s",
    )
    return int(completed[task_id]) >= 0


def _lookup(adp: FSL2Adapter, keys: list[ObjectKey]) -> list[bool]:
    task_id = adp.submit_lookup_and_lock_task(
        keys, {0: MemoryLayoutDesc(shapes=[], dtypes=[])}
    )
    bitmap = _wait_for(
        lambda: adp.query_lookup_and_lock_result(task_id),
        "lookup task did not complete within 5s",
    )
    return [bitmap.test(i) for i in range(len(keys))]


def _load_payload(adp: FSL2Adapter, key: ObjectKey, size: int) -> bytes | None:
    dst = _Buf(b"\x00" * size)
    task_id = adp.submit_load_task([key], cast("list[MemoryObj]", [dst]))
    bitmap = _wait_for(
        lambda: adp.query_load_result(task_id),
        "load task did not complete within 5s",
    )
    return bytes(dst.byte_array) if bitmap.test(0) else None


@pytest.fixture
def adapter(tmp_path: Path) -> Iterator[FSL2Adapter]:
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path)))
    try:
        yield adp
    finally:
        adp.close()


def test_long_key_roundtrip_uses_hierarchical_path(
    adapter: FSL2Adapter, tmp_path: Path
) -> None:
    key = _long_key()
    payload = b"payload-long-name"

    assert _store(adapter, [key], [payload])
    path = adapter._key_to_path(key)
    assert path.exists()
    assert path.relative_to(tmp_path).parts[0] == FS_LONG_PATH_DIR
    assert not (tmp_path / encode_fs_filename(key)).exists()
    assert _lookup(adapter, [key]) == [True]
    assert _load_payload(adapter, key, len(payload)) == payload

    adapter.delete([key])
    assert not path.exists()
    assert _lookup(adapter, [key]) == [False]


def test_relative_tmp_dir_long_key_roundtrips(tmp_path: Path) -> None:
    adp = FSL2Adapter(
        FSL2AdapterConfig(base_path=str(tmp_path), relative_tmp_dir="staging")
    )
    try:
        key = _long_key()
        payload = b"tmp-path"
        assert _store(adp, [key], [payload])
        assert adp._key_to_path(key).exists()
        assert not any(path.is_file() for path in (tmp_path / "staging").rglob("*"))
        assert _load_payload(adp, key, len(payload)) == payload
    finally:
        adp.close()


def test_legacy_digest_file_is_read_and_delete_fallback(
    adapter: FSL2Adapter, tmp_path: Path
) -> None:
    key = _long_key()
    payload = b"legacy-digest-payload"
    legacy = tmp_path / encode_fs_filename(key)
    legacy.write_bytes(payload)
    assert legacy.is_file()
    assert not adapter._key_to_path(key).exists()

    assert _lookup(adapter, [key]) == [True]
    assert _load_payload(adapter, key, len(payload)) == payload
    adapter.delete([key])
    assert not legacy.exists()
    assert _lookup(adapter, [key]) == [False]


def test_store_skips_when_legacy_digest_exists(
    adapter: FSL2Adapter, tmp_path: Path
) -> None:
    key = _long_key()
    legacy = tmp_path / encode_fs_filename(key)
    legacy.write_bytes(b"old")

    assert _store(adapter, [key], [b"new"])
    assert not adapter._key_to_path(key).exists()
    assert legacy.read_bytes() == b"old"
    assert _lookup(adapter, [key]) == [True]


def test_new_path_takes_precedence_over_legacy_digest(
    adapter: FSL2Adapter, tmp_path: Path
) -> None:
    key = _long_key()
    payload = b"new-payload"
    assert _store(adapter, [key], [payload])
    legacy = tmp_path / encode_fs_filename(key)
    legacy.write_bytes(b"old-payload")

    assert _load_payload(adapter, key, len(payload)) == payload


def _with_crc(payload: bytes) -> bytes:
    return b"LMC1" + zlib.crc32(payload).to_bytes(4, "little")


@pytest.fixture
def crc_adapter(tmp_path: Path) -> Iterator[FSL2Adapter]:
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path), checksum="crc32"))
    try:
        yield adp
    finally:
        adp.close()


def test_corrupted_new_path_does_not_fall_back_to_healthy_legacy_digest(
    crc_adapter: FSL2Adapter, tmp_path: Path
) -> None:
    key = _long_key()
    new_payload = b"new-payload-0"
    old_payload = b"old-payload-0"
    legacy = tmp_path / encode_fs_filename(key)
    legacy.write_bytes(old_payload + _with_crc(old_payload))
    new_path = crc_adapter._key_to_path(key)
    new_path.parent.mkdir(parents=True, exist_ok=True)
    damaged = bytearray(new_payload + _with_crc(new_payload))
    damaged[0] ^= 1
    new_path.write_bytes(damaged)

    assert _load_payload(crc_adapter, key, len(new_payload)) is None
    assert legacy.read_bytes() == old_payload + _with_crc(old_payload)
    assert new_path.read_bytes() == bytes(damaged)


def test_incomplete_new_path_does_not_fall_back_to_legacy_digest(
    adapter: FSL2Adapter, tmp_path: Path
) -> None:
    key = _long_key()
    old_payload = b"old-payload-0"
    legacy = tmp_path / encode_fs_filename(key)
    legacy.write_bytes(old_payload)
    new_path = adapter._key_to_path(key)
    new_path.parent.mkdir(parents=True, exist_ok=True)
    new_path.write_bytes(b"short")

    assert _load_payload(adapter, key, len(old_payload)) is None


def test_healthy_new_path_wins_over_corrupted_legacy_digest(
    crc_adapter: FSL2Adapter, tmp_path: Path
) -> None:
    key = _long_key()
    payload = b"new-payload-0"
    assert _store(crc_adapter, [key], [payload])
    legacy = tmp_path / encode_fs_filename(key)
    damaged = bytearray(b"old-payload-0" + _with_crc(b"old-payload-0"))
    damaged[0] ^= 1
    legacy.write_bytes(damaged)

    assert _load_payload(crc_adapter, key, len(payload)) == payload
