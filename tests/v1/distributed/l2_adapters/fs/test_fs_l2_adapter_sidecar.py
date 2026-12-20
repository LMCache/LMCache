# SPDX-License-Identifier: Apache-2.0
"""Tests for the key sidecar next to digest-named FS objects.

A name over ``NAME_MAX`` is replaced by ``l-<sha256>.data`` (#7032), so the key
is not recoverable from the file name. The adapter keeps ``l-<sha256>.key``
next to it with the reversible storage name, and delete removes both.
"""

# Standard
from collections.abc import Iterator
from pathlib import Path
from typing import cast
import os
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import (
    decode_key_sidecar,
    encode_fs_filename,
    is_digest_fs_name,
)
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj


class _Buf:
    """Minimal MemoryObj stand-in: only ``byte_array`` is read."""

    def __init__(self, data: bytes) -> None:
        self._data = bytearray(data)

    def get_size(self) -> int:
        return len(self._data)

    @property
    def byte_array(self) -> memoryview:
        return memoryview(self._data)


def _bufs(payloads: list[bytes]) -> list[MemoryObj]:
    return cast("list[MemoryObj]", [_Buf(p) for p in payloads])


def _store_and_wait(
    adp: FSL2Adapter, keys: list[ObjectKey], payloads: list[bytes]
) -> None:
    """Submit a store and poll until its result is available."""
    task_id = adp.submit_store_task(keys, _bufs(payloads))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        completed = adp.pop_completed_store_tasks()
        if task_id in completed:
            assert int(completed[task_id]) >= 0
            return
        time.sleep(0.01)
    pytest.fail("store task did not complete within 5s")


@pytest.fixture
def adapter(tmp_path: Path) -> Iterator[tuple[FSL2Adapter, Path]]:
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path)))
    try:
        yield adp, tmp_path
    finally:
        adp.close()


def _long_key(hash_byte: int = 1) -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes([hash_byte]) * 8,
        model_name="m" * 240,
        kv_rank=1,
        cache_salt="alice",
    )


def _short_key(hash_byte: int = 1) -> ObjectKey:
    return ObjectKey(chunk_hash=bytes([hash_byte]) * 8, model_name="llama", kv_rank=1)


def _paths(root: Path, key: ObjectKey) -> tuple[Path, Path]:
    data = root / encode_fs_filename(key)
    return data, data.with_suffix(".key")


def test_long_name_writes_a_recoverable_sidecar(
    adapter: tuple[FSL2Adapter, Path],
) -> None:
    adp, root = adapter
    key = _long_key()

    _store_and_wait(adp, [key], [b"x" * 64])

    data, sidecar = _paths(root, key)
    assert is_digest_fs_name(data.name)
    assert data.exists()
    assert sidecar.exists()
    assert decode_key_sidecar(sidecar.read_text()) == key


def test_sidecar_keeps_salt_and_tags(adapter: tuple[FSL2Adapter, Path]) -> None:
    adp, root = adapter
    key = ObjectKey(
        chunk_hash=b"\x03" * 8,
        model_name="m" * 240,
        kv_rank=2,
        cache_salt="alice",
        tags={"revision": "abc"},
    )

    _store_and_wait(adp, [key], [b"x" * 8])

    _, sidecar = _paths(root, key)
    assert decode_key_sidecar(sidecar.read_text()) == key


def test_sidecar_preserves_a_literal_sep_marker(
    adapter: tuple[FSL2Adapter, Path],
) -> None:
    adp, root = adapter
    key = ObjectKey(
        chunk_hash=b"\x07" * 8,
        model_name="m" * 230 + "-SEP-tail",
        kv_rank=1,
    )

    _store_and_wait(adp, [key], [b"x" * 8])

    data, sidecar = _paths(root, key)
    assert is_digest_fs_name(data.name)
    assert decode_key_sidecar(sidecar.read_text()) == key


def test_a_sidecar_failure_still_accounts_for_the_object(
    adapter: tuple[FSL2Adapter, Path], monkeypatch
) -> None:
    """The data file is committed before the sidecar; a failed sidecar rename
    must not hide the stored bytes from the accounting or the listeners."""
    adp, root = adapter
    key = _long_key()
    real_replace = os.replace

    def fail_sidecar(src, dst, *args, **kwargs):
        if str(dst).endswith(".key"):
            raise OSError("simulated sidecar publish failure")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_sidecar)

    _store_and_wait(adp, [key], [b"x" * 16])

    data, sidecar = _paths(root, key)
    assert data.exists()
    assert not sidecar.exists()
    assert adp.get_usage().total_bytes_used == 16


def test_short_name_has_no_sidecar(adapter: tuple[FSL2Adapter, Path]) -> None:
    adp, root = adapter
    key = _short_key()

    _store_and_wait(adp, [key], [b"x" * 8])

    data, sidecar = _paths(root, key)
    assert not is_digest_fs_name(data.name)
    assert data.exists()
    assert not sidecar.exists()


def test_delete_removes_data_and_sidecar(
    adapter: tuple[FSL2Adapter, Path],
) -> None:
    adp, root = adapter
    key = _long_key()
    _store_and_wait(adp, [key], [b"x" * 16])
    data, sidecar = _paths(root, key)
    assert data.exists() and sidecar.exists()

    adp.delete([key])

    assert not data.exists()
    assert not sidecar.exists()


def test_delete_tolerates_a_missing_sidecar(
    adapter: tuple[FSL2Adapter, Path],
) -> None:
    adp, root = adapter
    key = _long_key()
    _store_and_wait(adp, [key], [b"x" * 16])
    data, sidecar = _paths(root, key)
    sidecar.unlink()

    adp.delete([key])

    assert not data.exists()


def test_data_without_sidecar_stays_a_skip(
    adapter: tuple[FSL2Adapter, Path],
) -> None:
    adp, root = adapter
    key = _long_key()
    _store_and_wait(adp, [key], [b"x" * 16])
    data, sidecar = _paths(root, key)
    sidecar.unlink()

    _store_and_wait(adp, [key], [b"y" * 16])

    assert data.read_bytes() == b"x" * 16
    assert not sidecar.exists()


def test_delete_waits_for_an_in_flight_store_rename(
    adapter: tuple[FSL2Adapter, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A delete racing the data and sidecar renames leaves no orphan sidecar.

    The store publishes the data first and the sidecar second. Without a lock
    shared with delete, delete can remove the data while the store is between
    the two renames, and the store then publishes a sidecar whose data is gone.
    """
    adp, root = adapter
    key = _long_key()
    data, sidecar = _paths(root, key)
    data_renamed = threading.Event()
    release_store = threading.Event()
    real_replace = os.replace

    def replace(src, dst, *args, **kwargs):
        real_replace(src, dst, *args, **kwargs)
        if Path(dst) == data:
            data_renamed.set()
            if not release_store.wait(10):
                raise TimeoutError("test did not release the store")
        return None

    monkeypatch.setattr(os, "replace", replace)

    store_errors: list[Exception] = []
    delete_errors: list[Exception] = []

    def store() -> None:
        try:
            _store_and_wait(adp, [key], [b"x" * 16])
        except Exception as exc:
            store_errors.append(exc)

    def delete() -> None:
        try:
            adp.delete([key])
        except Exception as exc:
            delete_errors.append(exc)

    store_thread = threading.Thread(target=store)
    store_thread.start()
    delete_thread: threading.Thread | None = None
    blocked = False
    try:
        assert data_renamed.wait(5), "store did not reach the data rename"
        delete_thread = threading.Thread(target=delete)
        delete_thread.start()
        # With the key lock shared with store publication, delete must stay
        # blocked until the sidecar is in place and the store releases the lock.
        delete_thread.join(timeout=0.2)
        blocked = delete_thread.is_alive()
    finally:
        release_store.set()
        store_thread.join(timeout=10)
        if delete_thread is not None:
            delete_thread.join(timeout=10)

    assert not store_thread.is_alive(), store_errors
    assert delete_thread is not None
    assert not delete_thread.is_alive(), delete_errors
    assert blocked, "delete completed while the store held the key lock"
    assert not data.exists()
    assert not sidecar.exists()
