# SPDX-License-Identifier: Apache-2.0
"""Descriptor ownership and file slab setup."""

# Standard
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
import fcntl
import multiprocessing as mp
import os

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.gpu_connector._gds_backends import create_backend
from lmcache.v1.gpu_connector.gds_backends._file import (
    FDGDSBackend,
    FDGDSHandle,
    FileGDSBackend,
)
from lmcache.v1.gpu_connector.gds_backends.base import Submission
from lmcache.v1.gpu_connector.gds_backends.cufile import Backend

_TEST_SLAB_SIZE = 4096


class _LocalHandle(FDGDSHandle):
    """FDGDSHandle backed by a real POSIX descriptor without native GPU IO."""

    def read_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        raise NotImplementedError

    def write_async(
        self,
        buf_base: int,
        size: int,
        file_offset: int,
        buf_offset: int,
        raw_stream: int,
    ) -> Submission:
        raise NotImplementedError


class _LocalFileBackend(FileGDSBackend):
    """Exercise FileGDSBackend.open_slab on a real filesystem without GPU drivers."""

    name = "local-test"

    def open_handle(self, fd: int, path: str) -> _LocalHandle:
        return _LocalHandle(self, fd, None, path)

    def register_handle(self, fd: int) -> Any:
        return None

    def deregister_handle(self, handle: Any) -> None:
        return None

    def register_buffer(self, buf: torch.Tensor) -> None:
        return None

    def deregister_buffer(self, buf: torch.Tensor) -> None:
        return None

    def register_stream(self, raw_stream: int) -> None:
        return None

    def deregister_stream(self, raw_stream: int) -> None:
        return None


def _recv_tagged(conn: Any, expected: str) -> Any:
    assert conn.poll(30), f"timed out waiting for {expected!r}"
    tag, payload = conn.recv()
    assert tag == expected, f"expected {expected!r}, got {tag!r}: {payload!r}"
    return payload


def _slab_owner_worker(location: str, size: int, fill_byte: int, conn: Any) -> None:
    backend = _LocalFileBackend()
    try:
        handle = backend.open_slab(location, size, direct_io=False)
    except Exception as exc:
        conn.send(
            (
                "error",
                (
                    type(exc).__name__,
                    str(exc),
                    type(exc.__cause__).__name__ if exc.__cause__ else None,
                ),
            )
        )
        return
    assert isinstance(handle, FDGDSHandle)
    payload = bytes([fill_byte]) * size
    assert os.pwrite(handle.fd, payload, 0) == size
    conn.send(("opened", os.fstat(handle.fd).st_ino))
    while True:
        action = conn.recv()
        if action == "read":
            conn.send(("read", os.pread(handle.fd, size, 0)))
        elif action == "crash":
            os._exit(1)
        elif action == "close":
            break
        else:
            raise AssertionError(f"unexpected worker command: {action!r}")
    handle.close()
    conn.send(("closed", None))


@pytest.mark.parametrize("fails", [False, True])
def test_handle_closes_fd_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fails: bool,
) -> None:
    backend = Backend()
    fd = os.open(tmp_path / "slab", os.O_CREAT | os.O_RDWR, 0o600)
    monkeypatch.setattr(backend, "register_handle", Mock(return_value=17))
    handle = backend.open_handle(fd, "slab")
    deregister = Mock(side_effect=RuntimeError("deregister") if fails else None)
    monkeypatch.setattr(backend, "deregister_handle", deregister)
    if fails:
        with pytest.raises(RuntimeError, match="deregister"):
            handle.close()
    else:
        handle.close()
    handle.close()
    deregister.assert_called_once_with(17)
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize("name", ["cufile", "hipfile", "ugds", "phx", "nds"])
def test_registration_failure_closes_owned_descriptor(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    name: str,
) -> None:
    monkeypatch.setattr(torch.version, "cuda", "12.9")
    monkeypatch.setattr(torch.version, "hip", "6.3")
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(is_available=lambda: True),
        raising=False,
    )
    backend = create_backend(name)
    assert isinstance(backend, FDGDSBackend)
    fd = os.open(tmp_path / "slab", os.O_CREAT | os.O_RDWR, 0o600)
    monkeypatch.setattr(
        backend, "register_handle", Mock(side_effect=RuntimeError("register"))
    )
    with pytest.raises(RuntimeError, match="register"):
        backend.open_handle(fd, "slab")
    with pytest.raises(OSError):
        os.fstat(fd)


@pytest.mark.parametrize("direct_io", [False, True])
def test_file_slab_creation_order(
    monkeypatch: pytest.MonkeyPatch,
    direct_io: bool,
) -> None:
    backend = Backend()
    calls: list[object] = []

    def open_file(path: str, flags: int, *args: object) -> int:
        calls.append(("open", flags))
        return 7

    def register(fd: int) -> int:
        calls.append(("register", fd))
        return 17

    monkeypatch.setattr(os, "makedirs", lambda *a, **kw: calls.append("mkdir"))
    monkeypatch.setattr(os, "open", open_file)
    monkeypatch.setattr(fcntl, "flock", lambda fd, op: calls.append(("flock", fd, op)))
    monkeypatch.setattr(
        os, "ftruncate", lambda fd, length: calls.append(("ftruncate", fd, length))
    )
    monkeypatch.setattr(os, "close", lambda fd: calls.append(("close", fd)))
    monkeypatch.setattr(
        os, "posix_fallocate", lambda *a: calls.append(("allocate", a)), raising=False
    )
    monkeypatch.setattr(os, "O_DIRECT", 0x4000, raising=False)
    monkeypatch.setattr(backend, "register_handle", register)
    monkeypatch.setattr(backend, "deregister_handle", lambda handle: None)
    handle = backend.open_slab("/slabs", 4096, direct_io)
    assert handle.path == "/slabs/lmcache_gds_slab.bin"
    expected_flags = os.O_CREAT | os.O_RDWR | (os.O_DIRECT if direct_io else 0)
    assert not (expected_flags & os.O_TRUNC)
    assert calls == [
        "mkdir",
        ("open", expected_flags),
        ("flock", 7, fcntl.LOCK_EX | fcntl.LOCK_NB),
        ("ftruncate", 7, 0),
        ("allocate", (7, 0, 4096)),
        ("register", 7),
    ]
    handle.close()
    assert calls[-1] == ("close", 7)


def test_file_slab_lock_failure_closes_fd_without_truncating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Backend()
    calls: list[object] = []

    monkeypatch.setattr(os, "makedirs", lambda *a, **kw: None)
    monkeypatch.setattr(os, "open", lambda *a: 7)
    monkeypatch.setattr(
        fcntl,
        "flock",
        Mock(side_effect=BlockingIOError(11, "Resource temporarily unavailable")),
    )
    monkeypatch.setattr(
        os,
        "ftruncate",
        lambda *a: pytest.fail("ftruncate must not run before acquiring the lock"),
    )
    monkeypatch.setattr(
        os,
        "posix_fallocate",
        lambda *a: pytest.fail("posix_fallocate must not run before lock"),
        raising=False,
    )
    monkeypatch.setattr(os, "close", lambda fd: calls.append(("close", fd)))
    monkeypatch.setattr(
        backend,
        "register_handle",
        lambda *a: pytest.fail("register_handle must not run on lock failure"),
    )

    with pytest.raises(RuntimeError, match="already in use") as exc_info:
        backend.open_slab("/slabs", 4096, direct_io=False)
    assert isinstance(exc_info.value.__cause__, BlockingIOError)
    assert calls == [("close", 7)]


def test_file_slab_allocation_failure_closes_fd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    backend = Backend()
    closed: list[int] = []

    monkeypatch.setattr(os, "makedirs", lambda *a, **kw: None)
    monkeypatch.setattr(os, "open", lambda *a: 7)
    monkeypatch.setattr(fcntl, "flock", lambda *a: None)
    monkeypatch.setattr(os, "ftruncate", lambda *a: None)
    monkeypatch.setattr(
        os,
        "posix_fallocate",
        Mock(side_effect=OSError(28, "No space left on device")),
        raising=False,
    )
    monkeypatch.setattr(os, "close", closed.append)
    monkeypatch.setattr(
        backend,
        "register_handle",
        lambda *a: pytest.fail("register_handle must not run on allocation failure"),
    )

    with pytest.raises(OSError, match="No space left on device"):
        backend.open_slab("/slabs", 4096, direct_io=False)
    assert closed == [7]


def test_second_process_is_rejected_and_preserves_live_slab(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    location = str(tmp_path / "shared")
    parent_a, child_a = ctx.Pipe()
    parent_b, child_b = ctx.Pipe()
    proc_a = ctx.Process(
        target=_slab_owner_worker, args=(location, _TEST_SLAB_SIZE, 65, child_a)
    )
    proc_b = ctx.Process(
        target=_slab_owner_worker, args=(location, _TEST_SLAB_SIZE, 66, child_b)
    )
    try:
        proc_a.start()
        _recv_tagged(parent_a, "opened")

        proc_b.start()
        err_type, err_msg, cause_type = _recv_tagged(parent_b, "error")
        assert err_type == "RuntimeError"
        assert "already in use" in err_msg
        assert "lmcache_gds_slab.bin" in err_msg
        assert cause_type == "BlockingIOError"

        parent_a.send("read")
        assert _recv_tagged(parent_a, "read") == bytes([65]) * _TEST_SLAB_SIZE

        parent_a.send("close")
        _recv_tagged(parent_a, "closed")
    finally:
        for proc in (proc_a, proc_b):
            proc.join(30)
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
        for conn in (parent_a, child_a, parent_b, child_b):
            conn.close()
    assert proc_a.exitcode == 0
    assert proc_b.exitcode == 0


def test_same_process_duplicate_open_is_rejected_and_preserves_lock(
    tmp_path: Path,
) -> None:
    backend = _LocalFileBackend()
    location = str(tmp_path / "shared")
    handle = backend.open_slab(location, _TEST_SLAB_SIZE, direct_io=False)
    assert isinstance(handle, FDGDSHandle)
    try:
        expected = bytes([65]) * _TEST_SLAB_SIZE
        assert os.pwrite(handle.fd, expected, 0) == _TEST_SLAB_SIZE

        with pytest.raises(RuntimeError, match="already in use"):
            backend.open_slab(location, _TEST_SLAB_SIZE, direct_io=False)
        assert os.pread(handle.fd, _TEST_SLAB_SIZE, 0) == expected

        # Closing the rejected descriptor must not release the live handle's flock.
        with pytest.raises(RuntimeError, match="already in use"):
            backend.open_slab(location, _TEST_SLAB_SIZE, direct_io=False)
        assert os.pread(handle.fd, _TEST_SLAB_SIZE, 0) == expected
    finally:
        handle.close()

    reopened = backend.open_slab(location, _TEST_SLAB_SIZE, direct_io=False)
    assert isinstance(reopened, FDGDSHandle)
    try:
        assert os.pread(reopened.fd, _TEST_SLAB_SIZE, 0) == bytes(_TEST_SLAB_SIZE)
    finally:
        reopened.close()


def test_slab_reopens_after_owner_crash(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    location = str(tmp_path / "crash")
    parent_a, child_a = ctx.Pipe()
    proc_a = ctx.Process(
        target=_slab_owner_worker, args=(location, _TEST_SLAB_SIZE, 65, child_a)
    )
    try:
        proc_a.start()
        _recv_tagged(parent_a, "opened")
        parent_a.send("crash")
        proc_a.join(30)
        assert proc_a.exitcode == 1
    finally:
        if proc_a.is_alive():
            proc_a.terminate()
            proc_a.join(5)
        parent_a.close()
        child_a.close()

    backend = _LocalFileBackend()
    reopened = backend.open_slab(location, _TEST_SLAB_SIZE, direct_io=False)
    assert isinstance(reopened, FDGDSHandle)
    try:
        assert os.pread(reopened.fd, _TEST_SLAB_SIZE, 0) == bytes(_TEST_SLAB_SIZE)
    finally:
        reopened.close()


def test_distinct_directories_open_concurrently(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    loc_a = str(tmp_path / "server-a")
    loc_b = str(tmp_path / "server-b")
    parent_a, child_a = ctx.Pipe()
    parent_b, child_b = ctx.Pipe()
    proc_a = ctx.Process(
        target=_slab_owner_worker, args=(loc_a, _TEST_SLAB_SIZE, 65, child_a)
    )
    proc_b = ctx.Process(
        target=_slab_owner_worker, args=(loc_b, _TEST_SLAB_SIZE, 66, child_b)
    )
    try:
        proc_a.start()
        ino_a = _recv_tagged(parent_a, "opened")
        proc_b.start()
        ino_b = _recv_tagged(parent_b, "opened")
        assert ino_a != ino_b

        parent_a.send("read")
        parent_b.send("read")
        assert _recv_tagged(parent_a, "read") == bytes([65]) * _TEST_SLAB_SIZE
        assert _recv_tagged(parent_b, "read") == bytes([66]) * _TEST_SLAB_SIZE

        parent_a.send("close")
        parent_b.send("close")
        _recv_tagged(parent_a, "closed")
        _recv_tagged(parent_b, "closed")
    finally:
        for proc in (proc_a, proc_b):
            proc.join(30)
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
        for conn in (parent_a, child_a, parent_b, child_b):
            conn.close()
    assert proc_a.exitcode == 0
    assert proc_b.exitcode == 0
