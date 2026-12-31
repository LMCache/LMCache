# SPDX-License-Identifier: Apache-2.0
"""Physical DAX release must wait for confirmed unmapping."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import mmap
import os
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.l2_adapters.dax.core import DaxCore
from tests.v1.distributed.l2_adapters.dax.test_dax_l2_adapter import create_memory_obj


def test_close_does_not_block_status_while_unmapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Slow unmapping leaves status available and serializes concurrent closers."""
    entered, release = threading.Event(), threading.Event()
    closes: list[None] = []

    class SlowMapping(mmap.mmap):
        def close(self) -> None:
            closes.append(None)
            entered.set()
            assert release.wait(5)
            super().close()

    monkeypatch.setattr(mmap, "mmap", SlowMapping)
    path = tmp_path / "dax"
    path.write_bytes(bytes(4096))
    core = DaxCore[str](device_path=str(path), max_dax_size_bytes=4096, slot_bytes=64)
    with ThreadPoolExecutor(max_workers=3) as tasks:
        first = tasks.submit(core.close)
        try:
            assert entered.wait(5)
            second = tasks.submit(core.close)
            status = tasks.submit(core.report_status).result(timeout=1)
            assert status["closing"] and not status["is_healthy"]
            assert core.fd is not None and os.fstat(core.fd).st_size == 4096
            assert core.mmap_obj is not None and not core.mmap_obj.closed
        finally:
            release.set()
            first.result(timeout=5)
        second.result(timeout=5)
    assert len(closes) == 1


def test_close_retries_exported_mapping_and_refuses_new_work(tmp_path: Path) -> None:
    """An exported public view must prevent successful detach until released."""
    path = tmp_path / "dax"
    path.write_bytes(bytes(4096))
    core = DaxCore[str](device_path=str(path), max_dax_size_bytes=4096, slot_bytes=64)
    mapping, fd = core.mmap_obj, core.fd
    assert core.arena_view is not None and mapping is not None and fd is not None
    exported = core.arena_view[:1]
    try:
        with pytest.raises(BufferError):
            core.close()
        assert core.mmap_obj is mapping and not mapping.closed
        assert core.fd == fd and os.fstat(fd).st_size == 4096
        assert core.report_status()["closing"]
        assert not core.report_status()["is_healthy"]
        with pytest.raises(RuntimeError, match="closing"):
            core.remap(4096)
        obj = create_memory_obj(shape=torch.Size([8]), dtype=torch.uint8)
        assert not core.put_one("late", obj)
    finally:
        exported.release()
        core.close()
    assert mapping.closed and core.mmap_obj is None and core.fd is None
    core.close()


def test_close_error_does_not_retry_a_reused_fd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed close syscall must not let a retry close an unrelated descriptor."""
    path = tmp_path / "dax"
    path.write_bytes(bytes(4096))
    core = DaxCore[str](device_path=str(path), max_dax_size_bytes=4096, slot_bytes=64)
    fd = core.fd
    assert fd is not None
    real_close = os.close

    def uncertain_close(descriptor: int) -> None:
        real_close(descriptor)
        if descriptor == fd:
            raise OSError("close acknowledgement lost")

    with monkeypatch.context() as patch:
        patch.setattr(os, "close", uncertain_close)
        with pytest.raises(OSError, match="acknowledgement lost"):
            core.close()
    assert core.mmap_obj is None and core.fd is None
    replacement = os.open(path, os.O_RDONLY)
    if replacement != fd:
        os.dup2(replacement, fd)
        os.close(replacement)
    try:
        core.close()
        assert os.fstat(fd).st_size == 4096
    finally:
        os.close(fd)
