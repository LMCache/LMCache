# SPDX-License-Identifier: Apache-2.0
"""The file DMA's reads into GPU memory, and its waves with the reads faked."""

# Standard
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock
import ctypes
import os
import sys
import tempfile

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.gpu_connector.gds_backends.cufile import Backend
from lmcache.v1.multiprocess.object_group_transfer import file_dma, nic_dma
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    retrieve_dma_contexts,
)
from tests.v1.multiprocess.object_group_transfer.nic_dma_test_utils import (
    CHUNK_BYTES,
    FakeCacheContext,
    FakeTransport,
    chunk_step,
    kernels,
)

PAGE = file_dma.PAGE_BYTES
MIB = 1 << 20


@pytest.fixture(params=["fake", "gpu"])
def cufile_buffer(request, monkeypatch, tmp_path: Path) -> Iterator[torch.Tensor]:
    """48 MiB that read_file can fill: host memory behind a fake cuFile, or
    registered GPU memory. Files go to the current directory."""
    fake = request.param == "fake"
    folder = tmp_path if fake else os.environ.get("LMCACHE_GDS_TEST_DIR")
    if folder is None or (not fake and torch_device_type != "cuda"):
        pytest.skip("needs a GPU and LMCACHE_GDS_TEST_DIR")
    device = "cpu" if fake else torch_dev.current_device()
    raw = torch.zeros(48 * MIB + PAGE, dtype=torch.uint8, device=device)
    buffer = raw[-raw.data_ptr() % PAGE :][: 48 * MIB]
    parts = buffer.split(16 * MIB)
    if fake:
        bases = [part.data_ptr() for part in parts]

        def read(fd: int, base: ctypes.c_void_p, size: int, pos: int, start: int):
            assert base.value is not None and base.value in bases
            assert start + size <= 16 * MIB
            assert size % PAGE == pos % PAGE == start % PAGE == 0
            data = os.pread(fd, size, pos)
            ctypes.memmove(base.value + start, data, len(data))
            # Past the end it fails: -1, which the binding returns unsigned.
            return len(data) or 2**64 - 1

        bindings = SimpleNamespace(cuFileRead=read)
        monkeypatch.setitem(sys.modules, "cufile", SimpleNamespace(bindings=bindings))
        monkeypatch.setitem(sys.modules, "cufile.bindings", bindings)
        monkeypatch.setattr(os, "O_DIRECT", 0, raising=False)
        monkeypatch.setattr(torch_dev, "set_device", lambda device: None)
        driver = MagicMock(register_handle=lambda fd: fd)
        monkeypatch.setattr(file_dma, "_cufile", lambda: driver)
    else:
        driver = cast(MagicMock, Backend())
    for part in parts:
        driver.register_buffer(part)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        monkeypatch.chdir(temp)
        yield buffer
        monkeypatch.undo()
    for part in parts:
        driver.deregister_buffer(part)


def test_files_land_at_their_offsets_and_bad_files_fail(cufile_buffer) -> None:
    path = Path("kv")
    for size, offset in [(100, PAGE), (5 * PAGE + 7, 0), (33 * MIB + 5, 3 * PAGE)]:
        data = os.urandom(size)
        path.write_bytes(data)
        file_dma.read_file(str(path), size, cufile_buffer, offset)
        assert cufile_buffer[offset : offset + size].cpu().numpy().tobytes() == data
    # The first file ends inside a read, the second between two.
    for size in (100, 16 * MIB):
        path.write_bytes(bytes(size))
        with pytest.raises(OSError):
            file_dma.read_file(str(path), size + 1, cufile_buffer, 0)
    with pytest.raises(OSError):
        file_dma.read_file("missing", PAGE, cufile_buffer, 0)


@pytest.mark.parametrize("missing", [False, True])
def test_kernels_run_only_after_every_file_was_read(
    monkeypatch, tmp_path: Path, missing: bool
) -> None:
    def read_file(path: str, size: int, buffer: torch.Tensor, offset: int) -> None:
        content = bytearray(Path(path).read_bytes())
        buffer[offset : offset + size] = torch.frombuffer(content, dtype=torch.uint8)

    # The fake cache context's staging is host memory, which cuFile refuses.
    monkeypatch.setattr(file_dma, "read_file", read_file)
    monkeypatch.setattr(file_dma, "_cufile", MagicMock())
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    event = SimpleNamespace(is_complete=lambda: True)
    monkeypatch.setattr(nic_dma, "record_completion_event", lambda *args: event)
    # The fake cache context is on the CPU, which a CUDA build refuses.
    monkeypatch.setattr(nic_dma.torch_dev, "device", lambda device: nullcontext())
    monkeypatch.setattr(nic_dma.torch_dev, "stream", lambda stream: nullcontext())
    data = [bytes([i]) * CHUNK_BYTES for i in (1, 2)]
    paths = [tmp_path / "1", tmp_path / "2"]
    for path, content in zip(paths, data, strict=True):
        path.write_bytes(content)
    if missing:
        paths[1].unlink()
    log: list = []
    objs = [FakeTransport(log).borrowed(source=f"file://{path}") for path in paths]
    dma = file_dma.FileDmaContext(
        nic_dma.NicDmaEngine(),
        FakeCacheContext(),  # type: ignore[arg-type]
        backend="cufile",
    )
    with retrieve_dma_contexts():
        dma.run_step(chunk_step(objs, log))
        with pytest.raises(RuntimeError) if missing else nullcontext():
            dma.settle()
    dma.close()
    assert [chunks for _, _, chunks, _ in kernels(log)] == ([] if missing else [data])
