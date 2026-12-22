# SPDX-License-Identifier: Apache-2.0
"""The file DMA's reads into GPU memory, and its waves with the reads faked."""

# Standard
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import os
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


@pytest.mark.skipif(
    torch_device_type != "cuda" or "LMCACHE_GDS_TEST_DIR" not in os.environ,
    reason="needs a GPU and LMCACHE_GDS_TEST_DIR",
)
def test_files_land_at_their_offsets_and_bad_files_fail() -> None:
    device = torch_dev.current_device()
    raw = torch.zeros(48 * MIB + PAGE, dtype=torch.uint8, device=device)
    buffer = raw[-raw.data_ptr() % PAGE :][: 48 * MIB]
    parts = buffer.split(16 * MIB)
    for part in parts:
        Backend().register_buffer(part)
    with tempfile.TemporaryDirectory(dir=os.environ["LMCACHE_GDS_TEST_DIR"]) as temp:
        path = Path(temp, "kv")
        for size, offset in [(100, PAGE), (5 * PAGE + 7, 0), (33 * MIB + 5, 3 * PAGE)]:
            data = os.urandom(size)
            path.write_bytes(data)
            file_dma.read_file(str(path), size, buffer, offset)
            assert buffer[offset : offset + size].cpu().numpy().tobytes() == data
        with pytest.raises(OSError):
            file_dma.read_file(str(path), size + PAGE, buffer, 0)
        with pytest.raises(OSError):
            file_dma.read_file(f"{path}-missing", PAGE, buffer, 0)
    for part in parts:
        Backend().deregister_buffer(part)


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
    )
    with retrieve_dma_contexts():
        dma.run_step(chunk_step(objs, log))
        with pytest.raises(RuntimeError) if missing else nullcontext():
            dma.settle()
    dma.close()
    assert [chunks for _, _, chunks, _ in kernels(log)] == ([] if missing else [data])
