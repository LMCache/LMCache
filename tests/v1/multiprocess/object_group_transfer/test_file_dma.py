# SPDX-License-Identifier: Apache-2.0
"""The file DMA reads real files: into host memory, and into GPU memory when
there is a GPU and LMCACHE_GDS_TEST_DIR."""

# Standard
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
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

pytestmark = pytest.mark.skipif(not hasattr(os, "O_DIRECT"), reason="needs O_DIRECT")


@pytest.mark.parametrize("on_gpu", [False, True], ids=["host", "gpu"])
def test_files_land_at_their_offsets_and_bad_files_fail(tmp_path: Path, on_gpu) -> None:
    folder = os.environ.get("LMCACHE_GDS_TEST_DIR")
    if on_gpu and (torch_device_type != "cuda" or folder is None):
        pytest.skip("needs a GPU and LMCACHE_GDS_TEST_DIR")
    device = torch_dev.current_device() if on_gpu else "cpu"
    raw = torch.zeros(48 * MIB + PAGE, dtype=torch.uint8, device=device)
    buffer = raw[-raw.data_ptr() % PAGE :][: 48 * MIB]
    parts = buffer.split(16 * MIB) if on_gpu else ()
    for part in parts:
        Backend().register_buffer(part)
    with tempfile.TemporaryDirectory(dir=folder if on_gpu else tmp_path) as temp:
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
    """On a device with unified memory, whose staging is host memory."""
    spec = SimpleNamespace(has_unified_memory=lambda device: True)
    monkeypatch.setattr(file_dma, "get_device_spec", lambda device_type: spec)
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
