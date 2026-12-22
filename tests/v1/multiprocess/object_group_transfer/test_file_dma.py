# SPDX-License-Identifier: Apache-2.0
"""The file DMA engine, with fake objects, kernels and events, and the cuFile
reader on a real GPU."""

# Standard
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock
import ctypes
import os
import tempfile
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.multiprocess.object_group_transfer import file_dma, nic_dma
from lmcache.v1.multiprocess.object_group_transfer.api import StepTransfer
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    retrieve_dma_contexts,
)
from lmcache.v1.platform.base.dma_resources import SlotStaging
from tests.v1.multiprocess.object_group_transfer.nic_dma_test_utils import (
    CHUNK_BYTES,
    FakeCacheContext,
    FakeKernelEvent,
    FakeTransport,
    chunk_step,
    kernels,
)
import lmcache.lmcache_native as lmcache_native

SIZE = 5000
PAGE = file_dma.PAGE_BYTES
MIB = 1 << 20


class Transfer:
    """Runs steps whose file holds the step's number; a read (n) or the
    kernels (-n) of step n stay pending while in stalled."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.stalled: set[int] = set()
        self.reads: list[int] = []
        self.kv: dict[int, torch.Tensor] = {}
        self._step = 0
        monkeypatch.setattr(file_dma, "TIMEOUT_S", 0.01)
        monkeypatch.setattr(file_dma, "_abandoned_slots", [])
        stream = SimpleNamespace(
            current_stream=lambda device: None,
            record_completion_event=lambda device, stream: SimpleNamespace(
                is_complete=self._ready(-self._step)
            ),
        )
        monkeypatch.setattr(file_dma, "platform_stream", stream)
        context = MagicMock(max_batch_size=1)
        context.allocate_dma_staging = lambda slots, alignment, device: SlotStaging(
            [(torch.Size([SIZE]), torch.uint8)], [[0]], device, slots, alignment
        )
        self.dma = file_dma.FileDmaContext(file_dma.FileDmaEngine(), context)

    def _ready(self, step: int):
        return lambda: step not in self.stalled

    def run(self, step: int, size: int = SIZE) -> None:
        self._step = step

        def read_many(address, targets):
            self.reads.append(step)
            ctypes.memset(address, step, size)
            return SimpleNamespace(
                is_finished=self._ready(step), succeeded=lambda: True
            )

        def launch(staging, block_ids) -> None:
            self.kv[step] = staging.get_temp_object_group_buffer(0, 0).clone()

        obj = MagicMock(get_size=lambda: size, read_many=read_many)
        self.dma.run_step(
            StepTransfer(
                [obj],
                [],
                lambda staging: [staging.get_temp_object_group_buffer(0, 0)],
                launch,
                lmcache_native.TransferDirection.H2D,
            )
        )


def test_each_object_is_read_into_staging_then_copied(monkeypatch):
    transfer = Transfer(monkeypatch)
    for step in (1, 2, 3):
        transfer.run(step)
    transfer.dma.close()
    assert all(torch.all(kv == step) for step, kv in transfer.kv.items())
    assert list(transfer.kv) == [1, 2, 3] and not file_dma._abandoned_slots
    with pytest.raises(ValueError):
        transfer.run(4, size=SIZE + 1)


@pytest.mark.parametrize("pending", [2, -2], ids=["read", "kernels"])
def test_slots_in_use_are_neither_reused_nor_freed(monkeypatch, pending):
    """Step 2's read, or its kernels, never finish: step 4 may not read into
    the same slots, and close keeps them."""
    transfer = Transfer(monkeypatch)
    transfer.stalled = {pending}
    transfer.run(1)
    if pending > 0:
        with pytest.raises(RuntimeError):
            transfer.run(2)
    else:
        transfer.run(2)
    transfer.run(3)
    with pytest.raises(RuntimeError):
        transfer.run(4)
    assert transfer.reads == [1, 2, 3]
    transfer.dma.close()
    assert len(file_dma._abandoned_slots) == 1


class PosixReader:
    """Stands in for CuFileReader on host memory."""

    def __init__(self, buffer: torch.Tensor) -> None:
        self._buffer = buffer

    def read(self, targets) -> SimpleNamespace:
        ok = True
        for path, size, offset in targets:
            data = open(path, "rb").read(size) if os.path.exists(path) else b""
            ok &= len(data) == size
            ctypes.memmove(self._buffer.data_ptr() + offset, data, len(data))
        return SimpleNamespace(is_finished=lambda: True, succeeded=lambda: ok)

    def close(self) -> None:
        pass


@pytest.mark.parametrize("problem", [None, "missing", "lease"])
def test_a_views_file_reaches_the_kernels_only_if_it_was_read(
    monkeypatch, tmp_path, problem
):
    monkeypatch.setattr(file_dma, "CuFileReader", PosixReader)
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    done = FakeKernelEvent()
    done.complete = True
    monkeypatch.setattr(nic_dma, "record_completion_event", lambda *args: done)
    # The fake cache context is on the CPU, which a CUDA build refuses.
    monkeypatch.setattr(nic_dma.torch_dev, "device", lambda device: nullcontext())
    monkeypatch.setattr(nic_dma.torch_dev, "stream", lambda stream: nullcontext())
    log: list = []
    transport = FakeTransport(log)
    objs = []
    for i in range(2):
        path = tmp_path / f"{i}"
        path.write_bytes(bytes([i + 1]) * CHUNK_BYTES)
        objs.append(transport.borrowed(source=f"file://{path}"))
    if problem == "missing":
        path.unlink()
    elif problem == "lease":
        transport.end_lease(objs[1])

    context = FakeCacheContext()
    dma = file_dma.FileGpuDmaContext(nic_dma.NicDmaEngine(), context)
    with retrieve_dma_contexts():
        dma.run_step(chunk_step(objs, log))
        if problem is None:
            dma.settle()
        else:
            with pytest.raises(RuntimeError):
                dma.settle()
    dma.close()
    staged = [chunks for _, _, chunks, _ in kernels(log)]
    want = [[bytes([1]) * CHUNK_BYTES, bytes([2]) * CHUNK_BYTES]]
    assert staged == (want if problem is None else [])


@pytest.mark.skipif(
    torch_device_type != "cuda" or "LMCACHE_GDS_TEST_DIR" not in os.environ,
    reason="needs a GPU and LMCACHE_GDS_TEST_DIR",
)
def test_cufile_reads_land_at_their_offsets_and_bad_files_fail():
    def succeeds(*targets) -> bool:
        read = reader.read(targets)
        deadline = time.monotonic() + 30
        while not read.is_finished():
            assert time.monotonic() < deadline
            time.sleep(1e-3)
        return read.succeeded()

    raw = torch.zeros(
        64 * MIB + PAGE, dtype=torch.uint8, device=torch_dev.current_device()
    )
    buffer = raw[-raw.data_ptr() % PAGE :][: 64 * MIB]
    reader = file_dma.CuFileReader(buffer)
    with tempfile.TemporaryDirectory(dir=os.environ["LMCACHE_GDS_TEST_DIR"]) as folder:
        targets, expected, offset = [], [], PAGE
        for size in [100, PAGE, 5 * PAGE + 7, 16 * MIB, 33 * MIB + 5]:
            path = os.path.join(folder, str(size))
            expected.append(os.urandom(size))
            with open(path, "wb") as f:
                f.write(expected[-1])
                os.fsync(f.fileno())
            targets.append(file_dma.FileTarget(path, size, offset))
            offset += -(-size // PAGE) * PAGE + PAGE
        assert succeeds(*targets)
        for target, data in zip(targets, expected, strict=True):
            got = buffer[target.offset : target.offset + target.size]
            assert got.cpu().numpy().tobytes() == data
        assert not succeeds(file_dma.FileTarget(f"{folder}/none", PAGE, 0))
        assert not succeeds(targets[0]._replace(size=2 * PAGE, offset=0))
    reader.close()
