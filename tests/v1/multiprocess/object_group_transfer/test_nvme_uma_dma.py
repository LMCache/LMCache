# SPDX-License-Identifier: Apache-2.0
"""The unified-memory NVMe engine, with fake objects, kernels and events."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import ctypes

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.multiprocess.object_group_transfer import nvme_uma_dma
from lmcache.v1.multiprocess.object_group_transfer.api import StepTransfer
from lmcache.v1.platform.base.dma_resources import SlotStaging
import lmcache.lmcache_native as lmcache_native

SIZE = 5000


class Transfer:
    """Runs steps whose file holds the step's number; a read (n) or the
    kernels (-n) of step n stay pending while in stalled."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.stalled: set[int] = set()
        self.reads: list[int] = []
        self.kv: dict[int, torch.Tensor] = {}
        self._step = 0
        monkeypatch.setattr(nvme_uma_dma, "TIMEOUT_S", 0.01)
        monkeypatch.setattr(nvme_uma_dma, "_abandoned_slots", [])
        stream = SimpleNamespace(
            current_stream=lambda device: None,
            record_completion_event=lambda device, stream: SimpleNamespace(
                is_complete=self._ready(-self._step)
            ),
        )
        monkeypatch.setattr(nvme_uma_dma, "platform_stream", stream)
        context = MagicMock(max_batch_size=1)
        context.allocate_dma_staging = lambda slots, alignment, device: SlotStaging(
            [(torch.Size([SIZE]), torch.uint8)], [[0]], device, slots, alignment
        )
        self.dma = nvme_uma_dma.NvmeUmaDmaContext(
            nvme_uma_dma.NvmeUmaDmaEngine(), context
        )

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
    assert list(transfer.kv) == [1, 2, 3] and not nvme_uma_dma._abandoned_slots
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
    assert len(nvme_uma_dma._abandoned_slots) == 1
