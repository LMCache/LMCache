# SPDX-License-Identifier: Apache-2.0

"""Tests for the eviction controllers' background thread lifecycle."""

# Standard
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.storage_controllers import eviction_controller
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
    L2EvictionController,
)


class _WaitObservedEvent(threading.Event):
    def __init__(self):
        super().__init__()
        self.waiting = threading.Event()

    def wait(self, timeout=None):
        self.waiting.set()
        return super().wait(timeout)


@pytest.fixture
def l1_manager():
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=128 * 1024 * 1024,
            use_lazy=torch_dev.is_available(),
            init_size_in_bytes=128 * 1024 * 1024,
            align_bytes=0x1000,
        ),
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )
    mgr = DramL1Manager(config)
    yield mgr
    mgr.close()


@pytest.mark.parametrize("tier", ["l1", "l2"])
def test_stop_does_not_wait_for_the_next_poll(tier, l1_manager):
    """stop() returns promptly instead of waiting out the 1 s poll interval."""
    if tier == "l1":
        controller = L1EvictionController(
            l1_manager=l1_manager,
            eviction_config=EvictionConfig(eviction_policy="noop"),
        )
    else:
        controller = L2EvictionController([], quota_manager=None)
    observed = _WaitObservedEvent()
    if tier == "l1":
        controller._trigger.wake = observed
    else:
        controller._stop_flag = observed
    controller.start()
    try:
        assert observed.waiting.wait(5)
    finally:
        started = time.monotonic()
        controller.stop()
        elapsed = time.monotonic() - started

    assert elapsed < 0.5


def _keys(start: int, count: int) -> list[ObjectKey]:
    return [
        ObjectKey(ObjectKey.IntHash2Bytes(i), "model", 0)
        for i in range(start, start + count)
    ]


_LAYOUT = MemoryLayoutDesc([torch.Size([1024 * 1024])], [torch.uint8])


def _num_resident(l1_manager: DramL1Manager, keys: list[ObjectKey]) -> int:
    reads = l1_manager.reserve_read(keys)
    held = [key for key, (error, _) in reads.items() if error == L1Error.SUCCESS]
    l1_manager.finish_read(held)
    return len(held)


def _load_from_l2(l1_manager: DramL1Manager) -> None:
    """Load an object the way the prefetch controller does, leaving L1 empty."""
    key = ObjectKey(ObjectKey.IntHash2Bytes(1 << 20), "model", 0)
    l1_manager.reserve_write([key], [True], _LAYOUT)
    l1_manager.finish_write_and_reserve_read([key])
    l1_manager.finish_read([key])


@pytest.mark.parametrize(
    "l2_in_use, watermark, num_resident, num_written, evicts",
    [
        pytest.param(True, 0.5, 40, 40, True, id="reaches-watermark"),
        pytest.param(False, 0.5, 40, 40, False, id="reaches-watermark-no-l2"),
        pytest.param(True, 0.9, 96, 64, True, id="does-not-fit"),
        pytest.param(False, 0.9, 96, 64, False, id="does-not-fit-no-l2"),
        pytest.param(True, 0.9, 96, 200, False, id="larger-than-l1"),
    ],
)
def test_write_that_needs_space_evicts_at_once(
    l2_in_use, watermark, num_resident, num_written, evicts, l1_manager, monkeypatch
):
    """Once L2 is in use, a write that needs space starts a pass by itself.

    Before that, an evicted object may be lost, so only the periodic check
    evicts. No eviction makes room for a write larger than L1 (128 objects).
    """
    monkeypatch.setattr(eviction_controller, "_L1_CHECK_INTERVAL_SECONDS", 3600)
    controller = L1EvictionController(
        l1_manager=l1_manager,
        eviction_config=EvictionConfig(
            eviction_policy="LRU", trigger_watermark=watermark, eviction_ratio=1.0
        ),
    )
    if l2_in_use:
        _load_from_l2(l1_manager)
    passes = threading.Semaphore(0)
    delete = l1_manager.delete
    monkeypatch.setattr(
        l1_manager, "delete", lambda keys: (delete(keys), passes.release())[0]
    )
    resident = _keys(0, num_resident)
    written = _keys(num_resident, num_written)

    controller.start()
    try:
        l1_manager.reserve_write(resident, [False] * num_resident, _LAYOUT)
        l1_manager.finish_write(resident)
        assert _num_resident(l1_manager, resident) == num_resident
        l1_manager.reserve_write(written, [False] * num_written, _LAYOUT)
        assert passes.acquire(timeout=5 if evicts else 0.3) == evicts
    finally:
        controller.stop()

    assert _num_resident(l1_manager, resident) == (0 if evicts else num_resident)
