# SPDX-License-Identifier: Apache-2.0

"""Tests for the eviction controllers' background thread lifecycle."""

# Standard
import threading
import time

# Third Party
import pytest

# First Party
from lmcache import torch_dev
from lmcache.v1.distributed.config import (
    DRAML1ManagerConfig,
    EvictionConfig,
    L1MemoryManagerConfig,
)
from lmcache.v1.distributed.l1_manager.dram import DramL1Manager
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
    config = DRAML1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=128 * 1024 * 1024,
            use_lazy=torch_dev.is_available(),
            init_size_in_bytes=64 * 1024 * 1024,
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
    controller._stop_flag = _WaitObservedEvent()
    controller.start()
    try:
        assert controller._stop_flag.waiting.wait(5)
    finally:
        started = time.monotonic()
        controller.stop()
        elapsed = time.monotonic() - started

    assert elapsed < 0.5
