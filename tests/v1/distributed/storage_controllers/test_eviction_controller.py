# SPDX-License-Identifier: Apache-2.0

"""Tests for the eviction controllers' background threads."""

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
from lmcache.v1.distributed.internal_api import L1ManagerListener
from lmcache.v1.distributed.l1_manager import DramL1Manager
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


class _DeletionRecorder(L1ManagerListener):
    """Record the keys of each deletion the L1 manager reports."""

    def __init__(self, expected_keys: int) -> None:
        self.batches: list[list[ObjectKey]] = []
        self.all_deleted = threading.Event()
        self._remaining = expected_keys

    def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]) -> None:
        self.batches.append(list(keys))
        self._remaining -= len(keys)
        if self._remaining <= 0:
            self.all_deleted.set()

    def on_l1_keys_reserved_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_read_finished(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_reserved_write(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_write_finished(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_accessed(self, keys: list[ObjectKey]) -> None:
        pass


@pytest.fixture
def l1_manager():
    config = L1ManagerConfig(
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


def test_l1_eviction_deletes_in_small_batches(l1_manager):
    """A large eviction must not hold the L1 lock for every key at once.

    The L1 manager reports a deletion once per lock hold, so the size of each
    report bounds how long readers and writers wait behind eviction.
    """
    controller = L1EvictionController(
        l1_manager=l1_manager,
        eviction_config=EvictionConfig(
            eviction_policy="LRU", trigger_watermark=0.0, eviction_ratio=1.0
        ),
    )
    keys = [ObjectKey(ObjectKey.IntHash2Bytes(i), "model", 0) for i in range(1000)]
    layout = MemoryLayoutDesc([torch.Size([1024])], [torch.float32])
    l1_manager.reserve_write(keys, [False] * len(keys), layout)
    assert set(l1_manager.finish_write(keys).values()) == {L1Error.SUCCESS}
    recorder = _DeletionRecorder(expected_keys=len(keys))
    l1_manager.register_listener(recorder)

    controller.start()
    try:
        assert recorder.all_deleted.wait(10)
    finally:
        controller.stop()

    deleted = [key for batch in recorder.batches for key in batch]
    assert len(deleted) == len(keys)
    assert set(deleted) == set(keys)
    assert max(len(batch) for batch in recorder.batches) <= 256
