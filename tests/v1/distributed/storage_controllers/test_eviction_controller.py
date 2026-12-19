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
from lmcache.v1.distributed.eviction_policy import ARCEvictionPolicy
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


def test_l1_failed_eviction_does_not_become_arc_ghost_on_clear(l1_manager):
    """A victim whose L1 delete fails with KEY_IS_LOCKED is not retired on clear()."""
    controller = L1EvictionController(
        l1_manager=l1_manager,
        eviction_config=EvictionConfig(eviction_policy="ARC"),
    )
    policy = controller._eviction_policy
    assert isinstance(policy, ARCEvictionPolicy)

    layout = MemoryLayoutDesc(shapes=[torch.Size([16])], dtypes=[torch.uint8])
    keys = [
        ObjectKey(
            chunk_hash=ObjectKey.IntHash2Bytes(i),
            model_name="model",
            kv_rank=0,
        )
        for i in (1, 2)
    ]
    for key in keys:
        write = l1_manager.reserve_write([key], [False], layout)
        assert write[key][0] == L1Error.SUCCESS
        assert l1_manager.finish_write([key])[key] == L1Error.SUCCESS
        del write

    actions = policy.get_eviction_actions(
        0.5, key_eligible_filter=l1_manager.is_key_evictable
    )
    assert actions[0].keys == [keys[0]]

    # A concurrent reader locks keys[0] after is_key_evictable returns True.
    read = l1_manager.reserve_read([keys[0]])
    assert read[keys[0]][0] == L1Error.SUCCESS
    controller._execute_eviction_action(actions[0])
    assert l1_manager.finish_read([keys[0]])[keys[0]] == L1Error.SUCCESS
    del read

    l1_manager.clear()
    assert policy.get_debug_state()["b1"] == []

    write = l1_manager.reserve_write([keys[0]], [False], layout)
    assert write[keys[0]][0] == L1Error.SUCCESS
    assert l1_manager.finish_write([keys[0]])[keys[0]] == L1Error.SUCCESS
    del write

    state = policy.get_debug_state()
    assert state["target_t1_size"] == 0.0
    assert state["t1"] == [keys[0]]
    assert state["t2"] == []
