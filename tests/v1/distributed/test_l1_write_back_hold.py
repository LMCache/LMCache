# SPDX-License-Identifier: Apache-2.0
"""A key written to L1 must not be evicted before the StoreController has
taken it for the L2 store (#5350). CPU only: a real L1Manager and
MockL2Adapter."""

# Standard
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager as L1Manager
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.store_controller import (
    StoreController,
    StoreListener,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    DefaultStorePolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor

_LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([100, 2, 512])], dtypes=[torch.bfloat16])


def _key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=0,
    )


def _write(
    l1_manager: L1Manager, keys: list[ObjectKey], temporary: bool = False
) -> None:
    results = l1_manager.reserve_write(
        keys=keys, is_temporary=[temporary] * len(keys), layout_desc=_LAYOUT
    )
    assert all(err == L1Error.SUCCESS for err, _ in results.values())
    l1_manager.finish_write(keys)


def _evict(l1_manager: L1Manager, keys: list[ObjectKey]) -> None:
    """Evict like L1EvictionController: filter by eligibility, then delete."""
    l1_manager.delete([k for k in keys if l1_manager.is_key_evictable(k)])


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _l1(write_ttl_seconds: int = 600) -> L1Manager:
    return L1Manager(
        L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=32 * 1024 * 1024,
                use_lazy=False,
                init_size_in_bytes=32 * 1024 * 1024,
                align_bytes=0x1000,
            ),
            write_ttl_seconds=write_ttl_seconds,
            read_ttl_seconds=300,
        )
    )


@pytest.fixture
def l1_manager():
    mgr = _l1()
    yield mgr
    mgr.close()


def test_written_key_is_held_until_released():
    l1_manager = _l1(write_ttl_seconds=1)
    listener = StoreListener()
    l1_manager.register_listener(listener)
    key, temporary = _key(1), _key(2)
    _write(l1_manager, [key])
    _write(l1_manager, [temporary], temporary=True)

    assert not l1_manager.is_key_evictable(key)
    # Temporary keys are never reported to listeners, so never held.
    assert l1_manager.is_key_evictable(temporary)

    # Another tag's expired reservation must not make the held key evictable:
    # the eviction delete would take the resident object with it.
    staged = l1_manager.reserve_write(
        [key], [False], _LAYOUT, tag="other", allow_resident=True
    )
    assert staged[key][0] == L1Error.SUCCESS
    time.sleep(1.2)
    assert not l1_manager.is_key_evictable(key)
    _evict(l1_manager, [key])
    assert l1_manager.get_object_state(key) is not None

    l1_manager.release_write_back_holds([key])
    assert l1_manager.is_key_evictable(key)
    l1_manager.unregister_listener(listener)
    listener.close()
    l1_manager.close()


def test_key_evicted_before_store_loop_runs_still_reaches_l2(l1_manager):
    config = MockL2AdapterConfig(max_size_gb=0.1, mock_bandwidth_gb=10.0)
    adapter = MockL2Adapter(config)
    ctrl = StoreController(
        l1_manager=l1_manager,
        l2_adapters=[adapter],
        adapter_descriptors=[L2AdapterDescriptor(index=0, config=config)],
        policy=DefaultStorePolicy([l1_manager]),
    )
    keys = [_key(i) for i in range(10, 14)]
    try:
        # The store loop is not running yet, so the keys sit in its queue.
        _write(l1_manager, keys)
        # What L1EvictionController does under memory pressure.
        _evict(l1_manager, keys)

        ctrl.start()
        assert _wait_for(
            lambda: adapter.debug_get_stored_object_count() == len(keys)
        ), "keys evicted before the store loop ran never reached L2"
        assert _wait_for(lambda: all(l1_manager.is_key_evictable(k) for k in keys))
    finally:
        ctrl.stop()
        adapter.close()


def test_stop_releases_holds_of_unprocessed_keys(l1_manager):
    entered = threading.Event()
    unblock = threading.Event()

    class _BlockingPolicy(DefaultStorePolicy):
        def select_store_targets(self, keys, adapters):
            entered.set()
            unblock.wait(timeout=5.0)
            return super().select_store_targets(keys, adapters)

    ctrl = StoreController(
        l1_manager=l1_manager,
        l2_adapters=[],
        adapter_descriptors=[],
        policy=_BlockingPolicy([l1_manager]),
    )
    ctrl.start()
    first, queued = _key(20), _key(21)
    _write(l1_manager, [first])
    assert entered.wait(timeout=5.0)
    # The loop is busy with ``first``; ``queued`` waits, held, in its queue.
    _write(l1_manager, [queued])
    assert not l1_manager.is_key_evictable(queued)

    stopper = threading.Thread(target=ctrl.stop)
    stopper.start()
    time.sleep(0.1)
    unblock.set()
    stopper.join(timeout=10.0)

    assert l1_manager.is_key_evictable(first)
    assert l1_manager.is_key_evictable(queued)
    # Detached: a write after stop() is not held.
    _write(l1_manager, [_key(22)])
    assert l1_manager.is_key_evictable(_key(22))


def test_keys_waiting_for_the_store_budget_are_evictable(l1_manager):
    """The hold ends once the loop has taken a key: keys the budget defers
    wait unlocked (#5863), so slow L2 writes cannot fill L1 with held keys."""
    group_bytes = 4 * _LAYOUT.shapes[0].numel() * 2  # 4 bf16 objects
    total = l1_manager.config.memory_config.size_in_bytes
    assert _wait_for(lambda: l1_manager.get_memory_usage()[1] == total)
    # About 3 s per group: the first one stays in flight below.
    cfg = MockL2AdapterConfig(
        max_size_gb=0.01, mock_bandwidth_gb=group_bytes / 3 / (1 << 30)
    )
    adapter = MockL2Adapter(cfg)
    ctrl = StoreController(
        l1_manager=l1_manager,
        l2_adapters=[adapter],
        adapter_descriptors=[L2AdapterDescriptor(index=0, config=cfg)],
        policy=DefaultStorePolicy([l1_manager]),
        # store budget = trigger_watermark * (1 - eviction_ratio) of L1
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
            trigger_watermark=0.5,
            eviction_ratio=1 - 2 * 0.5 * group_bytes / total,
        ),
    )
    ctrl.start()
    groups = [[_key(100 + g * 4 + i) for i in range(4)] for g in range(2)]
    try:
        for keys in groups:
            _write(l1_manager, keys)
            assert _wait_for(lambda: ctrl.report_status()["pending_keys_count"] == 0)
        assert _wait_for(
            lambda: (
                ctrl.report_status()["queued_keys_count"] == 4
                and ctrl.report_status()["in_flight_task_count"] == 1
            )
        )
        assert all(l1_manager.is_key_evictable(k) for k in groups[1])
        assert not any(l1_manager.is_key_evictable(k) for k in groups[0])
    finally:
        ctrl.stop()
        adapter.close()
