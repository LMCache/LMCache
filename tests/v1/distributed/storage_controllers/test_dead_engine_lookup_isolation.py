# SPDX-License-Identifier: Apache-2.0
"""CPU regressions for MP lookups queued behind unconsumed read locks."""

# Standard
from contextlib import ExitStack
from threading import Event

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    DefaultPrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from tests.v1.distributed.utils import single_row_spec, wait_until


@pytest.mark.parametrize("shared_hit", [False, True], ids=["miss", "shared-l1"])
def test_lookup_passes_blocked_prefetch(shared_hit: bool) -> None:
    """A stalled reader cannot hold up a miss or a hit on its pinned bytes."""
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=1 << 20, use_lazy=False, shm_name=""
        ),
        read_ttl_seconds=5,
    )
    adapter_config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
    held, resident, stored, missing, writing = [
        ObjectKey(ObjectKey.IntHash2Bytes(i), "shared", 0, 0) for i in range(5)
    ]
    with ExitStack() as stack:
        manager = DramL1Manager(config)
        stack.callback(manager.close)
        adapter = MockL2Adapter(adapter_config)
        stack.callback(adapter.close)
        keys = [held, resident, stored, writing]
        writes = manager.reserve_write(keys, [False] * len(keys), layout)
        assert all(error == L1Error.SUCCESS for error, _ in writes.values())
        obj = writes[stored][1]
        assert obj is not None
        adapter.submit_store_task([stored], [obj])
        assert wait_until(lambda: adapter.debug_has_key(stored))
        manager.finish_write(keys)
        manager.delete([stored])

        controller = PrefetchController(
            l1_managers=[manager],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=config)],
            l2_adapters=[adapter],
            adapter_descriptors=[L2AdapterDescriptor(index=0, config=adapter_config)],
            policy=DefaultPrefetchPolicy(),
            inflight_watermark=4096 / manager.get_memory_usage()[1],
        )
        controller.start()
        stack.callback(controller.stop)

        lookups: list[ObjectKey] = []

        def submit(key: ObjectKey, done: Event) -> int:
            return controller.submit_prefetch_request(
                single_row_spec(
                    [key],
                    layout,
                    on_lookup_finished=lambda _: lookups.append(key),
                    on_prefetch_finished=lambda *_: done.set(),
                )
            )

        # Engine A consumes its first result and disappears with two more
        # requests queued. One needs a new L1 pin, the other an L2 load.
        first = Event()
        first_id = submit(held, first)
        assert first.wait(1)
        assert controller.query_prefetch_result(first_id) is not None
        assert manager.get_prefetch_locked_bytes() == 4096
        pending = Event()
        resident_id = submit(resident, pending)
        loaded = Event()
        stored_id = submit(stored, loaded)

        # A read held by a store is outside the prefetch budget. It cannot
        # turn an unrelated key into a shared prefetch hit.
        manager.reserve_read([writing])
        store_reader = Event()
        store_id = submit(writing, store_reader)

        # Engine B needs no additional pinned bytes. A must keep its reader
        # even after B releases its own reference to the same object.
        done = Event()
        healthy_id = submit(held if shared_hit else missing, done)
        assert done.wait(1), controller.report_status()
        result = controller.query_prefetch_result(healthy_id)
        assert result is not None
        assert (result.l1_hit_count, result.l2_hit_count) == (int(shared_hit), 0)
        if shared_hit:
            manager.finish_read([held])
            # Releasing B's reference must not hide A's still-active pin.
            again = Event()
            repeated_id = submit(held, again)
            assert again.wait(1)
            repeated = controller.query_prefetch_result(repeated_id)
            assert repeated is not None and repeated.l1_hit_count == 1
            manager.finish_read([held])
        assert manager.get_prefetch_locked_bytes() == 4096
        assert not manager.is_key_evictable(held)
        assert manager.is_key_evictable(resident)
        assert manager.get_staging_memory_usage() == 0
        assert not pending.is_set() and not loaded.is_set()
        assert not store_reader.is_set()
        assert stored not in lookups and resident not in lookups
        controller.abandon_prefetch_request(store_id)
        manager.finish_read([writing])
        assert wait_until(lambda: adapter.debug_get_locked_key_count() == 0)

        # A live owner returning the budget must resume both requests in order.
        manager.finish_read([held])
        assert pending.wait(1) and not loaded.is_set()
        hit = controller.query_prefetch_result(resident_id)
        assert hit is not None and hit.l1_hit_count == 1
        manager.finish_read([resident])
        assert loaded.wait(1)
        load = controller.query_prefetch_result(stored_id)
        assert load is not None and load.l2_hit_count == 1
        assert lookups[-2:] == [resident, stored]
        assert lookups.count(stored) == 1
        manager.finish_read([stored])
        assert wait_until(lambda: manager.get_prefetch_locked_bytes() == 0)
