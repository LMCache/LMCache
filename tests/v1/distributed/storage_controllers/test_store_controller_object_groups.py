# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the LMcache project

"""CPU-runnable tests verifying StoreController groups by object_group_id."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Iterator
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1 import memory_management
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    KeyListPage,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import (
    L1ManagerInterface,
    L2AdapterListener,
    L2StoreResult,
)
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.serde.base import SerdeConfig
from lmcache.v1.distributed.storage_controllers.store_controller import StoreController
from lmcache.v1.distributed.storage_controllers.store_policy import DefaultStorePolicy
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform import create_event_notifier

L1_POOL_BYTES = 1 << 20
WAIT_TIMEOUT_S = 5.0


class RecordingL2Adapter(L2AdapterInterface):
    """In-memory L2 adapter recording each submitted store batch."""

    def __init__(self, expected_keys: int) -> None:
        super().__init__(max_capacity_bytes=L1_POOL_BYTES)
        self._expected_keys = expected_keys
        self.store_calls: list[list[ObjectKey]] = []
        self.store_shapes: list[list[list[torch.Size]]] = []
        self.all_stored = threading.Event()

        self._store_notifier = create_event_notifier()
        self._lookup_notifier = create_event_notifier()
        self._load_notifier = create_event_notifier()
        self._task_lock = threading.Lock()
        self._next_id = 0
        self._completed_store: dict[L2TaskId, L2StoreResult] = {}
        self._stored_count = 0

    def get_store_event_fd(self) -> int:
        return self._store_notifier.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_notifier.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_notifier.fileno()

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        total_bytes = sum(obj.get_size() for obj in objects)
        with self._task_lock:
            self._next_id += 1
            task_id = self._next_id
            self.store_calls.append(list(keys))
            self.store_shapes.append([list(obj.get_shapes()) for obj in objects])
            self._completed_store[task_id] = L2StoreResult(True, total_bytes)
            self._stored_count += len(keys)
            if self._stored_count >= self._expected_keys:
                self.all_stored.set()
        self._store_notifier.notify()
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        with self._task_lock:
            completed = self._completed_store
            self._completed_store = {}
        return completed

    def submit_lookup_and_lock_task(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> L2TaskId:
        del keys, group_layout_descs
        with self._task_lock:
            self._next_id += 1
            return self._next_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        del task_id
        return Bitmap(0)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        del keys

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        del keys, objects
        with self._task_lock:
            self._next_id += 1
            return self._next_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        del task_id
        return Bitmap(0)

    def delete(self, keys: list[ObjectKey]) -> None:
        del keys

    def list_l2_keys(
        self,
        model_name: str | None = None,
        page_size: int = 500,
        cursor: str | None = None,
    ) -> KeyListPage:
        del model_name, page_size, cursor
        return KeyListPage(entries=(), next_page_token=None)

    def report_status(self) -> dict[str, object]:
        return {"is_healthy": True, "adapter": "recording"}

    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)

    def close(self) -> None:
        self._store_notifier.close()
        self._lookup_notifier.close()
        self._load_notifier.close()


class RecordingL2StoreListener(L2AdapterListener):
    """L2 listener signalling when expected keys have been committed."""

    def __init__(self, expected_keys: int) -> None:
        self._expected_keys = expected_keys
        self._lock = threading.Lock()
        self.stored_keys: list[ObjectKey] = []
        self.all_stored = threading.Event()

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        del sizes
        with self._lock:
            self.stored_keys.extend(keys)
            if len(self.stored_keys) >= self._expected_keys:
                self.all_stored.set()

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        del keys

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        del keys


def _patch_cpu_l1_allocator(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use plain CPU tensors instead of pinned CUDA/SHM buffers."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)


@pytest.fixture
def cpu_l1_manager(monkeypatch: pytest.MonkeyPatch) -> Iterator[DramL1Manager]:
    """Provide a CPU-only DramL1Manager that runs without a GPU."""
    _patch_cpu_l1_allocator(monkeypatch)
    manager = DramL1Manager(
        L1ManagerConfig(
            L1MemoryManagerConfig(
                size_in_bytes=L1_POOL_BYTES,
                use_lazy=False,
                shm_name="",
            )
        )
    )
    yield manager
    manager.close()


def _wait_until_evictable(
    manager: L1ManagerInterface,
    keys: list[ObjectKey],
    timeout_s: float = WAIT_TIMEOUT_S,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if all(manager.is_key_evictable(key) for key in keys):
            return True
        time.sleep(0.01)
    return False


class TestStoreControllerObjectGroups:
    """Verify StoreController keeps distinct object_group_id keys separate."""

    def test_distinct_object_groups_submitted_as_separate_store_tasks(
        self,
        cpu_l1_manager: DramL1Manager,
    ) -> None:
        adapter_cfg = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
        adapter = RecordingL2Adapter(expected_keys=2)
        controller = StoreController(
            l1_manager=cpu_l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[L2AdapterDescriptor(index=0, config=adapter_cfg)],
            policy=DefaultStorePolicy([cpu_l1_manager]),
            eviction_config=EvictionConfig(eviction_policy="noop"),
        )
        controller.start()
        try:
            k_group0 = ObjectKey(
                chunk_hash=ObjectKey.IntHash2Bytes(1),
                model_name="hybrid-model",
                kv_rank=0,
                object_group_id=0,
            )
            k_group1 = ObjectKey(
                chunk_hash=ObjectKey.IntHash2Bytes(2),
                model_name="hybrid-model",
                kv_rank=0,
                object_group_id=1,
            )
            layout_group0 = MemoryLayoutDesc(
                shapes=[torch.Size([2, 16, 4])],
                dtypes=[torch.bfloat16],
            )
            layout_group1 = MemoryLayoutDesc(
                shapes=[torch.Size([2, 64, 4])],
                dtypes=[torch.bfloat16],
            )

            res0 = cpu_l1_manager.reserve_write(
                keys=[k_group0],
                is_temporary=[False],
                layout_desc=layout_group0,
                tag="test",
            )
            res1 = cpu_l1_manager.reserve_write(
                keys=[k_group1],
                is_temporary=[False],
                layout_desc=layout_group1,
                tag="test",
            )
            assert res0[k_group0][0] == L1Error.SUCCESS
            assert res1[k_group1][0] == L1Error.SUCCESS

            finish_errs = cpu_l1_manager.finish_write(
                [k_group0, k_group1],
                tag="test",
            )
            assert finish_errs == {
                k_group0: L1Error.SUCCESS,
                k_group1: L1Error.SUCCESS,
            }

            assert adapter.all_stored.wait(timeout=WAIT_TIMEOUT_S)
            assert _wait_until_evictable(cpu_l1_manager, [k_group0, k_group1])

            assert len(adapter.store_calls) == 2
            assert all(len(batch) == 1 for batch in adapter.store_calls)
            assert {batch[0].object_group_id for batch in adapter.store_calls} == {0, 1}
            assert {
                batch[0].object_group_id: shapes[0]
                for batch, shapes in zip(
                    adapter.store_calls,
                    adapter.store_shapes,
                    strict=True,
                )
            } == {
                0: [torch.Size([2, 16, 4])],
                1: [torch.Size([2, 64, 4])],
            }
        finally:
            controller.stop()
            adapter.close()

    def test_storage_manager_fp8_serde_hybrid_object_groups_roundtrip(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Verify fp8 serde roundtrip across distinct object_group_id shapes."""
        _patch_cpu_l1_allocator(monkeypatch)
        adapter_cfg = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
        adapter_cfg.serde_config = SerdeConfig(type="fp8")
        sm_cfg = StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=L1_POOL_BYTES,
                    use_lazy=False,
                    shm_name="",
                )
            ),
            l2_adapter_config=L2AdaptersConfig(adapters=[adapter_cfg]),
            eviction_config=EvictionConfig(eviction_policy="noop"),
        )
        sm = StorageManager(sm_cfg)
        try:
            listener = RecordingL2StoreListener(expected_keys=2)
            sm.register_l2_listener(listener)

            k_small = ObjectKey(
                chunk_hash=ObjectKey.IntHash2Bytes(10),
                model_name="hybrid-model",
                kv_rank=0,
                object_group_id=0,
            )
            k_large = ObjectKey(
                chunk_hash=ObjectKey.IntHash2Bytes(20),
                model_name="hybrid-model",
                kv_rank=0,
                object_group_id=1,
            )
            layout_small = MemoryLayoutDesc(
                shapes=[torch.Size([2, 16, 8])],
                dtypes=[torch.bfloat16],
            )
            layout_large = MemoryLayoutDesc(
                shapes=[torch.Size([2, 64, 8])],
                dtypes=[torch.bfloat16],
            )

            reserved_small = sm.reserve_write([k_small], layout_small)
            reserved_large = sm.reserve_write([k_large], layout_large)
            assert set(reserved_small) == {k_small}
            assert set(reserved_large) == {k_large}

            small_tensor = reserved_small[k_small].tensor
            large_tensor = reserved_large[k_large].tensor
            assert small_tensor is not None
            assert large_tensor is not None
            small_tensor.fill_(1.0)
            large_tensor.fill_(2.0)

            owners = {**l1_owners_of(reserved_small), **l1_owners_of(reserved_large)}
            sm.finish_write([k_small, k_large], l1_owners=owners)

            assert listener.all_stored.wait(timeout=WAIT_TIMEOUT_S)
            l1 = sm.l1_managers()[0]
            assert _wait_until_evictable(l1, [k_small, k_large])

            sm.clear(force=True)
            assert l1.get_memory_usage()[0] == 0

            for key, group_id, layout, expected_val in (
                (k_small, 0, layout_small, 1.0),
                (k_large, 1, layout_large, 2.0),
            ):
                handle = sm.submit_prefetch_task(
                    PrefetchTaskSpec(
                        key_groups=[
                            GroupedObjectKeys(
                                keys=[key],
                                object_group_id=group_id,
                                layout_desc=layout,
                            ),
                        ]
                    )
                )
                assert sm.wait_prefetch_status(handle, timeout=WAIT_TIMEOUT_S)
                result = sm.query_prefetch_status(handle)
                assert result is not None
                assert result.l2_hit_count == 1
                assert result.hit_cells[0].popcount() == 1

                with sm.read_prefetched_results([key]) as objs:
                    assert objs is not None and len(objs) == 1
                    loaded = objs[0].tensor
                    assert loaded is not None
                    assert loaded.shape == layout.shapes[0]
                    assert torch.allclose(
                        loaded.float(),
                        torch.full(layout.shapes[0], expected_val),
                        rtol=0.1,
                        atol=0.1,
                    )

                sm.finish_read_prefetched([key])

            sm.clear()
            assert l1.get_memory_usage()[0] == 0
            assert sm.memcheck()
        finally:
            sm.close()
