# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for prefetch admission."""

# Standard
from contextlib import ExitStack
from threading import Event
from unittest.mock import patch
import time

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchLockMode,
    PrefetchResult,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.base import L2TaskId
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    InFlightPrefetchRequest,
    PrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    RetainPrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from lmcache.v1.memory_management import MemoryObj, MemoryObjMetadata, TensorMemoryObj
from tests.v1.distributed.utils import single_row_spec


def wait_for_result(
    controller: PrefetchController, request_id: int, timeout: float = 5.0
) -> PrefetchResult | None:
    """Poll query_prefetch_result until it returns the request's result."""
    deadline = time.monotonic() + timeout
    while (result := controller.query_prefetch_result(request_id)) is None:
        if time.monotonic() >= deadline:
            return None
        time.sleep(0.01)
    return result


class GatedLoadAdapter(MockL2Adapter):
    """MockL2Adapter that holds a submitted load until the test releases it."""

    def __init__(self) -> None:
        super().__init__(MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0))
        self.load_submitted = Event()
        self.release_load = Event()

    def submit_load_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        self.load_submitted.set()
        assert self.release_load.wait(timeout=10.0)
        return super().submit_load_task(keys, objects)


def store_key_in_l2(
    adapter: MockL2Adapter, key: ObjectKey, layout: MemoryLayoutDesc
) -> None:
    """Store one tensor object in the mock adapter and wait for completion."""
    tensor = torch.randn(layout.shapes[0], dtype=layout.dtypes[0])
    metadata = MemoryObjMetadata(
        shape=layout.shapes[0],
        dtype=layout.dtypes[0],
        address=0,
        phy_size=tensor.nelement() * tensor.element_size(),
        ref_count=0,
    )
    obj = TensorMemoryObj(raw_data=tensor, metadata=metadata, parent_allocator=None)
    adapter.submit_store_task([key], [obj])
    deadline = time.monotonic() + 5.0
    while not adapter.debug_has_key(key):
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_failed_admission_keeps_another_readers_lock() -> None:
    """A load whose L1 staging expired before admission is not a hit and must
    not release a concurrent reader's read lock on the key."""
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=1 << 20, use_lazy=False, shm_name=""
        ),
        write_ttl_seconds=1,
        read_ttl_seconds=300,
    )
    adapter_config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
    key = ObjectKey(ObjectKey.IntHash2Bytes(1), "admission", 0, 0)
    with ExitStack() as stack:
        manager = DramL1Manager(config)
        stack.callback(manager.close)
        adapter = GatedLoadAdapter()
        stack.callback(adapter.close)
        store_key_in_l2(adapter, key, layout)
        controller = PrefetchController(
            l1_managers=[manager],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=config)],
            l2_adapters=[adapter],
            adapter_descriptors=[L2AdapterDescriptor(index=0, config=adapter_config)],
            policy=RetainPrefetchPolicy(),
        )
        controller.start()
        stack.callback(controller.stop)
        request_id = controller.submit_prefetch_request(
            single_row_spec([key], layout, lock_mode=PrefetchLockMode.NO_LOCK)
        )
        assert adapter.load_submitted.wait(timeout=5.0)
        time.sleep(1.2)
        assert manager.reserve_write([key], [True], layout, tag="reader-b")[key][0] == (
            L1Error.SUCCESS
        )
        assert (
            manager.finish_write_and_reserve_read([key], read_locks=1, tag="reader-b")[
                key
            ][0]
            == L1Error.SUCCESS
        )
        adapter.release_load.set()
        result = wait_for_result(controller, request_id, timeout=10.0)
        assert manager.unsafe_read([key])[key][0] == L1Error.SUCCESS
        assert result is not None
        assert result.hit_cells[0].get_indices_list() == []
        assert manager.finish_read([key])[key] == L1Error.SUCCESS


def test_lookup_budget_reads_are_linear_in_a_burst() -> None:
    """A burst must account for outstanding lookups without quadratic reads."""
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=1 << 20, use_lazy=False, shm_name=""
        )
    )
    adapter_config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
    with ExitStack() as stack:
        manager = DramL1Manager(config)
        stack.callback(manager.close)
        adapter = MockL2Adapter(adapter_config)
        stack.callback(adapter.close)
        controller = PrefetchController(
            l1_managers=[manager],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=config)],
            l2_adapters=[adapter],
            adapter_descriptors=[L2AdapterDescriptor(index=0, config=adapter_config)],
            policy=RetainPrefetchPolicy(),
        )
        # Queue before start so all misses share a pass regardless of adapter timing.
        ids = []
        for i in range(8):
            key = ObjectKey(ObjectKey.IntHash2Bytes(i), "admission", 0, 0)
            ids.append(
                controller.submit_prefetch_request(single_row_spec([key], layout))
            )

        with patch.object(
            InFlightPrefetchRequest,
            "get_max_load_bytes",
            autospec=True,
            side_effect=InFlightPrefetchRequest.get_max_load_bytes,
        ) as reads:
            controller.start()
            stack.callback(controller.stop)
            for request_id in ids:
                result = wait_for_result(controller, request_id)
                assert result is not None
                assert result.l1_hit_count == result.l2_hit_count == 0
            assert 0 < reads.call_count <= len(ids)
