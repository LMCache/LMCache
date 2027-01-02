# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for prefetch admission."""

# Standard
from contextlib import ExitStack
from unittest.mock import patch
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchLockMode,
    PrefetchResult,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.l1_manager import DramL1Manager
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


@pytest.mark.parametrize("lock_mode", [PrefetchLockMode.LOCK, PrefetchLockMode.NO_LOCK])
def test_abandon_lookup_before_load(lock_mode: PrefetchLockMode) -> None:
    """A lookup callback can abandon a read without suppressing cache warming."""
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=1 << 20, use_lazy=False, shm_name=""
        )
    )
    adapter_config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
    local, remote = [
        ObjectKey(ObjectKey.IntHash2Bytes(i), "cancel", 0, 0) for i in range(2)
    ]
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
        staged = manager.reserve_write([local, remote], [False, False], layout)
        manager.finish_write([local])
        source = staged[remote][1]
        assert source is not None
        task = adapter.submit_store_task([remote], [source])
        deadline = time.monotonic() + 5
        while (stored := adapter.pop_completed_store_tasks().get(task)) is None:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert stored.is_successful()
        manager.finish_write_and_delete([remote])
        hits: list[int] = []

        def abandon(found: list[Bitmap]) -> None:
            hits.append(found[0].popcount())
            controller.abandon_prefetch_request(request_id)

        request_id = controller.submit_prefetch_request(
            single_row_spec(
                [local, remote],
                layout,
                num_kv_readers=2,
                lock_mode=lock_mode,
                on_lookup_finished=abandon,
            )
        )
        with patch.object(
            adapter, "submit_load_task", wraps=adapter.submit_load_task
        ) as load:
            controller.start()
            stack.callback(controller.stop)
            deadline = time.monotonic() + 5
            while (
                not hits
                or controller.report_status()["in_flight_request_count"]
                or adapter.debug_get_locked_key_count()
            ):
                assert time.monotonic() < deadline
                time.sleep(0.01)
            assert hits == [2]
            assert controller.query_prefetch_result(request_id) is None
            assert manager.is_key_evictable(local)
            assert manager.get_staging_memory_usage() == 0
            if lock_mode == PrefetchLockMode.LOCK:
                load.assert_not_called()
            else:
                load.assert_called_once()
                assert manager.is_key_evictable(remote)
