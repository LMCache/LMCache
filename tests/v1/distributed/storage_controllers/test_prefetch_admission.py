# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for prefetch admission."""

# Standard
from contextlib import ExitStack
from unittest.mock import patch
import time

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey, PrefetchResult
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


def test_failed_admission_does_not_underflow_concurrent_read_lock() -> None:
    """When finish_write_and_reserve_read rejects a key (e.g. force-deleted
    staging), _poll_load_results must not record it in l1_locked_keys or
    l2_loaded_cells, so a subsequent finish_read never underflows another
    reader's read lock on an is_temporary entry."""
    from unittest.mock import MagicMock

    from lmcache.lmcache_native import Bitmap
    from lmcache.v1.distributed.api import PrefetchLockMode
    from lmcache.v1.distributed.error import L1Error
    from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
        Bitmap2D,
        PrefetchKeyState,
    )

    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=1 << 20, use_lazy=False, shm_name=""
        )
    )
    adapter_config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
    key = ObjectKey(ObjectKey.IntHash2Bytes(42), "admission", 0, 0)

    with ExitStack() as stack:
        manager = DramL1Manager(config)
        stack.callback(manager.close)
        adapter = MockL2Adapter(adapter_config)
        stack.callback(adapter.close)

        # Reader B admits key as is_temporary=True and holds read_lock=1.
        res_b = manager.reserve_write([key], [True], layout, tag="reader-b")
        assert res_b[key][0] is L1Error.SUCCESS
        admit_b = manager.finish_write_and_reserve_read(
            [key], read_locks=1, tag="reader-b"
        )
        assert admit_b[key][0] is L1Error.SUCCESS

        controller = PrefetchController(
            l1_managers=[manager],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=config)],
            l2_adapters=[adapter],
            adapter_descriptors=[L2AdapterDescriptor(index=0, config=adapter_config)],
            policy=RetainPrefetchPolicy(),
        )

        # Request A has no staging for `key` (simulating force-delete / TTL expiry),
        # yet its L2 load returns bit 0 = 1.
        spec = single_row_spec([key], layout, lock_mode=PrefetchLockMode.NO_LOCK)
        planned = Bitmap2D([Bitmap(1)])
        planned[0].set(0)
        states = PrefetchKeyState()
        states.l1_reserved_keys[0] = planned.copy()
        states.l2_locked_keys[0] = planned.copy()
        request = InFlightPrefetchRequest(
            request_id=7,
            key_groups=spec.key_groups,
            fetching_policy=spec.fetching_policy,
            allowed_l1_memory_tags=spec.allowed_l1_memory_tags,
            allowed_l2_memory_tags=spec.allowed_l2_memory_tags,
            key_states=states,
            lock_mode=PrefetchLockMode.NO_LOCK,
            inflight_load_tasks={0: 99},
        )
        controller._in_flight_requests[7] = request

        loaded_bm = Bitmap(1)
        loaded_bm.set(0)
        adapter.query_load_result = MagicMock(return_value=loaded_bm)
        adapter.submit_unlock = MagicMock()

        controller._poll_load_results(request, {0})
        assert states.l1_locked_keys[0][0].popcount() == 0
        assert request.l2_loaded_cells[0].popcount() == 0

        controller._finish_request(request)
        # Reader B's is_temporary entry must still be alive and readable.
        read_b = manager.unsafe_read([key])
        assert read_b[key][0] is L1Error.SUCCESS
        manager.finish_read([key])
