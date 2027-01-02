# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for prefetch admission."""

# Standard
from contextlib import ExitStack
from threading import Event
from unittest.mock import patch
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey, PrefetchResult
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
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


@pytest.mark.parametrize("staggered", [False, True], ids=["burst", "staggered"])
def test_lookup_budget_reads_are_linear(staggered: bool) -> None:
    """Account for outstanding lookups once, even across admission passes."""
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
        # Hold results until all requests have reached L2. The final lookup
        # signals the loop again so earlier results can then be collected.
        submitted = Event()
        query = adapter.query_lookup_and_lock_result
        submit = adapter.submit_lookup_and_lock_task
        hold = Event()

        def notify_submit(
            keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
        ) -> L2TaskId:
            task = submit(keys, group_layout_descs)
            submitted.set()
            return task

        stack.enter_context(
            patch.object(adapter, "submit_lookup_and_lock_task", notify_submit)
        )
        stack.enter_context(
            patch.object(
                adapter,
                "query_lookup_and_lock_result",
                lambda task: None if hold.is_set() else query(task),
            )
        )
        ids = []
        with patch.object(
            InFlightPrefetchRequest,
            "get_max_load_bytes",
            autospec=True,
            side_effect=InFlightPrefetchRequest.get_max_load_bytes,
        ) as reads:
            if staggered:
                controller.start()
                stack.callback(controller.stop)
                hold.set()
            for i in range(8):
                if i == 7:
                    hold.clear()
                submitted.clear()
                key = ObjectKey(ObjectKey.IntHash2Bytes(i), "admission", 0, 0)
                ids.append(
                    controller.submit_prefetch_request(single_row_spec([key], layout))
                )
                if staggered:
                    assert submitted.wait(timeout=5)
            if not staggered:
                controller.start()
                stack.callback(controller.stop)
            for request_id in ids:
                result = wait_for_result(controller, request_id)
                assert result is not None
                assert result.l1_hit_count == result.l2_hit_count == 0
            assert 0 < reads.call_count <= len(ids)


def test_lookup_completion_frees_room_for_next_miss() -> None:
    """A completed miss must give its lookup budget back to a queued read."""
    capacity = 1 << 20
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=capacity, use_lazy=False, shm_name=""
        )
    )
    adapter_config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([1024])], dtypes=[torch.float32])
    held, first, second = [
        ObjectKey(ObjectKey.IntHash2Bytes(i), "release", 0, 0) for i in range(3)
    ]
    with ExitStack() as stack:
        manager = DramL1Manager(config)
        stack.callback(manager.close)
        # Keep one block locked so the idle-controller exception cannot hide
        # a leaked lookup charge. Only one more block fits under the watermark.
        manager.reserve_write([held], [False], layout)
        manager.finish_write([held])
        manager.reserve_read([held])
        stack.callback(manager.finish_read, [held])
        manager.track_prefetch_locked([held])
        assert manager.get_prefetch_locked_bytes() == 4096

        adapter = MockL2Adapter(adapter_config)
        stack.callback(adapter.close)
        controller = PrefetchController(
            l1_managers=[manager],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=config)],
            l2_adapters=[adapter],
            adapter_descriptors=[L2AdapterDescriptor(index=0, config=adapter_config)],
            policy=RetainPrefetchPolicy(),
            inflight_watermark=8192 / capacity,
        )
        ids = [
            controller.submit_prefetch_request(single_row_spec([key], layout))
            for key in (first, second)
        ]
        controller.start()
        stack.callback(controller.stop)
        for request_id in ids:
            result = wait_for_result(controller, request_id)
            assert result is not None
            assert result.l1_hit_count == result.l2_hit_count == 0
