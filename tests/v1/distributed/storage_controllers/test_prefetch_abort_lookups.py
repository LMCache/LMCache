# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for aborting prefetch requests with in-flight lookups."""

# Standard
from collections.abc import Iterator
from threading import Event
from unittest.mock import patch
import os
import select
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchLockMode,
    PrefetchResult,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    BufferOnlyPrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from lmcache.v1.memory_management import MemoryObj, MemoryObjMetadata, TensorMemoryObj


def _make_layout() -> MemoryLayoutDesc:
    return MemoryLayoutDesc(shapes=[torch.Size([2, 1024])], dtypes=[torch.float16])


def _make_key(i: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes([i]) * 32,
        model_name="test-model",
        kv_rank=0,
    )


def _make_spec(keys: list[ObjectKey], layout: MemoryLayoutDesc) -> PrefetchTaskSpec:
    return PrefetchTaskSpec(
        key_groups=[
            GroupedObjectKeys(
                object_group_id=0,
                keys=keys,
                layout_desc=layout,
                num_kv_readers=1,
            )
        ],
        fetching_policy="prefix",
        lock_mode=PrefetchLockMode.LOCK,
    )


def _make_l1_manager() -> DramL1Manager:
    return DramL1Manager(
        L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=64 * 1024 * 1024,
                use_lazy=False,
                shm_name="",
                align_bytes=0x1000,
            ),
            write_ttl_seconds=600,
            read_ttl_seconds=300,
        )
    )


def _make_adapter() -> MockL2Adapter:
    return MockL2Adapter(MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0))


def _make_controller(
    l1_manager: DramL1Manager,
    adapters: list[L2AdapterInterface],
) -> PrefetchController:
    return PrefetchController(
        l1_managers=[l1_manager],
        l1_manager_descriptors=[
            L1ManagerDescriptor(
                index=0,
                config=L1ManagerConfig(
                    memory_config=L1MemoryManagerConfig(
                        size_in_bytes=64 * 1024 * 1024,
                        use_lazy=False,
                        shm_name="",
                    )
                ),
            )
        ],
        l2_adapters=adapters,
        adapter_descriptors=[
            L2AdapterDescriptor(
                index=i,
                config=MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0),
            )
            for i in range(len(adapters))
        ],
        policy=BufferOnlyPrefetchPolicy(),
        inflight_watermark=0.5,
    )


def _wait_for_condition(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _wait_for_result(
    ctrl: PrefetchController, req_id: int, timeout: float = 5.0
) -> PrefetchResult | None:
    result: PrefetchResult | None = None

    def _done() -> bool:
        nonlocal result
        result = ctrl.query_prefetch_result(req_id)
        return result is not None

    assert _wait_for_condition(_done, timeout=timeout)
    return result


def _store_keys_in_l2(
    adapter: MockL2Adapter,
    keys: list[ObjectKey],
    layout: MemoryLayoutDesc,
) -> None:
    objs: list[MemoryObj] = []
    for _ in keys:
        tensor = torch.zeros(layout.shapes[0], dtype=layout.dtypes[0])
        metadata = MemoryObjMetadata(
            shape=layout.shapes[0],
            dtype=layout.dtypes[0],
            address=0,
            phy_size=tensor.nelement() * tensor.element_size(),
            ref_count=0,
        )
        objs.append(
            TensorMemoryObj(raw_data=tensor, metadata=metadata, parent_allocator=None)
        )
    adapter.submit_store_task(keys, objs)
    assert _wait_for_condition(lambda: all(adapter.debug_has_key(k) for k in keys))


def _write_keys_to_l1(
    l1_manager: DramL1Manager, keys: list[ObjectKey], layout: MemoryLayoutDesc
) -> None:
    written = l1_manager.reserve_write(
        keys, is_temporary=[False] * len(keys), layout_desc=layout
    )
    for key in keys:
        assert written[key][0] == L1Error.SUCCESS
    l1_manager.finish_write(keys)


def _assert_l2_unlocked(adapter: MockL2Adapter) -> None:
    assert _wait_for_condition(lambda: adapter.debug_get_locked_key_count() == 0), (
        "L2 read locks leaked"
    )


@pytest.fixture
def l1_manager() -> Iterator[DramL1Manager]:
    mgr = _make_l1_manager()
    try:
        yield mgr
    finally:
        mgr.close()


def test_partial_lookup_submit_failure_reclaims_l2_and_l1_locks(
    l1_manager: DramL1Manager,
) -> None:
    """When submitting lookups raises mid-loop in _start_lookup_phase, any L2
    lookup already submitted must be reaped and its L2/L1 locks released."""
    healthy, failing = _make_adapter(), _make_adapter()
    layout = _make_layout()
    keys = [_make_key(i) for i in range(4)]
    _store_keys_in_l2(healthy, keys[:2], layout)
    _write_keys_to_l1(l1_manager, keys[2:], layout)

    ctrl = _make_controller(l1_manager, [healthy, failing])
    ctrl.start()
    try:
        with patch.object(
            failing,
            "submit_lookup_and_lock_2d_task",
            side_effect=RuntimeError("lookup submit failure injected by test"),
        ):
            req_id = ctrl.submit_prefetch_request(_make_spec(keys, layout))
            result = _wait_for_result(ctrl, req_id)

        assert result is not None
        assert result.hit_cells[0].get_indices_list() == []
        assert _wait_for_condition(
            lambda: ctrl.report_status()["in_flight_request_count"] == 0
        )
        _assert_l2_unlocked(healthy)
        assert l1_manager.get_prefetch_locked_bytes() == 0
        for key in keys[2:]:
            assert l1_manager.is_key_evictable(key)
    finally:
        ctrl.stop()
        healthy.close()
        failing.close()


def test_lookup_submit_failure_waits_for_slow_lookup_before_retiring(
    l1_manager: DramL1Manager,
) -> None:
    """An abort triggered by a later adapter's submit failure keeps the request
    alive until the already-submitted slow lookup completes, then unlocks it."""
    healthy, failing = _make_adapter(), _make_adapter()
    layout = _make_layout()
    keys = [_make_key(i) for i in range(4)]
    _store_keys_in_l2(healthy, keys[:2], layout)
    _write_keys_to_l1(l1_manager, keys[2:], layout)

    release = Event()
    real_query = healthy.query_lookup_and_lock_2d_result

    def gated_query(
        task_id: L2TaskId, key_groups: list[GroupedObjectKeys] | None = None
    ) -> list[Bitmap] | None:
        if not release.is_set():
            return None
        return real_query(task_id, key_groups)

    ctrl = _make_controller(l1_manager, [healthy, failing])
    ctrl.start()
    try:
        with (
            patch.object(healthy, "query_lookup_and_lock_2d_result", gated_query),
            patch.object(
                failing,
                "submit_lookup_and_lock_2d_task",
                side_effect=RuntimeError("lookup submit failure injected by test"),
            ),
        ):
            req_id = ctrl.submit_prefetch_request(_make_spec(keys, layout))
            assert _wait_for_condition(
                lambda: healthy.debug_get_locked_key_count() == len(keys[:2])
            )
            assert ctrl.query_prefetch_result(req_id) is None
            assert ctrl.report_status()["in_flight_request_count"] == 1

            release.set()
            os.eventfd_write(healthy.get_lookup_and_lock_event_fd(), 1)
            result = _wait_for_result(ctrl, req_id)

        assert result is not None
        assert result.hit_cells[0].get_indices_list() == []
        assert _wait_for_condition(
            lambda: ctrl.report_status()["in_flight_request_count"] == 0
        )
        _assert_l2_unlocked(healthy)
        assert l1_manager.get_prefetch_locked_bytes() == 0
        for key in keys[2:]:
            assert l1_manager.is_key_evictable(key)
    finally:
        ctrl.stop()
        healthy.close()
        failing.close()


def test_lookups_that_ended_together_do_not_hold_the_abort(
    l1_manager: DramL1Manager,
) -> None:
    """When two lookups finish before the loop polls and the first query raises,
    the second lookup is reaped immediately without waiting for another signal."""
    failing, finished = _make_adapter(), _make_adapter()
    layout = _make_layout()
    keys = [_make_key(i) for i in range(4)]
    _store_keys_in_l2(failing, keys[:2], layout)
    _store_keys_in_l2(finished, keys[2:], layout)

    real_submit = finished.submit_lookup_and_lock_2d_task

    def submit_and_wait_both(
        key_groups: list[GroupedObjectKeys], skip: list[Bitmap] | None = None
    ) -> L2TaskId:
        task_id = real_submit(key_groups, skip)
        for adapter in (failing, finished):
            assert select.select([adapter.get_lookup_and_lock_event_fd()], [], [], 5.0)[
                0
            ]
        return task_id

    ctrl = _make_controller(l1_manager, [failing, finished])
    ctrl.start()
    try:
        with (
            patch.object(
                failing,
                "query_lookup_and_lock_2d_result",
                side_effect=RuntimeError("lookup query failure injected by test"),
            ),
            patch.object(
                finished,
                "submit_lookup_and_lock_2d_task",
                side_effect=submit_and_wait_both,
            ),
        ):
            req_id = ctrl.submit_prefetch_request(_make_spec(keys, layout))
            result = _wait_for_result(ctrl, req_id)

        assert result is not None
        assert result.hit_cells[0].get_indices_list() == []
        assert _wait_for_condition(
            lambda: ctrl.report_status()["in_flight_request_count"] == 0
        )
        _assert_l2_unlocked(finished)
    finally:
        ctrl.stop()
        failing.close()
        finished.close()
