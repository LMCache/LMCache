# SPDX-License-Identifier: Apache-2.0
"""Tests for how the store and prefetch controllers treat an unavailable adapter.

``adapter_available`` is the controllers' only view of the health monitor: a
callable that says whether an adapter's backend is up. Most tests flip it by
hand and check the controllers' observable behavior; the last group puts a
real ``L2HealthMonitor`` in between, driven by an adapter that reports failed
transfers.
"""

# Standard
from collections.abc import Callable
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryTags,
    ObjectKey,
    PrefetchLockMode,
    PrefetchResult,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    L1ManagerConfig,
    L1MemoryManagerConfig,
    L2HealthConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.base import L2TaskId
from lmcache.v1.distributed.l2_adapters.health import (
    HealthProbe,
    L2ReconnectError,
    ProbeStatus,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.l2_health_monitor import L2HealthMonitor
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    BufferOnlyPrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.store_controller import StoreController
from lmcache.v1.distributed.storage_controllers.store_policy import DefaultStorePolicy
from lmcache.v1.distributed.storage_controllers.utils import (
    Bitmap2D,
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from lmcache.v1.memory_management import MemoryObjMetadata, TensorMemoryObj


def _key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=0,
    )


def _layout() -> MemoryLayoutDesc:
    return MemoryLayoutDesc(shapes=[torch.Size([100, 2, 512])], dtypes=[torch.bfloat16])


def _l1_config() -> L1ManagerConfig:
    return L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=128 * 1024 * 1024,
            use_lazy=False,
            init_size_in_bytes=64 * 1024 * 1024,
            align_bytes=0x1000,
        ),
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )


def _descriptor(index: int) -> L2AdapterDescriptor:
    return L2AdapterDescriptor(
        index=index,
        config=MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0),
    )


def _spec(keys: list[ObjectKey]) -> PrefetchTaskSpec:
    group = GroupedObjectKeys(
        keys=keys,
        object_group_id=0,
        layout_desc=_layout(),
        sliding_window_size=FULL_ATTENTION_WINDOW_CHUNKS,
        num_kv_readers=1,
    )
    return PrefetchTaskSpec(
        key_groups=[group],
        fetching_policy="prefix",
        lock_mode=PrefetchLockMode.LOCK,
        allowed_l1_memory_tags=None,
        allowed_l2_memory_tags=None,
    )


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return False


def _wait_for_result(
    controller: PrefetchController, request_id: int, timeout: float = 5.0
) -> PrefetchResult | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = controller.query_prefetch_result(request_id)
        if result is not None:
            return result
        time.sleep(0.05)
    return None


def _hit_counts(result: PrefetchResult | None) -> tuple[int, int]:
    """(L1 hit cells, L2 hit cells) of a finished request."""
    assert result is not None, "prefetch did not complete"
    return (
        Bitmap2D(result.l1_hit_cells).popcount(),
        Bitmap2D(result.l2_hit_cells).popcount(),
    )


def _store_in_l2(adapter: MockL2Adapter, keys: list[ObjectKey]) -> None:
    layout = _layout()
    objs = []
    for _ in keys:
        tensor = torch.randn(layout.shapes[0], dtype=layout.dtypes[0])
        metadata = MemoryObjMetadata(
            shape=layout.shapes[0],
            dtype=layout.dtypes[0],
            address=0,
            phy_size=tensor.nelement() * tensor.element_size(),
            ref_count=0,
        )
        objs.append(TensorMemoryObj(tensor, metadata, parent_allocator=None))
    adapter.submit_store_task(keys, objs)  # type: ignore[arg-type]
    assert _wait_for(lambda: all(adapter.debug_has_key(k) for k in keys))


def _write_to_l1(l1_manager: DramL1Manager, keys: list[ObjectKey]) -> None:
    written = l1_manager.reserve_write(
        keys, is_temporary=[False] * len(keys), layout_desc=_layout()
    )
    for key in keys:
        assert written[key][0] == L1Error.SUCCESS
    l1_manager.finish_write(keys)


class _Availability:
    """The ``adapter_available`` callable, with a switch per adapter."""

    def __init__(self, num_adapters: int) -> None:
        self._up = {i: True for i in range(num_adapters)}

    def __call__(self, adapter_id: int) -> bool:
        return self._up[adapter_id]

    def set(self, adapter_id: int, up: bool) -> None:
        self._up[adapter_id] = up


class _StallingLookupAdapter(MockL2Adapter):
    """A mock adapter whose lookup results can be held back, like the lookups of
    an adapter whose backend does not answer.

    While stalled, the adapter does the lookup (and pins the keys it finds) but
    does not hand the result to the caller. ``submitted_lookups`` records the
    key list each lookup was submitted with, and ``unlocked`` every key passed
    to ``submit_unlock``.
    """

    def __init__(self) -> None:
        super().__init__(MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0))
        self.stalled = True
        self.submitted_lookups: list[list[ObjectKey]] = []
        self.unlocked: list[ObjectKey] = []
        self.lookup_result_polls = 0
        # When set, get_memory_tags raises, standing in for an unexpected
        # error while the controller plans a request.
        self.fail_memory_tags = False

    def submit_lookup_and_lock_task(self, keys, group_layout_descs) -> L2TaskId:
        self.submitted_lookups.append(list(keys))
        return super().submit_lookup_and_lock_task(keys, group_layout_descs)

    def query_lookup_and_lock_result(self, task_id: L2TaskId):
        self.lookup_result_polls += 1
        if self.stalled:
            return None
        return super().query_lookup_and_lock_result(task_id)

    def get_memory_tags(self) -> MemoryTags:
        if self.fail_memory_tags:
            raise RuntimeError("scripted planning error")
        return super().get_memory_tags()

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        self.unlocked.extend(keys)
        super().submit_unlock(keys)


def _adapter() -> MockL2Adapter:
    return MockL2Adapter(MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0))


class _StallingLoadAdapter(MockL2Adapter):
    """A mock adapter whose loads can be held back, like a backend that went
    silent while it was writing into L1.

    While stalled, a submitted load is held: it does not touch its L1 buffers
    and reports nothing. ``release`` hands the held loads to the mock, which
    then writes the buffers and reports; the result is returned under the task
    id the caller was given.
    """

    def __init__(self) -> None:
        super().__init__(MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0))
        self.stalled = True
        self.load_calls = 0
        self._held: list[tuple[list[ObjectKey], list]] = []
        # Task id the caller was given -> task id the mock ran it under.
        self._ran_as: dict[L2TaskId, L2TaskId] = {}
        self._next_held_id = 1_000_000
        self._held_ids: list[L2TaskId] = []

    def submit_load_task(self, keys, objects) -> L2TaskId:
        self.load_calls += 1
        if not self.stalled:
            return super().submit_load_task(keys, objects)
        task_id = self._next_held_id
        self._next_held_id += 1
        self._held.append((keys, objects))
        self._held_ids.append(task_id)
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        return super().query_load_result(self._ran_as.get(task_id, task_id))

    def release(self) -> None:
        """Let every held load run now, writing into the buffers it was
        given, and report under the id it was submitted with."""
        self.stalled = False
        held, self._held = self._held, []
        ids, self._held_ids = self._held_ids, []
        for (keys, objects), task_id in zip(held, ids, strict=True):
            self._ran_as[task_id] = super().submit_load_task(keys, objects)


@pytest.fixture
def l1_manager():
    manager = DramL1Manager(_l1_config())
    yield manager
    manager.close()


class TestStoreRouting:
    def test_unavailable_adapter_gets_no_new_stores_until_it_is_back(self, l1_manager):
        adapter = _adapter()
        availability = _Availability(1)
        availability.set(0, False)
        controller = StoreController(
            l1_manager,
            [adapter],
            [_descriptor(0)],
            DefaultStorePolicy([l1_manager]),
            adapter_available=availability,
        )
        controller.start()
        try:
            skipped = [_key(i) for i in range(2)]
            _write_to_l1(l1_manager, skipped)
            assert not _wait_for(
                lambda: adapter.debug_get_stored_object_count() > 0, timeout=0.5
            )

            availability.set(0, True)
            stored = [_key(10 + i) for i in range(2)]
            _write_to_l1(l1_manager, stored)

            assert _wait_for(lambda: all(adapter.debug_has_key(k) for k in stored))
            assert not any(adapter.debug_has_key(k) for k in skipped)
        finally:
            controller.stop()
            adapter.close()

    def test_available_adapters_still_get_the_keys(self, l1_manager):
        down, up = _adapter(), _adapter()
        availability = _Availability(2)
        availability.set(0, False)
        controller = StoreController(
            l1_manager,
            [down, up],
            [_descriptor(0), _descriptor(1)],
            DefaultStorePolicy([l1_manager]),
            adapter_available=availability,
        )
        controller.start()
        try:
            keys = [_key(i) for i in range(3)]
            _write_to_l1(l1_manager, keys)

            assert _wait_for(lambda: all(up.debug_has_key(k) for k in keys))
            assert down.debug_get_stored_object_count() == 0
        finally:
            controller.stop()
            down.close()
            up.close()


def _prefetch_controller(
    l1_manager: DramL1Manager,
    adapters: list,
    availability: Callable[[int], bool],
    inflight_watermark: float = 0.5,
) -> PrefetchController:
    return PrefetchController(
        l1_managers=[l1_manager],
        l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=_l1_config())],
        l2_adapters=adapters,
        adapter_descriptors=[_descriptor(i) for i in range(len(adapters))],
        policy=BufferOnlyPrefetchPolicy(),
        inflight_watermark=inflight_watermark,
        adapter_available=availability,
    )


class TestPrefetchRouting:
    def test_unavailable_adapter_is_not_asked(self, l1_manager):
        adapter = _adapter()
        keys = [_key(i) for i in range(3)]
        _store_in_l2(adapter, keys)
        availability = _Availability(1)
        availability.set(0, False)
        controller = _prefetch_controller(l1_manager, [adapter], availability)
        controller.start()
        try:
            request_id = controller.submit_prefetch_request(_spec(keys))
            assert _hit_counts(_wait_for_result(controller, request_id)) == (0, 0)

            availability.set(0, True)
            request_id = controller.submit_prefetch_request(_spec(keys))
            assert _hit_counts(_wait_for_result(controller, request_id)) == (0, 3)
        finally:
            controller.stop()
            adapter.close()

    def test_other_adapters_serve_while_one_is_down(self, l1_manager):
        down = _StallingLookupAdapter()
        up = _adapter()
        keys = [_key(i) for i in range(2)]
        _store_in_l2(up, keys)
        availability = _Availability(2)
        availability.set(0, False)
        controller = _prefetch_controller(l1_manager, [down, up], availability)
        controller.start()
        try:
            request_id = controller.submit_prefetch_request(_spec(keys))

            assert _hit_counts(_wait_for_result(controller, request_id)) == (0, 2)
        finally:
            controller.stop()
            down.close()
            up.close()


class TestAbandonedLookups:
    def test_a_lookup_waiting_on_an_adapter_that_goes_down_is_given_up(
        self, l1_manager
    ):
        adapter = _StallingLookupAdapter()
        keys = [_key(i) for i in range(3)]
        _store_in_l2(adapter, keys)
        availability = _Availability(1)
        controller = _prefetch_controller(l1_manager, [adapter], availability)
        controller.start()
        try:
            request_id = controller.submit_prefetch_request(_spec(keys))
            # The adapter holds its answer back: the request is stuck.
            assert _wait_for_result(controller, request_id, timeout=1.0) is None
            assert controller.report_status()["lookup_phase_count"] == 1

            availability.set(0, False)

            # The request finishes with no hits instead of waiting for ever.
            assert _hit_counts(_wait_for_result(controller, request_id)) == (0, 0)
            assert controller.report_status()["in_flight_request_count"] == 0
        finally:
            controller.stop()
            adapter.close()

    def test_a_late_lookup_result_is_unlocked_once_the_adapter_is_back(
        self, l1_manager
    ):
        adapter = _StallingLookupAdapter()
        keys = [_key(i) for i in range(3)]
        _store_in_l2(adapter, keys)
        availability = _Availability(1)
        controller = _prefetch_controller(l1_manager, [adapter], availability)
        controller.start()
        try:
            request_id = controller.submit_prefetch_request(_spec(keys))
            assert _wait_for(
                lambda: controller.report_status()["lookup_phase_count"] == 1
            )

            availability.set(0, False)
            _wait_for_result(controller, request_id)
            # The abandoned lookup did pin the keys on the adapter.
            assert adapter.debug_get_locked_key_count() == len(keys)

            adapter.stalled = False
            availability.set(0, True)

            assert _wait_for(
                lambda: adapter.debug_get_locked_key_count() == 0, timeout=5.0
            )
        finally:
            controller.stop()
            adapter.close()

    def test_a_result_after_a_long_outage_is_still_unlocked(self, l1_manager):
        # However long the outage, an abandoned lookup is kept until its
        # result is read (or its adapter removed): forgetting it would leave
        # the keys its result locked pinned on the adapter for ever. The
        # controller has no clock to move, so "long" is many loop iterations
        # (each at most 500 ms) during which the adapter stays down.
        adapter = _StallingLookupAdapter()
        keys = [_key(i) for i in range(3)]
        _store_in_l2(adapter, keys)
        availability = _Availability(1)
        controller = _prefetch_controller(l1_manager, [adapter], availability)
        controller.start()
        try:
            request_id = controller.submit_prefetch_request(_spec(keys))
            assert _wait_for(
                lambda: controller.report_status()["lookup_phase_count"] == 1
            )
            availability.set(0, False)
            assert _wait_for_result(controller, request_id) is not None
            assert adapter.debug_get_locked_key_count() == len(keys)
            # Wake the loop repeatedly with unrelated L1-only requests.
            in_l1 = [_key(100)]
            _write_to_l1(l1_manager, in_l1)
            for _ in range(20):
                other = controller.submit_prefetch_request(_spec(in_l1))
                assert _wait_for_result(controller, other) is not None
            time.sleep(1.2)
            # Back before its result: the entry is checked and found empty on
            # every iteration, and must still not be forgotten.
            availability.set(0, True)
            time.sleep(1.2)

            adapter.stalled = False

            assert _wait_for(
                lambda: adapter.debug_get_locked_key_count() == 0, timeout=5.0
            )
        finally:
            controller.stop()
            adapter.close()

    @pytest.mark.parametrize("in_l1", [0, 2], ids=["no-l1-hit", "l1-prefix-hit"])
    def test_a_late_result_unlocks_exactly_the_keys_it_locked(self, l1_manager, in_l1):
        # The adapter holds only some of the keys, and L1 may hold a prefix
        # (the case that lets a controller send L2 fewer keys than the
        # request has). Whatever list a lookup was submitted with, the late
        # result's bits index that list: exactly the submitted keys whose
        # bit is set are unlocked, nothing else.
        keys = [_key(i) for i in range(6)]
        _write_to_l1(l1_manager, keys[:in_l1])
        held = [keys[2], keys[4]]
        adapter = _StallingLookupAdapter()
        _store_in_l2(adapter, held)
        availability = _Availability(1)
        controller = _prefetch_controller(l1_manager, [adapter], availability)
        controller.start()
        try:
            request_id = controller.submit_prefetch_request(_spec(keys))
            assert _wait_for(
                lambda: controller.report_status()["lookup_phase_count"] == 1
            )
            availability.set(0, False)
            assert _wait_for_result(controller, request_id) is not None
            assert adapter.debug_get_locked_key_count() == len(held)
            (submitted,) = adapter.submitted_lookups

            adapter.stalled = False
            availability.set(0, True)

            assert _wait_for(lambda: adapter.debug_get_locked_key_count() == 0)
            assert sorted(adapter.unlocked, key=keys.index) == [
                k for k in submitted if k in held
            ]
        finally:
            controller.stop()
            adapter.close()

    def test_an_adapter_added_under_a_removed_ones_id_is_not_unlocked(self, l1_manager):
        # Removing an adapter drops its abandoned lookups. An entry kept past
        # the removal would be polled on whatever adapter gets the id next and
        # unlock keys there that nothing of this controller locked.
        removed = _StallingLookupAdapter()
        keys = [_key(i) for i in range(3)]
        _store_in_l2(removed, keys)
        availability = _Availability(1)
        controller = _prefetch_controller(l1_manager, [removed], availability)
        controller.start()
        replacement = _StallingLookupAdapter()
        try:
            request_id = controller.submit_prefetch_request(_spec(keys))
            assert _wait_for(
                lambda: controller.report_status()["lookup_phase_count"] == 1
            )
            availability.set(0, False)
            assert _wait_for_result(controller, request_id) is not None
            assert controller.request_remove_adapter(0).wait(timeout=5.0)

            controller.add_adapter(0, replacement, _descriptor(0))
            availability.set(0, True)
            time.sleep(1.2)

            assert replacement.lookup_result_polls == 0
            assert replacement.unlocked == []
        finally:
            controller.stop()
            removed.close()
            replacement.close()

    def test_a_request_whose_hand_off_fails_is_aborted_not_left_stuck(self, l1_manager):
        # Abandoning the stuck lookup hands the request to the load phase,
        # which plans over the other, still available adapter; that adapter
        # raising there stands in for any unexpected error in the hand-off.
        stuck = _StallingLookupAdapter()
        other = _StallingLookupAdapter()
        other.stalled = False
        keys = [_key(i) for i in range(3)]
        _write_to_l1(l1_manager, keys[:1])
        availability = _Availability(2)
        controller = _prefetch_controller(l1_manager, [stuck, other], availability)
        controller.start()
        try:
            request_id = controller.submit_prefetch_request(_spec(keys))
            assert _wait_for(lambda: other.lookup_result_polls >= 1)
            assert _wait_for_result(controller, request_id, timeout=0.3) is None
            other.fail_memory_tags = True
            availability.set(0, False)

            # Aborted: a result with no hits, and its L1 lock is returned.
            assert _hit_counts(_wait_for_result(controller, request_id)) == (0, 0)
            assert controller.report_status()["in_flight_request_count"] == 0
            assert l1_manager.is_key_evictable(keys[0])
        finally:
            controller.stop()
            stuck.close()
            other.close()

    def test_requests_held_back_by_stuck_lookups_proceed(self, l1_manager):
        adapter = _StallingLookupAdapter()
        availability = _Availability(1)
        # A tiny watermark: a few stuck requests fill it, so later ones wait.
        controller = _prefetch_controller(
            l1_manager, [adapter], availability, inflight_watermark=0.01
        )
        controller.start()
        try:
            request_ids = [
                controller.submit_prefetch_request(
                    _spec([_key(100 * n + i) for i in range(3)])
                )
                for n in range(6)
            ]
            assert _wait_for(
                lambda: controller.report_status()["pending_queue_size"] >= 1
            )

            availability.set(0, False)

            for request_id in request_ids:
                assert _hit_counts(_wait_for_result(controller, request_id)) == (0, 0)
            assert controller.report_status()["pending_queue_size"] == 0
        finally:
            controller.stop()
            adapter.close()


class TestLoadsStuckOnAnUnavailableAdapter:
    """A load whose adapter dies mid-transfer keeps its L1 staging buffers:
    the backend may still write them, so they are never freed early. The
    request it belongs to, and later requests, must not wait for it."""

    # 1 % of the 128 MiB L1: one 8-chunk load (1.6 MB) is over it.
    WATERMARK = 0.01

    @staticmethod
    def _stuck_load(l1_manager, availability, keys):
        adapter = _StallingLoadAdapter()
        _store_in_l2(adapter, keys)
        controller = _prefetch_controller(
            l1_manager, [adapter], availability, inflight_watermark=0.01
        )
        controller.start()
        stuck = controller.submit_prefetch_request(_spec(keys))
        assert _wait_for(lambda: adapter.load_calls == 1)
        assert _wait_for_result(controller, stuck, timeout=0.5) is None
        return adapter, controller, stuck

    def test_the_request_finishes_once_the_adapter_is_unavailable(self, l1_manager):
        keys = [_key(i) for i in range(8)]
        availability = _Availability(1)
        adapter, controller, stuck = self._stuck_load(l1_manager, availability, keys)
        try:
            staged = l1_manager.get_staging_memory_usage()
            availability.set(0, False)

            assert _hit_counts(_wait_for_result(controller, stuck)) == (0, 0)
            assert controller.report_status()["in_flight_request_count"] == 0
            # Its staging buffers stay reserved while the load may write them,
            # through later loop iterations too.
            time.sleep(0.6)
            assert l1_manager.get_staging_memory_usage() == staged
        finally:
            controller.stop()
            adapter.close()

    def test_l1_hits_are_not_held_back_by_the_stuck_load(self, l1_manager):
        keys = [_key(i) for i in range(8)]
        in_l1 = [_key(100 + i) for i in range(2)]
        _write_to_l1(l1_manager, in_l1)
        availability = _Availability(1)
        adapter, controller, stuck = self._stuck_load(l1_manager, availability, keys)
        try:
            # Over the watermark: while the adapter is up, the stuck load is
            # ordinary in-flight work and later requests wait for it.
            later = controller.submit_prefetch_request(_spec(in_l1))
            assert _wait_for_result(controller, later, timeout=0.5) is None
            assert controller.report_status()["pending_queue_size"] == 1

            availability.set(0, False)
            assert _hit_counts(_wait_for_result(controller, later)) == (2, 0)

            # Still stuck, buffers still staged: a new request after the
            # first one has gone through is admitted too.
            assert l1_manager.get_staging_memory_usage() > 0
            again = controller.submit_prefetch_request(_spec(in_l1))
            assert _hit_counts(_wait_for_result(controller, again)) == (2, 0)
            assert controller.report_status()["pending_queue_size"] == 0
        finally:
            controller.stop()
            adapter.close()

    def test_a_late_load_result_frees_its_buffers(self, l1_manager):
        keys = [_key(i) for i in range(8)]
        availability = _Availability(1)
        adapter, controller, stuck = self._stuck_load(l1_manager, availability, keys)
        try:
            availability.set(0, False)
            assert _hit_counts(_wait_for_result(controller, stuck)) == (0, 0)
            assert l1_manager.get_staging_memory_usage() > 0

            adapter.release()

            # The buffers are freed only once the load has reported, and the
            # keys the load locked on the adapter are unlocked.
            assert _wait_for(lambda: l1_manager.get_staging_memory_usage() == 0)
            assert _wait_for(lambda: adapter.debug_get_locked_key_count() == 0)
            # The loaded data is discarded: the request it was for is gone.
            assert all(
                err != L1Error.SUCCESS
                for err, _ in l1_manager.reserve_read(keys, 1).values()
            )
        finally:
            controller.stop()
            adapter.close()

    def test_a_load_that_was_never_given_up_completes_as_before(self, l1_manager):
        keys = [_key(i) for i in range(8)]
        availability = _Availability(1)
        adapter, controller, stuck = self._stuck_load(l1_manager, availability, keys)
        try:
            adapter.release()

            assert _hit_counts(_wait_for_result(controller, stuck)) == (0, 8)
        finally:
            controller.stop()
            adapter.close()

    def test_loads_from_other_adapters_still_land(self, l1_manager):
        # The dead adapter holds the second half, the live one the first, so
        # under prefix fetching the first half is still a hit.
        first, second = [_key(i) for i in range(4)], [_key(4 + i) for i in range(4)]
        live = _adapter()
        dead = _StallingLoadAdapter()
        _store_in_l2(live, first)
        _store_in_l2(dead, second)
        availability = _Availability(2)
        controller = _prefetch_controller(l1_manager, [live, dead], availability)
        controller.start()
        try:
            request_id = controller.submit_prefetch_request(_spec(first + second))
            assert _wait_for(lambda: dead.load_calls == 1)

            availability.set(1, False)

            assert _hit_counts(_wait_for_result(controller, request_id)) == (0, 4)
            assert _wait_for(lambda: live.debug_get_locked_key_count() == 0)
        finally:
            controller.stop()
            dead.close()
            live.close()

    def test_the_stuck_buffers_do_not_count_against_the_watermark(self, l1_manager):
        # Admission checks the watermark only while some request is in flight,
        # so a second adapter holds one lookup open the whole time.
        keys = [_key(i) for i in range(8)]
        dead = _StallingLoadAdapter()
        blocker = _StallingLookupAdapter()
        _store_in_l2(dead, keys)
        availability = _Availability(2)
        availability.set(1, False)
        controller = _prefetch_controller(
            l1_manager, [dead, blocker], availability, inflight_watermark=0.01
        )
        controller.start()
        try:
            stuck = controller.submit_prefetch_request(_spec(keys))
            assert _wait_for(lambda: dead.load_calls == 1)
            availability.set(0, False)
            assert _wait_for_result(controller, stuck) is not None
            availability.set(1, True)
            held_open = controller.submit_prefetch_request(_spec([_key(300)]))
            assert _wait_for(
                lambda: controller.report_status()["lookup_phase_count"] == 1
            )

            # 2 small chunks: under the watermark unless the stuck 1.6 MB count.
            controller.submit_prefetch_request(_spec([_key(400), _key(401)]))

            # Admitted: it left the pending queue and started its lookup.
            assert _wait_for(
                lambda: controller.report_status()["lookup_phase_count"] == 2
            )
            assert controller.report_status()["pending_queue_size"] == 0
            assert _wait_for_result(controller, held_open, timeout=0.1) is None
        finally:
            controller.stop()
            dead.close()
            blocker.close()

    def test_stop_releases_the_buffers_of_an_abandoned_load(self, l1_manager):
        keys = [_key(i) for i in range(8)]
        availability = _Availability(1)
        adapter, controller, stuck = self._stuck_load(l1_manager, availability, keys)
        try:
            availability.set(0, False)
            assert _wait_for_result(controller, stuck) is not None
            assert l1_manager.get_staging_memory_usage() > 0
        finally:
            controller.stop()
            adapter.close()

        # Like any load still in flight at shutdown.
        assert l1_manager.get_staging_memory_usage() == 0

    def test_removing_the_adapter_waits_for_its_abandoned_load(self, l1_manager):
        keys = [_key(i) for i in range(8)]
        availability = _Availability(1)
        adapter, controller, stuck = self._stuck_load(l1_manager, availability, keys)
        try:
            availability.set(0, False)
            assert _wait_for_result(controller, stuck) is not None

            removed = controller.request_remove_adapter(0)
            # The load may still write L1, so the adapter stays attached.
            assert not removed.wait(timeout=0.5)

            adapter.release()
            assert removed.wait(timeout=5.0)
            assert l1_manager.get_staging_memory_usage() == 0
        finally:
            controller.stop()
            adapter.close()


def test_l1_only_hits_are_unaffected_by_an_unavailable_adapter(l1_manager):
    adapter = _adapter()
    keys = [_key(i) for i in range(2)]
    _write_to_l1(l1_manager, keys)
    availability = _Availability(1)
    availability.set(0, False)
    controller = _prefetch_controller(l1_manager, [adapter], availability)
    controller.start()
    try:
        request_id = controller.submit_prefetch_request(_spec(keys))

        assert _hit_counts(_wait_for_result(controller, request_id)) == (2, 0)
    finally:
        controller.stop()
        adapter.close()


class _SplitPlaneAdapter(MockL2Adapter):
    """Shaped like P2P over NIXL: the control plane (probe, lookup) keeps
    answering while the data plane (load) can be down.

    A load submitted while ``data_plane_up`` is false fails (empty bitmap), and
    the adapter reports it from a thread of its own, as a transfer thread
    would. With ``reconnect_supported`` its ``reconnect`` checks the data plane
    the way P2P does with a transfer on the new connection: it reports it
    healthy when it works and raises otherwise.
    """

    def __init__(self, reconnect_supported: bool = True) -> None:
        super().__init__(MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0))
        self.data_plane_up = True
        self._reconnect_supported = reconnect_supported
        self.lookup_calls = 0
        self.load_calls = 0
        self.probe_calls = 0
        self.reconnect_calls = 0
        # task id -> key count of a load that failed; prefetch thread only.
        self._failed_loads: dict[L2TaskId, int] = {}

    @property
    def supports_health_probe(self) -> bool:
        return True

    def probe_health(self, timeout_s: float) -> HealthProbe:
        self.probe_calls += 1
        return HealthProbe(ProbeStatus.OK)

    @property
    def supports_reconnect(self) -> bool:
        return self._reconnect_supported

    def reconnect(self, timeout_s: float) -> None:
        self.reconnect_calls += 1
        if not self.data_plane_up:
            raise L2ReconnectError("data plane still down")
        self.report_data_plane(True)

    def submit_lookup_and_lock_task(self, keys, group_layout_descs) -> L2TaskId:
        self.lookup_calls += 1
        return super().submit_lookup_and_lock_task(keys, group_layout_descs)

    def submit_load_task(self, keys, objects) -> L2TaskId:
        self.load_calls += 1
        task_id = super().submit_load_task(keys, objects)
        if not self.data_plane_up:
            self._failed_loads[task_id] = len(keys)
            threading.Thread(
                target=self.report_data_plane, args=(False, "RDMA read failed")
            ).start()
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        result = super().query_load_result(task_id)
        if result is not None and task_id in self._failed_loads:
            return Bitmap(self._failed_loads.pop(task_id))
        return result


def _monitor_for(adapters: list) -> L2HealthMonitor:
    """An enabled monitor whose loop never fires during a test; the test runs
    probe rounds with ``check_once``."""
    monitor = L2HealthMonitor(
        L2HealthConfig(check_interval_s=3600, probe_timeout_s=1, failure_threshold=3)
    )
    for i, adapter in enumerate(adapters):
        monitor.register(i, adapter, "p2p")
    return monitor


class TestDataPlaneFailureReports:
    """A real ``L2HealthMonitor`` between an adapter that reports failed
    transfers and the controllers, for a data plane that fails while every
    probe passes."""

    def test_a_failed_transfer_stops_new_work_until_a_reconnect_restores_it(
        self, l1_manager
    ):
        adapter = _SplitPlaneAdapter()
        keys = [_key(i) for i in range(3)]
        _store_in_l2(adapter, keys)
        monitor = _monitor_for([adapter])
        prefetch = _prefetch_controller(l1_manager, [adapter], monitor.is_available)
        store = StoreController(
            l1_manager,
            [adapter],
            [_descriptor(0)],
            DefaultStorePolicy([l1_manager]),
            adapter_available=monitor.is_available,
        )
        prefetch.start()
        store.start()
        try:
            adapter.data_plane_up = False
            first = prefetch.submit_prefetch_request(_spec(keys))
            # The lookup (control plane) finds the keys; the load fails.
            assert _hit_counts(_wait_for_result(prefetch, first)) == (0, 0)
            assert _wait_for(lambda: not monitor.is_available(0))
            lookups, loads = adapter.lookup_calls, adapter.load_calls

            second = prefetch.submit_prefetch_request(_spec(keys))
            assert _hit_counts(_wait_for_result(prefetch, second)) == (0, 0)
            assert (adapter.lookup_calls, adapter.load_calls) == (lookups, loads)
            skipped = [_key(100 + i) for i in range(2)]
            _write_to_l1(l1_manager, skipped)
            assert not _wait_for(
                lambda: any(adapter.debug_has_key(k) for k in skipped), timeout=0.5
            )

            # The probe passes, but the data plane is still down: the reconnect
            # fails, and no work is routed in the meantime.
            monitor.check_once()
            assert _wait_for(lambda: adapter.reconnect_calls == 1)
            assert _wait_for(lambda: _status_state(monitor) == "unavailable")
            assert not monitor.is_available(0)

            adapter.data_plane_up = True
            monitor.check_once()
            assert _wait_for(lambda: monitor.is_available(0))

            third = prefetch.submit_prefetch_request(_spec(keys))
            assert _hit_counts(_wait_for_result(prefetch, third)) == (0, 3)
            stored = [_key(200 + i) for i in range(2)]
            _write_to_l1(l1_manager, stored)
            assert _wait_for(lambda: all(adapter.debug_has_key(k) for k in stored))
        finally:
            store.stop()
            prefetch.stop()
            adapter.close()

    def test_requests_move_to_another_adapter_after_the_first_failed_transfer(
        self, l1_manager
    ):
        # Planned first: the L2 tier is planned in ascending adapter index.
        broken = _SplitPlaneAdapter()
        healthy = _adapter()
        keys = [_key(i) for i in range(3)]
        _store_in_l2(broken, keys)
        _store_in_l2(healthy, keys)
        monitor = _monitor_for([broken, healthy])
        controller = _prefetch_controller(
            l1_manager, [broken, healthy], monitor.is_available
        )
        controller.start()
        try:
            broken.data_plane_up = False
            first = controller.submit_prefetch_request(_spec(keys))
            assert _hit_counts(_wait_for_result(controller, first)) == (0, 0)
            assert _wait_for(lambda: not monitor.is_available(0))
            loads = broken.load_calls

            second = controller.submit_prefetch_request(_spec(keys))

            assert _hit_counts(_wait_for_result(controller, second)) == (0, 3)
            assert broken.load_calls == loads
        finally:
            controller.stop()
            broken.close()
            healthy.close()

    def test_a_probe_blind_to_the_data_plane_lets_only_one_transfer_through(
        self, l1_manager
    ):
        adapter = _SplitPlaneAdapter()
        keys = [_key(i) for i in range(3)]
        _store_in_l2(adapter, keys)
        monitor = _monitor_for([adapter])
        controller = _prefetch_controller(l1_manager, [adapter], monitor.is_available)
        controller.start()
        try:
            adapter.data_plane_up = False
            first = controller.submit_prefetch_request(_spec(keys))
            _wait_for_result(controller, first)
            assert _wait_for(lambda: not monitor.is_available(0))
            loads = adapter.load_calls
            for probe_round in range(1, 4):
                # The probe passes every round, but a reconnect on a broken
                # data plane fails, so the adapter never gets another transfer.
                monitor.check_once()
                assert _wait_for(lambda n=probe_round: adapter.reconnect_calls == n)
                assert _wait_for(lambda: _status_state(monitor) == "unavailable")
                request_id = controller.submit_prefetch_request(_spec(keys))
                _wait_for_result(controller, request_id)
                assert not monitor.is_available(0)
            assert adapter.load_calls == loads
        finally:
            controller.stop()
            adapter.close()

    def test_without_reconnect_support_only_the_adapters_report_restores_it(
        self, l1_manager
    ):
        adapter = _SplitPlaneAdapter(reconnect_supported=False)
        keys = [_key(i) for i in range(3)]
        _store_in_l2(adapter, keys)
        monitor = _monitor_for([adapter])
        controller = _prefetch_controller(l1_manager, [adapter], monitor.is_available)
        controller.start()
        try:
            adapter.data_plane_up = False
            first = controller.submit_prefetch_request(_spec(keys))
            _wait_for_result(controller, first)
            assert _wait_for(lambda: not monitor.is_available(0))

            adapter.data_plane_up = True
            for _ in range(3):
                monitor.check_once()
            assert not monitor.is_available(0)
            assert adapter.reconnect_calls == 0

            adapter.report_data_plane(True)
            second = controller.submit_prefetch_request(_spec(keys))
            assert _hit_counts(_wait_for_result(controller, second)) == (0, 3)
        finally:
            controller.stop()
            adapter.close()


def _status_state(monitor: L2HealthMonitor) -> str:
    return monitor.report_status()["adapters"][0]["state"]
