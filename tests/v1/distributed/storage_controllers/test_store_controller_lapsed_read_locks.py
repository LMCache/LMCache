# SPDX-License-Identifier: Apache-2.0
"""
CPU-only regression tests for StoreController releasing lapsed L1 read locks.

Covers the concurrency race in LMCache#7261:
- A store slower than L1 ``read_ttl_seconds`` completing after a new reader
  re-acquires the lapsed read lock.
- ``StoreController.stop()`` cleaning up an in-flight store whose read lock
  has already lapsed while a new reader holds a fresh lock.
- A slow failing ``submit_store_task()`` raising after the read lock lapses.
- A boundary TOCTOU race where ``StoreController`` starts releasing just before
  the TTL expires, stalls waiting for ``L1Manager._lock``, and a new reader
  acquires the expired lock before ``finish_read`` runs.
"""

# Standard
from collections.abc import Iterator
from typing import Optional
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.store_controller import StoreController
from lmcache.v1.distributed.storage_controllers.store_policy import (
    BufferOnlyStorePolicy,
    DefaultStorePolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
import lmcache.v1.memory_management as memory_management
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform import create_event_notifier


def make_object_key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=0,
    )


def make_layout() -> MemoryLayoutDesc:
    return MemoryLayoutDesc(
        shapes=[torch.Size([16, 2, 64])],
        dtypes=[torch.bfloat16],
    )


def wait_for_condition(
    predicate,
    timeout: float = 5.0,
    poll_interval: float = 0.02,
) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_interval)
    return False


def write_key_to_l1(
    l1_manager: DramL1Manager,
    key: ObjectKey,
    layout: MemoryLayoutDesc,
) -> None:
    res = l1_manager.reserve_write([key], [False], layout)
    assert res[key][0] == L1Error.SUCCESS and res[key][1] is not None
    assert l1_manager.finish_write([key])[key] == L1Error.SUCCESS


class GatedStoreAdapter(L2AdapterInterface):
    """Minimal L2 adapter whose store completions are explicitly gated by tests."""

    def __init__(self, fail_submit_gate: threading.Event | None = None) -> None:
        super().__init__(max_capacity_bytes=0)
        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()
        self._lock = threading.Lock()
        self._next_task_id: L2TaskId = 1
        self._submitted: list[tuple[L2TaskId, list[ObjectKey], int]] = []
        self._completed: dict[L2TaskId, L2StoreResult] = {}
        self.submitted_event = threading.Event()
        self.submit_started_event = threading.Event()
        self._fail_submit_gate = fail_submit_gate

    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(segment=MemorySegment.DRAM, residency=MemoryResidency.LOCAL)

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        self.submit_started_event.set()
        if self._fail_submit_gate is not None:
            self._fail_submit_gate.wait(timeout=10.0)
            raise RuntimeError("injected delayed submit failure")
        with self._lock:
            task_id = self._next_task_id
            self._next_task_id += 1
            nbytes = sum(obj.get_size() for obj in objects)
            self._submitted.append((task_id, list(keys), nbytes))
        self.submitted_event.set()
        return task_id

    def complete_all(self, success: bool = True) -> None:
        with self._lock:
            for task_id, _keys, nbytes in self._submitted:
                self._completed[task_id] = L2StoreResult(
                    success, nbytes if success else 0
                )
            self._submitted.clear()
        self._store_efd.notify()

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        with self._lock:
            done = dict(self._completed)
            self._completed.clear()
            return done

    def submit_lookup_and_lock_task(self, keys: list[ObjectKey]) -> L2TaskId:
        raise NotImplementedError

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Optional[Bitmap]:
        raise NotImplementedError

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        pass

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        raise NotImplementedError

    def query_load_result(self, task_id: L2TaskId) -> Optional[Bitmap]:
        raise NotImplementedError

    def close(self) -> None:
        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()


def make_descriptor(index: int = 0) -> L2AdapterDescriptor:
    return L2AdapterDescriptor(
        index=index,
        config=MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0),
    )


@pytest.fixture
def cpu_l1_factory(monkeypatch: pytest.MonkeyPatch):
    """Build real DramL1Manager instances backed by plain CPU tensors."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)

    created: list[DramL1Manager] = []

    def _make(read_ttl_seconds: int = 1) -> DramL1Manager:
        mgr = DramL1Manager(
            L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=16 * 1024 * 1024,
                    use_lazy=False,
                    init_size_in_bytes=16 * 1024 * 1024,
                    align_bytes=0x1000,
                ),
                write_ttl_seconds=600,
                read_ttl_seconds=read_ttl_seconds,
            )
        )
        created.append(mgr)
        return mgr

    yield _make
    for mgr in created:
        mgr.close()


@pytest.fixture
def short_ttl_l1(cpu_l1_factory) -> Iterator[DramL1Manager]:
    yield cpu_l1_factory(read_ttl_seconds=1)


def test_late_store_completion_preserves_new_reader_lock(
    short_ttl_l1: DramL1Manager,
) -> None:
    """A store completing after its read lock TTL expires must not release
    a later reader's lock."""
    adapter = GatedStoreAdapter()
    ctrl = StoreController(
        l1_manager=short_ttl_l1,
        l2_adapters=[adapter],
        adapter_descriptors=[make_descriptor(0)],
        policy=DefaultStorePolicy([short_ttl_l1]),
    )
    ctrl.start()
    try:
        key = make_object_key(1)
        write_key_to_l1(short_ttl_l1, key, make_layout())
        assert adapter.submitted_event.wait(timeout=5.0)

        # Wait until the store's own 1 s read lock has lapsed.
        state = short_ttl_l1.get_object_state(key)
        assert state is not None
        assert wait_for_condition(lambda: not state.read_lock.is_locked(), timeout=3.0)

        # A new reader acquires a fresh read lock (counter reset to 1).
        err, obj = short_ttl_l1.reserve_read([key])[key]
        assert err == L1Error.SUCCESS and obj is not None
        assert state.read_lock.is_locked()

        # Now let the slow L2 store complete.
        adapter.complete_all(success=True)
        assert wait_for_condition(
            lambda: ctrl.report_status()["in_flight_task_count"] == 0,
            timeout=5.0,
        )

        # The new reader's lock must still be held and protect against deletion.
        assert state.read_lock.is_locked()
        assert not short_ttl_l1.is_key_evictable(key)
        assert short_ttl_l1.delete([key])[key] == L1Error.KEY_IS_LOCKED

        # Once the new reader finishes, deletion succeeds normally.
        assert short_ttl_l1.finish_read([key])[key] == L1Error.SUCCESS
        assert short_ttl_l1.delete([key])[key] == L1Error.SUCCESS
    finally:
        ctrl.stop()
        adapter.close()


def test_stop_with_lapsed_in_flight_store_preserves_new_reader_lock(
    short_ttl_l1: DramL1Manager,
) -> None:
    """StoreController.stop() must not release a later reader's lock when
    cleaning up an in-flight store whose read lock has already lapsed."""
    adapter = GatedStoreAdapter()
    ctrl = StoreController(
        l1_manager=short_ttl_l1,
        l2_adapters=[adapter],
        adapter_descriptors=[make_descriptor(0)],
        policy=DefaultStorePolicy([short_ttl_l1]),
    )
    ctrl.start()
    stopped = False
    try:
        key = make_object_key(2)
        write_key_to_l1(short_ttl_l1, key, make_layout())
        assert adapter.submitted_event.wait(timeout=5.0)

        state = short_ttl_l1.get_object_state(key)
        assert state is not None
        assert wait_for_condition(lambda: not state.read_lock.is_locked(), timeout=3.0)

        err, obj = short_ttl_l1.reserve_read([key])[key]
        assert err == L1Error.SUCCESS and obj is not None

        ctrl.stop()
        stopped = True

        assert state.read_lock.is_locked()
        assert short_ttl_l1.delete([key])[key] == L1Error.KEY_IS_LOCKED

        assert short_ttl_l1.finish_read([key])[key] == L1Error.SUCCESS
        assert short_ttl_l1.delete([key])[key] == L1Error.SUCCESS
    finally:
        if not stopped:
            ctrl.stop()
        adapter.close()


def test_submit_failure_after_ttl_preserves_new_reader_lock(
    short_ttl_l1: DramL1Manager,
) -> None:
    """If adapter.submit_store_task() blocks past the read lock TTL and then
    raises, the error cleanup must not strip a later reader's lock."""
    fail_gate = threading.Event()
    adapter = GatedStoreAdapter(fail_submit_gate=fail_gate)
    ctrl = StoreController(
        l1_manager=short_ttl_l1,
        l2_adapters=[adapter],
        adapter_descriptors=[make_descriptor(0)],
        policy=DefaultStorePolicy([short_ttl_l1]),
    )
    ctrl.start()
    try:
        key = make_object_key(3)
        write_key_to_l1(short_ttl_l1, key, make_layout())
        assert adapter.submit_started_event.wait(timeout=5.0)

        state = short_ttl_l1.get_object_state(key)
        assert state is not None
        assert wait_for_condition(lambda: not state.read_lock.is_locked(), timeout=3.0)

        err, obj = short_ttl_l1.reserve_read([key])[key]
        assert err == L1Error.SUCCESS and obj is not None

        fail_gate.set()
        # Give the store loop time to handle the exception path.
        time.sleep(0.2)

        assert state.read_lock.is_locked()
        assert short_ttl_l1.delete([key])[key] == L1Error.KEY_IS_LOCKED

        assert short_ttl_l1.finish_read([key])[key] == L1Error.SUCCESS
        assert short_ttl_l1.delete([key])[key] == L1Error.SUCCESS
    finally:
        fail_gate.set()
        ctrl.stop()
        adapter.close()


def test_boundary_toctou_lock_contention_preserves_new_reader_lock(
    short_ttl_l1: DramL1Manager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even if StoreController enters finish_read just before the TTL expires,
    stalling on L1Manager._lock while the TTL expires and a new reader acquires
    the lock must not strip the new reader's lock."""
    adapter = GatedStoreAdapter()
    ctrl = StoreController(
        l1_manager=short_ttl_l1,
        l2_adapters=[adapter],
        adapter_descriptors=[make_descriptor(0)],
        policy=DefaultStorePolicy([short_ttl_l1]),
    )

    entering_finish_read = threading.Event()
    real_finish_read = short_ttl_l1.finish_read

    def spy_finish_read(*args, **kwargs):
        entering_finish_read.set()
        return real_finish_read(*args, **kwargs)

    monkeypatch.setattr(short_ttl_l1, "finish_read", spy_finish_read)
    ctrl.start()
    try:
        key = make_object_key(4)
        write_key_to_l1(short_ttl_l1, key, make_layout())
        assert adapter.submitted_event.wait(timeout=5.0)

        state = short_ttl_l1.get_object_state(key)
        assert state is not None
        assert state.read_lock.is_locked()

        # Hold L1Manager._lock while triggering store completion BEFORE the
        # 1 s TTL expires, so StoreController passes any unlocked deadline
        # check and blocks waiting for L1Manager._lock inside finish_read().
        with short_ttl_l1._lock:
            adapter.complete_all(success=True)
            assert entering_finish_read.wait(timeout=0.5), (
                "StoreController should enter finish_read before TTL expiry"
            )
            # Wait until the store's read lock expires while holding _lock.
            assert wait_for_condition(
                lambda: not state.read_lock.is_locked(), timeout=3.0
            )
            # Simulate a new reader acquiring the expired lock ahead of the
            # blocked finish_read call (resets TTLLock counter to 1).
            state.read_lock.lock()
            assert state.read_lock.is_locked()

        assert wait_for_condition(
            lambda: ctrl.report_status()["in_flight_task_count"] == 0,
            timeout=5.0,
        )

        # The TTLLock generation check must have ignored the stale unlock.
        assert state.read_lock.is_locked()
        assert short_ttl_l1.delete([key])[key] == L1Error.KEY_IS_LOCKED

        assert real_finish_read([key])[key] == L1Error.SUCCESS
        assert short_ttl_l1.delete([key])[key] == L1Error.SUCCESS
    finally:
        ctrl.stop()
        adapter.close()


def test_store_within_ttl_releases_read_lock(cpu_l1_factory) -> None:
    """A normal store completing before its read lock TTL releases its lock."""
    l1 = cpu_l1_factory(read_ttl_seconds=30)
    adapter = GatedStoreAdapter()
    ctrl = StoreController(
        l1_manager=l1,
        l2_adapters=[adapter],
        adapter_descriptors=[make_descriptor(0)],
        policy=DefaultStorePolicy([l1]),
    )
    ctrl.start()
    try:
        key = make_object_key(5)
        write_key_to_l1(l1, key, make_layout())
        assert adapter.submitted_event.wait(timeout=5.0)

        state = l1.get_object_state(key)
        assert state is not None
        assert state.read_lock.is_locked()

        adapter.complete_all(success=True)
        assert wait_for_condition(
            lambda: ctrl.report_status()["in_flight_task_count"] == 0,
            timeout=5.0,
        )

        assert not state.read_lock.is_locked()
        assert l1.is_key_evictable(key)
        assert l1.delete([key])[key] == L1Error.SUCCESS
    finally:
        ctrl.stop()
        adapter.close()


def test_stop_within_ttl_releases_read_lock(cpu_l1_factory) -> None:
    """stop() still releases unexpired in-flight read locks on shutdown."""
    l1 = cpu_l1_factory(read_ttl_seconds=30)
    adapter = GatedStoreAdapter()
    ctrl = StoreController(
        l1_manager=l1,
        l2_adapters=[adapter],
        adapter_descriptors=[make_descriptor(0)],
        policy=DefaultStorePolicy([l1]),
    )
    ctrl.start()
    stopped = False
    try:
        key = make_object_key(6)
        write_key_to_l1(l1, key, make_layout())
        assert adapter.submitted_event.wait(timeout=5.0)

        state = l1.get_object_state(key)
        assert state is not None
        assert state.read_lock.is_locked()

        ctrl.stop()
        stopped = True

        assert not state.read_lock.is_locked()
        assert l1.delete([key])[key] == L1Error.SUCCESS
    finally:
        if not stopped:
            ctrl.stop()
        adapter.close()


def test_concurrent_reader_within_ttl_keeps_lock_when_store_completes(
    cpu_l1_factory,
) -> None:
    """When a concurrent reader locks the object before TTL expiry, a timely
    store completion decrements only its own lock and leaves the reader locked."""
    l1 = cpu_l1_factory(read_ttl_seconds=30)
    adapter = GatedStoreAdapter()
    ctrl = StoreController(
        l1_manager=l1,
        l2_adapters=[adapter],
        adapter_descriptors=[make_descriptor(0)],
        policy=DefaultStorePolicy([l1]),
    )
    ctrl.start()
    try:
        key = make_object_key(7)
        write_key_to_l1(l1, key, make_layout())
        assert adapter.submitted_event.wait(timeout=5.0)

        err, obj = l1.reserve_read([key])[key]
        assert err == L1Error.SUCCESS and obj is not None

        adapter.complete_all(success=True)
        assert wait_for_condition(
            lambda: ctrl.report_status()["in_flight_task_count"] == 0,
            timeout=5.0,
        )

        state = l1.get_object_state(key)
        assert state is not None
        assert state.read_lock.is_locked()
        assert l1.delete([key])[key] == L1Error.KEY_IS_LOCKED

        assert l1.finish_read([key])[key] == L1Error.SUCCESS
        assert not state.read_lock.is_locked()
        assert l1.delete([key])[key] == L1Error.SUCCESS
    finally:
        ctrl.stop()
        adapter.close()


def test_buffer_only_late_store_defers_delete_until_new_reader_finishes(
    short_ttl_l1: DramL1Manager,
) -> None:
    """Under BufferOnlyStorePolicy, a late store completion must preserve a new
    reader's lock and defer L1 deletion until that reader finishes."""
    adapter = GatedStoreAdapter()
    ctrl = StoreController(
        l1_manager=short_ttl_l1,
        l2_adapters=[adapter],
        adapter_descriptors=[make_descriptor(0)],
        policy=BufferOnlyStorePolicy([short_ttl_l1]),
    )
    ctrl.start()
    try:
        key = make_object_key(8)
        write_key_to_l1(short_ttl_l1, key, make_layout())
        assert adapter.submitted_event.wait(timeout=5.0)

        state = short_ttl_l1.get_object_state(key)
        assert state is not None
        assert wait_for_condition(lambda: not state.read_lock.is_locked(), timeout=3.0)

        err, obj = short_ttl_l1.reserve_read([key])[key]
        assert err == L1Error.SUCCESS and obj is not None

        adapter.complete_all(success=True)
        assert wait_for_condition(
            lambda: ctrl.report_status()["in_flight_task_count"] == 0,
            timeout=5.0,
        )

        # Object must still exist and remain locked while the new reader holds it.
        assert short_ttl_l1.get_object_state(key) is not None
        assert state.read_lock.is_locked()
        assert ctrl.report_status()["deferred_l1_deletion_count"] == 1

        # Once the new reader finishes, deferred deletion cleans up the object.
        assert short_ttl_l1.finish_read([key])[key] == L1Error.SUCCESS
        assert wait_for_condition(
            lambda: short_ttl_l1.get_object_state(key) is None,
            timeout=5.0,
        )
    finally:
        ctrl.stop()
        adapter.close()


def test_finish_read_lock_generations_unit(cpu_l1_factory) -> None:
    """BaseL1Manager.finish_read passes lock_generations to TTLLock.unlock()."""
    l1 = cpu_l1_factory(read_ttl_seconds=30)
    key = make_object_key(9)
    write_key_to_l1(l1, key, make_layout())

    lock_generations: dict[ObjectKey, int] = {}
    err, obj = l1.reserve_read([key], lock_generations=lock_generations)[key]
    assert err == L1Error.SUCCESS and obj is not None
    assert key in lock_generations
    live_gen = lock_generations[key]

    state = l1.get_object_state(key)
    assert state is not None

    # Stale generation: TTLLock ignores unlock and finish_read reports
    # KEY_IN_WRONG_STATE without releasing the live lock.
    res = l1.finish_read([key], lock_generations={key: live_gen + 999})
    assert res == {key: L1Error.KEY_IN_WRONG_STATE}
    assert state.read_lock.is_locked()

    # Matching generation: unlock succeeds normally.
    res = l1.finish_read([key], lock_generations=lock_generations)
    assert res == {key: L1Error.SUCCESS}
    assert not state.read_lock.is_locked()


def test_mixed_relocked_and_deleted_keys_preserve_surviving_reader_locks(
    short_ttl_l1: DramL1Manager,
) -> None:
    """When a multi-key store expires and some keys are re-acquired while another
    is deleted, stale completion must preserve the surviving readers' locks."""
    adapter = GatedStoreAdapter()
    ctrl = StoreController(
        l1_manager=short_ttl_l1,
        l2_adapters=[adapter],
        adapter_descriptors=[make_descriptor(0)],
        policy=DefaultStorePolicy([short_ttl_l1]),
    )
    ctrl.start()
    try:
        keys = [make_object_key(10), make_object_key(11), make_object_key(12)]
        layout = make_layout()
        write_res = short_ttl_l1.reserve_write(keys, [False] * len(keys), layout)
        assert all(
            write_res[k][0] == L1Error.SUCCESS and write_res[k][1] is not None
            for k in keys
        )
        assert all(
            err == L1Error.SUCCESS for err in short_ttl_l1.finish_write(keys).values()
        )
        assert adapter.submitted_event.wait(timeout=5.0)

        def _all_submitted() -> bool:
            with adapter._lock:
                return sum(len(item[1]) for item in adapter._submitted) == len(keys)

        assert wait_for_condition(_all_submitted, timeout=5.0)

        states = {k: short_ttl_l1.get_object_state(k) for k in keys}
        assert all(s is not None for s in states.values())
        assert wait_for_condition(
            lambda: all(
                not s.read_lock.is_locked() for s in states.values() if s is not None
            ),
            timeout=3.0,
        )

        # Acquire fresh readers on the first two keys and delete the third key.
        surviving = keys[:2]
        deleted_key = keys[2]
        read_res = short_ttl_l1.reserve_read(surviving)
        assert all(
            read_res[k][0] == L1Error.SUCCESS and read_res[k][1] is not None
            for k in surviving
        )
        for k in surviving:
            st = states[k]
            assert st is not None and st.read_lock.is_locked()
        assert short_ttl_l1.delete([deleted_key])[deleted_key] == L1Error.SUCCESS
        assert short_ttl_l1.get_object_state(deleted_key) is None

        # Complete the stale store and confirm surviving locks stay intact.
        adapter.complete_all(success=True)
        assert wait_for_condition(
            lambda: ctrl.report_status()["in_flight_task_count"] == 0,
            timeout=5.0,
        )

        assert short_ttl_l1.get_object_state(deleted_key) is None
        for k in surviving:
            st = short_ttl_l1.get_object_state(k)
            assert st is not None
            assert st.read_lock.is_locked()
            assert not short_ttl_l1.is_key_evictable(k)
            assert short_ttl_l1.delete([k])[k] == L1Error.KEY_IS_LOCKED

        # Once the surviving readers finish, deletion succeeds normally.
        assert short_ttl_l1.finish_read(surviving) == {
            k: L1Error.SUCCESS for k in surviving
        }
        assert short_ttl_l1.delete(surviving) == {k: L1Error.SUCCESS for k in surviving}
    finally:
        ctrl.stop()
        adapter.close()
