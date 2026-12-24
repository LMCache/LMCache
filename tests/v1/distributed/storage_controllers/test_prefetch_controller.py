# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for the PrefetchController.

Tests verify the end-to-end prefetch flow through the public interface:
submit a grouped request, lock and look up L1 and L2, plan, reserve L1
buffers, load from L2, admit the loads, and publish one bitmap per key group.

Uses a real DramL1Manager and MockL2Adapter (with debug methods) to exercise
the full integration without mocking internals.
"""

# Standard
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from threading import Event
from unittest.mock import MagicMock, patch
import asyncio
import os
import select
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    FetchingPolicy,
    GroupedObjectKeys,
    L1ManagerId,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchLockMode,
    PrefetchPriority,
    PrefetchResult,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    L1ManagerConfig,
    L1MemoryManagerConfig,
    ShadowL1ManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l1_manager import DramL1Manager, ShadowL1Manager
from lmcache.v1.distributed.l2_adapters import create_l2_adapter
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p_mod
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import L2AdapterConfigBase
from lmcache.v1.distributed.l2_adapters.fault_inject_l2_adapter import (
    FaultInjectL2Adapter,
)
from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
    FSNativeL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import (
    P2PL2Adapter,
    P2PL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.raw_block import RawBlockCore, encode_object_key
from lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter import (
    RawBlockL2Adapter,
    RawBlockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PrefetchController,
    _get_max_load_bytes,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    BufferOnlyPrefetchPolicy,
    DefaultPrefetchPolicy,
    PrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    Bitmap2D,
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from tests.v1.distributed.borrowing_mock import (
    BorrowingMockL2Adapter,
    BorrowingMockL2AdapterConfig,
)
from tests.v1.distributed.utils import should_use_lazy_alloc

if not torch_dev.is_available():
    pytest.skip(
        f"Requires available {torch_device_type} runtime",
        allow_module_level=True,
    )

FULL = FULL_ATTENTION_WINDOW_CHUNKS


# =============================================================================
# Helpers
# =============================================================================


def make_object_key(chunk_id: int, gid: int = 0, kv_rank: int = 0) -> ObjectKey:
    """Create a test ObjectKey for one chunk of one object group and rank."""
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=kv_rank,
        object_group_id=gid,
    )


def make_layout() -> MemoryLayoutDesc:
    """Create a small MemoryLayoutDesc for testing."""
    return MemoryLayoutDesc(
        shapes=[torch.Size([100, 2, 512])],
        dtypes=[torch.bfloat16],
    )


def make_group(
    keys: list[ObjectKey],
    gid: int = 0,
    window: int = FULL,
    num_kv_readers: int = 1,
) -> GroupedObjectKeys:
    """Wrap chunk-ordered keys as one key group."""
    return GroupedObjectKeys(
        keys=keys,
        object_group_id=gid,
        layout_desc=make_layout(),
        sliding_window_size=window,
        num_kv_readers=num_kv_readers,
    )


def make_spec(
    rows: list[GroupedObjectKeys],
    fetching_policy: FetchingPolicy = "prefix",
    lock_mode: PrefetchLockMode = PrefetchLockMode.LOCK,
    allowed_l1_memory_tags: frozenset[MemoryTags] | None = None,
    allowed_l2_memory_tags: frozenset[MemoryTags] | None = None,
    priority: PrefetchPriority = PrefetchPriority.NORMAL,
    held_bytes: int = 0,
    **callbacks,
) -> PrefetchTaskSpec:
    """Build a request over the given rows; ``callbacks`` are the spec's
    completion callbacks."""
    return PrefetchTaskSpec(
        key_groups=rows,
        fetching_policy=fetching_policy,
        lock_mode=lock_mode,
        allowed_l1_memory_tags=allowed_l1_memory_tags,
        allowed_l2_memory_tags=allowed_l2_memory_tags,
        priority=priority,
        held_bytes=held_bytes,
        **callbacks,
    )


def single_row_spec(
    keys: list[ObjectKey], num_kv_readers: int = 1, **kwargs
) -> PrefetchTaskSpec:
    """Build a single full-attention row request over ``keys``."""
    return make_spec([make_group(keys, num_kv_readers=num_kv_readers)], **kwargs)


def make_l1_config(
    size_in_bytes: int = 128 * 1024 * 1024, use_lazy: bool | None = None
) -> L1ManagerConfig:
    """Create an L1 manager config of the given capacity.

    A non-lazy pool enforces ``size_in_bytes`` exactly; the default follows
    the platform's preferred allocation mode.
    """
    return L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=size_in_bytes,
            use_lazy=should_use_lazy_alloc() if use_lazy is None else use_lazy,
            init_size_in_bytes=min(size_in_bytes, 64 * 1024 * 1024),
            align_bytes=0x1000,
        ),
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )


def make_adapter(bandwidth_gb: float = 10.0) -> MockL2Adapter:
    """Create a MockL2Adapter; a low bandwidth keeps loads in flight longer."""
    config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=bandwidth_gb)
    return MockL2Adapter(config)


def make_descriptor(index: int) -> L2AdapterDescriptor:
    """Create an L2AdapterDescriptor for testing."""
    config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    return L2AdapterDescriptor(index=index, config=config)


def make_controller(
    l1_manager: DramL1Manager,
    adapters: list,
    policy: PrefetchPolicy | None = None,
    inflight_watermark: float = 0.5,
) -> PrefetchController:
    """Build a controller over one L1 manager and the given adapters."""
    return PrefetchController(
        l1_managers=[l1_manager],
        l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=make_l1_config())],
        l2_adapters=adapters,
        adapter_descriptors=[make_descriptor(i) for i in range(len(adapters))],
        policy=policy or BufferOnlyPrefetchPolicy(),
        inflight_watermark=inflight_watermark,
    )


def wait_for_condition(
    predicate,
    timeout: float = 5.0,
    poll_interval: float = 0.05,
) -> bool:
    """Poll until a predicate returns True or timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_interval)
    return False


def wait_for_result(
    ctrl: PrefetchController,
    req_id: int,
    timeout: float = 5.0,
    poll_interval: float = 0.05,
) -> PrefetchResult | None:
    """Poll query_prefetch_result until it returns the result."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = ctrl.query_prefetch_result(req_id)
        if result is not None:
            return result
        time.sleep(poll_interval)
    return None


def row_bits(result: PrefetchResult | None, row: int = 0) -> list[int]:
    """Return the set chunk indices of one row of a result, failing on None."""
    assert result is not None, "prefetch did not complete"
    return result.hit_cells[row].get_indices_list()


def hit_counts(result: PrefetchResult | None) -> tuple[int, int]:
    """Return the (L1, L2) hit cell counts of a result, failing on None.

    Also checks the documented invariant: the two tier grids are disjoint
    and together make up ``hit_cells``.
    """
    assert result is not None, "prefetch did not complete"
    l1, l2 = Bitmap2D(result.l1_hit_cells), Bitmap2D(result.l2_hit_cells)
    assert (l1 & l2).popcount() == 0
    assert [r.get_indices_list() for r in l1 + l2] == [
        r.get_indices_list() for r in result.hit_cells
    ]
    return l1.popcount(), l2.popcount()


def store_keys_in_l2(
    adapter: MockL2Adapter,
    keys: list[ObjectKey],
    layout: MemoryLayoutDesc,
) -> None:
    """Store test data directly in L2 adapter and wait for completion."""
    if not keys:
        return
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
        obj = TensorMemoryObj(raw_data=tensor, metadata=metadata, parent_allocator=None)
        objs.append(obj)
    adapter.submit_store_task(keys, objs)  # type: ignore
    ok = wait_for_condition(
        lambda: all(adapter.debug_has_key(k) for k in keys),
        timeout=5.0,
    )
    assert ok, "Failed to store test data in L2 adapter"


def write_keys_to_l1(
    l1_manager: DramL1Manager, keys: list[ObjectKey], layout: MemoryLayoutDesc
) -> None:
    """Make ``keys`` resident and unlocked in L1 as permanent objects."""
    written = l1_manager.reserve_write(
        keys, is_temporary=[False] * len(keys), layout_desc=layout
    )
    for key in keys:
        assert written[key][0] == L1Error.SUCCESS
    l1_manager.finish_write(keys)


def assert_read_locked(l1_manager: DramL1Manager, keys: list[ObjectKey]) -> None:
    """Assert every key is resident and holds a read lock."""
    read_results = l1_manager.unsafe_read(keys)
    for key in keys:
        assert read_results[key][0] == L1Error.SUCCESS, f"{key} not read-locked"


def assert_absent(l1_manager: DramL1Manager, keys: list[ObjectKey]) -> None:
    """Assert no key is resident in L1."""
    read_results = l1_manager.reserve_read(keys)
    for key in keys:
        assert read_results[key][0] == L1Error.KEY_NOT_EXIST, f"{key} is resident"


def assert_l2_unlocked(adapter: MockL2Adapter) -> None:
    """Assert the adapter holds no read lock, waiting for async unlocks."""
    ok = wait_for_condition(lambda: adapter.debug_get_locked_key_count() == 0)
    assert ok, "L2 locks should be released"


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def l1_manager():
    """Create an DramL1Manager with a reasonable memory config."""
    mgr = DramL1Manager(make_l1_config())
    yield mgr
    mgr.close()


# =============================================================================
# Lifecycle
# =============================================================================


class TestLifecycle:
    def test_start_stop(self, l1_manager):
        """Controller should start and stop cleanly."""
        adapter = make_adapter()
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        ctrl.stop()
        adapter.close()

    def test_start_stop_no_adapters(self, l1_manager):
        """Controller should start and stop cleanly with no adapters."""
        ctrl = make_controller(l1_manager, [])
        ctrl.start()
        ctrl.stop()

    @pytest.mark.parametrize("failure", ["second_manager", "thread_start"])
    def test_listener_registration_rolls_back(self, l1_manager, failure):
        second = MagicMock(spec=L1ManagerInterface)
        ctrl = PrefetchController(
            l1_managers=[l1_manager, second],
            l1_manager_descriptors=[
                L1ManagerDescriptor(index=i, config=make_l1_config()) for i in range(2)
            ],
            l2_adapters=[],
            adapter_descriptors=[],
            policy=BufferOnlyPrefetchPolicy(),
        )
        target, method = (
            (second, "register_listener")
            if failure == "second_manager"
            else (ctrl._thread, "start")
        )

        def fail(*args):
            assert len(l1_manager._registered_listeners) == 1
            raise RuntimeError("startup failed")

        with patch.object(target, method, side_effect=fail):
            with pytest.raises(RuntimeError, match="startup failed"):
                ctrl.start()
        assert not l1_manager._registered_listeners
        if failure == "thread_start":
            second.unregister_listener.assert_called_once_with(
                second.register_listener.call_args.args[0]
            )

        ctrl.start()
        try:
            assert l1_manager._registered_listeners == [
                second.register_listener.call_args.args[0]
            ]
        finally:
            ctrl.stop()
        assert not l1_manager._registered_listeners

    def test_report_status_keys(self, l1_manager):
        """Status reports health, queue depths, and adapter counts."""
        adapter = make_adapter()
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        status = ctrl.report_status()

        assert status["is_healthy"] is True
        assert status["num_l2_adapters"] == 1
        assert status["num_active_adapters"] == 1
        assert status["num_draining_adapters"] == 0
        assert status["in_flight_request_count"] == 0
        assert status["pending_queue_size"] == 0
        ctrl.stop()
        adapter.close()


# =============================================================================
# Single adapter
# =============================================================================


class TestSingleAdapterPrefetch:
    def test_full_prefix_hit(self, l1_manager):
        """All keys in L2 -> all loaded and read-locked."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1, 2, 3, 4]
        assert hit_counts(result) == (0, 5)
        assert_read_locked(l1_manager, keys)
        l1_manager.finish_read(keys)
        ctrl.stop()
        adapter.close()

    def test_prefix_with_gap(self, l1_manager):
        """L2 has {0,1,3,4} -> only the prefix {0,1} is loaded."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        store_keys_in_l2(adapter, [keys[i] for i in (0, 1, 3, 4)], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1]
        assert_read_locked(l1_manager, keys[:2])
        assert_absent(l1_manager, keys[2:])
        l1_manager.finish_read(keys[:2])
        ctrl.stop()
        adapter.close()

    def test_full_fetching_keeps_gaps(self, l1_manager):
        """Under "full" every found key is loaded, gaps included."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        stored = [keys[i] for i in (0, 1, 3, 4)]
        store_keys_in_l2(adapter, stored, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, fetching_policy="full")
        )
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1, 3, 4]
        assert_read_locked(l1_manager, stored)
        assert_absent(l1_manager, [keys[2]])
        l1_manager.finish_read(stored)
        ctrl.stop()
        adapter.close()

    @pytest.mark.parametrize(
        ("fetching_policy", "expected_rows"),
        [
            ("full", [[0, 1, 2, 3, 4, 5, 6], [2, 5]]),
            ("whole_chunk", [[2, 5], [2, 5]]),
        ],
    )
    def test_chunks_another_row_misses(
        self, l1_manager, fetching_policy: FetchingPolicy, expected_rows
    ):
        """Row 0 holds every chunk, row 1 only chunks 2 and 5, across L1 and
        L2. Under "full" rows are independent, so every found cell is a hit;
        under "whole_chunk" only the chunks both rows hold are, and the rest
        of row 0 is left unlocked. Both report every found cell."""
        adapter = make_adapter()
        layout = make_layout()
        row0 = [make_object_key(i, gid=0) for i in range(7)]
        row1 = [make_object_key(i, gid=1) for i in range(7)]
        write_keys_to_l1(l1_manager, row0[:4] + [row1[2]], layout)
        store_keys_in_l2(adapter, row0[4:] + [row1[5]], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            make_spec(
                [make_group(row0, gid=0), make_group(row1, gid=1)],
                fetching_policy=fetching_policy,
            )
        )
        result = wait_for_result(ctrl, req_id)
        ctrl.stop()
        adapter.close()

        assert [row_bits(result, 0), row_bits(result, 1)] == expected_rows
        assert result is not None and result.found_cells is not None
        assert [row.get_indices_list() for row in result.found_cells] == [
            [0, 1, 2, 3, 4, 5, 6],
            [2, 5],
        ]
        held = [row0[c] for c in expected_rows[0]] + [row1[2], row1[5]]
        assert_read_locked(l1_manager, held)
        # A dropped cell holds no lock: one that was resident stays evictable,
        # one that came from L2 does not stay in L1.
        for key in row0[:4]:
            if key not in held:
                assert l1_manager.is_key_evictable(key)
        assert_absent(l1_manager, [key for key in row0[4:] if key not in held])
        l1_manager.finish_read(held)

    def test_key0_missing(self, l1_manager):
        """L2 has {1,2,3} but not 0 -> nothing is loaded."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(4)]
        store_keys_in_l2(adapter, keys[1:], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == []
        assert_absent(l1_manager, keys)
        assert_l2_unlocked(adapter)
        ctrl.stop()
        adapter.close()

    def test_load_failure_truncates_prefix(self, l1_manager):
        """A mid-prefix load failure trims the hit and frees the failed
        buffer; the keys past the failure are not retained."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        inner = make_adapter()
        store_keys_in_l2(inner, keys, layout)
        fault = FaultInjectL2Adapter(inner, rate=0.0, seed=0, gap_indices=(2,))
        ctrl = make_controller(l1_manager, [fault])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1]
        assert hit_counts(result) == (0, 2)
        assert_read_locked(l1_manager, keys[:2])
        assert_absent(l1_manager, [keys[2]])
        assert l1_manager.get_staging_memory_usage() == 0
        l1_manager.finish_read(keys[:2])
        ctrl.stop()
        fault.close()

    def test_load_failure_under_full_keeps_the_rest(self, l1_manager):
        """Under "full" a failed load drops only the failed key."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        inner = make_adapter()
        store_keys_in_l2(inner, keys, layout)
        fault = FaultInjectL2Adapter(inner, rate=0.0, seed=0, gap_indices=(2,))
        ctrl = make_controller(l1_manager, [fault])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, fetching_policy="full")
        )
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1, 3, 4]
        held = [keys[i] for i in (0, 1, 3, 4)]
        assert_read_locked(l1_manager, held)
        assert l1_manager.get_staging_memory_usage() == 0
        l1_manager.finish_read(held)
        ctrl.stop()
        fault.close()


# =============================================================================
# Multiple adapters
# =============================================================================


class TestRawBlockWorkerFailure:
    @pytest.mark.parametrize("failure_phase", ["lookup", "load"])
    def test_worker_failure_preserves_other_hits_and_releases_resources(
        self, l1_manager: DramL1Manager, failure_phase: str
    ) -> None:
        """A failed raw-block worker must not abort hits from healthy tiers."""
        layout = make_layout()
        keys = [make_object_key(index) for index in range(3)]
        stored_key = encode_object_key(keys[2]).encoded
        locked_keys: set[str] = set()
        worker_failed = Event()
        if failure_phase == "lookup":
            worker_failed.set()

        def reject_failed_worker() -> None:
            if worker_failed.is_set():
                raise RuntimeError("io_uring worker submission failed: test error")

        def lookup_keys(
            encoded_keys: Sequence[str], *, lock: bool = False
        ) -> list[bool]:
            results = [encoded_key == stored_key for encoded_key in encoded_keys]
            if lock:
                locked_keys.update(
                    encoded_key
                    for encoded_key, found in zip(encoded_keys, results, strict=True)
                    if found
                )
            worker_failed.set()
            return results

        raw_config = RawBlockL2AdapterConfig(
            device_path="/unused/raw-block",
            slot_bytes=1024 * 1024,
            use_odirect=False,
            io_engine="io_uring",
            num_store_workers=1,
            num_lookup_workers=1,
            num_load_workers=1,
        )
        with patch(
            "lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter.RawBlockCore",
            autospec=RawBlockCore,
        ) as core_cls:
            core = core_cls.return_value
            core.report_status.return_value = {"usable_capacity_bytes": 1024 * 1024}
            core.snapshot_indexed_keys.return_value = []
            core.raise_if_failed.side_effect = reject_failed_worker
            core.exists_many.side_effect = lookup_keys
            core.unlock_many.side_effect = locked_keys.difference_update
            raw_adapter = RawBlockL2Adapter(raw_config)
            healthy_adapter = make_adapter()
            ctrl = PrefetchController(
                l1_managers=[l1_manager],
                l1_manager_descriptors=[
                    L1ManagerDescriptor(index=0, config=make_l1_config())
                ],
                l2_adapters=[raw_adapter, healthy_adapter],
                adapter_descriptors=[
                    L2AdapterDescriptor(index=0, config=raw_config),
                    make_descriptor(1),
                ],
                policy=BufferOnlyPrefetchPolicy(),
            )
            try:
                write_keys_to_l1(l1_manager, keys[:1], layout)
                store_keys_in_l2(healthy_adapter, keys[1:2], layout)
                ctrl.start()
                req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
                result = wait_for_result(ctrl, req_id)

                assert row_bits(result) == [0, 1]
                assert hit_counts(result) == (1, 1)
                assert_read_locked(l1_manager, keys[:2])
                assert_absent(l1_manager, keys[2:])
                assert l1_manager.get_staging_memory_usage() == 0
                assert not locked_keys
                assert_l2_unlocked(healthy_adapter)
                assert ctrl.query_prefetch_result(req_id) is None
                assert wait_for_condition(
                    lambda: ctrl.report_status()["in_flight_request_count"] == 0
                )
                core.put_many.assert_not_called()
                core.load_many_into.assert_not_called()
                if failure_phase == "lookup":
                    core.exists_many.assert_not_called()
                else:
                    core.exists_many.assert_called_once()
                    core.unlock_many.assert_called_once()
                l1_manager.finish_read(keys[:2])
            finally:
                ctrl.stop()
                raw_adapter.close()
                healthy_adapter.close()


class TestMultiAdapterPrefetch:
    def test_disjoint_adapters(self, l1_manager):
        """Adapter 0 has {0,1}, adapter 1 has {2,3} -> full prefix of 4."""
        adapters = [make_adapter(), make_adapter()]
        layout = make_layout()
        keys = [make_object_key(i) for i in range(4)]
        store_keys_in_l2(adapters[0], keys[:2], layout)
        store_keys_in_l2(adapters[1], keys[2:], layout)
        ctrl = make_controller(l1_manager, adapters)
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1, 2, 3]
        assert_read_locked(l1_manager, keys)
        for adapter in adapters:
            assert_l2_unlocked(adapter)
        l1_manager.finish_read(keys)
        ctrl.stop()
        for a in adapters:
            a.close()

    def test_overlap_both_release_locks(self, l1_manager):
        """Both adapters hold key 1; the full prefix is loaded once and
        every adapter's locks come back."""
        adapters = [make_adapter(), make_adapter()]
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapters[0], keys[:2], layout)
        store_keys_in_l2(adapters[1], keys[1:], layout)
        ctrl = make_controller(l1_manager, adapters)
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1, 2]
        assert_read_locked(l1_manager, keys)
        for adapter in adapters:
            assert_l2_unlocked(adapter)
        assert l1_manager.get_staging_memory_usage() == 0
        l1_manager.finish_read(keys)
        ctrl.stop()
        for a in adapters:
            a.close()


class TestAbortDuringLoads:
    def test_buffers_stay_reserved_until_the_other_load_ends(self, l1_manager):
        """One adapter's load fails with an error while another's still runs:
        the running load can still write its buffers, so nothing is freed,
        and no result is published, until it reports."""
        failing, running = make_adapter(), make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(4)]
        store_keys_in_l2(failing, keys[:2], layout)
        store_keys_in_l2(running, keys[2:], layout)
        release, polled_after_failure, failed = Event(), Event(), Event()
        real_query = running.query_load_result

        def fail(task_id: L2TaskId) -> Bitmap | None:
            failed.set()
            raise RuntimeError("load failure injected by the test")

        def query_when_released(task_id: L2TaskId) -> Bitmap | None:
            if release.is_set():
                return real_query(task_id)
            if failed.is_set():
                polled_after_failure.set()
            return None

        def wake_and_check() -> bool:
            os.eventfd_write(running.get_load_event_fd(), 1)
            return polled_after_failure.is_set()

        ctrl = make_controller(l1_manager, [failing, running])
        ctrl.start()
        try:
            with (
                patch.object(failing, "query_load_result", side_effect=fail),
                patch.object(
                    running, "query_load_result", side_effect=query_when_released
                ),
            ):
                req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
                assert wait_for_condition(wake_and_check)
                assert l1_manager.get_staging_memory_usage() > 0
                assert ctrl.query_prefetch_result(req_id) is None

                release.set()
                wake_and_check()
                result = wait_for_result(ctrl, req_id)
            assert row_bits(result) == []
            assert l1_manager.get_staging_memory_usage() == 0
            assert_absent(l1_manager, keys)
            for adapter in (failing, running):
                assert_l2_unlocked(adapter)
        finally:
            ctrl.stop()
            for adapter in (failing, running):
                adapter.close()

    def test_loads_that_ended_together_do_not_hold_the_abort(self, l1_manager):
        """Each load signals once. When both ended before the loop polled, the
        error of the first must not leave the second waiting for a signal."""
        failing, finished = make_adapter(), make_adapter()
        keys = [make_object_key(i) for i in range(4)]
        store_keys_in_l2(failing, keys[:2], make_layout())
        store_keys_in_l2(finished, keys[2:], make_layout())
        real_submit = finished.submit_load_task

        def submit_and_let_both_end(*args, **kwargs) -> L2TaskId:
            # Runs on the loop thread, so it cannot poll in the meantime.
            task_id = real_submit(*args, **kwargs)
            for adapter in (failing, finished):
                assert select.select([adapter.get_load_event_fd()], [], [], 5.0)[0]
            return task_id

        ctrl = make_controller(l1_manager, [failing, finished])
        ctrl.start()
        try:
            with (
                patch.object(
                    failing, "query_load_result", side_effect=RuntimeError("injected")
                ),
                patch.object(
                    finished, "submit_load_task", side_effect=submit_and_let_both_end
                ),
            ):
                req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
                result = wait_for_result(ctrl, req_id)
            assert row_bits(result) == []
            assert l1_manager.get_staging_memory_usage() == 0
            for adapter in (failing, finished):
                assert_l2_unlocked(adapter)
        finally:
            ctrl.stop()
            for adapter in (failing, finished):
                adapter.close()

    def test_error_after_a_load_was_read_does_not_wait_for_it(self, l1_manager):
        """A load reports only once, so an error while admitting its result
        must abort the request at once instead of polling the load again."""
        adapter = make_adapter()
        keys = [make_object_key(i) for i in range(2)]
        store_keys_in_l2(adapter, keys, make_layout())
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        try:
            with patch.object(
                l1_manager,
                "finish_write_and_reserve_read",
                side_effect=RuntimeError("admission failure injected by the test"),
            ):
                req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
                result = wait_for_result(ctrl, req_id)
            assert row_bits(result) == []
            assert l1_manager.get_staging_memory_usage() == 0
            assert_l2_unlocked(adapter)
        finally:
            ctrl.stop()
            adapter.close()


# =============================================================================
# No hits and L1-only paths
# =============================================================================


class TestNoHitsAndFastPath:
    def test_no_keys_in_l2(self, l1_manager):
        """Keys in no L2 -> empty result and no locks left anywhere."""
        adapter = make_adapter()
        keys = [make_object_key(i) for i in range(3)]
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == []
        assert_l2_unlocked(adapter)
        ctrl.stop()
        adapter.close()

    def test_no_adapters_serves_l1_synchronously(self, l1_manager):
        """Without adapters the request is answered on the calling thread,
        before the loop thread is even started."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(4)]
        write_keys_to_l1(l1_manager, keys[:2], layout)
        ctrl = make_controller(l1_manager, [])

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = ctrl.query_prefetch_result(req_id)

        assert row_bits(result) == [0, 1]
        assert hit_counts(result) == (2, 0)
        assert_read_locked(l1_manager, keys[:2])
        l1_manager.finish_read(keys[:2])

    def test_no_allowed_l2_ignores_l2_and_answers_synchronously(self, l1_manager):
        """An empty allowed L2 set serves the L1 prefix without touching L2."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(4)]
        store_keys_in_l2(adapter, keys, layout)
        write_keys_to_l1(l1_manager, keys[:2], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, allowed_l2_memory_tags=frozenset())
        )
        result = ctrl.query_prefetch_result(req_id)

        assert row_bits(result) == [0, 1]
        assert adapter.debug_get_locked_key_count() == 0
        assert_absent(l1_manager, keys[2:])
        l1_manager.finish_read(keys[:2])
        ctrl.stop()
        adapter.close()

    def test_no_allowed_l2_releases_out_of_prefix_l1_hits(self, l1_manager):
        """L1 holds {0,2}: only {0} is a prefix hit; {2} is released."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        write_keys_to_l1(l1_manager, [keys[0], keys[2]], layout)
        ctrl = make_controller(l1_manager, [])

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, allowed_l2_memory_tags=frozenset())
        )
        result = ctrl.query_prefetch_result(req_id)

        assert row_bits(result) == [0]
        assert l1_manager.is_key_evictable(keys[2])
        l1_manager.finish_read([keys[0]])


# =============================================================================
# Result queries
# =============================================================================


class TestQueryResult:
    def test_result_consumed_once(self, l1_manager):
        """The first query returns the grid; the second returns None."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(2)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1]
        assert ctrl.query_prefetch_result(req_id) is None
        l1_manager.finish_read(keys)
        ctrl.stop()
        adapter.close()

    def test_unknown_request_returns_none(self, l1_manager):
        """Querying an id that was never submitted returns None."""
        ctrl = make_controller(l1_manager, [])
        ctrl.start()

        assert ctrl.query_prefetch_result(999) is None
        ctrl.stop()

    def test_result_has_one_row_per_group(self, l1_manager):
        """A two-row request gets a two-row result of the group width."""
        adapter = make_adapter()
        layout = make_layout()
        rows = [
            make_group([make_object_key(i, gid=0) for i in range(3)], gid=0),
            make_group([make_object_key(i, gid=1) for i in range(3)], gid=1),
        ]
        store_keys_in_l2(adapter, rows[0].keys + rows[1].keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(make_spec(rows))
        result = wait_for_result(ctrl, req_id)

        assert result is not None
        assert len(result.hit_cells) == 2
        assert all(len(row) == 3 for row in result.hit_cells)
        assert row_bits(result, 0) == [0, 1, 2]
        assert row_bits(result, 1) == [0, 1, 2]
        l1_manager.finish_read(rows[0].keys + rows[1].keys)
        ctrl.stop()
        adapter.close()


class CallbackRecorder:
    """Records every call of a spec's two completion callbacks."""

    def __init__(self) -> None:
        # ("lookup" | "prefetch", calling thread, set bits per row, l1 owners)
        self.calls: list[
            tuple[
                str,
                threading.Thread,
                list[list[int]],
                dict[ObjectKey, L1ManagerId] | None,
            ]
        ] = []

    def on_lookup_finished(self, found: list[Bitmap]) -> None:
        self.calls.append(
            (
                "lookup",
                threading.current_thread(),
                [row.get_indices_list() for row in found],
                None,
            )
        )

    def on_prefetch_finished(
        self, hits: list[Bitmap], l1_owners: dict[ObjectKey, L1ManagerId]
    ) -> None:
        self.calls.append(
            (
                "prefetch",
                threading.current_thread(),
                [row.get_indices_list() for row in hits],
                dict(l1_owners),
            )
        )

    def summary(self) -> list[tuple[str, list[list[int]], dict | None]]:
        """Return the calls in order, without their threads."""
        return [(name, cells, owners) for name, _, cells, owners in self.calls]

    def threads(self) -> list[threading.Thread]:
        """Return the thread of every call, in order."""
        return [thread for _, thread, _, _ in self.calls]

    def as_kwargs(self) -> dict:
        """Return the callbacks as ``PrefetchTaskSpec`` keyword arguments."""
        return {
            "on_lookup_finished": self.on_lookup_finished,
            "on_prefetch_finished": self.on_prefetch_finished,
        }


def raising_callback(*_args) -> None:
    raise RuntimeError("callback failure injected by the test")


class FailingLookupAdapter(MockL2Adapter):
    """MockL2Adapter whose lookup results cannot be read."""

    def __init__(self) -> None:
        super().__init__(MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0))

    def query_lookup_and_lock_result(self, task_id: L2TaskId):
        raise RuntimeError("lookup failure injected by the test")


class TestCompletionCallbacks:
    def test_l2_path_fires_each_callback_once_on_the_controller_thread(
        self, l1_manager
    ):
        """L1 holds {0}, L2 holds {1,2,4}: the lookup reports every found
        key, then the prefetch reports the prefix now in L1 and its owners."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        write_keys_to_l1(l1_manager, keys[:1], layout)
        store_keys_in_l2(adapter, [keys[1], keys[2], keys[4]], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        recorder = CallbackRecorder()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, **recorder.as_kwargs())
        )
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1, 2]
        owners = dict.fromkeys(keys[:3], l1_manager.l1_manager_id)
        assert recorder.summary() == [
            ("lookup", [[0, 1, 2, 4]], None),
            ("prefetch", [[0, 1, 2]], owners),
        ]
        assert threading.current_thread() not in recorder.threads()
        assert ctrl.query_prefetch_result(req_id) is None
        l1_manager.finish_read(keys[:3])
        ctrl.stop()
        adapter.close()

    def test_callbacks_report_one_bitmap_per_key_group(self, l1_manager):
        """Both callbacks report one bitmap per key group, in group order."""
        adapter = make_adapter()
        layout = make_layout()
        rows = [
            make_group([make_object_key(i, gid=0) for i in range(3)], gid=0),
            make_group([make_object_key(i, gid=1) for i in range(3)], gid=1),
        ]
        store_keys_in_l2(adapter, rows[0].keys + rows[1].keys[:2], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        recorder = CallbackRecorder()

        req_id = ctrl.submit_prefetch_request(make_spec(rows, **recorder.as_kwargs()))
        result = wait_for_result(ctrl, req_id)

        assert result is not None
        owners = dict.fromkeys(
            rows[0].keys[:2] + rows[1].keys[:2], l1_manager.l1_manager_id
        )
        assert recorder.summary() == [
            ("lookup", [[0, 1, 2], [0, 1]], None),
            ("prefetch", [[0, 1], [0, 1]], owners),
        ]
        l1_manager.finish_read(rows[0].keys[:2] + rows[1].keys[:2])
        ctrl.stop()
        adapter.close()

    @pytest.mark.parametrize(
        "attach_adapter", [False, True], ids=["no_l2", "l2_denied"]
    )
    def test_l1_only_request_fires_both_on_the_calling_thread(
        self, l1_manager, attach_adapter
    ):
        """A request served inline has fired both callbacks, on the calling
        thread, by the time the submission returns."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(4)]
        write_keys_to_l1(l1_manager, keys[:2], layout)
        adapters = [make_adapter()] if attach_adapter else []
        ctrl = make_controller(l1_manager, adapters)
        recorder = CallbackRecorder()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(
                keys, allowed_l2_memory_tags=frozenset(), **recorder.as_kwargs()
            )
        )

        owners = dict.fromkeys(keys[:2], l1_manager.l1_manager_id)
        assert recorder.calls == [
            ("lookup", threading.current_thread(), [[0, 1]], None),
            ("prefetch", threading.current_thread(), [[0, 1]], owners),
        ]
        assert row_bits(ctrl.query_prefetch_result(req_id)) == [0, 1]
        assert ctrl.query_prefetch_result(req_id) is None
        l1_manager.finish_read(keys[:2])
        for adapter in adapters:
            adapter.close()

    def test_no_lock_request_reports_no_owner(self, l1_manager):
        """Under NO_LOCK the request retains no read lock, so the prefetch
        callback gets the hits and an empty owner mapping."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(2)]
        write_keys_to_l1(l1_manager, keys, layout)
        ctrl = make_controller(l1_manager, [])
        recorder = CallbackRecorder()

        ctrl.submit_prefetch_request(
            single_row_spec(
                keys, lock_mode=PrefetchLockMode.NO_LOCK, **recorder.as_kwargs()
            )
        )

        assert recorder.calls[-1][2:] == ([[0, 1]], {})

    def test_abandoned_request_fires_no_callback(self, l1_manager):
        """A request abandoned before the controller ran it fires neither
        callback, although it is still looked up and loaded."""
        adapter = LookupCountingAdapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        recorder = CallbackRecorder()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, **recorder.as_kwargs())
        )
        assert ctrl.abandon_prefetch_request(req_id) == {}
        ctrl.start()
        finished = wait_for_condition(
            lambda: (
                adapter.lookup_count == 1
                and ctrl.report_status()["in_flight_request_count"] == 0
            ),
            timeout=15.0,
        )

        assert finished
        assert recorder.calls == []
        assert_absent(l1_manager, keys)
        ctrl.stop()
        adapter.close()

    def test_request_abandoned_after_lookup_skips_the_prefetch_callback(
        self, l1_manager
    ):
        """Abandoning during the load leaves the lookup callback's one call
        and never fires the prefetch callback."""
        adapter = make_adapter(bandwidth_gb=0.001)
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        recorder = CallbackRecorder()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, **recorder.as_kwargs())
        )
        looked_up = wait_for_condition(lambda: len(recorder.calls) == 1)
        ctrl.abandon_prefetch_request(req_id)
        finished = wait_for_condition(
            lambda: ctrl.report_status()["in_flight_request_count"] == 0,
            timeout=15.0,
        )

        assert looked_up and finished
        assert recorder.summary() == [("lookup", [[0, 1, 2]], None)]
        ctrl.stop()
        adapter.close()

    def test_raising_callbacks_do_not_break_the_request_or_the_loop(self, l1_manager):
        """Callbacks that raise leave the request's result intact, and the
        controller keeps serving later requests."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(4)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        first = ctrl.submit_prefetch_request(
            single_row_spec(
                keys[:2],
                on_lookup_finished=raising_callback,
                on_prefetch_finished=raising_callback,
            )
        )
        first_result = wait_for_result(ctrl, first)
        second = ctrl.submit_prefetch_request(single_row_spec(keys[2:]))
        second_result = wait_for_result(ctrl, second)

        assert row_bits(first_result) == [0, 1]
        assert row_bits(second_result) == [0, 1]
        assert_read_locked(l1_manager, keys)
        l1_manager.finish_read(keys)
        ctrl.stop()
        adapter.close()

    def test_raising_callbacks_do_not_break_an_inline_request(self, l1_manager):
        """On the inline path a raising callback does not reach the
        submitter, and the result is still published."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(2)]
        write_keys_to_l1(l1_manager, keys, layout)
        ctrl = make_controller(l1_manager, [])

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(
                keys,
                on_lookup_finished=raising_callback,
                on_prefetch_finished=raising_callback,
            )
        )

        assert row_bits(ctrl.query_prefetch_result(req_id)) == [0, 1]
        l1_manager.finish_read(keys)

    def test_failed_request_still_fires_each_callback_once(self, l1_manager):
        """A request the controller gives up on reports nothing found and
        nothing in L1, so a caller waiting on a callback is still woken."""
        adapter = FailingLookupAdapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        recorder = CallbackRecorder()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, **recorder.as_kwargs())
        )
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == []
        assert recorder.summary() == [
            ("lookup", [[]], None),
            ("prefetch", [[]], {}),
        ]
        ctrl.stop()
        adapter.close()

    def test_prefetch_callback_can_query_the_result(self, l1_manager):
        """The result is already queryable when the prefetch callback runs."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(2)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        queried: list[PrefetchResult | None] = []
        done = Event()

        def query_result(
            _hits: list[Bitmap], _owners: dict[ObjectKey, L1ManagerId]
        ) -> None:
            queried.append(ctrl.query_prefetch_result(req_id))
            done.set()

        # Started after the submission so the callback can name the request.
        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, on_prefetch_finished=query_result)
        )
        ctrl.start()

        assert done.wait(timeout=10.0)
        assert row_bits(queried[0]) == [0, 1]
        l1_manager.finish_read(keys)
        ctrl.stop()
        adapter.close()


class TestAbandonPrefetchRequest:
    def test_finished_request_hands_its_locks_to_the_caller(self, l1_manager):
        """Abandoning a finished request names the read locks it retained and
        drops its result; the locks stay held for the caller to release, and
        abandoning it again changes nothing."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        assert wait_for_condition(
            lambda: ctrl.report_status()["completed_results_count"] == 1,
            timeout=10.0,
        )
        l1_owners = ctrl.abandon_prefetch_request(req_id)

        assert l1_owners == dict.fromkeys(keys, l1_manager.l1_manager_id)
        assert ctrl.query_prefetch_result(req_id) is None
        assert ctrl.abandon_prefetch_request(req_id) == {}
        assert_read_locked(l1_manager, keys)
        l1_manager.finish_read(keys)
        ctrl.stop()
        adapter.close()

    def test_request_in_progress_releases_its_locks_when_it_finishes(self, l1_manager):
        """Abandoning a request still loading hands over no lock; when the
        loads land it keeps no read lock and publishes no result."""
        adapter = make_adapter(bandwidth_gb=0.001)
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        in_flight = wait_for_condition(
            lambda: ctrl.report_status()["in_flight_request_count"] == 1
        )
        abandoned = ctrl.abandon_prefetch_request(req_id)
        finished = wait_for_condition(
            lambda: ctrl.report_status()["in_flight_request_count"] == 0,
            timeout=15.0,
        )

        assert in_flight and finished
        assert abandoned == {}
        assert ctrl.query_prefetch_result(req_id) is None
        assert ctrl.report_status()["completed_results_count"] == 0
        # The loaded copies were temporary: with no reader left they are gone.
        assert_absent(l1_manager, keys)
        assert_l2_unlocked(adapter)
        ctrl.stop()
        adapter.close()


# =============================================================================
# L2 lock release
# =============================================================================


class TestL2LockRelease:
    def test_locks_released_after_prefix_trim(self, l1_manager):
        """Locks on both prefix and trimmed keys come back."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        store_keys_in_l2(adapter, [keys[i] for i in (0, 1, 3, 4)], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1]
        assert_l2_unlocked(adapter)
        l1_manager.finish_read(keys[:2])
        ctrl.stop()
        adapter.close()

    def test_locks_released_for_l1_served_keys(self, l1_manager):
        """Keys L2 also holds but L1 serves are unlocked on L2 at planning."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(4)]
        store_keys_in_l2(adapter, keys, layout)
        write_keys_to_l1(l1_manager, keys[:2], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1, 2, 3]
        assert_l2_unlocked(adapter)
        assert_read_locked(l1_manager, keys)
        l1_manager.finish_read(keys)
        ctrl.stop()
        adapter.close()


# =============================================================================
# Admission and ordering
# =============================================================================


class GatedLoadAdapter(MockL2Adapter):
    """MockL2Adapter that holds load completion until ``release`` is set."""

    def __init__(self) -> None:
        super().__init__(MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0))
        self.release = Event()

    async def _execute_load_in_loop(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: L2TaskId,
    ) -> None:
        while not self.release.is_set():
            await asyncio.sleep(0.005)
        await super()._execute_load_in_loop(keys, objects, task_id)


class TestAdmission:
    def test_admits_more_than_eight_below_watermark(self, l1_manager):
        """Requests whose loads stay far below the watermark are all in
        flight at once, past the old fixed limit of eight."""
        adapter = GatedLoadAdapter()
        layout = make_layout()
        all_keys = [make_object_key(i) for i in range(12)]
        store_keys_in_l2(adapter, all_keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        try:
            req_ids = [
                ctrl.submit_prefetch_request(single_row_spec([k])) for k in all_keys
            ]
            all_in_flight = wait_for_condition(
                lambda: ctrl.report_status()["in_flight_request_count"] == len(all_keys)
            )
            adapter.release.set()
            results = [wait_for_result(ctrl, r, timeout=15.0) for r in req_ids]
        finally:
            adapter.release.set()
            ctrl.stop()
            adapter.close()

        assert all_in_flight
        assert [row_bits(r) for r in results] == [[0]] * len(all_keys)
        assert l1_manager.get_staging_memory_usage() == 0
        l1_manager.finish_read(all_keys)

    def test_watermark_holds_back_requests(self):
        """Once prefetch holds the watermark, later requests wait in the
        pending queue; the first is admitted even though it alone exceeds the
        budget, and each later one starts as soon as the one before is
        consumed."""
        layout = make_layout()
        object_bytes = 100 * 2 * 512 * 2
        l1_manager = DramL1Manager(
            make_l1_config(size_in_bytes=object_bytes * 16 + 65536, use_lazy=False)
        )
        adapter = make_adapter(bandwidth_gb=0.001)
        all_keys = [make_object_key(i) for i in range(8)]
        store_keys_in_l2(adapter, all_keys, layout)
        # The budget is ~1.6 objects; every request loads two.
        ctrl = make_controller(l1_manager, [adapter], inflight_watermark=0.1)
        ctrl.start()
        try:
            req_ids = [
                ctrl.submit_prefetch_request(
                    single_row_spec(all_keys[i * 2 : i * 2 + 2])
                )
                for i in range(4)
            ]
            assert wait_for_condition(
                lambda: (
                    ctrl.report_status()["pending_queue_size"] == 3
                    and ctrl.report_status()["in_flight_request_count"] == 1
                )
            ), ctrl.report_status()
            for i, req_id in enumerate(req_ids):
                result = wait_for_result(ctrl, req_id, timeout=15.0)
                assert row_bits(result) == [0, 1]
                # Consuming the result releases the budget for the next one.
                l1_manager.finish_read(all_keys[i * 2 : i * 2 + 2])
            assert l1_manager.get_staging_memory_usage() == 0
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    @pytest.mark.parametrize(
        "queued_priority", [None, PrefetchPriority.NORMAL, PrefetchPriority.HIGH]
    )
    def test_peer_request_never_waits(self, queued_priority):
        """A ``PEER`` request that L1 cannot admit at once, or that would pass
        a waiting request, is answered from L1 alone instead of waiting: a
        local request may hold the budget while it waits for that peer."""
        layout = make_layout()
        object_bytes = 100 * 2 * 512 * 2
        l1_manager = DramL1Manager(
            make_l1_config(size_in_bytes=object_bytes * 16 + 65536, use_lazy=False)
        )
        peer = StalledLookupAdapter(
            MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
        )
        local_l2 = make_adapter()
        in_l1 = [make_object_key(0)]
        write_keys_to_l1(l1_manager, in_l1, layout)
        # One key fits beside the stalled lookup's 6; three keys do not.
        in_l2 = [
            make_object_key(i) for i in range(1, 4 if queued_priority is None else 2)
        ]
        store_keys_in_l2(local_l2, in_l2, layout)
        local_keys = [make_object_key(100 + i) for i in range(6)]
        # The budget is 8 objects; the stalled lookup reserves 6.
        ctrl = make_controller(l1_manager, [peer, local_l2], inflight_watermark=0.5)
        ctrl.start()
        try:
            ctrl.submit_prefetch_request(single_row_spec(local_keys))
            assert wait_for_condition(
                lambda: ctrl.report_status()["in_flight_request_count"] == 1
            )
            if queued_priority is not None:
                waiting = [make_object_key(200 + i) for i in range(4)]
                ctrl.submit_prefetch_request(
                    single_row_spec(waiting, priority=queued_priority)
                )
                queue_name = (
                    "high_priority_queue_size"
                    if queued_priority == PrefetchPriority.HIGH
                    else "pending_queue_size"
                )
                assert wait_for_condition(lambda: ctrl.report_status()[queue_name] == 1)
            # Like a P2P lookup: only local storage, not the stalled peer.
            req = ctrl.submit_prefetch_request(
                single_row_spec(
                    in_l1 + in_l2,
                    priority=PrefetchPriority.PEER,
                    allowed_l2_memory_tags=frozenset({LOCAL_STORAGE_TAGS}),
                )
            )
            result = wait_for_result(ctrl, req)
            assert hit_counts(result) == (1, 0)
            assert_read_locked(l1_manager, in_l1)
            l1_manager.finish_read(in_l1)
        finally:
            peer.release.set()
            ctrl.stop()
            peer.close()
            local_l2.close()
            l1_manager.close()

    @pytest.mark.parametrize("fails_at", [None, "lock", "plan"])
    def test_second_peer_request_falls_back_to_l1(self, fails_at):
        """While one ``PEER`` request is in flight, the next is answered from
        L1 alone: a PEER load holds budget that local requests wait for. If
        that L1 answer raises, before or after its L1 hits are locked, the
        peer still gets an answer, a miss, and no lock is left."""
        layout = make_layout()
        l1_manager = DramL1Manager(make_l1_config(use_lazy=False))
        peer = StalledLookupAdapter(
            MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
        )
        local_l2 = make_adapter()
        in_l1 = [make_object_key(0)]
        write_keys_to_l1(l1_manager, in_l1, layout)
        in_l2 = [make_object_key(1)]
        store_keys_in_l2(local_l2, in_l2, layout)
        policy = BufferOnlyPrefetchPolicy()
        ctrl = make_controller(l1_manager, [peer, local_l2], policy=policy)
        ctrl.start()
        try:
            # Stays in flight until the stalled adapter answers.
            ctrl.submit_prefetch_request(
                single_row_spec([make_object_key(100)], priority=PrefetchPriority.PEER)
            )
            assert wait_for_condition(
                lambda: ctrl.report_status()["in_flight_request_count"] == 1
            )
            spec = single_row_spec(
                in_l1 + in_l2,
                priority=PrefetchPriority.PEER,
                allowed_l2_memory_tags=frozenset({LOCAL_STORAGE_TAGS}),
            )
            if fails_at is not None:
                target, method = (
                    (l1_manager, "reserve_read")
                    if fails_at == "lock"
                    else (policy, "plan_load")
                )
                with patch.object(target, method, side_effect=RuntimeError("boom")):
                    failed = ctrl.submit_prefetch_request(spec)
                    assert hit_counts(wait_for_result(ctrl, failed)) == (0, 0)
                assert l1_manager.is_key_evictable(in_l1[0])
            second = ctrl.submit_prefetch_request(spec)
            assert hit_counts(wait_for_result(ctrl, second)) == (1, 0)
            l1_manager.finish_read(in_l1)
        finally:
            peer.release.set()
            ctrl.stop()
            peer.close()
            local_l2.close()
            l1_manager.close()

    @pytest.mark.parametrize(
        ("priority", "retained"),
        [
            (PrefetchPriority.PEER, False),
            (PrefetchPriority.NORMAL, True),
        ],
    )
    def test_peer_load_leaves_l1_after_it_is_read(self, priority, retained):
        """With nothing waiting and room in the budget, a ``PEER`` request
        loads its L2 keys like any request; the load is temporary and freed
        once its reader finishes, even under a retaining policy, while a
        ``NORMAL`` load stays resident in L1."""
        layout = make_layout()
        l1_manager = DramL1Manager(make_l1_config(use_lazy=False))
        adapter = make_adapter()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter], policy=DefaultPrefetchPolicy())
        ctrl.start()
        try:
            req = ctrl.submit_prefetch_request(single_row_spec(keys, priority=priority))
            assert hit_counts(wait_for_result(ctrl, req)) == (0, 3)
            assert_read_locked(l1_manager, keys)
            l1_manager.finish_read(keys)
            if retained:
                res = l1_manager.reserve_read(keys)
                for key in keys:
                    assert res[key][0] == L1Error.SUCCESS
                l1_manager.finish_read(keys)
            else:
                assert_absent(l1_manager, keys)
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    @pytest.mark.parametrize("first_ends", ["finished", "aborted"])
    def test_peer_slot_is_freed_when_a_peer_request_ends(self, first_ends):
        """Once a ``PEER`` request finishes or is aborted, the next ``PEER``
        request loads from L2 again instead of falling back to L1."""
        layout = make_layout()
        l1_manager = DramL1Manager(make_l1_config(use_lazy=False))
        adapter = make_adapter()
        first_keys = [make_object_key(0)]
        second_keys = [make_object_key(1)]
        store_keys_in_l2(adapter, first_keys + second_keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        try:
            first_spec = single_row_spec(first_keys, priority=PrefetchPriority.PEER)
            if first_ends == "aborted":
                with patch.object(
                    adapter, "query_load_result", side_effect=RuntimeError("boom")
                ):
                    first = ctrl.submit_prefetch_request(first_spec)
                    assert hit_counts(wait_for_result(ctrl, first)) == (0, 0)
            else:
                first = ctrl.submit_prefetch_request(first_spec)
                assert hit_counts(wait_for_result(ctrl, first)) == (0, 1)
                l1_manager.finish_read(first_keys)
            second = ctrl.submit_prefetch_request(
                single_row_spec(second_keys, priority=PrefetchPriority.PEER)
            )
            assert hit_counts(wait_for_result(ctrl, second)) == (0, 1)
            l1_manager.finish_read(second_keys)
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    def test_peer_load_keeps_a_resident_copy(self):
        """A ``PEER`` request leaves keys already resident in L1 untouched
        while freeing keys it loaded from L2 once read."""
        layout = make_layout()
        l1_manager = DramL1Manager(make_l1_config(use_lazy=False))
        adapter = make_adapter()
        resident = [make_object_key(0)]
        l2_only = [make_object_key(1)]
        write_keys_to_l1(l1_manager, resident, layout)
        store_keys_in_l2(adapter, resident + l2_only, layout)
        ctrl = make_controller(l1_manager, [adapter], policy=DefaultPrefetchPolicy())
        ctrl.start()
        try:
            req = ctrl.submit_prefetch_request(
                single_row_spec(resident + l2_only, priority=PrefetchPriority.PEER)
            )
            assert hit_counts(wait_for_result(ctrl, req)) == (1, 1)
            assert_read_locked(l1_manager, resident + l2_only)
            l1_manager.finish_read(resident + l2_only)
            res = l1_manager.reserve_read(resident)
            assert res[resident[0]][0] == L1Error.SUCCESS
            l1_manager.finish_read(resident)
            assert_absent(l1_manager, l2_only)
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    def test_temporary_peer_load_lives_until_its_last_reader(self) -> None:
        """A temporary ``PEER`` load hit by a concurrent local reader stays
        readable until both readers release their locks."""
        layout = make_layout()
        l1_manager = DramL1Manager(make_l1_config(use_lazy=False))
        adapter = make_adapter()
        key = make_object_key(0)
        store_keys_in_l2(adapter, [key], layout)
        ctrl = make_controller(l1_manager, [adapter], policy=DefaultPrefetchPolicy())
        ctrl.start()
        try:
            peer_req = ctrl.submit_prefetch_request(
                single_row_spec([key], priority=PrefetchPriority.PEER)
            )
            assert hit_counts(wait_for_result(ctrl, peer_req)) == (0, 1)
            local_req = ctrl.submit_prefetch_request(
                single_row_spec([key], priority=PrefetchPriority.NORMAL)
            )
            assert hit_counts(wait_for_result(ctrl, local_req)) == (1, 0)

            # Each reader holds one lock on the same key.
            l1_manager.finish_read([key])
            assert_read_locked(l1_manager, [key])
            l1_manager.finish_read([key])
            assert_absent(l1_manager, [key])
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    @pytest.mark.parametrize(
        ("priority", "expected_hits"),
        [
            (PrefetchPriority.PEER, (1, 0)),
            (PrefetchPriority.NORMAL, (1, 5)),
        ],
    )
    def test_peer_request_is_not_admitted_past_the_budget_when_idle(
        self, priority, expected_hits
    ):
        """Even on an idle controller, a ``PEER`` request larger than the
        watermark budget falls back to L1 alone instead of using the idle
        exception that still admits local requests."""
        layout = make_layout()
        object_bytes = 100 * 2 * 512 * 2
        # L1 holds ~8.32 objects; at inflight_watermark=0.5 the budget is ~4.16
        # objects. A 6-key request (1 in L1 + 5 in L2) exceeds the budget (6 >
        # 4.16) so PEER falls back to L1, while all 6 keys fit in L1 (6 < 8.32)
        # so NORMAL is admitted via the idle exception and loads all 5 from L2.
        l1_manager = DramL1Manager(
            make_l1_config(size_in_bytes=object_bytes * 8 + 65536, use_lazy=False)
        )
        adapter = make_adapter()
        in_l1 = [make_object_key(0)]
        write_keys_to_l1(l1_manager, in_l1, layout)
        in_l2 = [make_object_key(i) for i in range(1, 6)]
        store_keys_in_l2(adapter, in_l2, layout)
        ctrl = make_controller(l1_manager, [adapter], inflight_watermark=0.5)
        ctrl.start()
        try:
            req = ctrl.submit_prefetch_request(
                single_row_spec(in_l1 + in_l2, priority=priority)
            )
            result = wait_for_result(ctrl, req)
            assert hit_counts(result) == expected_hits
            locked = in_l1 if priority == PrefetchPriority.PEER else in_l1 + in_l2
            assert_read_locked(l1_manager, locked)
            l1_manager.finish_read(locked)
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    def test_request_waits_for_l1_free_space(self):
        """Below the watermark, a request still waits while L1 lacks free
        space for all of its loads, and starts once space is freed."""
        layout = make_layout()
        object_bytes = 100 * 2 * 512 * 2
        l1_manager = DramL1Manager(
            make_l1_config(size_in_bytes=object_bytes * 8 + 65536, use_lazy=False)
        )
        fillers = [make_object_key(100 + i) for i in range(6)]
        write_keys_to_l1(l1_manager, fillers, layout)
        adapter = make_adapter(bandwidth_gb=0.0002)
        first, second = [make_object_key(0)], [make_object_key(1), make_object_key(2)]
        store_keys_in_l2(adapter, first + second, layout)
        # A watermark of 1.0 leaves free space as the only binding limit.
        ctrl = make_controller(l1_manager, [adapter], inflight_watermark=1.0)
        ctrl.start()
        try:
            req_first = ctrl.submit_prefetch_request(single_row_spec(first))
            req_second = ctrl.submit_prefetch_request(single_row_spec(second))
            # One object of free space is left beside the first request.
            assert wait_for_condition(
                lambda: (
                    ctrl.report_status()["pending_queue_size"] == 1
                    and ctrl.report_status()["in_flight_request_count"] == 1
                )
            ), ctrl.report_status()

            l1_manager.delete(fillers)
            result_first = wait_for_result(ctrl, req_first, timeout=15.0)
            result_second = wait_for_result(ctrl, req_second, timeout=15.0)

            assert row_bits(result_first) == [0]
            assert row_bits(result_second) == [0, 1]
            l1_manager.finish_read(first + second)
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    def test_windowed_row_counts_only_its_window(self):
        """Admission counts what a hit can load: a two-chunk request with a
        window-1 row needs three objects, not four."""
        rows = [
            make_group([make_object_key(i, gid=0) for i in range(2)], window=1),
            make_group([make_object_key(i, gid=1) for i in range(2)], gid=1),
        ]
        object_bytes = 100 * 2 * 512 * 2
        assert _get_max_load_bytes(rows) == 3 * object_bytes

    def test_two_sequential_requests(self, l1_manager):
        """Back-to-back requests complete independently."""
        adapter = make_adapter()
        layout = make_layout()
        keys1 = [make_object_key(i) for i in range(3)]
        keys2 = [make_object_key(i) for i in range(10, 14)]
        store_keys_in_l2(adapter, keys1 + keys2, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req1 = ctrl.submit_prefetch_request(single_row_spec(keys1))
        assert row_bits(wait_for_result(ctrl, req1)) == [0, 1, 2]
        req2 = ctrl.submit_prefetch_request(single_row_spec(keys2))
        assert row_bits(wait_for_result(ctrl, req2)) == [0, 1, 2, 3]

        l1_manager.finish_read(keys1)
        l1_manager.finish_read(keys2)
        ctrl.stop()
        adapter.close()

    def test_two_requests_same_keys_both_hit(self, l1_manager):
        """Two in-flight requests over the same L2 keys both hit; one copy
        is resident and read-locked once per request."""
        adapter = make_adapter(bandwidth_gb=0.01)
        layout = make_layout()
        keys = [make_object_key(i) for i in range(4)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_a = ctrl.submit_prefetch_request(single_row_spec(keys))
        req_b = ctrl.submit_prefetch_request(single_row_spec(keys))
        result_a = wait_for_result(ctrl, req_a, timeout=15.0)
        result_b = wait_for_result(ctrl, req_b, timeout=15.0)
        ctrl.stop()
        adapter.close()

        assert row_bits(result_a) == [0, 1, 2, 3]
        assert row_bits(result_b) == [0, 1, 2, 3]
        assert l1_manager.get_staging_memory_usage() == 0
        used, _ = l1_manager.get_memory_usage()
        one_copy = l1_manager.get_object_state(keys[0]).memory_obj.get_size()
        assert used == one_copy * len(keys)
        l1_manager.finish_read(keys)
        assert_read_locked(l1_manager, keys)
        l1_manager.finish_read(keys)
        for key in keys:
            assert l1_manager.get_object_state(key) is None


# =============================================================================
# Read locks per key
# =============================================================================


class TestNumKVReaders:
    @pytest.mark.parametrize("num_kv_readers", [1, 2, 4])
    def test_loaded_keys_hold_one_lock_per_reader(self, l1_manager, num_kv_readers):
        """Keys stay readable until every reader has released its lock."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(2)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, num_kv_readers=num_kv_readers)
        )
        assert row_bits(wait_for_result(ctrl, req_id)) == [0, 1]

        for _ in range(num_kv_readers - 1):
            l1_manager.finish_read(keys, read_locks=1)
            assert_read_locked(l1_manager, keys)
        l1_manager.finish_read(keys, read_locks=1)
        assert_absent(l1_manager, keys)
        ctrl.stop()
        adapter.close()

    def test_l1_hits_hold_one_lock_per_reader(self, l1_manager):
        """Keys served from L1 carry the same lock count as loaded keys."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(2)]
        write_keys_to_l1(l1_manager, keys, layout)
        ctrl = make_controller(l1_manager, [])

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys, num_kv_readers=2))
        assert row_bits(ctrl.query_prefetch_result(req_id)) == [0, 1]

        l1_manager.finish_read(keys, read_locks=1)
        assert_read_locked(l1_manager, keys)
        l1_manager.finish_read(keys, read_locks=1)
        for key in keys:
            assert l1_manager.is_key_evictable(key)


# =============================================================================
# Lock mode and retention
# =============================================================================


class TestLockModeAndRetention:
    def test_no_lock_loads_unlocked_and_permanent(self, l1_manager):
        """NO_LOCK leaves loaded keys resident, unlocked, and permanent."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, lock_mode=PrefetchLockMode.NO_LOCK)
        )
        assert row_bits(wait_for_result(ctrl, req_id)) == [0, 1, 2]

        unsafe = l1_manager.unsafe_read(keys)
        for key in keys:
            assert unsafe[key][0] == L1Error.KEY_NOT_READABLE
        probe = l1_manager.reserve_read(keys)
        for key in keys:
            assert probe[key][0] == L1Error.SUCCESS
        l1_manager.finish_read(keys)
        again = l1_manager.reserve_read(keys)
        for key in keys:
            assert again[key][0] == L1Error.SUCCESS
        l1_manager.finish_read(keys)
        l1_manager.delete(keys)
        ctrl.stop()
        adapter.close()

    def test_no_lock_releases_l1_hits(self, l1_manager):
        """NO_LOCK reports L1 hits but leaves no lock on them."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        write_keys_to_l1(l1_manager, keys, layout)
        ctrl = make_controller(l1_manager, [])

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, lock_mode=PrefetchLockMode.NO_LOCK)
        )

        assert row_bits(ctrl.query_prefetch_result(req_id)) == [0, 1, 2]
        for key in keys:
            assert l1_manager.is_key_evictable(key)

    def test_skip_l1_policy_deletes_keys_after_finish_read(self, l1_manager):
        """The skip_l1 policy loads temporary objects."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter], policy=BufferOnlyPrefetchPolicy())
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        assert row_bits(wait_for_result(ctrl, req_id)) == [0, 1, 2]

        l1_manager.finish_read(keys)
        assert_absent(l1_manager, keys)
        ctrl.stop()
        adapter.close()

    def test_default_policy_keeps_keys_after_finish_read(self, l1_manager):
        """The default policy loads permanent objects."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter], policy=DefaultPrefetchPolicy())
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        assert row_bits(wait_for_result(ctrl, req_id)) == [0, 1, 2]

        l1_manager.finish_read(keys)
        probe = l1_manager.reserve_read(keys)
        for key in keys:
            assert probe[key][0] == L1Error.SUCCESS
        l1_manager.finish_read(keys)
        l1_manager.delete(keys)
        ctrl.stop()
        adapter.close()


# =============================================================================
# L1 and L2 together
# =============================================================================


class TestL1AndL2:
    def test_l1_suffix_extends_l2_prefix(self, l1_manager):
        """L1 has 2-4, L2 has 0-1 -> the union prefix of 5 is retained."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        store_keys_in_l2(adapter, keys[:2], layout)
        write_keys_to_l1(l1_manager, keys[2:], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)
        ctrl.stop()
        adapter.close()

        assert row_bits(result) == [0, 1, 2, 3, 4]
        assert hit_counts(result) == (3, 2)
        assert result.l1_hit_cells[0].get_indices_list() == [2, 3, 4]
        assert result.l2_hit_cells[0].get_indices_list() == [0, 1]
        assert_read_locked(l1_manager, keys)
        l1_manager.finish_read(keys)

    def test_l1_resident_key_is_not_reloaded(self, l1_manager):
        """A key in both tiers is served from L1; L2 loads only the rest."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        store_keys_in_l2(adapter, keys, layout)
        write_keys_to_l1(l1_manager, [keys[1]], layout)
        resident = l1_manager.get_object_state(keys[1]).memory_obj
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)
        ctrl.stop()
        adapter.close()

        assert row_bits(result) == [0, 1, 2, 3, 4]
        assert l1_manager.get_object_state(keys[1]).memory_obj is resident
        assert l1_manager.get_staging_memory_usage() == 0
        assert_read_locked(l1_manager, keys)
        l1_manager.finish_read(keys)

    def test_out_of_prefix_l1_hits_are_released(self, l1_manager):
        """L1 hits past a gap are unlocked at planning and stay evictable, but
        are still reported found."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        store_keys_in_l2(adapter, keys[:1], layout)
        write_keys_to_l1(l1_manager, keys[3:], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)
        ctrl.stop()
        adapter.close()

        assert row_bits(result) == [0]
        assert result is not None and result.found_cells is not None
        assert [row.get_indices_list() for row in result.found_cells] == [[0, 3, 4]]
        for key in keys[3:]:
            assert l1_manager.is_key_evictable(key)
        l1_manager.finish_read(keys[:1])


# =============================================================================
# Hybrid attention (sliding-window rows)
# =============================================================================


class TestSlidingWindowRows:
    def test_windowed_row_keeps_only_its_window(self, l1_manager):
        """Rows [full, window 2] over 4 chunks all in L1: the full row keeps
        every chunk, the windowed row keeps chunks 2-3 and releases 0-1."""
        layout = make_layout()
        full_keys = [make_object_key(i, gid=0) for i in range(4)]
        sw_keys = [make_object_key(i, gid=1) for i in range(4)]
        write_keys_to_l1(l1_manager, full_keys + sw_keys, layout)
        ctrl = make_controller(l1_manager, [])

        req_id = ctrl.submit_prefetch_request(
            make_spec(
                [make_group(full_keys, gid=0), make_group(sw_keys, gid=1, window=2)]
            )
        )
        result = ctrl.query_prefetch_result(req_id)

        assert row_bits(result, 0) == [0, 1, 2, 3]
        assert row_bits(result, 1) == [2, 3]
        assert_read_locked(l1_manager, full_keys + sw_keys[2:])
        for key in sw_keys[:2]:
            assert l1_manager.is_key_evictable(key)
        l1_manager.finish_read(full_keys + sw_keys[2:])

    def test_windowed_row_loads_only_its_window_from_l2(self, l1_manager):
        """L1 holds chunks 0-1 of both rows, L2 the rest: the final window
        moves to chunks 4-5, so the windowed row loads only those and its
        L1 chunks are released."""
        adapter = make_adapter()
        layout = make_layout()
        full_keys = [make_object_key(i, gid=0) for i in range(6)]
        sw_keys = [make_object_key(i, gid=1) for i in range(6)]
        write_keys_to_l1(l1_manager, full_keys[:2] + sw_keys[:2], layout)
        store_keys_in_l2(adapter, full_keys[2:] + sw_keys[2:], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            make_spec(
                [make_group(full_keys, gid=0), make_group(sw_keys, gid=1, window=2)]
            )
        )
        result = wait_for_result(ctrl, req_id)
        ctrl.stop()
        adapter.close()

        assert row_bits(result, 0) == [0, 1, 2, 3, 4, 5]
        assert row_bits(result, 1) == [4, 5]
        assert_read_locked(l1_manager, full_keys + sw_keys[4:])
        assert_absent(l1_manager, sw_keys[2:4])
        for key in sw_keys[:2]:
            assert l1_manager.is_key_evictable(key)
        assert l1_manager.get_staging_memory_usage() == 0
        l1_manager.finish_read(full_keys + sw_keys[4:])

    @pytest.mark.parametrize("fetching_policy", ["full", "whole_chunk"])
    def test_full_fetching_refuses_windowed_rows(
        self, l1_manager, fetching_policy: FetchingPolicy
    ):
        """ "full" and "whole_chunk" with a sliding-window row plan nothing
        and leak nothing."""
        adapter = make_adapter()
        layout = make_layout()
        full_keys = [make_object_key(i, gid=0) for i in range(3)]
        sw_keys = [make_object_key(i, gid=1) for i in range(3)]
        store_keys_in_l2(adapter, full_keys + sw_keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            make_spec(
                [make_group(full_keys, gid=0), make_group(sw_keys, gid=1, window=1)],
                fetching_policy=fetching_policy,
            )
        )
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result, 0) == []
        assert row_bits(result, 1) == []
        assert_l2_unlocked(adapter)
        assert_absent(l1_manager, full_keys + sw_keys)
        ctrl.stop()
        adapter.close()


# =============================================================================
# L1 serves the whole request
# =============================================================================


class LookupCountingAdapter(MockL2Adapter):
    """MockL2Adapter that counts the lookup tasks submitted to it."""

    def __init__(self) -> None:
        super().__init__(MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0))
        self.lookup_count = 0

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        self.lookup_count += 1
        return super().submit_lookup_and_lock_task(keys, group_layout_descs)


class TestL1ServesWholeRequest:
    @pytest.mark.parametrize(
        "fetching_policy, window, row1_in_l1, lookups, hits",
        [
            ("prefix", FULL, [0, 1, 2, 3], 0, (8, 0)),
            ("prefix", FULL, [0, 1, 2], 1, (7, 1)),
            ("prefix", 1, [3], 0, (5, 0)),
            ("full", FULL, [0, 1, 2, 3], 0, (8, 0)),
            ("full", FULL, [0, 2, 3], 1, (7, 1)),
            ("whole_chunk", FULL, [0, 1, 2, 3], 0, (8, 0)),
            ("whole_chunk", FULL, [0, 2, 3], 1, (7, 1)),
        ],
        ids=[
            "l1_serves_all",
            "missing_last_chunk",
            "window_in_l1",
            "full_l1_serves_all",
            "full_missing_a_chunk",
            "whole_chunk_l1_serves_all",
            "whole_chunk_missing_a_chunk",
        ],
    )
    def test_l2_looked_up_only_when_l1_misses_a_chunk(
        self,
        l1_manager,
        fetching_policy: FetchingPolicy,
        window: int,
        row1_in_l1: list[int],
        lookups: int,
        hits: tuple[int, int],
    ):
        """L2 holds every cell, L1 all of row 0 and part of row 1: L2 is
        looked up only when L1 does not serve every chunk."""
        adapter = LookupCountingAdapter()
        layout = make_layout()
        row0 = [make_object_key(i, gid=0) for i in range(4)]
        row1 = [make_object_key(i, gid=1) for i in range(4)]
        store_keys_in_l2(adapter, row0 + row1, layout)
        write_keys_to_l1(l1_manager, row0 + [row1[i] for i in row1_in_l1], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            make_spec(
                [make_group(row0, gid=0), make_group(row1, gid=1, window=window)],
                fetching_policy=fetching_policy,
            )
        )
        result = wait_for_result(ctrl, req_id)

        assert adapter.lookup_count == lookups
        assert row_bits(result, 0) == [0, 1, 2, 3]
        assert hit_counts(result) == hits
        assert_l2_unlocked(adapter)
        ctrl.stop()
        adapter.close()


# =============================================================================
# Reservation failures
# =============================================================================


class AdmissionRacingL1Manager:
    """DramL1Manager wrapper emulating a concurrent writer that admits a key
    right after the controller's L1 lock pass.

    ``staged_key`` must already be staged (``reserve_write`` without
    ``finish_write``) by the test. After the first delegated
    ``reserve_read`` returns, the wrapper admits it on the inner manager, so
    the controller's subsequent ``reserve_write`` finds the key resident.
    """

    def __init__(self, inner: DramL1Manager, staged_key: ObjectKey) -> None:
        self._inner = inner
        self._staged_key = staged_key
        self.admitted = False

    def __getattr__(self, name: str):
        attr = getattr(self._inner, name)
        if not callable(attr):
            return attr

        def wrapped(*args, **kwargs):
            result = attr(*args, **kwargs)
            if name == "reserve_read" and not self.admitted:
                self.admitted = True
                self._inner.finish_write([self._staged_key])
            return result

        return wrapped


_NOT_RACED_L1_CALLS = frozenset(
    {
        "register_listener",
        "unregister_listener",
        "get_memory_tags",
        "get_memory_usage",
        "get_staging_memory_usage",
        "get_prefetch_locked_bytes",
    }
)


class EvictionRacingL1Manager:
    """DramL1Manager wrapper emulating a concurrent evictor, deterministically.

    After every delegated call returns, it attempts to evict ``target_key``
    via the public ``delete`` API, which succeeds only while the key holds no
    read or write lock. The evictor stops after its first success.
    """

    def __init__(self, inner: DramL1Manager, target_key: ObjectKey) -> None:
        self._inner = inner
        self._target_key = target_key
        self._evicted = False
        self.eviction_attempts: list[tuple[str, L1Error]] = []

    def _run_evictor(self, after_call: str) -> None:
        if self._evicted:
            return
        result = self._inner.delete([self._target_key])[self._target_key]
        self.eviction_attempts.append((after_call, result))
        if result == L1Error.SUCCESS:
            self._evicted = True

    def __getattr__(self, name: str):
        attr = getattr(self._inner, name)
        # Listeners and memory tags are controller lifecycle operations,
        # and the usage reads are admission bookkeeping made before the
        # request locks anything: neither is a request-path call for the
        # evictor to race with.
        if not callable(attr) or name in _NOT_RACED_L1_CALLS:
            return attr

        def wrapped(*args, **kwargs):
            result = attr(*args, **kwargs)
            self._run_evictor(name)
            return result

        return wrapped


class TestReservationFailures:
    @pytest.mark.parametrize(
        ("fetching_policy", "expected_rows"),
        [
            ("full", [[0, 1, 2], []]),
            ("whole_chunk", [[], []]),
            ("prefix", [[], []]),
        ],
    )
    def test_out_of_memory_row_is_dropped(self, fetching_policy, expected_rows):
        """An L1 with room for one row's buffers but not two leaks nothing.
        Under "prefix" the unreserved row empties the servable prefix; under
        "full" rows are independent, so the reserved row is still a hit; under
        "whole_chunk" a chunk counts only when every row loads, so the
        whole-column trim releases the reserved row too."""
        layout = make_layout()
        object_bytes = 100 * 2 * 512 * 2
        l1_manager = DramL1Manager(
            make_l1_config(size_in_bytes=object_bytes * 4 + 65536, use_lazy=False)
        )
        adapter = make_adapter()
        rows = [
            make_group([make_object_key(i, gid=0) for i in range(3)], gid=0),
            make_group([make_object_key(i, gid=1) for i in range(3)], gid=1),
        ]
        all_keys = rows[0].keys + rows[1].keys
        store_keys_in_l2(adapter, all_keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        try:
            req_id = ctrl.submit_prefetch_request(
                make_spec(rows, fetching_policy=fetching_policy)
            )
            result = wait_for_result(ctrl, req_id, timeout=10.0)

            assert [row_bits(result, 0), row_bits(result, 1)] == expected_rows
            # Every cell is reported found: it did not fit, it was not evicted.
            assert result is not None and result.found_cells is not None
            assert [row.get_indices_list() for row in result.found_cells] == [
                [0, 1, 2],
                [0, 1, 2],
            ]
            held = [
                rows[r].keys[c] for r, cols in enumerate(expected_rows) for c in cols
            ]
            if held:
                assert_read_locked(l1_manager, held)
            assert_absent(l1_manager, [k for k in all_keys if k not in held])
            assert l1_manager.get_staging_memory_usage() == 0
            assert_l2_unlocked(adapter)
            if held:
                l1_manager.finish_read(held)
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    def test_out_of_memory_trims_to_whole_columns(self):
        """Under ``"whole_chunk"`` the shortfall keeps only columns
        complete in every row. Batched reservation is all-or-nothing per
        row, so a row that cannot fully reserve empties the whole-column
        set; the released chunks stay loadable (found, no locks held)."""
        layout = make_layout()
        object_bytes = 100 * 2 * 512 * 2
        l1_manager = DramL1Manager(
            make_l1_config(size_in_bytes=object_bytes * 4 + 65536, use_lazy=False)
        )
        adapter = make_adapter()
        rows = [
            make_group([make_object_key(i, gid=0) for i in range(3)], gid=0),
            make_group([make_object_key(i, gid=1) for i in range(3)], gid=1),
        ]
        all_keys = rows[0].keys + rows[1].keys
        store_keys_in_l2(adapter, all_keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        try:
            req_id = ctrl.submit_prefetch_request(
                make_spec(rows, fetching_policy="whole_chunk")
            )
            result = wait_for_result(ctrl, req_id, timeout=10.0)

            assert [row_bits(result, 0), row_bits(result, 1)] == [[], []]
            # Capacity-dropped columns are still reported found -- absent
            # would mean evicted.
            assert result is not None and result.found_cells is not None
            assert [row.get_indices_list() for row in result.found_cells] == [
                [0, 1, 2],
                [0, 1, 2],
            ]
            assert_absent(l1_manager, all_keys)
            assert l1_manager.get_staging_memory_usage() == 0
            assert_l2_unlocked(adapter)
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    def test_out_of_memory_reports_released_l1_cells_as_found(self):
        """Row 0 is in L1 and row 1 only in L2, and row 1 cannot reserve.
        Under ``"whole_chunk"`` no chunk is whole, so row 0's L1 locks are
        released before the request finishes; its cells are still reported
        found, because the chunks exist and only did not fit."""
        layout = make_layout()
        object_bytes = 100 * 2 * 512 * 2
        l1_manager = DramL1Manager(
            make_l1_config(size_in_bytes=object_bytes * 4 + 65536, use_lazy=False)
        )
        adapter = make_adapter()
        rows = [
            make_group([make_object_key(i, gid=0) for i in range(3)], gid=0),
            make_group([make_object_key(i, gid=1) for i in range(3)], gid=1),
        ]
        write_keys_to_l1(l1_manager, rows[0].keys, layout)
        store_keys_in_l2(adapter, rows[1].keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        try:
            req_id = ctrl.submit_prefetch_request(
                make_spec(rows, fetching_policy="whole_chunk")
            )
            result = wait_for_result(ctrl, req_id, timeout=10.0)

            assert [row_bits(result, 0), row_bits(result, 1)] == [[], []]
            assert result is not None and result.found_cells is not None
            assert [row.get_indices_list() for row in result.found_cells] == [
                [0, 1, 2],
                [0, 1, 2],
            ]
            for key in rows[0].keys:
                assert l1_manager.is_key_evictable(key)
            assert_absent(l1_manager, rows[1].keys)
            assert l1_manager.get_staging_memory_usage() == 0
            assert_l2_unlocked(adapter)
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    def test_contended_key_is_served_under_prefix(self, l1_manager):
        """A key another writer admits after the lock pass is still staged
        (``allow_resident``); admission read-locks the resident copy, so
        "prefix" keeps the whole hit instead of stopping before the key."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        staged = l1_manager.reserve_write(
            [keys[1]], is_temporary=[False], layout_desc=layout
        )
        assert staged[keys[1]][0] == L1Error.SUCCESS
        racing_l1 = AdmissionRacingL1Manager(l1_manager, staged_key=keys[1])
        ctrl = make_controller(racing_l1, [adapter])  # type: ignore[arg-type]
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)
        ctrl.stop()

        assert racing_l1.admitted, "the racing writer never interleaved"
        assert row_bits(result) == [0, 1, 2]
        assert_read_locked(l1_manager, keys)
        assert l1_manager.get_staging_memory_usage() == 0
        assert_l2_unlocked(adapter)
        adapter.close()
        l1_manager.finish_read(keys)

    def test_contended_key_is_served_under_full(self, l1_manager):
        """Under "full" the contended key is served as well."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        staged = l1_manager.reserve_write(
            [keys[0]], is_temporary=[False], layout_desc=layout
        )
        assert staged[keys[0]][0] == L1Error.SUCCESS
        racing_l1 = AdmissionRacingL1Manager(l1_manager, staged_key=keys[0])
        ctrl = make_controller(racing_l1, [adapter])  # type: ignore[arg-type]
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, fetching_policy="full")
        )
        result = wait_for_result(ctrl, req_id)
        ctrl.stop()

        assert racing_l1.admitted
        assert row_bits(result) == [0, 1, 2]
        assert_read_locked(l1_manager, keys)
        assert l1_manager.get_staging_memory_usage() == 0
        assert_l2_unlocked(adapter)
        adapter.close()
        l1_manager.finish_read(keys)

    def test_l1_hit_survives_racing_evictor(self, l1_manager):
        """A resident key is locked at lookup, so an evictor cannot remove
        it and the full prefix is retained."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(5)]
        store_keys_in_l2(adapter, keys, layout)
        write_keys_to_l1(l1_manager, [keys[1]], layout)
        racing_l1 = EvictionRacingL1Manager(l1_manager, target_key=keys[1])
        ctrl = make_controller(racing_l1, [adapter])  # type: ignore[arg-type]
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)
        ctrl.stop()
        adapter.close()

        assert racing_l1.eviction_attempts, "evictor never interleaved"
        assert all(err != L1Error.SUCCESS for _, err in racing_l1.eviction_attempts)
        assert row_bits(result) == [0, 1, 2, 3, 4]
        assert_read_locked(l1_manager, keys)
        l1_manager.finish_read(keys)


# =============================================================================
# Runtime adapter add and remove
# =============================================================================


class TestRuntimeAdapters:
    def test_added_adapter_serves_new_requests(self, l1_manager):
        """A request after add_adapter loads from the new adapter."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        ctrl = make_controller(l1_manager, [])
        ctrl.start()
        adapter = make_adapter()
        store_keys_in_l2(adapter, keys, layout)

        ctrl.add_adapter(0, adapter, make_descriptor(0))
        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0, 1, 2]
        assert ctrl.report_status()["num_active_adapters"] == 1
        l1_manager.finish_read(keys)
        ctrl.stop()
        adapter.close()

    def test_remove_waits_for_in_flight_load(self, l1_manager):
        """Draining completes only after the request using the adapter has
        returned its locks, and the request still hits."""
        adapter = make_adapter(bandwidth_gb=0.001)
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        # The lookup has locked the keys on L2: the request now uses the
        # adapter, and the slow load keeps it in use for a while.
        assert wait_for_condition(
            lambda: adapter.debug_get_locked_key_count() == len(keys), timeout=5.0
        )
        done = ctrl.request_remove_adapter(0)
        assert not done.wait(timeout=0.2)
        result = wait_for_result(ctrl, req_id, timeout=30.0)
        assert done.wait(timeout=5.0)

        assert row_bits(result) == [0, 1, 2]
        assert ctrl.report_status()["num_l2_adapters"] == 0
        l1_manager.finish_read(keys)
        ctrl.stop()
        adapter.close()

    def test_draining_adapter_is_not_looked_up(self, l1_manager):
        """After removal a request never routes to the removed adapter."""
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        assert ctrl.request_remove_adapter(0).wait(timeout=5.0)
        req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == []
        assert adapter.debug_get_locked_key_count() == 0
        ctrl.stop()
        adapter.close()

    def test_requests_during_drain_release_their_admission_slot(self, l1_manager):
        """An L1-only request admitted during drain must leave the in-flight
        table, freeing its slot without a later load signal re-finishing it."""
        adapter = make_adapter(bandwidth_gb=0.001)
        layout = make_layout()
        slow_keys = [make_object_key(i) for i in range(20)]
        store_keys_in_l2(adapter, slow_keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        slow = ctrl.submit_prefetch_request(single_row_spec(slow_keys))
        assert wait_for_condition(
            lambda: adapter.debug_get_locked_key_count() == len(slow_keys)
        )
        # The slow load keeps the adapter attached but draining: new
        # requests see no active adapter and complete on L1 alone.
        done = ctrl.request_remove_adapter(0)
        assert not done.wait(timeout=0.2)

        for i in range(3):
            req_id = ctrl.submit_prefetch_request(
                single_row_spec([make_object_key(100 + i)])
            )
            assert row_bits(wait_for_result(ctrl, req_id, timeout=5.0)) == []
            # Publication slightly precedes retirement; allow the controller
            # to finish that step before checking the admission slot.
            assert wait_for_condition(
                lambda: ctrl.report_status()["in_flight_request_count"] == 1
            ), ctrl.report_status()
            assert ctrl.report_status()["pending_queue_size"] == 0
        assert not done.is_set()

        assert row_bits(wait_for_result(ctrl, slow, timeout=30.0)) == list(range(20))
        assert done.wait(timeout=5.0)
        # Retired requests cannot be re-finished and republish consumed results.
        assert ctrl.report_status()["completed_results_count"] == 0
        l1_manager.finish_read(slow_keys)
        ctrl.stop()
        adapter.close()

    def test_double_remove_is_safe(self, l1_manager):
        """Removing an already-removed adapter signals immediately."""
        adapter = make_adapter()
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        assert ctrl.request_remove_adapter(0).wait(timeout=5.0)
        assert ctrl.request_remove_adapter(0).wait(timeout=5.0)
        ctrl.stop()
        adapter.close()


# =============================================================================
# Memory tag filtering
# =============================================================================

DRAM_TAGS = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
CXL_TAGS = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)
LOCAL_STORAGE_TAGS = MemoryTags(MemorySegment.STORAGE, MemoryResidency.LOCAL)
REMOTE_STORAGE_TAGS = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)


class RetaggedL1Manager:
    """DramL1Manager wrapper that reports different memory tags."""

    def __init__(self, inner: DramL1Manager, tags: MemoryTags) -> None:
        self._inner = inner
        self._tags = tags

    def get_memory_tags(self) -> MemoryTags:
        return self._tags

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


class RemoteMockL2Adapter(MockL2Adapter):
    """Mock adapter that reports remote storage tags."""

    def get_memory_tags(self) -> MemoryTags:
        return REMOTE_STORAGE_TAGS


class StalledLookupAdapter(RemoteMockL2Adapter):
    """Remote adapter whose lookups answer only after ``release`` is set,
    like a peer that has not answered yet."""

    def __init__(self, config: MockL2AdapterConfig) -> None:
        super().__init__(config)
        self.release = Event()

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        if not self.release.is_set():
            return None
        return super().query_lookup_and_lock_result(task_id)


def make_dram_cxl_controller(
    dram_l1: DramL1Manager, cxl_inner: DramL1Manager, adapters: list
) -> PrefetchController:
    """Build a controller over a DRAM L1 (index 0) and a CXL-tagged L1
    (index 1); mock adapters bind to the DRAM L1."""
    return PrefetchController(
        l1_managers=[dram_l1, RetaggedL1Manager(cxl_inner, CXL_TAGS)],  # type: ignore[list-item]
        l1_manager_descriptors=[
            L1ManagerDescriptor(index=0, config=make_l1_config()),
            L1ManagerDescriptor(index=1, config=make_l1_config()),
        ],
        l2_adapters=adapters,
        adapter_descriptors=[make_descriptor(i) for i in range(len(adapters))],
        policy=BufferOnlyPrefetchPolicy(),
    )


class TestMemoryTagFiltering:
    def test_disallowed_l1_hits_are_misses_and_stay_unlocked(self, l1_manager):
        """Only allowed L1 managers contribute hits; the others keep no lock."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(2)]
        cxl_inner = DramL1Manager(make_l1_config())
        write_keys_to_l1(l1_manager, keys[:1], layout)
        write_keys_to_l1(cxl_inner, keys[1:], layout)
        ctrl = make_dram_cxl_controller(l1_manager, cxl_inner, [])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(
                keys,
                fetching_policy="full",
                allowed_l1_memory_tags=frozenset({DRAM_TAGS}),
            )
        )
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0]
        assert hit_counts(result) == (1, 0)
        assert cxl_inner.is_key_evictable(keys[1])
        l1_manager.finish_read(keys[:1])
        ctrl.stop()
        cxl_inner.close()

    def test_only_allowed_l2_adapters_are_loaded_from(self, l1_manager):
        """A key held only by a disallowed adapter is a miss."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(2)]
        local = make_adapter()
        remote = RemoteMockL2Adapter(
            MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
        )
        store_keys_in_l2(local, keys[:1], layout)
        store_keys_in_l2(remote, keys[1:], layout)
        ctrl = make_controller(l1_manager, [local, remote])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(
                keys,
                fetching_policy="full",
                allowed_l2_memory_tags=frozenset({LOCAL_STORAGE_TAGS}),
            )
        )
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0]
        assert hit_counts(result) == (0, 1)
        assert_absent(l1_manager, keys[1:])
        assert_l2_unlocked(remote)
        l1_manager.finish_read(keys[:1])
        ctrl.stop()
        local.close()
        remote.close()

    def test_filter_matching_no_adapter_serves_from_l1(self, l1_manager):
        """A non-empty L2 filter that matches no adapter serves L1 only."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(2)]
        adapter = make_adapter()
        write_keys_to_l1(l1_manager, keys[:1], layout)
        store_keys_in_l2(adapter, keys[1:], layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(
                keys, allowed_l2_memory_tags=frozenset({REMOTE_STORAGE_TAGS})
            )
        )
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0]
        assert hit_counts(result) == (1, 0)
        assert_absent(l1_manager, keys[1:])
        l1_manager.finish_read(keys[:1])
        ctrl.stop()
        adapter.close()

    def test_allowed_l2_loads_into_disallowed_affinity_l1(self, l1_manager):
        """L2 loads land in the adapter's affinity L1 even when that L1's
        tags are not allowed."""
        layout = make_layout()
        keys = [make_object_key(0)]
        cxl_inner = DramL1Manager(make_l1_config())
        adapter = make_adapter()
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_dram_cxl_controller(l1_manager, cxl_inner, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, allowed_l1_memory_tags=frozenset({CXL_TAGS}))
        )
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == [0]
        assert hit_counts(result) == (0, 1)
        assert result is not None
        assert result.l1_owners == {keys[0]: l1_manager.l1_manager_id}
        assert_read_locked(l1_manager, keys)
        assert_absent(cxl_inner, keys)
        l1_manager.finish_read(keys)
        ctrl.stop()
        adapter.close()
        cxl_inner.close()

    def test_key_resident_in_disallowed_affinity_l1_is_a_miss(self, l1_manager):
        """A key already resident in a disallowed affinity L1 cannot be
        loaded there again, so it is reported as a miss."""
        layout = make_layout()
        keys = [make_object_key(0)]
        cxl_inner = DramL1Manager(make_l1_config())
        adapter = make_adapter()
        write_keys_to_l1(l1_manager, keys, layout)
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_dram_cxl_controller(l1_manager, cxl_inner, [adapter])
        ctrl.start()

        req_id = ctrl.submit_prefetch_request(
            single_row_spec(keys, allowed_l1_memory_tags=frozenset({CXL_TAGS}))
        )
        result = wait_for_result(ctrl, req_id)

        assert row_bits(result) == []
        assert l1_manager.is_key_evictable(keys[0])
        assert_l2_unlocked(adapter)
        ctrl.stop()
        adapter.close()
        cxl_inner.close()


# =============================================================================
# Shutdown
# =============================================================================


class TestShutdown:
    def test_stop_releases_in_flight_locks(self, l1_manager):
        """Stopping mid-load returns L2 locks and L1 buffers."""
        adapter = make_adapter(bandwidth_gb=0.001)
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()

        ctrl.submit_prefetch_request(single_row_spec(keys))
        # The lookup locks the keys on L2; the slow load then keeps them held.
        assert wait_for_condition(
            lambda: adapter.debug_get_locked_key_count() == len(keys), timeout=5.0
        )
        ctrl.stop()

        assert_l2_unlocked(adapter)
        assert l1_manager.get_staging_memory_usage() == 0
        assert ctrl.report_status()["in_flight_request_count"] == 0
        adapter.close()


# =============================================================================
# Borrowing: an adapter bound to a shadow L1 borrows views instead of copying
# =============================================================================


def make_borrower(
    l1_manager: DramL1Manager, adapter_id: int = 0
) -> tuple[ShadowL1Manager, BorrowingMockL2Adapter]:
    """A borrowing adapter and the configured DRAM shadow L1 it will bind
    views into; the shadow inherits the local L1's lock TTLs."""
    shadow = ShadowL1Manager(
        ShadowL1ManagerConfig(
            tag=f"shadow{adapter_id}",
            read_ttl_seconds=l1_manager.config.read_ttl_seconds,
            write_ttl_seconds=l1_manager.config.write_ttl_seconds,
        )
    )
    return shadow, BorrowingMockL2Adapter(BorrowingMockL2AdapterConfig())


def make_borrowing_controller(
    l1_manager: DramL1Manager,
    adapter: L2AdapterInterface | None,
    shadow: ShadowL1Manager | None,
    config: L2AdapterConfigBase | None = None,
) -> PrefetchController:
    """A controller over one local L1, the shadow if given, and the borrower
    (adapter 0) if given."""
    l1_managers: list[L1ManagerInterface] = [
        m for m in (l1_manager, shadow) if m is not None
    ]
    adapters: list[L2AdapterInterface] = [] if adapter is None else [adapter]
    return PrefetchController(
        l1_managers=l1_managers,
        l1_manager_descriptors=[
            L1ManagerDescriptor(index=m.l1_manager_id, config=m.config)
            for m in l1_managers
        ],
        l2_adapters=adapters,
        adapter_descriptors=[
            L2AdapterDescriptor(
                index=0, config=config or BorrowingMockL2AdapterConfig()
            )
            for _ in adapters
        ],
        policy=DefaultPrefetchPolicy(),
    )


class TestBorrowing:
    def test_registration_refuses_a_borrower_without_a_shadow(self, l1_manager):
        """A borrower is refused at construction and at runtime when no shadow
        L1 of its segment is configured, instead of binding to the L1 that
        owns memory."""
        borrower = BorrowingMockL2Adapter(BorrowingMockL2AdapterConfig())
        borrower_desc = L2AdapterDescriptor(
            index=0, config=BorrowingMockL2AdapterConfig()
        )
        try:
            with pytest.raises(ValueError, match="No L1 has"):
                make_borrowing_controller(l1_manager, borrower, None)
            ctrl = make_controller(l1_manager, [])
            ctrl.start()
            try:
                with pytest.raises(ValueError, match="No L1 has"):
                    ctrl.add_adapter(0, borrower, borrower_desc)
            finally:
                ctrl.stop()
        finally:
            borrower.close()

    def test_runtime_borrower_leaves_once_its_requests_finish(self, l1_manager):
        """A borrower added at runtime borrows into the configured shadow. Its
        removal from the controller completes once no request references it;
        the views readers still hold outlive that, and the storage manager
        waits for them before closing the borrower."""
        shadow, adapter = make_borrower(l1_manager, adapter_id=1)
        layout = make_layout()
        keys = [make_object_key(i) for i in range(2)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_borrowing_controller(l1_manager, None, shadow)
        ctrl.start()
        try:
            ctrl.add_adapter(
                1,
                adapter,
                L2AdapterDescriptor(index=1, config=BorrowingMockL2AdapterConfig()),
            )
            result = wait_for_result(
                ctrl, ctrl.submit_prefetch_request(single_row_spec(keys))
            )
            assert row_bits(result) == [0, 1]
            assert result is not None
            assert result.l1_owners == dict.fromkeys(keys, shadow.l1_manager_id)

            assert ctrl.request_remove_adapter(1).wait(timeout=5.0)
            assert adapter.get_local_borrow_count() == 2
            # The shadow stays but is never a hit source: nothing serves them.
            result = wait_for_result(
                ctrl, ctrl.submit_prefetch_request(single_row_spec(keys))
            )
            assert row_bits(result) == []
            shadow.finish_read(keys)
            assert adapter.get_local_borrow_count() == 0
            assert_l2_unlocked(adapter)
        finally:
            ctrl.stop()
            adapter.close()
            shadow.close()

    def test_failed_load_of_a_borrower_returns_the_reservation(self, l1_manager):
        """A key the borrower reserved but could not bind (its load reports a
        miss) is unlocked at the owner and is not a hit."""
        shadow, adapter = make_borrower(l1_manager)
        keys = [make_object_key(i) for i in range(2)]
        store_keys_in_l2(adapter, keys, make_layout())
        ctrl = make_borrowing_controller(l1_manager, adapter, shadow)
        ctrl.start()
        try:
            adapter.refuse_loads_of.add(keys[1])
            result = wait_for_result(
                ctrl, ctrl.submit_prefetch_request(single_row_spec(keys))
            )
            assert row_bits(result) == [0]
            assert adapter.get_local_borrow_count() == 1
            shadow.finish_read(keys[:1])
            assert_l2_unlocked(adapter)
        finally:
            ctrl.stop()
            adapter.close()
            shadow.close()

    def test_lent_views_are_admitted_into_the_shadow_l1(self, l1_manager):
        """Borrowed keys hit without allocating in any L1, and their lease
        holds the L2 lock until the last reader finishes."""
        shadow, adapter = make_borrower(l1_manager)
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_borrowing_controller(l1_manager, adapter, shadow)
        ctrl.start()
        try:
            result = wait_for_result(
                ctrl, ctrl.submit_prefetch_request(single_row_spec(keys))
            )
            assert row_bits(result) == [0, 1, 2]
            assert result is not None
            assert result.l1_owners == dict.fromkeys(keys, shadow.l1_manager_id)
            assert l1_manager.get_memory_usage()[0] == 0
            assert_absent(l1_manager, keys)
            reads = shadow.unsafe_read(keys)
            assert all(reads[key][0] == L1Error.SUCCESS for key in keys)
            assert adapter.debug_get_locked_key_count() == len(keys)
            shadow.finish_read(keys)
            assert_l2_unlocked(adapter)
        finally:
            ctrl.stop()
            adapter.close()
            shadow.close()

    def test_concurrent_borrows_of_one_key_both_hit(self, l1_manager):
        """Two LOCK prefetches whose lookups of one hot key are outstanding
        together both hit: the second request is admitted while the first is
        still looking up (a shadow L1 has no capacity to gate on), and the
        first borrower's unlock must not return the second one's reservation.
        The resident view adopts the second lease and serves both readers
        under one peer lock."""
        shadow, adapter = make_borrower(l1_manager)
        key = make_object_key(0)
        store_keys_in_l2(adapter, [key], make_layout())
        ctrl = make_borrowing_controller(l1_manager, adapter, shadow)
        ctrl.start()
        try:
            adapter.hold_lookups = True
            first = ctrl.submit_prefetch_request(single_row_spec([key]))
            second = ctrl.submit_prefetch_request(single_row_spec([key]))
            deadline = time.monotonic() + 5.0
            while adapter.lookup_count < 2 and time.monotonic() < deadline:
                time.sleep(0.02)
            assert adapter.lookup_count == 2
            adapter.release_lookups()
            results = [wait_for_result(ctrl, first), wait_for_result(ctrl, second)]
            assert [row_bits(r) for r in results] == [[0], [0]]
            assert adapter.debug_get_locked_key_count() == 1
            assert shadow.finish_read([key], read_locks=2)[key] == L1Error.SUCCESS
            assert_l2_unlocked(adapter)
        finally:
            ctrl.stop()
            adapter.close()
            shadow.close()

    @pytest.mark.parametrize("lock_mode", list(PrefetchLockMode))
    def test_one_file_adapter_borrows_now_and_copies_for_later(
        self, l1_manager, tmp_path, lock_mode
    ):
        """With a DRAM and a file shadow L1, LOCK borrows the file, which is
        not deleted until its reader finishes; NO_LOCK loads it into DRAM."""
        shadow = ShadowL1Manager(
            ShadowL1ManagerConfig(tag="fs", segment=MemorySegment.STORAGE)
        )
        config = FSNativeL2AdapterConfig(str(tmp_path))
        adapter = create_l2_adapter(config)
        key = make_object_key(0)
        layout = make_layout()
        path = tmp_path / encode_fs_filename(key)
        path.write_bytes(bytes(layout.shapes[0].numel() * layout.dtypes[0].itemsize))
        ctrl = make_borrowing_controller(l1_manager, adapter, shadow, config)
        ctrl.start()
        try:
            result = wait_for_result(
                ctrl,
                ctrl.submit_prefetch_request(
                    single_row_spec([key], lock_mode=lock_mode)
                ),
            )
            assert result is not None and row_bits(result) == [0]
            if lock_mode == PrefetchLockMode.NO_LOCK:
                assert l1_manager.reserve_read([key])[key][0] == L1Error.SUCCESS
                l1_manager.finish_read([key])
                l1_manager.delete([key])
            else:
                assert result.l1_owners == {key: shadow.l1_manager_id}
                assert_absent(l1_manager, [key])
                view = shadow.unsafe_read([key])[key][1]
                assert isinstance(view, BorrowedMemoryObj)
                assert view.source == f"file://{path}"
                adapter.delete([key])
                assert path.exists()
                shadow.finish_read([key])
            adapter.delete([key])
            assert not path.exists()
        finally:
            ctrl.stop()
            adapter.close()
            shadow.close()

    def test_warm_prefetch_skips_borrower_and_shadow_l1(self, l1_manager):
        """A NO_LOCK prefetch neither looks up a borrower (a borrowed view cannot
        outlive its read locks, so it would be a false hit) nor reads a shadow
        L1; a LOCK prefetch borrows afresh even for a key already resident,
        instead of hitting the shadow."""
        shadow, adapter = make_borrower(l1_manager)
        key = make_object_key(0)
        store_keys_in_l2(adapter, [key], make_layout())
        ctrl = make_borrowing_controller(l1_manager, adapter, shadow)
        ctrl.start()
        try:
            warm = wait_for_result(
                ctrl,
                ctrl.submit_prefetch_request(
                    single_row_spec([key], lock_mode=PrefetchLockMode.NO_LOCK)
                ),
            )
            assert row_bits(warm) == []
            assert adapter.lookup_count == 0
            assert_l2_unlocked(adapter)

            for expected_lookups in (1, 2):
                hit = wait_for_result(
                    ctrl, ctrl.submit_prefetch_request(single_row_spec([key]))
                )
                assert row_bits(hit) == [0]
                assert adapter.lookup_count == expected_lookups
            assert adapter.debug_get_locked_key_count() == 1
            shadow.finish_read([key], read_locks=2)
            assert_l2_unlocked(adapter)
        finally:
            ctrl.stop()
            adapter.close()
            shadow.close()


# =============================================================================
# P2P: one failing peer among several
# =============================================================================


class _PeerFuture:
    """A peer RPC reply: resolved with a value or error, or never (``pending``)."""

    def __init__(
        self, value: object = None, exc: Exception | None = None, pending: bool = False
    ) -> None:
        self._value, self._exc, self._pending = value, exc, pending

    def result(self, timeout: float | None = None) -> object:
        if self._exc is not None:
            raise self._exc
        return self._value

    def add_done_callback(self, fn) -> None:
        if not self._pending:
            fn(self)


def _peer_client(behavior: str, num_keys: int) -> MagicMock:
    """A peer request client that ``holds`` the keys, or fails in one way."""
    client = MagicMock()
    failure = RuntimeError("peer failed")
    if behavior == "never_acks":
        client.p2p_lookup_and_lock.return_value = _PeerFuture(pending=True)
    elif behavior == "ack_fails":
        client.p2p_lookup_and_lock.return_value = _PeerFuture(exc=failure)
    else:
        client.p2p_lookup_and_lock.return_value = _PeerFuture(value=7)
    if behavior == "query_fails":
        client.p2p_query_lookup_results.return_value = _PeerFuture(exc=failure)
    else:
        client.p2p_query_lookup_results.return_value = _PeerFuture(
            value=[TransferChannelAddress(offset=i, size=1) for i in range(num_keys)]
        )
    client.p2p_unlock_objects.return_value = _PeerFuture()
    return client


@contextmanager
def _p2p_peers(
    behaviors: list[str], num_keys: int
) -> Iterator[tuple[list[P2PL2Adapter], list[MagicMock]]]:
    """P2P adapters over fake peers, with the peers' request clients; the
    real periodic notifier pulses their fds, as in a server. Reads complete
    at once and succeed."""
    clients = [_peer_client(b, num_keys) for b in behaviors]
    tc_client = MagicMock()
    tc_client.submit_read.return_value = 1
    tc_client.query_status.return_value = MagicMock(
        is_finished=MagicMock(return_value=True), succeeded_mask=[True] * num_keys
    )
    tc_ctx = MagicMock()
    tc_ctx.get_transfer_channel_client.return_value = tc_client
    tc_ctx.get_transfer_channel_address.side_effect = lambda pairs: [
        TransferChannelAddress(offset=o, size=n) for o, n in pairs
    ]
    adapters = []
    with (
        patch.object(p2p_mod, "P2PClient", side_effect=clients),
        patch.object(p2p_mod, "get_transfer_channel_context", return_value=tc_ctx),
    ):
        for i in range(len(behaviors)):
            adapters.append(
                P2PL2Adapter(
                    P2PL2AdapterConfig(
                        peer_mq_server_url=f"grpc://peer{i}:5555",
                        peer_transfer_channel_server_url=f"peer{i}:7600",
                        lookup_timeout_s=30.0,
                    )
                )
            )
    try:
        yield adapters, clients
    finally:
        for adapter in adapters:
            adapter.close()


class TestP2PPeerFailures:
    @pytest.mark.parametrize("behavior", ["never_acks", "ack_fails", "query_fails"])
    def test_a_failing_peer_does_not_lose_a_healthy_peers_hits(
        self, l1_manager, behavior
    ):
        """One peer fails while another holds every key: the request is served
        from the healthy peer, and a peer that never answers costs the RPC
        timeout rather than the 30 s lookup deadline."""
        keys = [make_object_key(i) for i in range(4)]
        with (
            patch.object(p2p_mod, "LOOKUP_RPC_TIMEOUT_S", 0.2),
            _p2p_peers([behavior, "holds"], len(keys)) as (adapters, _),
        ):
            ctrl = make_controller(l1_manager, adapters, DefaultPrefetchPolicy())
            ctrl.start()
            try:
                start = time.monotonic()
                req_id = ctrl.submit_prefetch_request(single_row_spec(keys))
                result = wait_for_result(ctrl, req_id, timeout=5.0)
                elapsed = time.monotonic() - start
            finally:
                ctrl.stop()
        assert row_bits(result) == [0, 1, 2, 3]
        assert elapsed < 2.0

    def test_every_lock_taken_by_replica_peers_is_released(self, l1_manager):
        """Several peers hold the same keys and several requests ask for them
        at once: every request is served, and each peer gets back exactly
        the read locks its lookups took, whether it was read from or not."""
        keys = [make_object_key(i) for i in range(4)]
        num_requests = 3
        with _p2p_peers(["holds", "holds", "holds"], len(keys)) as (adapters, clients):
            ctrl = make_controller(l1_manager, adapters, DefaultPrefetchPolicy())
            ctrl.start()
            try:
                req_ids = [
                    ctrl.submit_prefetch_request(single_row_spec(keys))
                    for _ in range(num_requests)
                ]
                results = [wait_for_result(ctrl, r, timeout=5.0) for r in req_ids]
            finally:
                ctrl.stop()
        assert all(row_bits(r) == [0, 1, 2, 3] for r in results)
        for client in clients:
            # Each answered query read-locked every key on that peer.
            locked = client.p2p_query_lookup_results.call_count * len(keys)
            unlocked = sum(
                len(call.args[0]) for call in client.p2p_unlock_objects.call_args_list
            )
            assert locked == num_requests * len(keys)
            assert unlocked == locked


# =============================================================================
# Prefetch-locked bytes in the watermark, prefetch priority
# =============================================================================

OBJECT_BYTES = 100 * 2 * 512 * 2


def make_budget_l1(num_objects: int = 16) -> DramL1Manager:
    """A non-lazy L1 that holds exactly ``num_objects`` test objects."""
    return DramL1Manager(
        make_l1_config(size_in_bytes=OBJECT_BYTES * num_objects + 65536, use_lazy=False)
    )


def watermark_for(l1_manager: DramL1Manager, num_objects: float) -> float:
    """The in-flight watermark whose budget is ``num_objects`` test objects."""
    _used, total = l1_manager.get_memory_usage()
    return OBJECT_BYTES * num_objects / total


class TestPrefetchLockedBudget:
    @pytest.mark.parametrize(
        "priority, queue",
        [
            (PrefetchPriority.NORMAL, "pending_queue_size"),
            (PrefetchPriority.HIGH, "high_priority_queue_size"),
        ],
    )
    def test_unconsumed_loads_hold_back_new_requests(
        self, monkeypatch, priority, queue
    ):
        """Loaded-but-unconsumed objects count against the watermark:
        once they fill it, a new request waits with nothing in flight, and it
        starts as soon as the earlier reader releases its objects."""
        # The release itself must wake the queue, independently of the
        # periodic retry used for silent read-TTL expiry.
        monkeypatch.setattr(
            "lmcache.v1.distributed.storage_controllers.prefetch_controller."
            "PREFETCH_LOOP_POLL_TIMEOUT_MS",
            60_000,
        )
        l1_manager = make_budget_l1()
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(6)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(
            l1_manager,
            [adapter],
            inflight_watermark=watermark_for(l1_manager, 5.5),
        )
        ctrl.start()
        try:
            first = wait_for_result(
                ctrl, ctrl.submit_prefetch_request(single_row_spec(keys[0:2]))
            )
            second = wait_for_result(
                ctrl, ctrl.submit_prefetch_request(single_row_spec(keys[2:4]))
            )
            assert row_bits(first) == [0, 1] and row_bits(second) == [0, 1]
            assert l1_manager.get_prefetch_locked_bytes() == 4 * OBJECT_BYTES

            third_id = ctrl.submit_prefetch_request(
                single_row_spec(keys[4:6], priority=priority)
            )
            assert wait_for_condition(lambda: ctrl.report_status()[queue] == 1), (
                ctrl.report_status()
            )
            assert ctrl.report_status()["in_flight_request_count"] == 0
            assert ctrl.query_prefetch_result(third_id) is None

            l1_manager.finish_read(keys[0:2])
            third = wait_for_result(ctrl, third_id)
            assert row_bits(third) == [0, 1]
            l1_manager.finish_read(keys[2:6])
            assert l1_manager.get_prefetch_locked_bytes() == 0
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    def test_l1_hits_are_charged_until_released(self, l1_manager):
        """L1 hits stay pinned for the request like loads from L2, so they
        count until the reader releases them."""
        layout = make_layout()
        keys = [make_object_key(i) for i in range(3)]
        write_keys_to_l1(l1_manager, keys, layout)
        adapter = make_adapter()
        ctrl = make_controller(l1_manager, [adapter])
        ctrl.start()
        try:
            result = wait_for_result(
                ctrl, ctrl.submit_prefetch_request(single_row_spec(keys))
            )
            assert hit_counts(result) == (3, 0)
            assert l1_manager.get_prefetch_locked_bytes() == 3 * OBJECT_BYTES
            l1_manager.finish_read(keys)
            assert l1_manager.get_prefetch_locked_bytes() == 0
        finally:
            ctrl.stop()
            adapter.close()

    def test_held_bytes_do_not_hold_back_the_next_leg(self, monkeypatch):
        """The second leg of a lookup starts although the objects its first
        leg holds, plus its own, exceed the watermark."""
        # No periodic retry: the request must start on its own submission.
        monkeypatch.setattr(
            "lmcache.v1.distributed.storage_controllers.prefetch_controller."
            "PREFETCH_LOOP_POLL_TIMEOUT_MS",
            60_000,
        )
        l1_manager = make_budget_l1()
        adapter = make_adapter()
        layout = make_layout()
        keys = [make_object_key(i) for i in range(6)]
        store_keys_in_l2(adapter, keys, layout)
        ctrl = make_controller(
            l1_manager,
            [adapter],
            inflight_watermark=watermark_for(l1_manager, 5.5),
        )
        ctrl.start()
        try:
            first = wait_for_result(
                ctrl, ctrl.submit_prefetch_request(single_row_spec(keys[0:4]))
            )
            assert row_bits(first) == [0, 1, 2, 3]
            held_bytes = l1_manager.get_prefetch_locked_bytes()
            assert held_bytes == 4 * OBJECT_BYTES

            # 4 objects held + 2 requested > the 5.5 budget.
            second = wait_for_result(
                ctrl,
                ctrl.submit_prefetch_request(
                    single_row_spec(
                        keys[4:6],
                        priority=PrefetchPriority.HIGH,
                        held_bytes=held_bytes,
                    )
                ),
            )
            assert row_bits(second) == [0, 1]
            l1_manager.finish_read(keys)
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()

    def test_high_priority_starts_ahead_of_waiting_normal_request(self):
        """A HIGH-priority request that fits starts while an earlier NORMAL
        request is still waiting for budget."""
        l1_manager = make_budget_l1()
        adapter = make_adapter()
        layout = make_layout()
        held, new_keys, cont_keys = (
            [make_object_key(i) for i in range(3)],
            [make_object_key(i) for i in range(10, 13)],
            [make_object_key(20)],
        )
        store_keys_in_l2(adapter, held + new_keys + cont_keys, layout)
        ctrl = make_controller(
            l1_manager,
            [adapter],
            inflight_watermark=watermark_for(l1_manager, 5.5),
        )
        ctrl.start()
        try:
            assert row_bits(
                wait_for_result(
                    ctrl, ctrl.submit_prefetch_request(single_row_spec(held))
                )
            ) == [0, 1, 2]
            new_id = ctrl.submit_prefetch_request(single_row_spec(new_keys))
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_queue_size"] == 1
            )
            cont_id = ctrl.submit_prefetch_request(
                single_row_spec(cont_keys, priority=PrefetchPriority.HIGH)
            )
            assert row_bits(wait_for_result(ctrl, cont_id)) == [0]
            assert ctrl.report_status()["pending_queue_size"] == 1
            assert ctrl.query_prefetch_result(new_id) is None

            l1_manager.finish_read(held + cont_keys)
            assert row_bits(wait_for_result(ctrl, new_id)) == [0, 1, 2]
            l1_manager.finish_read(new_keys)
        finally:
            ctrl.stop()
            adapter.close()
            l1_manager.close()
