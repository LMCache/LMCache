# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for StorageManager.
"""

# Standard
import dataclasses
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchLockMode,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdaptersConfig,
)
from lmcache.v1.distributed.l2_adapters.fs_native_l2_adapter import (
    FSNativeL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBusConfig, init_event_bus
from tests.v1.distributed.utils import (
    should_use_lazy_alloc,
    single_row_spec,
)

if not torch_dev.is_available():
    pytest.skip(
        f"Requires available {torch_device_type} runtime",
        allow_module_level=True,
    )

try:
    # First Party
    from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
except ImportError:
    # Skip tests if L1Manager cannot be imported
    pytest.skip(
        "Skipping because StorageManager cannot be imported", allow_module_level=True
    )


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def basic_memory_config():
    """Create a basic L1MemoryManagerConfig for testing."""
    return L1MemoryManagerConfig(
        size_in_bytes=128 * 1024 * 1024,  # 128MB
        use_lazy=should_use_lazy_alloc(),
        init_size_in_bytes=64 * 1024 * 1024,  # 64MB
        align_bytes=0x1000,  # 4KB
    )


@pytest.fixture
def small_memory_config():
    """Create a small L1MemoryManagerConfig to test memory exhaustion."""
    return L1MemoryManagerConfig(
        size_in_bytes=64 * 1024 * 1024,  # 64MB
        use_lazy=should_use_lazy_alloc(),
        init_size_in_bytes=64 * 1024 * 1024,  # 64MB
        align_bytes=0x1000,
    )


@pytest.fixture
def basic_l1_config(basic_memory_config):
    """Create a basic L1ManagerConfig for testing."""
    return L1ManagerConfig(
        memory_config=basic_memory_config,
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )


@pytest.fixture
def small_l1_config(small_memory_config):
    """Create a small L1ManagerConfig to test memory exhaustion."""
    return L1ManagerConfig(
        memory_config=small_memory_config,
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )


@pytest.fixture
def basic_storage_manager_config(basic_l1_config):
    """Create a basic StorageManagerConfig for testing"""
    return StorageManagerConfig(
        l1_manager_config=basic_l1_config,
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
        ),
    )


@pytest.fixture
def small_storage_manager_config(small_l1_config):
    """Create a small StorageManagerConfig to test memory exhaustion."""
    return StorageManagerConfig(
        l1_manager_config=small_l1_config,
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
        ),
    )


@pytest.fixture
def basic_layout():
    """Create a basic MemoryLayoutDesc for testing."""
    return MemoryLayoutDesc(
        shapes=[torch.Size([100, 2, 512])],
        dtypes=[torch.bfloat16],
    )


@pytest.fixture
def large_layout():
    """Create a large MemoryLayoutDesc that will exhaust small memory.

    Each allocation is 8MB (2M elements * 4 bytes).
    """
    return MemoryLayoutDesc(
        shapes=[torch.Size([2048, 1024])],  # 2M elements * 4 bytes = 8MB
        dtypes=[torch.float32],
    )


def make_object_key(chunk_hash: int, model_name: str = "test_model", kv_rank: int = 0):
    """Helper to create ObjectKey instances."""
    hash_bytes = ObjectKey.IntHash2Bytes(chunk_hash)
    return ObjectKey(chunk_hash=hash_bytes, model_name=model_name, kv_rank=kv_rank)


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


def wait_for_prefetch_status(
    sm: StorageManager,
    handle,
    timeout: float = 10.0,
    poll_interval: float = 0.05,
) -> int | None:
    """Poll query_prefetch_status until it returns a non-None value.

    Returns the contiguous prefix-hit count (``count_leading_ones``) of the
    found bitmap, matching the dense semantics these tests assert on.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = sm.query_prefetch_status(handle)
        if result is not None:
            return result.hit_cells[0].count_leading_ones()
        time.sleep(poll_interval)
    return None


def write_keys_and_wait_for_l2(
    sm: StorageManager,
    keys: list[ObjectKey],
    layout: MemoryLayoutDesc,
) -> None:
    """Write keys to L1 and wait for the L2 store to release its L1 locks."""
    ret = sm.reserve_write(keys, layout)
    assert len(ret) == len(keys)
    sm.finish_write(list(ret), l1_owners_of(ret))

    adapter = sm._l2_adapters[0]
    ok = wait_for_condition(
        lambda: all(
            adapter.debug_has_key(key)  # type: ignore[attr-defined]
            and sm.l1_managers()[0].is_key_evictable(key)
            for key in keys
        ),
        timeout=10.0,
    )
    assert ok, "Keys should be stored in L2 and unlocked by StoreController"


def wait_for_sparse_found(
    sm: StorageManager,
    handle,
    timeout: float = 10.0,
    poll_interval: float = 0.05,
) -> set[int] | None:
    """Poll query_prefetch_status; return the found-key index set.

    For SPARSE prefetches the result bitmap is gap-tolerant, so callers read
    the full set via ``get_indices_list`` rather than ``count_leading_ones``.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        result = sm.query_prefetch_status(handle)
        if result is not None:
            return set(result.hit_cells[0].get_indices_list())
        time.sleep(poll_interval)
    return None


# =============================================================================
# Tests
# =============================================================================


class TestStorageManagerBasic:
    """Tests for basic functionality of StorageManager."""

    def test_basic_reserve_write(self, basic_storage_manager_config, basic_layout):
        """Test basic reserve and write functionality."""
        storage_manager = StorageManager(basic_storage_manager_config)

        object_key = make_object_key(chunk_hash=12345)

        # Reserve space for the object
        ret = storage_manager.reserve_write([object_key], basic_layout)
        assert object_key in ret
        assert ret[object_key] is not None

        # Should not have any error
        storage_manager.finish_write(list(ret), l1_owners_of(ret))

        storage_manager.close()

    def test_reserve_write_multiple_keys(
        self, basic_storage_manager_config, basic_layout
    ):
        """Test reserve_write with multiple keys."""
        storage_manager = StorageManager(basic_storage_manager_config)

        keys = [make_object_key(i) for i in range(5)]

        ret = storage_manager.reserve_write(keys, basic_layout)

        # All keys should be allocated
        assert len(ret) == len(keys)
        for key in keys:
            assert key in ret
            assert ret[key] is not None

        storage_manager.close()

    def test_reserve_write_oom(self, small_storage_manager_config, large_layout):
        """Test reserve_write raises L1Error on out-of-memory."""
        storage_manager = StorageManager(small_storage_manager_config)

        keys = [make_object_key(i) for i in range(20)]

        ret = storage_manager.reserve_write(keys, large_layout)

        # At least some of the keys could be allocated
        assert len(ret) < len(keys)

        # If some keys were allocated, they should not be None
        for key, obj in ret.items():
            assert obj is not None

        storage_manager.close()

    def test_basic_prefetch(self, basic_storage_manager_config, basic_layout):
        """Test basic prefetch functionality."""
        storage_manager = StorageManager(basic_storage_manager_config)

        object_keys = [make_object_key(i) for i in range(5)]

        # Write keys into storage manager
        ret = storage_manager.reserve_write(object_keys, basic_layout)
        for key in object_keys:
            assert key in ret
            assert ret[key] is not None
        storage_manager.finish_write(list(ret), l1_owners_of(ret))

        # Prefetch all the objects
        handle = storage_manager.submit_prefetch_task(
            single_row_spec(object_keys, basic_layout)
        )

        hit_count = (
            storage_manager.query_prefetch_status(handle)
            .hit_cells[0]
            .count_leading_ones()
        )
        assert hit_count is not None
        assert hit_count == len(object_keys)

        storage_manager.close()

    def test_prefetch_partial_prefix_hits(
        self, basic_storage_manager_config, basic_layout
    ):
        """Test prefetch with partial hits."""
        # 5 keys: 0, 1, 3, 4 are written, 2 is missing
        storage_manager = StorageManager(basic_storage_manager_config)

        object_keys = [make_object_key(i) for i in range(5)]

        # Write only some keys into storage manager
        keys_to_write = [object_keys[0], object_keys[1], object_keys[3], object_keys[4]]
        ret = storage_manager.reserve_write(keys_to_write, basic_layout)
        for key in keys_to_write:
            assert key in ret
            assert ret[key] is not None
        storage_manager.finish_write(list(ret), l1_owners_of(ret))

        # Prefetch all the objects
        handle = storage_manager.submit_prefetch_task(
            single_row_spec(object_keys, basic_layout)
        )

        hit_count = (
            storage_manager.query_prefetch_status(handle)
            .hit_cells[0]
            .count_leading_ones()
        )
        assert hit_count is not None
        assert hit_count == 2  # Only 2 keys were written

        # The last 2 keys should be unlocked (deletable)
        assert storage_manager.delete_l1_keys(object_keys[3:]) == (2, 0)

        storage_manager.close()

    def test_read_prefetched_basic(self, basic_storage_manager_config, basic_layout):
        """Test reading prefetched objects."""
        storage_manager = StorageManager(basic_storage_manager_config)

        object_keys = [make_object_key(i) for i in range(3)]

        # Write keys into storage manager
        ret = storage_manager.reserve_write(object_keys, basic_layout)
        for key in object_keys:
            assert key in ret
            assert ret[key] is not None
        storage_manager.finish_write(list(ret), l1_owners_of(ret))

        # Prefetch all the objects
        handle = storage_manager.submit_prefetch_task(
            single_row_spec(object_keys, basic_layout)
        )

        hit_count = (
            storage_manager.query_prefetch_status(handle)
            .hit_cells[0]
            .count_leading_ones()
        )
        assert hit_count is not None
        assert hit_count == len(object_keys)

        # Read the prefetched objects
        with storage_manager.read_prefetched_results(object_keys) as retrieved_objects:
            assert retrieved_objects is not None
            assert len(retrieved_objects) == len(object_keys)

        # Finish reading
        storage_manager.finish_read_prefetched(object_keys)

        # Now the objects should be unlocked again
        assert storage_manager.delete_l1_keys(object_keys) == (len(object_keys), 0)

        storage_manager.close()

    def test_read_prefetched_not_found(
        self, basic_storage_manager_config, basic_layout
    ):
        """Test reading prefetched objects that were not found."""
        storage_manager = StorageManager(basic_storage_manager_config)

        object_keys = [make_object_key(i) for i in range(5)]

        # Write all objects into storage manager
        ret = storage_manager.reserve_write(object_keys, basic_layout)
        for key in object_keys:
            assert key in ret
            assert ret[key] is not None
        storage_manager.finish_write(list(ret), l1_owners_of(ret))

        # Prefetch objects except the first one
        handle = storage_manager.submit_prefetch_task(
            single_row_spec(object_keys[1:], basic_layout)
        )
        hit_count = (
            storage_manager.query_prefetch_status(handle)
            .hit_cells[0]
            .count_leading_ones()
        )
        assert hit_count is not None
        assert hit_count == len(object_keys) - 1

        # Attempt to read all the objects, should get None
        with storage_manager.read_prefetched_results(object_keys) as retrieved_objects:
            assert retrieved_objects is None

        # Remaining 4 objects should be unlocked (i.e., no dangling read locks)
        assert storage_manager.delete_l1_keys(object_keys[1:]) == (4, 0)
        storage_manager.close()


@pytest.mark.parametrize("task_age_ttls", [0, 1], ids=["fresh", "past_read_ttl"])
def test_abandon_prefetch_task_hands_over_unexpired_locks(
    basic_storage_manager_config, basic_l1_config, basic_layout, task_age_ttls
):
    """An abandoned finished task loses its result and hands its read locks
    to the caller, unless it is older than the read-lock TTL: such a lock may
    belong to a later reader."""
    sm = StorageManager(basic_storage_manager_config)
    keys = [make_object_key(i) for i in range(3)]
    ret = sm.reserve_write(keys, basic_layout)
    sm.finish_write(list(ret), l1_owners_of(ret))
    handle = sm.submit_prefetch_task(single_row_spec(keys, basic_layout))
    task_age = task_age_ttls * basic_l1_config.read_ttl_seconds

    l1_owners = sm.abandon_prefetch_task(
        dataclasses.replace(handle, submit_time=handle.submit_time - task_age)
    )

    assert set(l1_owners) == (set() if task_age_ttls else set(keys))
    assert sm.query_prefetch_status(handle) is None
    assert sm.delete_l1_keys(keys) == (0, len(keys))
    sm.close()


# =============================================================================
# Tests for multi-reader (count / num_readers) support
# =============================================================================


class TestStorageManagerMultiReader:
    """Tests for the num_readers / count parameters.

    These parameters allow multiple workers (e.g. MLA with
    TP > 1) to each hold an independent read lock on the same
    prefetched object.
    """

    def test_prefetch_with_multiple_readers(
        self, basic_storage_manager_config, basic_layout
    ):
        """submit_prefetch_task(num_kv_readers=N) acquires N locks."""
        sm = StorageManager(basic_storage_manager_config)
        keys = [make_object_key(i) for i in range(3)]

        # Write keys
        ret = sm.reserve_write(keys, basic_layout)
        assert len(ret) == len(keys)
        sm.finish_write(list(ret), l1_owners_of(ret))

        num_kv_readers = 3
        handle = sm.submit_prefetch_task(
            single_row_spec(keys, basic_layout, num_kv_readers=num_kv_readers)
        )
        hit = sm.query_prefetch_status(handle).hit_cells[0].count_leading_ones()
        assert hit == len(keys)

        # Release the whole reservation
        sm.finish_read_prefetched(keys, read_locks=num_kv_readers)

        # All locks released -> objects writable again
        assert sm.delete_l1_keys(keys) == (len(keys), 0)

        sm.close()

    def test_finish_read_prefetched_partial_read_locks(
        self, basic_storage_manager_config, basic_layout
    ):
        """Partial read-lock release leaves locks held."""
        sm = StorageManager(basic_storage_manager_config)
        keys = [make_object_key(i) for i in range(2)]

        ret = sm.reserve_write(keys, basic_layout)
        sm.finish_write(list(ret), l1_owners_of(ret))

        num_kv_readers = 4
        handle = sm.submit_prefetch_task(
            single_row_spec(keys, basic_layout, num_kv_readers=num_kv_readers)
        )
        hit = sm.query_prefetch_status(handle).hit_cells[0].count_leading_ones()
        assert hit == len(keys)

        # Release 2 of 4 read locks
        sm.finish_read_prefetched(keys, read_locks=2)

        # Objects should still be locked (2 locks remain)
        assert sm.delete_l1_keys(keys) == (0, len(keys))

        # Release the remaining 2 read locks
        sm.finish_read_prefetched(keys, read_locks=2)

        # Now writable
        assert sm.delete_l1_keys(keys) == (len(keys), 0)

        sm.close()

    def test_prefetch_skipped_keys_released_with_extra(
        self, basic_storage_manager_config, basic_layout
    ):
        """Non-prefix L1 hits are released with correct extra.

        Keys {0,1,3,4} exist, key 2 is missing.  The prefix
        hits are {0,1}; keys {3,4} must have their N locks
        released to avoid dangling locks.
        """
        sm = StorageManager(basic_storage_manager_config)
        all_keys = [make_object_key(i) for i in range(5)]
        existing = [all_keys[i] for i in [0, 1, 3, 4]]

        ret = sm.reserve_write(existing, basic_layout)
        sm.finish_write(list(ret), l1_owners_of(ret))

        num_kv_readers = 2
        handle = sm.submit_prefetch_task(
            single_row_spec(all_keys, basic_layout, num_kv_readers=num_kv_readers)
        )
        hit = sm.query_prefetch_status(handle).hit_cells[0].count_leading_ones()
        # Only prefix {0,1} count as hits
        assert hit is not None
        assert hit == 2

        # Finish the prefix hits
        sm.finish_read_prefetched(all_keys[:2], read_locks=num_kv_readers)

        # Keys {3,4} should be unlocked (skipped locks released)
        assert sm.delete_l1_keys([all_keys[3], all_keys[4]]) == (2, 0)

        sm.close()

    def test_reader_count_default_is_one(
        self, basic_storage_manager_config, basic_layout
    ):
        """The default single-reader spec behaves same as before."""
        sm = StorageManager(basic_storage_manager_config)
        keys = [make_object_key(i) for i in range(3)]

        ret = sm.reserve_write(keys, basic_layout)
        sm.finish_write(list(ret), l1_owners_of(ret))

        handle = sm.submit_prefetch_task(single_row_spec(keys, basic_layout))
        hit = sm.query_prefetch_status(handle).hit_cells[0].count_leading_ones()
        assert hit == len(keys)

        # Single finish is enough
        sm.finish_read_prefetched(keys)

        assert sm.delete_l1_keys(keys) == (len(keys), 0)

        sm.close()


# =============================================================================
# L2 Prefetch Integration Tests
# =============================================================================


@pytest.fixture
def l2_storage_manager_config(basic_l1_config):
    """Create a StorageManagerConfig with one MockL2Adapter."""
    return StorageManagerConfig(
        l1_manager_config=basic_l1_config,
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
        ),
        l2_adapter_config=L2AdaptersConfig(
            adapters=[
                MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0),
            ],
        ),
    )


def test_rows_declare_their_own_reader_count(
    basic_storage_manager_config, basic_layout
):
    """Each row takes its own ``num_kv_readers`` locks: the shared group's
    objects take one lock per worker, the sharded group's one."""
    # First Party
    from lmcache.v1.distributed.api import (
        GroupedObjectKeys,
        ObjectKey,
        PrefetchTaskSpec,
    )

    sm = StorageManager(basic_storage_manager_config)
    shared = [make_object_key(i) for i in range(2)]
    sharded = [
        ObjectKey(
            chunk_hash=ObjectKey.IntHash2Bytes(i),
            model_name="test_model",
            kv_rank=0,
            object_group_id=1,
        )
        for i in range(2)
    ]
    ret = sm.reserve_write(shared + sharded, basic_layout)
    sm.finish_write(list(ret), l1_owners_of(ret))

    handle = sm.submit_prefetch_task(
        PrefetchTaskSpec(
            key_groups=[
                GroupedObjectKeys(
                    keys=shared,
                    object_group_id=0,
                    layout_desc=basic_layout,
                    num_kv_readers=3,
                ),
                GroupedObjectKeys(
                    keys=sharded, object_group_id=1, layout_desc=basic_layout
                ),
            ]
        )
    )
    status = sm.query_prefetch_status(handle)
    assert [cells.count_leading_ones() for cells in status.hit_cells] == [2, 2]

    # The sharded group took the default single lock.
    sm.finish_read_prefetched(sharded, read_locks=1)
    assert sm.delete_l1_keys(sharded) == (2, 0)
    # The shared group took three: one reader leaves two locks held.
    sm.finish_read_prefetched(shared, read_locks=1)
    assert sm.delete_l1_keys(shared) == (0, 2)
    sm.finish_read_prefetched(shared, read_locks=2)
    assert sm.delete_l1_keys(shared) == (2, 0)

    sm.close()


class TestStorageManagerL2Prefetch:
    """Tests for prefetching from L2 through StorageManager."""

    @pytest.mark.parametrize("prefer_backed", [False, True])
    def test_queued_store_eviction_with_real_fs(
        self, tmp_path, basic_l1_config, basic_layout, prefer_backed, monkeypatch
    ):
        """Delay the real store listener to test eviction of a queued write."""
        config = StorageManagerConfig(
            l1_manager_config=basic_l1_config,
            eviction_config=EvictionConfig(
                eviction_policy="LRU",
                trigger_watermark=1.0,
                prefer_l2_backed=prefer_backed,
            ),
            l2_adapter_config=L2AdaptersConfig(
                adapters=[FSNativeL2AdapterConfig(base_path=str(tmp_path))]
            ),
        )
        sm = StorageManager(config)
        release = threading.Event()
        entered = threading.Event()
        try:
            backed, queued = [make_object_key(i) for i in range(2)]
            first = sm.reserve_write([backed], basic_layout)
            sm.finish_write([backed], l1_owners_of(first))
            assert wait_for_condition(
                lambda: (
                    any(p.is_file() for p in tmp_path.rglob("*"))
                    and sm.l1_managers()[0].is_key_evictable(backed)
                ),
                timeout=20.0,
            )
            store = next(iter(sm._store_controllers.values()))
            listener = store._listener
            pop = listener.pop_pending_changes

            def delayed_pop():
                entered.set()
                if not release.wait(timeout=20.0):
                    raise TimeoutError("store listener gate timed out")
                return pop()

            monkeypatch.setattr(listener, "pop_pending_changes", delayed_pop)
            listener.notify()
            assert entered.wait(timeout=10.0)
            second = sm.reserve_write([queued], basic_layout)
            assert list(second) == [queued]
            sm.finish_write([queued], l1_owners_of(second))
            assert store.report_status()["pending_keys_count"] == 1
            manager = sm.l1_managers()[0]
            manager.touch_keys([backed])
            controller = sm._eviction_controllers[0]
            policy = controller._eviction_policy
            expected = backed if prefer_backed else queued
            assert wait_for_condition(
                lambda: (
                    policy.get_eviction_actions(0.5, manager.is_key_evictable)[0].keys
                    == [expected]
                ),
                timeout=10.0,
            )
            action = policy.get_eviction_actions(0.5, manager.is_key_evictable)[0]
            controller.execute_eviction_action(action)
            assert not manager.is_key_evictable(expected)
            release.set()
            if prefer_backed:
                assert wait_for_condition(
                    lambda: len([p for p in tmp_path.rglob("*") if p.is_file()]) == 2,
                    timeout=20.0,
                )
        finally:
            release.set()
            sm.close()

    @pytest.mark.parametrize(
        ("prefer_backed", "withdraw"),
        [(False, None), (True, None), (True, "delete"), (True, "detach")],
    )
    def test_fs_native_backing_changes_l1_victim(
        self, tmp_path, basic_l1_config, basic_layout, prefer_backed, withdraw
    ):
        """A real store completion changes the selected L1 eviction victim."""
        config = StorageManagerConfig(
            l1_manager_config=basic_l1_config,
            eviction_config=EvictionConfig(
                eviction_policy="LRU",
                trigger_watermark=1.0,
                prefer_l2_backed=prefer_backed,
            ),
            l2_adapter_config=L2AdaptersConfig(
                adapters=[FSNativeL2AdapterConfig(base_path=str(tmp_path))]
            ),
        )
        sm = StorageManager(config)
        try:
            pending, backed = [make_object_key(i) for i in range(2)]
            # A temporary object remains in L1 without being sent to L2.
            first = sm.reserve_write([pending], basic_layout, is_temporary=True)
            assert list(first) == [pending]
            sm.finish_write([pending], l1_owners_of(first))
            second = sm.reserve_write([backed], basic_layout)
            assert list(second) == [backed]
            sm.finish_write([backed], l1_owners_of(second))
            assert wait_for_condition(
                lambda: (
                    any(p.is_file() for p in tmp_path.rglob("*"))
                    and sm.l1_managers()[0].is_key_evictable(backed)
                ),
                timeout=20.0,
            )
            # The selected eviction action is not exposed by StorageManager.
            controller = sm._eviction_controllers[0]
            policy = controller._eviction_policy
            manager = sm.l1_managers()[0]

            def selected():
                actions = policy.get_eviction_actions(0.5, manager.is_key_evictable)
                return actions[0].keys if actions else []

            expected = backed if prefer_backed else pending
            assert wait_for_condition(lambda: selected() == [expected], timeout=10.0)
            if withdraw == "delete":
                sm.l2_adapters()[0][1].delete([backed])
                assert not any(p.is_file() for p in tmp_path.rglob("*"))
                expected = pending
                assert wait_for_condition(lambda: selected() == [pending], timeout=10.0)
            elif withdraw == "detach":
                sm.delete_l2_adapter(0)
                expected = pending
                assert wait_for_condition(lambda: selected() == [pending], timeout=10.0)
            action = policy.get_eviction_actions(0.5, manager.is_key_evictable)[0]
            controller.execute_eviction_action(action)
            assert not manager.is_key_evictable(expected)
            assert manager.is_key_evictable(backed if expected == pending else pending)
        finally:
            sm.close()

    def test_fs_native_round_trip_with_l2_backed_preference(
        self, tmp_path, basic_l1_config, basic_layout
    ):
        """The preference must preserve real filesystem store and reload."""
        config = StorageManagerConfig(
            l1_manager_config=basic_l1_config,
            eviction_config=EvictionConfig(
                eviction_policy="LRU", prefer_l2_backed=True
            ),
            l2_adapter_config=L2AdaptersConfig(
                adapters=[FSNativeL2AdapterConfig(base_path=str(tmp_path))]
            ),
        )
        sm = StorageManager(config)
        try:
            keys = [make_object_key(i) for i in range(3)]
            reserved = sm.reserve_write(keys, basic_layout)
            assert len(reserved) == len(keys)
            sm.finish_write(list(reserved), l1_owners_of(reserved))
            assert wait_for_condition(
                lambda: (
                    len([p for p in tmp_path.rglob("*") if p.is_file()]) >= 3
                    and all(sm.l1_managers()[0].is_key_evictable(k) for k in keys)
                ),
                timeout=20.0,
            )
            sm.clear()
            handle = sm.submit_prefetch_task(single_row_spec(keys, basic_layout))
            assert wait_for_prefetch_status(sm, handle) == len(keys)
            with sm.read_prefetched_results(keys) as objects:
                assert objects is not None and len(objects) == len(keys)
            sm.finish_read_prefetched(keys)
        finally:
            sm.close()

    def test_prefetch_from_l2(self, l2_storage_manager_config, basic_layout):
        """Write to L1 → store to L2 → clear L1 → prefetch from L2."""
        sm = StorageManager(l2_storage_manager_config)
        keys = [make_object_key(i) for i in range(5)]

        write_keys_and_wait_for_l2(sm, keys, basic_layout)

        sm.clear()
        used, _ = sm.l1_managers()[0].get_memory_usage()
        assert used == 0, f"L1 should be empty after clear, but {used} bytes used"

        # Prefetch — L1 has 0 hits, L2 should have all 5
        handle = sm.submit_prefetch_task(single_row_spec(keys, basic_layout))
        hit_count = wait_for_prefetch_status(sm, handle)

        assert hit_count is not None, "Prefetch should complete"
        assert hit_count == 5, f"Expected 5 hits from L2, got {hit_count}"

        # Verify keys are read-locked in L1 after prefetch
        with sm.read_prefetched_results(keys) as objs:
            assert objs is not None
            assert len(objs) == len(keys)

        sm.finish_read_prefetched(keys)
        sm.close()

    def test_prefetch_mixed_l1_l2(self, l2_storage_manager_config, basic_layout):
        """Some keys in L1, rest in L2 → combined prefix hits."""
        sm = StorageManager(l2_storage_manager_config)

        # Use distinct hash ranges for L1-only vs L2 keys
        all_keys = [make_object_key(i) for i in range(5)]
        l2_only_keys = all_keys[2:]  # keys 2, 3, 4 only in L2

        # Write all keys to L1 (StoreController will push to L2)
        write_keys_and_wait_for_l2(sm, all_keys, basic_layout)

        # Delete only keys 2, 3, 4 from L1 so they must come from L2
        sm.l1_managers()[0].delete(l2_only_keys)

        # Prefetch all 5 keys: first 2 from L1, next 3 from L2
        handle = sm.submit_prefetch_task(single_row_spec(all_keys, basic_layout))
        hit_count = wait_for_prefetch_status(sm, handle)

        assert hit_count is not None, "Prefetch should complete"
        assert hit_count == 5, (
            f"Expected 5 combined hits (2 L1 + 3 L2), got {hit_count}"
        )

        # Clean up read locks
        sm.finish_read_prefetched(all_keys)
        sm.close()

    def test_prefetch_nothing_in_l2(self, l2_storage_manager_config, basic_layout):
        """Prefetch keys not in L2 → returns 0 L2 hits."""
        sm = StorageManager(l2_storage_manager_config)

        # Don't write anything — keys exist nowhere
        keys = [make_object_key(i) for i in range(3)]

        handle = sm.submit_prefetch_task(single_row_spec(keys, basic_layout))
        hit_count = wait_for_prefetch_status(sm, handle)

        assert hit_count is not None, "Prefetch should complete"
        assert hit_count == 0, f"Expected 0 hits, got {hit_count}"

        sm.close()

    @pytest.mark.parametrize(
        ("prefetch_policy", "stays_in_l1"), [("default", True), ("skip_l1", False)]
    )
    def test_loaded_keys_stay_in_l1_unless_policy_is_skip_l1(
        self, l2_storage_manager_config, basic_layout, prefetch_policy, stays_in_l1
    ):
        """Under the default prefetch policy, keys loaded from L2 stay in L1
        after the read, like stored keys do; ``skip_l1`` frees them."""
        l2_storage_manager_config.prefetch_policy = prefetch_policy
        sm = StorageManager(l2_storage_manager_config)
        keys = [make_object_key(i) for i in range(3)]
        write_keys_and_wait_for_l2(sm, keys, basic_layout)
        sm.clear()

        handle = sm.submit_prefetch_task(single_row_spec(keys, basic_layout))
        assert wait_for_prefetch_status(sm, handle) == 3
        sm.finish_read_prefetched(keys)

        l1 = sm.l1_managers()[0]
        freed = wait_for_condition(lambda: l1.get_memory_usage()[0] == 0, timeout=1.0)
        assert freed is not stays_in_l1
        sm.close()

    def test_warm_without_l2_is_noop(self, l2_storage_manager_config, basic_layout):
        """``mode=WARM`` with no allowed L2 adapter submits no controller request.

        Regression: the WARM branch must honor an empty
        ``allowed_l2_memory_tags`` (it previously ignored it, issuing L2
        lookup/load work and mutating L1). The returned
        :class:`PrefetchHandle` is the public signal — no request id to track
        and no L2-sourced indices; since the controller is the only path that
        loads from L2, this also means L1 is left untouched.
        """
        sm = StorageManager(l2_storage_manager_config)
        keys = [make_object_key(i) for i in range(3)]

        # Put the keys in L2 so a non-skip warm would have something to load,
        # then clear L1 so a load would be the only way they could reappear.
        write_keys_and_wait_for_l2(sm, keys, basic_layout)
        sm.clear()

        handle = sm.submit_prefetch_task(
            single_row_spec(
                keys,
                basic_layout,
                lock_mode=PrefetchLockMode.NO_LOCK,
                allowed_l2_memory_tags=frozenset(),
            )
        )

        # No L2 allowed: nothing was loaded from L2, and the L1-only result
        # is available as soon as the submit returns.
        assert handle.total_requested_keys == len(keys)
        found = sm.query_prefetch_status(handle)
        assert found is not None
        assert [row.get_indices_list() for row in found.hit_cells] == [[]]

        sm.close()

    def test_sparse_without_l2_locks_only_l1(
        self, l2_storage_manager_config, basic_layout
    ):
        """``policy=SPARSE`` with no allowed L2 adapter submits no controller
        request.

        Only L1-resident keys are locked and reported found; keys present only
        in L2 are reported as misses.
        """
        sm = StorageManager(l2_storage_manager_config)
        all_keys = [make_object_key(i) for i in range(3)]

        # All keys reach L2; delete key 1 from L1 so it is L2-only.
        write_keys_and_wait_for_l2(sm, all_keys, basic_layout)
        deleted, skipped = sm.delete_l1_keys([all_keys[1]])
        assert (deleted, skipped) == (1, 0)

        handle = sm.submit_prefetch_task(
            single_row_spec(
                all_keys,
                basic_layout,
                fetching_policy="full",
                allowed_l2_memory_tags=frozenset(),
            )
        )

        # No L2 allowed: the L2-only key is a miss.
        found = sm.query_prefetch_status(handle)
        assert found is not None
        assert [row.get_indices_list() for row in found.hit_cells] == [[0, 2]]

        sm.finish_read_prefetched([all_keys[0], all_keys[2]])
        sm.close()

    def test_query_prefetch_status_splits_cells_by_tier(
        self, l2_storage_manager_config, basic_layout
    ):
        """Hit cells L1 already held and cells loaded from L2 are reported
        separately, and the result is consumed by the first query."""
        sm = StorageManager(l2_storage_manager_config)
        keys = [make_object_key(i) for i in range(5)]

        # All keys reach L2; keys 2..4 are then L2-only.
        write_keys_and_wait_for_l2(sm, keys, basic_layout)
        deleted, skipped = sm.delete_l1_keys(keys[2:])
        assert (deleted, skipped) == (3, 0)

        handle = sm.submit_prefetch_task(single_row_spec(keys, basic_layout))
        assert sm.wait_prefetch_status(handle, timeout=10.0)
        result = sm.query_prefetch_status(handle)

        assert result is not None
        assert [r.get_indices_list() for r in result.hit_cells] == [[0, 1, 2, 3, 4]]
        assert [r.get_indices_list() for r in result.l1_hit_cells] == [[0, 1]]
        assert [r.get_indices_list() for r in result.l2_hit_cells] == [[2, 3, 4]]
        assert sm.query_prefetch_status(handle) is None

        sm.finish_read_prefetched(keys)
        sm.close()

    def test_prefetch_l2_partial_prefix(self, l2_storage_manager_config, basic_layout):
        """L2 has keys {0,1,3,4} but not 2 → L2 returns prefix of 2."""
        sm = StorageManager(l2_storage_manager_config)

        all_keys = [make_object_key(i) for i in range(5)]
        # Write only keys 0, 1, 3, 4 (skip key 2)
        keys_to_write = [all_keys[i] for i in [0, 1, 3, 4]]
        write_keys_and_wait_for_l2(sm, keys_to_write, basic_layout)

        sm.clear()
        used, _ = sm.l1_managers()[0].get_memory_usage()
        assert used == 0, f"L1 should be empty after clear, but {used} bytes used"

        handle = sm.submit_prefetch_task(single_row_spec(all_keys, basic_layout))
        hit_count = wait_for_prefetch_status(sm, handle)

        assert hit_count is not None, "Prefetch should complete"
        assert hit_count == 2, (
            f"Expected 2 prefix hits from L2 (gap at index 2), got {hit_count}"
        )

        # Only prefix keys {0, 1} should be readable
        with sm.read_prefetched_results(all_keys[:2]) as objs:
            assert objs is not None
            assert len(objs) == 2

        sm.finish_read_prefetched(all_keys[:2])
        sm.close()

    def test_prefetch_l1_prefix_plus_l2_continuation(
        self, l2_storage_manager_config, basic_layout
    ):
        """L1 has keys {0,1}, L2 has {2,3,4} → combined prefix of 5."""
        sm = StorageManager(l2_storage_manager_config)

        all_keys = [make_object_key(i) for i in range(5)]

        # Write all keys → StoreController stores all to L2
        write_keys_and_wait_for_l2(sm, all_keys, basic_layout)

        # Delete keys {2,3,4} from L1 only, keeping them in L2
        sm.l1_managers()[0].delete(all_keys[2:])

        # Prefetch: L1 prefix hits = 2 (keys 0,1), L2 loads {2,3,4} → total = 5
        handle = sm.submit_prefetch_task(single_row_spec(all_keys, basic_layout))
        hit_count = wait_for_prefetch_status(sm, handle)

        assert hit_count is not None
        assert hit_count == 5, f"Expected 5 total hits (2 L1 + 3 L2), got {hit_count}"

        sm.finish_read_prefetched(all_keys)
        sm.close()

    def test_prefetch_l2_with_sliding_window(
        self, l2_storage_manager_config, basic_layout
    ):
        """L2 fold respects sliding windows: only in-window SW keys retained."""
        sm = StorageManager(l2_storage_manager_config)

        # 2 object groups (full_attn + sw=2), 1 rank, 4 chunks = 8 keys; one
        # chunk-ordered key row per group.
        num_chunks = 4
        full_keys = [make_object_key(c) for c in range(num_chunks)]
        sw_keys = [make_object_key(100 + c) for c in range(num_chunks)]
        all_keys = full_keys + sw_keys

        # Write all 8 keys → L2
        write_keys_and_wait_for_l2(sm, all_keys, basic_layout)

        # Clear L1 entirely so everything must come from L2
        sm.clear()

        handle = sm.submit_prefetch_task(
            PrefetchTaskSpec(
                key_groups=[
                    GroupedObjectKeys(
                        keys=full_keys, object_group_id=0, layout_desc=basic_layout
                    ),
                    GroupedObjectKeys(
                        keys=sw_keys,
                        object_group_id=1,
                        layout_desc=basic_layout,
                        sliding_window_size=2,
                    ),
                ]
            )
        )

        # Wait for L2 prefetch to complete
        deadline = time.monotonic() + 10.0
        result = None
        while time.monotonic() < deadline:
            result = sm.query_prefetch_status(handle)
            if result is not None:
                break
            time.sleep(0.05)
        assert result is not None, "L2 prefetch should complete"

        full_row, sw_row = result.hit_cells
        # full-attn group: all chunks retained
        assert full_row.get_indices_list() == list(range(num_chunks))
        # SW group (w=2): only the last 2 chunks are in the window
        assert sw_row.get_indices_list() == [2, 3]

        # Clean up read locks on retained keys
        retained_keys = full_row.gather(full_keys) + sw_row.gather(sw_keys)
        sm.finish_read_prefetched(retained_keys)
        sm.close()

    def test_prefetch_l1_plus_l2_sliding_window(
        self, l2_storage_manager_config, basic_layout
    ):
        """L1 has first 2 chunks, L2 has next 2 → fold trims SW correctly."""
        sm = StorageManager(l2_storage_manager_config)

        # 2 groups (full=-1, sw=2), 1 rank, 4 chunks = 8 keys
        num_chunks = 4
        full_keys = [make_object_key(c) for c in range(num_chunks)]
        sw_keys = [make_object_key(100 + c) for c in range(num_chunks)]
        all_keys = full_keys + sw_keys

        # Write all keys → L2
        write_keys_and_wait_for_l2(sm, all_keys, basic_layout)

        # Delete chunks 2-3 of both groups from L1, keeping them in L2
        sm.l1_managers()[0].delete(full_keys[2:] + sw_keys[2:])

        # Prefetch: L1 has chunks 0-1, L2 should provide chunks 2-3
        handle = sm.submit_prefetch_task(
            PrefetchTaskSpec(
                key_groups=[
                    GroupedObjectKeys(
                        keys=full_keys, object_group_id=0, layout_desc=basic_layout
                    ),
                    GroupedObjectKeys(
                        keys=sw_keys,
                        object_group_id=1,
                        layout_desc=basic_layout,
                        sliding_window_size=2,
                    ),
                ]
            )
        )

        deadline = time.monotonic() + 10.0
        result = None
        while time.monotonic() < deadline:
            result = sm.query_prefetch_status(handle)
            if result is not None:
                break
            time.sleep(0.05)
        assert result is not None, "L1+L2 SW prefetch should complete"

        full_row, sw_row = result.hit_cells
        # All full-attn chunks should be retained
        assert full_row.get_indices_list() == list(range(num_chunks))
        # The union of L1 (chunks 0-1) and L2 (chunks 2-3) serves a 4-chunk
        # prefix; a window-2 row retains only its trailing two chunks, so
        # the L1-resident SW chunks 0-1 are released.
        assert sw_row.get_indices_list() == [2, 3]
        assert sm.delete_l1_keys(sw_keys[:2]) == (2, 0)

        retained_keys = full_row.gather(full_keys) + sw_row.gather(sw_keys)
        sm.finish_read_prefetched(retained_keys)
        sm.close()


# =============================================================================
# Tests for L1/L2 health-monitoring failure event production
# =============================================================================


@pytest.fixture
def captured_events():
    """Enable the global event bus and capture all L1/L2 failure events.

    Replaces the process-wide ``_global_bus`` with a fresh enabled bus,
    subscribes a callback for the three failure event types, yields the
    captured-events list, then resets the bus to disabled on teardown so
    later tests don't see leftover state.
    """
    bus = init_event_bus(EventBusConfig(enabled=True, max_queue_size=10_000))
    events: list[Event] = []

    def _capture(event: Event) -> None:
        events.append(event)

    for et in (
        EventType.L1_ALLOCATION_FAILED,
        EventType.L1_READ_FAILED,
        EventType.L2_PREFETCH_FAILED,
    ):
        bus.subscribe(et, _capture)
    bus.start()
    try:
        yield events
    finally:
        bus.stop()
        init_event_bus(EventBusConfig(enabled=False))


def _events_of_type(events: list, event_type: EventType) -> list:
    return [e for e in events if e.event_type == event_type]


class TestFailureEventProduction:
    """Verifies L1/L2 health-monitoring events are published at the
    right producer call sites with the expected metadata."""

    def test_reserve_write_oom_emits_l1_allocation_failed(
        self, small_storage_manager_config, large_layout, captured_events
    ):
        """OOM during user store must publish L1_ALLOCATION_FAILED with
        during=l1_store and the OOM keys."""
        sm = StorageManager(small_storage_manager_config)
        try:
            keys = [make_object_key(i) for i in range(20)]
            sm.reserve_write(keys, large_layout)

            # Allow drain thread to deliver the event.
            assert wait_for_condition(
                lambda: (
                    len(
                        _events_of_type(captured_events, EventType.L1_ALLOCATION_FAILED)
                    )
                    >= 1
                ),
                timeout=2.0,
            )

            alloc_events = _events_of_type(
                captured_events, EventType.L1_ALLOCATION_FAILED
            )
            assert len(alloc_events) == 1
            meta = alloc_events[0].metadata
            assert meta["during"] == "l1_store"
            assert len(meta["keys"]) > 0
            # All emitted keys must be from the OOM subset of the request.
            assert set(meta["keys"]).issubset(set(keys))
        finally:
            sm.close()

    def test_unsafe_read_missing_key_emits_l1_read_failed(
        self, basic_storage_manager_config, basic_layout, captured_events
    ):
        """Deleting a key between reserve_read and unsafe_read must publish
        L1_READ_FAILED with during=l1_retrieve, reason=not_found."""
        sm = StorageManager(basic_storage_manager_config)
        try:
            keys = [make_object_key(i) for i in range(3)]

            # Write + finish_write so the keys are readable.
            ret = sm.reserve_write(keys, basic_layout)
            assert len(ret) == len(keys)
            sm.finish_write(list(ret), l1_owners_of(ret))

            # Prefetch to acquire read locks on all keys.
            handle = sm.submit_prefetch_task(single_row_spec(keys, basic_layout))
            assert wait_for_prefetch_status(sm, handle) == len(keys)

            # Force a mid-read race by removing the key from L1Manager's
            # internal state dict, bypassing the lock check that
            # ``delete`` enforces. This simulates the exact TOCTOU
            # anomaly the metric is designed to catch: reserve_read acquired
            # a lock, but the key vanished before unsafe_read.
            del sm.l1_managers()[0]._objects[keys[1]]

            # Now attempt to read — unsafe_read should find the middle key
            # missing, emitting L1_READ_FAILED(during=l1_retrieve,
            # reason=not_found).
            with sm.read_prefetched_results(keys) as objs:
                assert objs is None  # all_good=False because middle key is gone

            assert wait_for_condition(
                lambda: (
                    len(_events_of_type(captured_events, EventType.L1_READ_FAILED)) >= 1
                ),
                timeout=2.0,
            )

            read_events = _events_of_type(captured_events, EventType.L1_READ_FAILED)
            assert len(read_events) == 1
            meta = read_events[0].metadata
            assert meta["during"] == "l1_retrieve"
            assert meta["reason"] == "not_found"
            assert keys[1] in meta["keys"]
        finally:
            sm.close()


class TestStorageManagerGroupedRows:
    """The grouped interface: per-(object group, kv rank) rows in, one found
    bitmap per row out."""

    def test_two_groups_two_ranks_prefix_rows(
        self, basic_storage_manager_config, basic_layout
    ):
        """2 groups x 2 ranks x 3 chunks, L1 only. Group 1 rank 1 misses chunk
        2, so the model-wide prefix hit is 2 chunks; every row reports exactly
        the retained chunks and out-of-prefix L1 hits are released."""
        sm = StorageManager(basic_storage_manager_config)
        num_chunks = 3
        rows_keys = {
            (gid, rank): [
                make_object_key(100 * gid + 10 * rank + c, kv_rank=rank)
                for c in range(num_chunks)
            ]
            for gid in (0, 1)
            for rank in (0, 1)
        }
        resident = [k for keys in rows_keys.values() for k in keys]
        resident.remove(rows_keys[(1, 1)][2])
        ret = sm.reserve_write(resident, basic_layout)
        assert len(ret) == len(resident)
        sm.finish_write(list(ret), l1_owners_of(ret))

        spec = PrefetchTaskSpec(
            key_groups=[
                GroupedObjectKeys(
                    keys=rows_keys[(gid, rank)],
                    object_group_id=gid,
                    layout_desc=basic_layout,
                )
                for gid in (0, 1)
                for rank in (0, 1)
            ]
        )
        handle = sm.submit_prefetch_task(spec)
        assert handle.total_requested_keys == 12

        found = sm.query_prefetch_status(handle)
        assert found is not None
        assert len(found.hit_cells) == 4
        assert [row.get_indices_list() for row in found.hit_cells] == [[0, 1]] * 4

        # Chunk 2 of the complete rows was L1-resident but lies past the
        # model-wide hit: its read lock was released, so it is deletable.
        extra = [rows_keys[(0, 0)][2], rows_keys[(0, 1)][2], rows_keys[(1, 0)][2]]
        assert sm.delete_l1_keys(extra) == (len(extra), 0)
        # The retained keys are read-locked.
        retained = [
            rows_keys[(g, r)][c] for g in (0, 1) for r in (0, 1) for c in (0, 1)
        ]
        assert sm.delete_l1_keys(retained) == (0, len(retained))

        sm.finish_read_prefetched(retained)
        assert sm.delete_l1_keys(retained) == (len(retained), 0)
        sm.close()

    @pytest.mark.parametrize(
        ("fetching_policy", "expected_hits"),
        [("full", [[1], [0, 2]]), ("whole_chunk", [[], []])],
    )
    def test_two_groups_holding_different_chunks(
        self,
        basic_storage_manager_config,
        basic_layout,
        fetching_policy,
        expected_hits,
    ):
        """Two groups that share no chunk. ``"full"`` treats groups
        independently: every resident key is a hit and read-locked.
        ``"whole_chunk"`` counts a chunk only when every group holds it, so
        nothing is a hit. Both report the residents in ``found_cells``."""
        sm = StorageManager(basic_storage_manager_config)
        g0_keys = [make_object_key(c) for c in range(3)]
        g1_keys = [make_object_key(10 + c) for c in range(3)]
        # Resident: group 0 chunk 1; group 1 chunks 0 and 2.
        resident = [g0_keys[1], g1_keys[0], g1_keys[2]]
        ret = sm.reserve_write(resident, basic_layout)
        sm.finish_write(list(ret), l1_owners_of(ret))

        handle = sm.submit_prefetch_task(
            PrefetchTaskSpec(
                key_groups=[
                    GroupedObjectKeys(
                        keys=g0_keys, object_group_id=0, layout_desc=basic_layout
                    ),
                    GroupedObjectKeys(
                        keys=g1_keys, object_group_id=1, layout_desc=basic_layout
                    ),
                ],
                fetching_policy=fetching_policy,
            )
        )
        found = sm.query_prefetch_status(handle)
        assert found is not None
        assert [row.get_indices_list() for row in found.hit_cells] == expected_hits
        assert found.found_cells is not None
        assert [row.get_indices_list() for row in found.found_cells] == [[1], [0, 2]]

        if fetching_policy == "full":
            assert sm.delete_l1_keys(resident) == (0, len(resident))
            sm.finish_read_prefetched(resident)
        assert sm.delete_l1_keys(resident) == (len(resident), 0)

        sm.close()


class TestStorageManagerSparsePrefetch:
    """SPARSE prefetch: retain a read lock on every found key, not just the
    leading contiguous prefix."""

    def test_sparse_keeps_all_found_not_just_prefix(
        self, basic_storage_manager_config, basic_layout
    ):
        """Sparse L1 prefetch retains + read-locks every found key, including
        those past a gap (unlike the contiguous-prefix default)."""
        sm = StorageManager(basic_storage_manager_config)
        all_keys = [make_object_key(i) for i in range(5)]
        # Write {0,1,3,4}; key 2 is the gap.
        existing = [all_keys[i] for i in (0, 1, 3, 4)]
        ret = sm.reserve_write(existing, basic_layout)
        sm.finish_write(list(ret), l1_owners_of(ret))

        handle = sm.submit_prefetch_task(
            single_row_spec(all_keys, basic_layout, fetching_policy="full")
        )
        found = wait_for_sparse_found(sm, handle, timeout=10.0)

        # Sparse: all four found indices, NOT just the prefix {0, 1}.
        assert found == {0, 1, 3, 4}

        # Every found key is read-locked (none write-reservable).
        assert sm.delete_l1_keys(existing) == (0, len(existing))

        # Releasing the full found set frees them.
        sm.finish_read_prefetched(existing)
        assert sm.delete_l1_keys(existing) == (len(existing), 0)

        sm.close()

    def test_sparse_from_l2_loads_all_found(
        self, l2_storage_manager_config, basic_layout
    ):
        """Sparse prefetch from L2 loads every found key (controller skips the
        prefix-only trim), not just the prefix before a gap."""
        sm = StorageManager(l2_storage_manager_config)
        all_keys = [make_object_key(i) for i in range(5)]
        # L2 has {0,1,3,4}; gap at 2.
        existing = [all_keys[i] for i in (0, 1, 3, 4)]
        write_keys_and_wait_for_l2(sm, existing, basic_layout)
        sm.clear()
        used, _ = sm.l1_managers()[0].get_memory_usage()
        assert used == 0

        handle = sm.submit_prefetch_task(
            single_row_spec(all_keys, basic_layout, fetching_policy="full")
        )
        found = wait_for_sparse_found(sm, handle, timeout=10.0)

        # Sparse from L2: all found {0,1,3,4}, NOT the contiguous prefix {0,1}.
        assert found == {0, 1, 3, 4}

        sm.finish_read_prefetched(existing)
        sm.close()


class TestStorageManagerDelete:
    """Tests for StorageManager.delete_l1_keys()."""

    def test_delete_counts_deleted_and_missing(
        self, basic_storage_manager_config, basic_layout
    ):
        """delete_l1_keys reports deleted keys; missing keys are a no-op."""
        storage_manager = StorageManager(basic_storage_manager_config)

        resident = make_object_key(1)
        missing = make_object_key(2)
        reserved = storage_manager.reserve_write([resident], basic_layout)
        storage_manager.finish_write(list(reserved), l1_owners_of(reserved))

        assert storage_manager.delete_l1_keys([resident, missing]) == (1, 0)
        assert storage_manager.l1_managers()[0].get_object_state(resident) is None

        storage_manager.close()

    def test_delete_non_force_skips_locked_force_removes(
        self, basic_storage_manager_config, basic_layout
    ):
        """A locked key is skipped by non-force delete and removed by force."""
        storage_manager = StorageManager(basic_storage_manager_config)

        # Reserve write without finishing -> the key is write-locked.
        key = make_object_key(1)
        storage_manager.reserve_write([key], basic_layout)

        # Non-force delete refuses the locked key; its reservation survives.
        assert storage_manager.delete_l1_keys([key]) == (0, 1)
        assert (
            storage_manager.report_status()["l1_manager"]["staging_object_count"] == 1
        )

        # Force delete removes it regardless of the lock.
        assert storage_manager.delete_l1_keys([key], force=True) == (1, 0)
        assert (
            storage_manager.report_status()["l1_manager"]["staging_object_count"] == 0
        )
        assert storage_manager.delete_l1_keys([key]) == (0, 0)

        storage_manager.close()
