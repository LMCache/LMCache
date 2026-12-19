# SPDX-License-Identifier: Apache-2.0
"""
Unit and end-to-end tests for SecondHitStorePolicy, DeferredStorePolicy,
and deferred access re-evaluation in StoreController / LookupModule.

Tests verify the public StorePolicy, DeferredStorePolicy, StoreListener,
StoreController, StorageManager, LookupModule, and CLI configuration
contracts without accessing private attributes of the classes under test.
"""

# Standard
from collections.abc import Callable, Iterator
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    MAINTENANCE_TOUCH_ATTRIBUTE,
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchLockMode,
    PrefetchTaskSpec,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
    parse_args,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.deferred_store_policy import (
    DeferredStorePolicy,
)
from lmcache.v1.distributed.storage_controllers.p2p_store_policy import (
    P2PStorePolicy,
)
from lmcache.v1.distributed.storage_controllers.second_hit_store_policy import (
    SecondHitStorePolicy,
)
from lmcache.v1.distributed.storage_controllers.store_controller import (
    StoreController,
    StoreListener,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    DefaultStorePolicy,
    create_store_policy,
    get_registered_store_policies,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules.lookup import LookupModule

# =============================================================================
# Helpers
# =============================================================================


def make_object_key(
    chunk_id: int,
    kv_rank: int = 0,
    extra_attributes: dict[str, object] | None = None,
) -> ObjectKey:
    """Create a test ObjectKey with the given chunk ID and KV rank."""
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=kv_rank,
        extra_attributes=extra_attributes,
    )


def make_descriptor(index: int) -> L2AdapterDescriptor:
    """Create an L2AdapterDescriptor for testing."""
    config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    return L2AdapterDescriptor(index=index, config=config)


def make_peer_descriptor(
    index: int,
    write_enabled: bool = True,
    threshold: float = 0.0,
) -> L2AdapterDescriptor:
    """Create a P2P L2AdapterDescriptor for testing."""
    config = P2PL2AdapterConfig(
        peer_mq_server_url=f"tcp://peer{index}:5555",
        peer_transfer_channel_server_url=f"peer{index}:7600",
        write_enabled=write_enabled,
        write_l1_usage_threshold=threshold,
    )
    return L2AdapterDescriptor(index=index, config=config)


def make_layout() -> MemoryLayoutDesc:
    """Create a small CPU-compatible MemoryLayoutDesc for testing."""
    return MemoryLayoutDesc(
        shapes=[torch.Size([16, 2, 64])],
        dtypes=[torch.bfloat16],
    )


def make_l1_manager(size_in_bytes: int = 16 * 1024 * 1024) -> DramL1Manager:
    """Create a CPU-compatible DramL1Manager without lazy GPU allocation."""
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=size_in_bytes,
            use_lazy=False,
            init_size_in_bytes=size_in_bytes,
            align_bytes=0x1000,
        ),
        write_ttl_seconds=600,
        read_ttl_seconds=300,
    )
    return DramL1Manager(config)


def make_adapter() -> MockL2Adapter:
    """Create a fast in-memory MockL2Adapter."""
    config = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    return MockL2Adapter(config)


def wait_for_condition(
    predicate: Callable[[], bool],
    timeout: float = 5.0,
    poll_interval: float = 0.02,
) -> bool:
    """Poll until ``predicate`` returns True or ``timeout`` elapses."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(poll_interval)
    return False


def write_keys_to_l1(
    l1_manager: DramL1Manager,
    keys: list[ObjectKey],
    layout: MemoryLayoutDesc,
) -> list[ObjectKey]:
    """Reserve and finish writing ``keys`` to ``l1_manager``."""
    results = l1_manager.reserve_write(
        keys=keys,
        is_temporary=[False] * len(keys),
        layout_desc=layout,
    )
    written = [k for k, (_, obj) in results.items() if obj is not None]
    if written:
        l1_manager.finish_write(written)
    return written


class _StoreSubmitRecorder:
    """Wrap ``MockL2Adapter.submit_store_task`` to count calls and bytes."""

    def __init__(self, adapter: MockL2Adapter) -> None:
        self._lock = threading.Lock()
        self.task_count = 0
        self.submitted_keys: list[list[ObjectKey]] = []
        self.submitted_bytes = 0
        orig = adapter.submit_store_task

        def wrapped(
            keys: list[ObjectKey],
            objects: list[MemoryObj],
        ) -> int:
            with self._lock:
                self.task_count += 1
                self.submitted_keys.append(list(keys))
                self.submitted_bytes += sum(obj.get_size() for obj in objects)
            return orig(keys, objects)

        adapter.submit_store_task = wrapped  # type: ignore[method-assign]


@pytest.fixture
def l1_manager() -> Iterator[DramL1Manager]:
    """Provide a CPU-compatible DramL1Manager and close it after each test."""
    mgr = make_l1_manager()
    yield mgr
    mgr.close()


# =============================================================================
# CLI & Registry Discovery Tests
# =============================================================================


class TestSecondHitRegistrationAndCLI:
    """Verify automatic policy registration and CLI option discovery."""

    def test_policy_is_registered_and_creatable(self) -> None:
        """``second_hit`` is auto-discovered and constructs SecondHitStorePolicy."""
        assert "second_hit" in get_registered_store_policies()
        policy = create_store_policy("second_hit", [])
        assert isinstance(policy, SecondHitStorePolicy)
        assert isinstance(policy, DeferredStorePolicy)

    def test_cli_parses_second_hit_store_policy(self) -> None:
        """``--l2-store-policy second_hit`` parses into StorageManagerConfig."""
        cfg = parse_args(
            [
                "--l1-size-gb",
                "1",
                "--eviction-policy",
                "LRU",
                "--l2-store-policy",
                "second_hit",
            ]
        )
        assert cfg.store_policy == "second_hit"


# =============================================================================
# SecondHitStorePolicy Unit Tests
# =============================================================================


class TestSecondHitStorePolicyUnit:
    """Test SecondHitStorePolicy against the DeferredStorePolicy contract."""

    @pytest.mark.parametrize("bad_limit", [0, -1, -100])
    def test_invalid_max_history_entries_raises(self, bad_limit: int) -> None:
        """Non-positive max_history_entries is rejected at construction."""
        with pytest.raises(ValueError, match="max_history_entries"):
            SecondHitStorePolicy([], max_history_entries=bad_limit)

    def test_first_hit_declined_second_hit_admitted_to_all_adapters(self) -> None:
        """First write returns {}; second write admits to every adapter."""
        policy = SecondHitStorePolicy([])
        keys = [make_object_key(i) for i in range(3)]
        adapters = [make_descriptor(0), make_descriptor(1)]

        first = policy.select_store_targets(keys, adapters)
        assert first == {}

        second = policy.select_store_targets(keys, adapters)
        assert set(second.keys()) == {0, 1}
        assert second[0] == keys
        assert second[1] == keys
        # Returned lists must be independent copies.
        second[0].append(make_object_key(99))
        assert len(second[1]) == 3
        assert len(keys) == 3

    def test_select_access_targets_admits_regardless_of_ghost_eviction(self) -> None:
        """In-L1 access always admits even when ghost history has evicted the key."""
        policy = SecondHitStorePolicy([], max_history_entries=1)
        ka, kb = make_object_key(0), make_object_key(1)
        adapters = [make_descriptor(0), make_descriptor(1)]

        # Writing B evicts A from the 1-entry ghost history.
        assert policy.select_store_targets([ka], adapters) == {}
        assert policy.select_store_targets([kb], adapters) == {}

        # Both keys are still resident in L1; access promotes both unconditionally.
        res_a = policy.select_access_targets([ka], adapters)
        assert res_a == {0: [ka], 1: [ka]}
        res_b = policy.select_access_targets([kb], adapters)
        assert res_b == {0: [kb], 1: [kb]}

    def test_select_access_targets_handles_empty_and_duplicates(self) -> None:
        """select_access_targets returns {} on empty inputs and deduplicates."""
        policy = SecondHitStorePolicy([])
        k0 = make_object_key(0)
        adapters = [make_descriptor(0)]

        assert policy.select_access_targets([], adapters) == {}
        assert policy.select_access_targets([k0], []) == {}
        assert policy.select_access_targets([k0, k0], adapters) == {0: [k0]}

    def test_mixed_new_and_seen_keys_admits_only_seen(self) -> None:
        """A batch mixing new and previously seen keys admits only seen ones."""
        policy = SecondHitStorePolicy([])
        k0, k1, k2 = make_object_key(0), make_object_key(1), make_object_key(2)
        adapters = [make_descriptor(0)]

        assert policy.select_store_targets([k0, k1], adapters) == {}
        assert policy.select_store_targets([k1, k2], adapters) == {0: [k1]}
        assert policy.select_store_targets([k2], adapters) == {0: [k2]}

    def test_duplicate_keys_in_single_batch_count_as_one_observation(self) -> None:
        """Duplicate keys within one call do not self-promote to a second hit."""
        policy = SecondHitStorePolicy([])
        k0 = make_object_key(0)
        adapters = [make_descriptor(0)]

        assert policy.select_store_targets([k0, k0], adapters) == {}
        assert policy.select_store_targets([k0, k0], adapters) == {0: [k0]}

    def test_empty_keys_or_adapters_returns_empty_without_mutating_history(
        self,
    ) -> None:
        """Empty keys or empty adapters return {} and leave history unchanged."""
        policy = SecondHitStorePolicy([])
        k0 = make_object_key(0)
        adapters = [make_descriptor(0)]

        assert policy.select_store_targets([], adapters) == {}
        assert policy.select_store_targets([k0], []) == {}
        # k0 was never observed with an active adapter, so its first real call declines.
        assert policy.select_store_targets([k0], adapters) == {}
        assert policy.select_store_targets([k0], adapters) == {0: [k0]}

    def test_distinct_kv_ranks_are_tracked_independently(self) -> None:
        """Same chunk_hash with different kv_rank has distinct identity."""
        policy = SecondHitStorePolicy([])
        rank0 = make_object_key(7, kv_rank=0)
        rank1 = make_object_key(7, kv_rank=1)
        adapters = [make_descriptor(0)]

        assert policy.select_store_targets([rank0], adapters) == {}
        assert policy.select_store_targets([rank1], adapters) == {}
        assert policy.select_store_targets([rank0], adapters) == {0: [rank0]}
        assert policy.select_store_targets([rank1], adapters) == {0: [rank1]}

    def test_bounded_history_evicts_oldest_fifo_and_refreshes_hits(self) -> None:
        """History stays bounded: oldest un-reused keys evict FIFO, hits refresh."""
        policy = SecondHitStorePolicy([], max_history_entries=3)
        k0, k1, k2, k3, k4 = (make_object_key(i) for i in range(5))
        adapters = [make_descriptor(0)]

        # Fill history with [k0, k1, k2].
        assert policy.select_store_targets([k0, k1, k2], adapters) == {}
        # Hit k0 so its recency moves ahead of k1 and k2 -> order [k1, k2, k0].
        assert policy.select_store_targets([k0], adapters) == {0: [k0]}
        # Insert k3 -> evicts oldest (k1) -> order [k2, k0, k3].
        assert policy.select_store_targets([k3], adapters) == {}
        # k0 and k2 are still present; k1 was evicted so it requires a new second hit.
        assert policy.select_store_targets([k0], adapters) == {0: [k0]}
        assert policy.select_store_targets([k1], adapters) == {}
        # k1 is now back in history (evicted k2 -> order [k3, k0, k1]).
        assert policy.select_store_targets([k1], adapters) == {0: [k1]}
        # Insert k4 -> evicts k3; verify k3 now needs a fresh second hit.
        assert policy.select_store_targets([k4], adapters) == {}
        assert policy.select_store_targets([k3], adapters) == {}

    def test_select_l1_deletions_never_deletes(self) -> None:
        """Admitted hot keys remain in L1."""
        policy = SecondHitStorePolicy([])
        keys = [make_object_key(i) for i in range(4)]

        assert policy.select_l1_deletions(keys, make_descriptor(0)) == []
        assert policy.select_l1_deletions([], make_descriptor(0)) == []


# =============================================================================
# StoreListener Safety Tests
# =============================================================================


class TestStoreListenerCloseSafety:
    """Verify StoreListener ignores callbacks safely after close()."""

    def test_callbacks_after_close_do_not_raise(self) -> None:
        """Closing a listener suppresses subsequent notify and callback errors."""
        listener = StoreListener()
        listener.close()
        # Repeated close, notify, and listener callbacks must not raise EBADF.
        listener.close()
        listener.notify()
        listener.on_l1_keys_write_finished([make_object_key(0)])
        listener.on_l1_keys_deleted_by_manager([make_object_key(0)])
        listener.on_l1_keys_accessed([make_object_key(0)])
        assert listener.pop_pending_changes() == ([], [])


# =============================================================================
# StoreController Integration Tests
# =============================================================================


class TestSecondHitStoreControllerIntegration:
    """Integration tests with DramL1Manager, StoreController, and MockL2Adapter."""

    def test_one_hit_scan_writes_zero_bytes_to_l2(
        self, l1_manager: DramL1Manager
    ) -> None:
        """One-hit keys written and evicted without reuse produce 0 L2 writes."""
        adapter = make_adapter()
        recorder = _StoreSubmitRecorder(adapter)
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[make_descriptor(0)],
            policy=SecondHitStorePolicy([l1_manager]),
        )
        ctrl.start()
        try:
            keys = [make_object_key(i) for i in range(6)]
            assert write_keys_to_l1(l1_manager, keys, make_layout()) == keys
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_keys_count"] == 0
            )
            time.sleep(0.15)
            assert recorder.task_count == 0
            assert recorder.submitted_bytes == 0
            assert adapter.debug_get_stored_object_count() == 0

            # Evict/delete from L1 without touching -> still 0 L2 writes.
            deleted = l1_manager.delete(keys)
            assert all(err == L1Error.SUCCESS for err in deleted.values())
            time.sleep(0.15)
            assert recorder.task_count == 0
            assert recorder.submitted_bytes == 0
            assert adapter.debug_get_stored_object_count() == 0
        finally:
            ctrl.stop()
            adapter.close()

    def test_maintenance_touch_does_not_promote_cold_keys(
        self, l1_manager: DramL1Manager
    ) -> None:
        """Keys tagged with MAINTENANCE_TOUCH_ATTRIBUTE do not promote to L2."""
        adapter = make_adapter()
        recorder = _StoreSubmitRecorder(adapter)
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[make_descriptor(0)],
            policy=SecondHitStorePolicy([l1_manager]),
        )
        ctrl.start()
        try:
            keys = [make_object_key(i) for i in range(4)]
            assert write_keys_to_l1(l1_manager, keys, make_layout()) == keys
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_keys_count"] == 0
            )

            maint_keys = [
                make_object_key(i, extra_attributes={MAINTENANCE_TOUCH_ATTRIBUTE: True})
                for i in range(4)
            ]
            l1_manager.touch_keys(maint_keys)
            time.sleep(0.15)
            assert recorder.task_count == 0
            assert adapter.debug_get_stored_object_count() == 0
        finally:
            ctrl.stop()
            adapter.close()

    def test_in_l1_second_hit_promotes_once_and_ignores_further_touches(
        self, l1_manager: DramL1Manager
    ) -> None:
        """touch_keys promotes deferred keys to all adapters once; 3rd/4th do not."""
        adapters = [make_adapter(), make_adapter()]
        recorders = [_StoreSubmitRecorder(ad) for ad in adapters]
        l2_adapters: list[L2AdapterInterface] = list(adapters)
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=l2_adapters,
            adapter_descriptors=[make_descriptor(0), make_descriptor(1)],
            policy=SecondHitStorePolicy([l1_manager]),
        )
        ctrl.start()
        try:
            keys = [make_object_key(i) for i in range(4)]
            assert write_keys_to_l1(l1_manager, keys, make_layout()) == keys
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_keys_count"] == 0
            )
            time.sleep(0.1)
            assert all(ad.debug_get_stored_object_count() == 0 for ad in adapters)

            # 2nd hit via touch_keys promotes to both adapters.
            l1_manager.touch_keys(keys)
            assert wait_for_condition(
                lambda: all(ad.debug_has_key(k) for ad in adapters for k in keys)
            )
            assert wait_for_condition(
                lambda: ctrl.report_status()["in_flight_task_count"] == 0
            )
            assert [r.task_count for r in recorders] == [1, 1]

            # 3rd and 4th touches must NOT trigger duplicate L2 stores.
            l1_manager.touch_keys(keys)
            l1_manager.touch_keys(keys)
            time.sleep(0.15)
            assert [r.task_count for r in recorders] == [1, 1]
            # Hot objects remain resident in L1.
            assert all(l1_manager.get_object_state(k) is not None for k in keys)
        finally:
            ctrl.stop()
            for ad in adapters:
                ad.close()

    def test_small_ghost_window_still_promotes_alternating_resident_l1_keys(
        self, l1_manager: DramL1Manager
    ) -> None:
        """With max_history_entries=1, alternating resident keys [A, B] both
        promote to L2 when touched in L1."""
        adapter = make_adapter()
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[make_descriptor(0)],
            policy=SecondHitStorePolicy([l1_manager], max_history_entries=1),
        )
        ctrl.start()
        try:
            key_a = make_object_key(10)
            key_b = make_object_key(20)
            assert write_keys_to_l1(l1_manager, [key_a], make_layout()) == [key_a]
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_keys_count"] == 0
            )
            assert write_keys_to_l1(l1_manager, [key_b], make_layout()) == [key_b]
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_keys_count"] == 0
            )
            time.sleep(0.1)
            assert adapter.debug_get_stored_object_count() == 0

            # Touching A (evicted from 1-entry ghost history) and B both promote.
            l1_manager.touch_keys([key_a])
            assert wait_for_condition(lambda: adapter.debug_has_key(key_a))
            l1_manager.touch_keys([key_b])
            assert wait_for_condition(lambda: adapter.debug_has_key(key_b))
            assert adapter.debug_get_stored_object_count() == 2
        finally:
            ctrl.stop()
            adapter.close()

    def test_post_eviction_ghost_hit_promotes_immediately_on_rewrite(
        self, l1_manager: DramL1Manager
    ) -> None:
        """Keys evicted after 1st write are stored immediately on 2nd write."""
        adapter = make_adapter()
        recorder = _StoreSubmitRecorder(adapter)
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[make_descriptor(0)],
            policy=SecondHitStorePolicy([l1_manager]),
        )
        ctrl.start()
        try:
            keys = [make_object_key(i) for i in range(3)]
            assert write_keys_to_l1(l1_manager, keys, make_layout()) == keys
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_keys_count"] == 0
            )
            time.sleep(0.1)
            assert adapter.debug_get_stored_object_count() == 0

            # Delete from L1 without ever touching.
            deleted = l1_manager.delete(keys)
            assert all(err == L1Error.SUCCESS for err in deleted.values())
            time.sleep(0.1)
            assert adapter.debug_get_stored_object_count() == 0

            # Rewrite to L1: ghost history hits -> immediate L2 store.
            assert write_keys_to_l1(l1_manager, keys, make_layout()) == keys
            assert wait_for_condition(
                lambda: all(adapter.debug_has_key(k) for k in keys)
            )
            assert recorder.task_count == 1
        finally:
            ctrl.stop()
            adapter.close()

    def test_pre_write_touch_in_same_poll_round_does_not_promote_first_write(
        self, l1_manager: DramL1Manager
    ) -> None:
        """touch_keys([K]) before initial finish_write([K]) in the same poll
        round must not promote K on its first write."""
        adapter = make_adapter()
        recorder = _StoreSubmitRecorder(adapter)
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[make_descriptor(0)],
            policy=SecondHitStorePolicy([l1_manager]),
        )
        # Fire touch BEFORE finish_write while the loop thread is not yet
        # started so both callbacks land in the exact same listener drain.
        key = make_object_key(42)
        l1_manager.touch_keys([key])
        assert write_keys_to_l1(l1_manager, [key], make_layout()) == [key]

        ctrl.start()
        try:
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_keys_count"] == 0
            )
            time.sleep(0.15)
            assert recorder.task_count == 0
            assert adapter.debug_get_stored_object_count() == 0

            # A genuine post-write touch now promotes K.
            l1_manager.touch_keys([key])
            assert wait_for_condition(lambda: adapter.debug_has_key(key))
            assert recorder.task_count == 1
        finally:
            ctrl.stop()
            adapter.close()

    def test_callbacks_after_controller_stop_do_not_raise_ebadf(
        self, l1_manager: DramL1Manager
    ) -> None:
        """L1Manager callbacks firing after StoreController.stop() are safe."""
        adapter = make_adapter()
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[make_descriptor(0)],
            policy=SecondHitStorePolicy([l1_manager]),
        )
        ctrl.start()
        k0 = make_object_key(0)
        assert write_keys_to_l1(l1_manager, [k0], make_layout()) == [k0]
        ctrl.stop()
        adapter.close()

        # L1Manager is still alive and still holds the registered listener.
        k1 = make_object_key(1)
        l1_manager.touch_keys([k0])
        assert write_keys_to_l1(l1_manager, [k1], make_layout()) == [k1]
        deleted = l1_manager.delete([k0, k1])
        assert all(err == L1Error.SUCCESS for err in deleted.values())

    def test_p2p_two_writable_peers_never_duplicates_on_touch_keys(
        self, l1_manager: DramL1Manager
    ) -> None:
        """Regression: P2PStorePolicy routes to 1 peer only; touch_keys must
        not spill a duplicate copy to the other peer."""
        adapters = [make_adapter(), make_adapter()]
        recorders = [_StoreSubmitRecorder(ad) for ad in adapters]
        l2_adapters: list[L2AdapterInterface] = list(adapters)
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=l2_adapters,
            adapter_descriptors=[
                make_peer_descriptor(0, write_enabled=True, threshold=0.0),
                make_peer_descriptor(1, write_enabled=True, threshold=0.0),
            ],
            policy=P2PStorePolicy([l1_manager]),
        )
        ctrl.start()
        try:
            keys = [make_object_key(0), make_object_key(1)]
            # Hold a read lock so P2PStorePolicy's L1 deletion defers while we
            # exercise touch_keys on the resident L1 keys.
            assert write_keys_to_l1(l1_manager, keys, make_layout()) == keys
            assert wait_for_condition(
                lambda: adapters[0].debug_get_stored_object_count() == len(keys)
            )
            l1_manager.touch_keys(keys)
            l1_manager.touch_keys(keys)
            time.sleep(0.15)
            assert [r.task_count for r in recorders] == [1, 0]
            assert adapters[1].debug_get_stored_object_count() == 0
        finally:
            ctrl.stop()
            for ad in adapters:
                ad.close()

    def test_partial_routing_policy_only_reevaluates_unrouted_adapters(
        self, l1_manager: DramL1Manager
    ) -> None:
        """Adapters that already stored a key never get duplicate stores on touch."""

        class _SplitAdmissionPolicy(DeferredStorePolicy):
            """Store immediately to adapter 0; admit adapter 1 on access."""

            def __init__(self, l1_managers: list[L1ManagerInterface]) -> None:
                super().__init__(l1_managers)

            def select_store_targets(
                self,
                keys: list[ObjectKey],
                adapters: list[L2AdapterDescriptor],
            ) -> dict[int, list[ObjectKey]]:
                for ad in adapters:
                    if ad.index == 0:
                        return {0: list(keys)}
                return {}

            def select_access_targets(
                self,
                keys: list[ObjectKey],
                adapters: list[L2AdapterDescriptor],
            ) -> dict[int, list[ObjectKey]]:
                return {ad.index: list(keys) for ad in adapters}

            def select_l1_deletions(
                self,
                keys: list[ObjectKey],
                adapter: L2AdapterDescriptor,
            ) -> list[ObjectKey]:
                return []

        adapters = [make_adapter(), make_adapter()]
        recorders = [_StoreSubmitRecorder(ad) for ad in adapters]
        l2_adapters: list[L2AdapterInterface] = list(adapters)
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=l2_adapters,
            adapter_descriptors=[make_descriptor(0), make_descriptor(1)],
            policy=_SplitAdmissionPolicy([l1_manager]),
        )
        ctrl.start()
        try:
            keys = [make_object_key(0), make_object_key(1)]
            assert write_keys_to_l1(l1_manager, keys, make_layout()) == keys
            assert wait_for_condition(
                lambda: all(adapters[0].debug_has_key(k) for k in keys)
            )
            time.sleep(0.1)
            assert adapters[1].debug_get_stored_object_count() == 0
            assert [r.task_count for r in recorders] == [1, 0]

            # Access promotes only to adapter 1; adapter 0 is untouched.
            l1_manager.touch_keys(keys)
            assert wait_for_condition(
                lambda: all(adapters[1].debug_has_key(k) for k in keys)
            )
            assert [r.task_count for r in recorders] == [1, 1]

            # Further touches are complete no-ops.
            l1_manager.touch_keys(keys)
            time.sleep(0.15)
            assert [r.task_count for r in recorders] == [1, 1]
        finally:
            ctrl.stop()
            for ad in adapters:
                ad.close()

    def test_default_policy_touch_keys_causes_zero_duplicate_stores(
        self, l1_manager: DramL1Manager
    ) -> None:
        """Regression: DefaultStorePolicy never duplicates L2 stores on touch_keys."""
        adapter = make_adapter()
        recorder = _StoreSubmitRecorder(adapter)
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter],
            adapter_descriptors=[make_descriptor(0)],
            policy=DefaultStorePolicy([l1_manager]),
        )
        ctrl.start()
        try:
            keys = [make_object_key(i) for i in range(4)]
            assert write_keys_to_l1(l1_manager, keys, make_layout()) == keys
            assert wait_for_condition(
                lambda: all(adapter.debug_has_key(k) for k in keys)
            )
            assert wait_for_condition(
                lambda: ctrl.report_status()["in_flight_task_count"] == 0
            )
            assert recorder.task_count == 1

            for _ in range(5):
                l1_manager.touch_keys(keys)
            time.sleep(0.15)
            assert recorder.task_count == 1
        finally:
            ctrl.stop()
            adapter.close()

    def test_touch_while_queued_under_budget_still_promotes_to_l2(
        self, l1_manager: DramL1Manager
    ) -> None:
        """An access arriving while a key's initial write is queued for budget
        still promotes the key once budget frees up."""
        layout = make_layout()
        obj_bytes = layout.shapes[0].numel() * 2
        # Slow enough that the first promoted batch holds the zero-budget slot.
        slow_adapter = MockL2Adapter(
            MockL2AdapterConfig(
                max_size_gb=0.01,
                mock_bandwidth_gb=obj_bytes / 1.0 / (1 << 30),
            )
        )
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[slow_adapter],
            adapter_descriptors=[make_descriptor(0)],
            policy=SecondHitStorePolicy([l1_manager]),
            eviction_config=EvictionConfig(
                eviction_policy="LRU", trigger_watermark=0.5, eviction_ratio=1.0
            ),
        )
        ctrl.start()
        try:
            # Occupy the single in-flight slot with a promoted batch.
            first = [make_object_key(0, kv_rank=0)]
            assert write_keys_to_l1(l1_manager, first, layout) == first
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_keys_count"] == 0
            )
            l1_manager.touch_keys(first)
            assert wait_for_condition(
                lambda: ctrl.report_status()["in_flight_task_count"] == 1
            )

            # Write a second group (different kv_rank) while over budget, then
            # touch it immediately while it is still queued.
            second = [make_object_key(1, kv_rank=1)]
            assert write_keys_to_l1(l1_manager, second, layout) == second
            assert wait_for_condition(
                lambda: ctrl.report_status()["queued_keys_count"] == 1
            )
            l1_manager.touch_keys(second)

            # Once the slow store finishes, both groups reach L2.
            assert wait_for_condition(
                lambda: (
                    slow_adapter.debug_has_key(first[0])
                    and slow_adapter.debug_has_key(second[0])
                ),
                timeout=10.0,
            )
        finally:
            ctrl.stop()
            slow_adapter.close()

    def test_add_adapter_after_deferred_write_receives_subsequent_promotion(
        self, l1_manager: DramL1Manager
    ) -> None:
        """Dynamically adding an adapter includes it in subsequent deferred
        promotions of already-resident keys."""
        adapter0 = make_adapter()
        adapter1 = make_adapter()
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=[adapter0],
            adapter_descriptors=[make_descriptor(0)],
            policy=SecondHitStorePolicy([l1_manager]),
        )
        ctrl.start()
        try:
            keys = [make_object_key(0), make_object_key(1)]
            assert write_keys_to_l1(l1_manager, keys, make_layout()) == keys
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_keys_count"] == 0
            )
            time.sleep(0.1)
            assert adapter0.debug_get_stored_object_count() == 0

            # Dynamically attach adapter 1 before the second hit.
            ctrl.add_adapter(1, adapter1, make_descriptor(1))

            l1_manager.touch_keys(keys)
            assert wait_for_condition(
                lambda: (
                    all(adapter0.debug_has_key(k) for k in keys)
                    and all(adapter1.debug_has_key(k) for k in keys)
                )
            )
        finally:
            ctrl.stop()
            adapter0.close()
            adapter1.close()

    def test_remove_adapter_clears_deferred_tracking_without_errors(
        self, l1_manager: DramL1Manager
    ) -> None:
        """Removing an adapter stops deferred accesses from routing to it."""
        adapters = [make_adapter(), make_adapter()]
        l2_adapters: list[L2AdapterInterface] = list(adapters)
        ctrl = StoreController(
            l1_manager=l1_manager,
            l2_adapters=l2_adapters,
            adapter_descriptors=[make_descriptor(0), make_descriptor(1)],
            policy=SecondHitStorePolicy([l1_manager]),
        )
        ctrl.start()
        try:
            keys = [make_object_key(0), make_object_key(1)]
            assert write_keys_to_l1(l1_manager, keys, make_layout()) == keys
            assert wait_for_condition(
                lambda: ctrl.report_status()["pending_keys_count"] == 0
            )
            time.sleep(0.1)

            drained = ctrl.request_remove_adapter(1)
            assert drained.wait(timeout=5.0)

            l1_manager.touch_keys(keys)
            assert wait_for_condition(
                lambda: all(adapters[0].debug_has_key(k) for k in keys)
            )
            time.sleep(0.1)
            assert adapters[1].debug_get_stored_object_count() == 0
        finally:
            ctrl.stop()
            for ad in adapters:
                ad.close()


# =============================================================================
# End-to-End StorageManager & LookupModule Tests
# =============================================================================


class TestSecondHitStorageManagerE2E:
    """End-to-end tests through StorageManager and LookupModule public APIs."""

    def test_prefetch_hit_promotes_hot_prefix_while_one_hit_scan_skips_l2(
        self,
    ) -> None:
        """Prefetching an L1-resident hot prefix promotes it to L2 so it survives
        L1 eviction, while an un-reused scan never consumes L2 capacity."""
        cfg = StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=16 * 1024 * 1024,
                    use_lazy=False,
                    init_size_in_bytes=16 * 1024 * 1024,
                    align_bytes=0x1000,
                ),
                write_ttl_seconds=600,
                read_ttl_seconds=300,
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            l2_adapter_config=L2AdaptersConfig(
                adapters=[MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)]
            ),
            store_policy="second_hit",
        )
        sm = StorageManager(cfg)
        layout = make_layout()
        hot_keys = [make_object_key(i) for i in range(3)]
        scan_keys = [make_object_key(100 + i) for i in range(5)]

        try:
            # 1. Write hot keys and one-hit scan keys to L1.
            reserved = sm.reserve_write(hot_keys + scan_keys, layout)
            assert len(reserved) == len(hot_keys) + len(scan_keys)
            sm.finish_write(hot_keys + scan_keys, l1_owners_of(reserved))

            assert wait_for_condition(
                lambda: (
                    sm.report_status()["store_controller"]["pending_keys_count"] == 0
                )
            )
            time.sleep(0.15)
            assert sm.report_status()["l2_adapters"][0]["stored_object_count"] == 0

            # 2. Reuse hot keys via StorageManager.submit_prefetch_task (L1 hit ->
            #    PrefetchController calls touch_keys -> StoreController admits to L2).
            done = threading.Event()
            handle = sm.submit_prefetch_task(
                PrefetchTaskSpec(
                    key_groups=[
                        GroupedObjectKeys(
                            keys=hot_keys, object_group_id=0, layout_desc=layout
                        )
                    ],
                    fetching_policy="full",
                    lock_mode=PrefetchLockMode.NO_LOCK,
                    on_prefetch_finished=lambda _hits, _owners: done.set(),
                )
            )
            assert done.wait(timeout=5.0)
            result = sm.query_prefetch_status(handle)
            assert result is not None
            assert result.l1_hit_cells[0].popcount() == len(hot_keys)

            # Hot keys are promoted to L2 and store read locks are released;
            # scan keys are still absent.
            assert wait_for_condition(
                lambda: (
                    sm.report_status()["l2_adapters"][0]["stored_object_count"]
                    == len(hot_keys)
                    and sm.report_status()["store_controller"]["in_flight_task_count"]
                    == 0
                    and sm.report_status()["l1_manager"]["read_locked_count"] == 0
                )
            )

            # 3. Drop everything from L1 only, then prefetch both sets.
            sm.delete_keys(
                hot_keys + scan_keys,
                l1_memory_tags=frozenset(
                    {MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)}
                ),
                l2_memory_tags=frozenset(),
            )
            assert wait_for_condition(
                lambda: sm.report_status()["l1_manager"]["total_object_count"] == 0
            )

            # Hot keys hit L2; scan keys miss L2 completely.
            done_hot = threading.Event()
            hot_handle = sm.submit_prefetch_task(
                PrefetchTaskSpec(
                    key_groups=[
                        GroupedObjectKeys(
                            keys=hot_keys, object_group_id=0, layout_desc=layout
                        )
                    ],
                    fetching_policy="full",
                    lock_mode=PrefetchLockMode.NO_LOCK,
                    on_prefetch_finished=lambda _hits, _owners: done_hot.set(),
                )
            )
            assert done_hot.wait(timeout=5.0)
            hot_res = sm.query_prefetch_status(hot_handle)
            assert hot_res is not None
            assert hot_res.l2_hit_cells[0].popcount() == len(hot_keys)

            done_scan = threading.Event()
            scan_handle = sm.submit_prefetch_task(
                PrefetchTaskSpec(
                    key_groups=[
                        GroupedObjectKeys(
                            keys=scan_keys, object_group_id=0, layout_desc=layout
                        )
                    ],
                    fetching_policy="full",
                    lock_mode=PrefetchLockMode.NO_LOCK,
                    on_prefetch_finished=lambda _hits, _owners: done_scan.set(),
                )
            )
            assert done_scan.wait(timeout=5.0)
            scan_res = sm.query_prefetch_status(scan_handle)
            assert scan_res is not None
            assert scan_res.hit_cells[0].popcount() == 0
        finally:
            sm.close()

    def test_lookup_module_end_session_keeps_cold_request_out_of_l2_and_promotes_hit(
        self,
    ) -> None:
        """End-to-end LookupModule + StorageManager + MockL2Adapter:
        Request 1 (lookup miss -> store -> end_session) stores 0 chunks to L2;
        Request 2 (lookup hit -> end_session) promotes all hit chunks to L2."""
        cfg = StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=16 * 1024 * 1024,
                    use_lazy=False,
                    init_size_in_bytes=16 * 1024 * 1024,
                    align_bytes=0x1000,
                ),
                write_ttl_seconds=600,
                read_ttl_seconds=300,
            ),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            l2_adapter_config=L2AdaptersConfig(
                adapters=[MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)]
            ),
            store_policy="second_hit",
        )
        layout = make_layout()
        chunk_size = 4
        tokens = list(range(12))  # 3 full chunks

        ctx = MPCacheServerContext(cfg, chunk_size=chunk_size, hash_algorithm="blake3")
        lookup_mod = LookupModule(ctx)
        try:
            ctx.layout_desc_registry.register(
                model_name="test_model",
                world_size=1,
                layout_desc=layout,
                chunk_size=chunk_size,
                hash_algorithm="blake3",
            )

            # Request 1: cold lookup miss -> store to L1 -> end_session.
            req1_key = IPCCacheServerKey.from_token_ids(
                model_name="test_model",
                world_size=1,
                worker_id=None,
                token_ids=tokens,
                start=0,
                end=len(tokens),
                request_id="req-cold-1",
            )
            lookup_mod.lookup(req1_key, tp_size=1)
            assert lookup_mod.wait_prefetch_status("req-cold-1", timeout=5.0) == 0

            session1 = ctx.session_manager.get("req-cold-1")
            assert session1 is not None
            chunk_hashes = [
                TokenHasher.hash_to_bytes(h)
                for h in session1.get_hashes(0, len(tokens))
            ]
            assert len(chunk_hashes) == 3
            obj_keys = ipc_key_to_object_keys(
                req1_key, chunk_hashes, [0], DEFAULT_SHARD_REPLICATION_DESC
            )[0]
            reserved = ctx.storage_manager.reserve_write(obj_keys, layout)
            assert len(reserved) == 3
            ctx.storage_manager.finish_write(obj_keys, l1_owners_of(reserved))

            # end_session touches all 3 chunks for LRU ordering (maintenance touch).
            lookup_mod.end_session("req-cold-1")
            assert wait_for_condition(
                lambda: (
                    ctx.storage_manager.report_status()["store_controller"][
                        "pending_keys_count"
                    ]
                    == 0
                )
            )
            time.sleep(0.15)
            assert (
                ctx.storage_manager.report_status()["l2_adapters"][0][
                    "stored_object_count"
                ]
                == 0
            )

            # Request 2: second request hits all 3 chunks in L1 -> promotes to L2.
            req2_key = IPCCacheServerKey.from_token_ids(
                model_name="test_model",
                world_size=1,
                worker_id=None,
                token_ids=tokens,
                start=0,
                end=len(tokens),
                request_id="req-hot-2",
            )
            lookup_mod.lookup(req2_key, tp_size=1)
            assert lookup_mod.wait_prefetch_status("req-hot-2", timeout=5.0) == len(
                tokens
            )
            lookup_mod.free_lookup_locks(req2_key, tp_size=1)
            lookup_mod.end_session("req-hot-2")

            assert wait_for_condition(
                lambda: (
                    ctx.storage_manager.report_status()["l2_adapters"][0][
                        "stored_object_count"
                    ]
                    == 3
                )
            )
        finally:
            lookup_mod.close()
            ctx.close()
