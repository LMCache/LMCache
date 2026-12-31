# SPDX-License-Identifier: Apache-2.0
"""CPU integration tests for targeted stores and concurrent peer writes."""

# Standard
from collections.abc import Callable, Iterator
from threading import Event
from unittest.mock import patch
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    FULL_ATTENTION_WINDOW_CHUNKS,
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchLockMode,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.p2p_store_policy import (
    P2PStorePolicy,
    store_destination,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    BufferOnlyPrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.store_controller import StoreController
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)

CONFIG = L1ManagerConfig(
    memory_config=L1MemoryManagerConfig(
        size_in_bytes=8 << 20,
        use_lazy=False,
        init_size_in_bytes=8 << 20,
        align_bytes=4096,
    ),
    write_ttl_seconds=60,
    read_ttl_seconds=60,
)
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([32, 32])], dtypes=[torch.float32])
MOCK = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)


@pytest.fixture
def l1_manager() -> Iterator[DramL1Manager]:
    manager = DramL1Manager(CONFIG)
    yield manager
    manager.close()


def make_object_key(i: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(i), model_name="model", kv_rank=0
    )


def wait_for_condition(condition: Callable[[], bool], timeout: float) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.002)
    return False


def request(key: ObjectKey) -> PrefetchTaskSpec:
    row = GroupedObjectKeys(
        keys=[key],
        object_group_id=0,
        layout_desc=LAYOUT,
        sliding_window_size=FULL_ATTENTION_WINDOW_CHUNKS,
        num_kv_readers=1,
    )
    return PrefetchTaskSpec(
        key_groups=[row], fetching_policy="prefix", lock_mode=PrefetchLockMode.NO_LOCK
    )


@pytest.mark.parametrize("threshold", [0.0, 1.0])
def test_p2p_store_to_retention(l1_manager: DramL1Manager, threshold: float) -> None:
    """Batched completions preserve each request's destination and retention."""
    peers = [MockL2Adapter(MOCK), MockL2Adapter(MOCK)]
    descriptors = [
        L2AdapterDescriptor(
            index=i,
            config=P2PL2AdapterConfig(
                peer_mq_server_url=f"grpc://10.0.0.{i + 1}:5000",
                peer_transfer_channel_server_url=f"peer{i}:7600",
                write_enabled=True,
                peer_instance_id=f"decode{i}",
                write_l1_usage_threshold=threshold,
            ),
        )
        for i in range(2)
    ]
    ctrl = StoreController(
        l1_manager=l1_manager,
        l2_adapters=peers,
        adapter_descriptors=descriptors,
        policy=P2PStorePolicy([l1_manager]),
    )
    keys = [make_object_key(i) for i in range(2)]
    ctrl.start()
    try:
        for i, key in enumerate(keys):
            with store_destination(f"decode{1 - i}"):
                l1_manager.reserve_write(
                    [key], is_temporary=[False], layout_desc=LAYOUT
                )
                l1_manager.finish_write([key])
        assert wait_for_condition(
            lambda: all(peers[1 - i].debug_has_key(k) for i, k in enumerate(keys)),
            timeout=5,
        )
        assert wait_for_condition(
            lambda: all(
                (l1_manager.get_object_state(k) is None) == (threshold == 0)
                for k in keys
            ),
            timeout=5,
        )
        assert wait_for_condition(
            lambda: ctrl.report_status()["in_flight_task_count"] == 0, 5
        )
        assert all(not peers[i].debug_has_key(k) for i, k in enumerate(keys))
    finally:
        ctrl.stop()
        for peer in peers:
            peer.close()


@pytest.mark.parametrize("finish", [True, False])
def test_p2p_prefetch_coalesces_only_pending_keys(
    l1_manager: DramL1Manager, finish: bool
) -> None:
    """A stalled push cannot block unrelated requests or suppress fallback."""
    adapter = MockL2Adapter(MOCK)
    spy = patch.object(
        adapter,
        "submit_lookup_and_lock_2d_task",
        wraps=adapter.submit_lookup_and_lock_2d_task,
    )
    lookup = spy.start()
    ctrl = PrefetchController(
        l1_managers=[l1_manager],
        l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=CONFIG)],
        l2_adapters=[adapter],
        adapter_descriptors=[L2AdapterDescriptor(index=0, config=MOCK)],
        policy=BufferOnlyPrefetchPolicy(),
    )
    key, other = make_object_key(0), make_object_key(1)
    l1_manager.reserve_write([key], is_temporary=[False], layout_desc=LAYOUT, tag="p2p")
    assert l1_manager.has_unfinished_write([key], "p2p", 1.0)
    assert not l1_manager.has_unfinished_write([key], "p2p", 0.0)
    ctrl.start()
    try:
        pending = ctrl.submit_prefetch_request(request(key))
        immediate = ctrl.submit_prefetch_request(request(other))
        assert wait_for_condition(
            lambda: ctrl.query_prefetch_result(immediate) is not None, 0.4
        )
        assert lookup.call_count == 1
        assert ctrl.query_prefetch_result(pending) is None
        if finish:
            l1_manager.finish_write([key], tag="p2p")
        results = []

        def done() -> bool:
            result = ctrl.query_prefetch_result(pending)
            if result is None:
                return False
            results.append(result)
            return True

        assert wait_for_condition(done, 1.5)
        result = results[0]
        assert result is not None
        assert result.hit_cells[0].get_indices_list() == ([0] if finish else [])
        assert lookup.call_count == (1 if finish else 2)
        assert ctrl.report_status()["peer_waiters"] == 0
    finally:
        ctrl.stop()
        spy.stop()
        adapter.close()


@pytest.mark.parametrize("healthy", [False, True])
def test_p2p_failed_push_preserves_local_copy(
    l1_manager: DramL1Manager, healthy: bool
) -> None:
    """A known unhealthy peer or submission error cannot evict the only copy."""
    peer = MockL2Adapter(MOCK)
    config = P2PL2AdapterConfig(
        "grpc://10.0.0.1:5000",
        "peer:7600",
        write_enabled=True,
        write_l1_usage_threshold=0,
    )
    ctrl = StoreController(
        l1_manager=l1_manager,
        l2_adapters=[peer],
        adapter_descriptors=[L2AdapterDescriptor(index=0, config=config)],
        policy=P2PStorePolicy([l1_manager]),
    )
    key = make_object_key(3)
    checked = Event()

    def status() -> dict[str, bool]:
        checked.set()
        return {"is_healthy": healthy}

    try:
        with (
            patch.object(peer, "report_status", side_effect=status),
            patch.object(
                peer, "submit_store_task", side_effect=RuntimeError("unavailable")
            ) as submit,
        ):
            ctrl.start()
            l1_manager.reserve_write([key], is_temporary=[False], layout_desc=LAYOUT)
            with store_destination("10.0.0.1"):
                l1_manager.finish_write([key])
            assert checked.wait(3)
            ctrl.stop()
            assert submit.call_count == int(healthy)
            assert l1_manager.get_object_state(key) is not None
    finally:
        peer.close()
