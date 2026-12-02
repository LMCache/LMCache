# SPDX-License-Identifier: Apache-2.0
"""Regression tests for PrefetchController backfill admission and on-demand L1 eviction.

Runs without CUDA (CPU DramL1Manager with shm_name="" + MockL2Adapter).
Verifies:
  1. Smaller requests behind a blocked large head backfill instead of HoL-blocking.
  2. Backfill is starvation-free for both in-budget heads (slack-bounded) and
     oversized heads (_MAX_OVERSIZED_HEAD_BYPASS-bounded).
  3. On-demand L1 eviction resolves the below-trigger-watermark OOM dead zone
     and removes the 1s periodic sleep stall when free bytes are exhausted.
  4. When all L1 objects are read-locked (none evictable), on-demand eviction
     returns immediately without hanging or deadlocking.
"""

# Future
from __future__ import annotations

# Standard
from typing import Callable
import time

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchPriority,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    L2AdaptersConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l1_manager import DramL1Manager
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    _MAX_OVERSIZED_HEAD_BYPASS,
    PrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    DefaultPrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of


def make_key(chunk_id: int) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test-model",
        kv_rank=0,
        object_group_id=0,
    )


def make_layout(chunk_bytes: int = 262_144) -> MemoryLayoutDesc:
    # 256 KiB per object (bfloat16 = 2 bytes)
    return MemoryLayoutDesc(
        shapes=[torch.Size([chunk_bytes // 2])],
        dtypes=[torch.bfloat16],
    )


def make_l1(size_bytes: int) -> DramL1Manager:
    cfg = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=size_bytes,
            init_size_in_bytes=size_bytes,
            use_lazy=False,
            align_bytes=4096,
            shm_name="",
        ),
        write_ttl_seconds=300,
        read_ttl_seconds=300,
    )
    return DramL1Manager(cfg)


def make_mock_l2() -> tuple[MockL2Adapter, L2AdapterDescriptor]:
    cfg = MockL2AdapterConfig(max_size_gb=1.0, mock_bandwidth_gb=100.0)
    return MockL2Adapter(cfg), L2AdapterDescriptor(index=0, config=cfg)


def store_in_l2(
    l1: DramL1Manager,
    adapter: MockL2Adapter,
    keys: list[ObjectKey],
    layout: MemoryLayoutDesc,
) -> None:
    res = l1.reserve_write(keys, [False] * len(keys), layout, tag="seed")
    objs = [res[k][1] for k in keys]
    assert all(o is not None for o in objs)
    tid = adapter.submit_store_task(keys, objs)  # type: ignore[arg-type]
    deadline = time.monotonic() + 5.0
    while tid not in adapter.pop_completed_store_tasks():
        assert time.monotonic() < deadline
        time.sleep(0.005)
    l1.finish_write_and_delete(keys, tag="seed")


def wait_cond(pred: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.005)
    return pred()


def wait_result(ctrl: PrefetchController, req_id: int, timeout: float = 5.0):
    assert ctrl.wait_prefetch_result(req_id, timeout=timeout)
    res = ctrl.query_prefetch_result(req_id)
    assert res is not None
    return res


def spec_for(
    keys: list[ObjectKey],
    layout: MemoryLayoutDesc,
    priority: PrefetchPriority = PrefetchPriority.NORMAL,
) -> PrefetchTaskSpec:
    group = GroupedObjectKeys(object_group_id=0, keys=keys, layout_desc=layout)
    return PrefetchTaskSpec(
        key_groups=[group],
        fetching_policy="prefix",
        priority=priority,
    )


def test_small_request_backfills_ahead_of_blocked_large_head():
    """A small request that fits in watermark slack starts immediately even when
    an earlier large request is blocked at the head of _pending_queue."""
    chunk = 262_144  # 256 KiB
    # L1 = 32 objects = 8 MiB; inflight_watermark = 0.5 => budget = 16 objects
    l1 = make_l1(chunk * 32)
    layout = make_layout(chunk)
    adapter, adapter_desc = make_mock_l2()

    # Holder: 12 objs; Head: 12 objs (slack = 16 - 12 = 4 objs); Small: 2 objs
    holder_keys = [make_key(i) for i in range(12)]
    head_keys = [make_key(100 + i) for i in range(12)]
    small_keys = [make_key(200 + i) for i in range(2)]
    store_in_l2(l1, adapter, holder_keys + head_keys + small_keys, layout)

    l1_desc = L1ManagerDescriptor(index=l1.l1_manager_id, config=l1.config)
    ctrl = PrefetchController(
        l1_managers=[l1],
        l1_manager_descriptors=[l1_desc],
        l2_adapters=[adapter],
        adapter_descriptors=[adapter_desc],
        policy=DefaultPrefetchPolicy(),
        inflight_watermark=0.5,
    )
    ctrl.start()
    try:
        # 1. Admit holder (12/16 budget held while read-locked).
        holder_id = ctrl.submit_prefetch_request(spec_for(holder_keys, layout))
        res_holder = wait_result(ctrl, holder_id)
        assert res_holder.l2_hit_count == 12

        # 2. Submit large head (12 + 12 = 24 > 16 -> blocked at queue[0]).
        head_id = ctrl.submit_prefetch_request(spec_for(head_keys, layout))
        assert wait_cond(lambda: ctrl.report_status()["pending_queue_size"] == 1)

        # 3. Submit small request (2 <= 4 slack, 12 + 2 = 14 <= 16 -> backfills).
        t0 = time.perf_counter()
        small_id = ctrl.submit_prefetch_request(spec_for(small_keys, layout))
        res_small = wait_result(ctrl, small_id, timeout=2.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res_small.l2_hit_count == 2
        assert elapsed_ms < 500.0
        assert ctrl.query_prefetch_result(head_id) is None

        # 4. Release holder -> head starts immediately even while small holds 2
        # locks because 2 + 12 = 14 <= 16 (zero starvation).
        l1.finish_read(holder_keys)
        res_head = wait_result(ctrl, head_id, timeout=2.0)
        assert res_head.l2_hit_count == 12

        l1.finish_read(small_keys + head_keys)
    finally:
        ctrl.stop()
        adapter.close()
        l1.close()


def test_oversized_head_is_not_starved_past_bypass_limit():
    """When the head request exceeds the inflight watermark (needs idle L1),
    at most _MAX_OVERSIZED_HEAD_BYPASS smaller requests may bypass it."""
    chunk = 262_144
    # L1 = 32 objs; watermark = 0.25 => budget = 8 objs
    l1 = make_l1(chunk * 32)
    layout = make_layout(chunk)
    adapter, adapter_desc = make_mock_l2()

    holder_keys = [make_key(i) for i in range(4)]
    giant_keys = [make_key(100 + i) for i in range(10)]  # 10 > budget(8)
    small_batches = [[make_key(200 + i)] for i in range(_MAX_OVERSIZED_HEAD_BYPASS + 2)]
    all_keys = holder_keys + giant_keys + [k for b in small_batches for k in b]
    store_in_l2(l1, adapter, all_keys, layout)

    l1_desc = L1ManagerDescriptor(index=l1.l1_manager_id, config=l1.config)
    ctrl = PrefetchController(
        l1_managers=[l1],
        l1_manager_descriptors=[l1_desc],
        l2_adapters=[adapter],
        adapter_descriptors=[adapter_desc],
        policy=DefaultPrefetchPolicy(),
        inflight_watermark=0.25,
    )
    ctrl.start()
    try:
        holder_id = ctrl.submit_prefetch_request(spec_for(holder_keys, layout))
        assert wait_result(ctrl, holder_id).l2_hit_count == 4

        giant_id = ctrl.submit_prefetch_request(spec_for(giant_keys, layout))
        assert wait_cond(lambda: ctrl.report_status()["pending_queue_size"] == 1)

        # First _MAX_OVERSIZED_HEAD_BYPASS small requests bypass and complete.
        for i in range(_MAX_OVERSIZED_HEAD_BYPASS):
            sid = ctrl.submit_prefetch_request(spec_for(small_batches[i], layout))
            assert wait_result(ctrl, sid, timeout=2.0).l2_hit_count == 1
            l1.finish_read(small_batches[i])

        # The next small request must NOT bypass once bypass cap is reached.
        extra_id = ctrl.submit_prefetch_request(
            spec_for(small_batches[_MAX_OVERSIZED_HEAD_BYPASS], layout)
        )
        assert wait_cond(lambda: ctrl.report_status()["pending_queue_size"] == 2)
        time.sleep(0.05)
        assert ctrl.query_prefetch_result(extra_id) is None

        # Releasing holder lets giant head run first, then extra small request.
        l1.finish_read(holder_keys)
        assert wait_result(ctrl, giant_id, timeout=2.0).l2_hit_count == 10
        l1.finish_read(giant_keys)
        assert wait_result(ctrl, extra_id, timeout=2.0).l2_hit_count == 1
        l1.finish_read(small_batches[_MAX_OVERSIZED_HEAD_BYPASS])
    finally:
        ctrl.stop()
        adapter.close()
        l1.close()


def test_on_demand_eviction_resolves_watermark_gap_oom_and_fast_wakeup():
    """On-demand eviction reclaims unlocked LRU objects below trigger_watermark
    so a valid prefetch (< inflight_watermark) succeeds 100% instead of OOMing,
    and wakes in milliseconds instead of waiting for time.sleep(1)."""
    chunk = 262_144
    # L1 = 32 objs = 8 MiB; trigger_watermark = 0.80, inflight = 0.50 (16 objs)
    l1 = make_l1(chunk * 32)
    layout = make_layout(chunk)
    adapter, adapter_desc = make_mock_l2()

    target_keys = [make_key(500 + i) for i in range(12)]  # 37.5% < 50% inflight
    store_in_l2(l1, adapter, target_keys, layout)

    evict_ctrl = L1EvictionController(
        l1_manager=l1,
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
            trigger_watermark=0.80,
            eviction_ratio=0.20,
        ),
    )
    evict_ctrl.start()

    # Fill L1 to 75% (24/32 objs < 80% trigger_watermark -> 8 free < 12 needed)
    filler_keys = [make_key(1000 + i) for i in range(24)]
    res = l1.reserve_write(filler_keys, [False] * 24, layout, tag="fill")
    assert all(res[k][1] is not None for k in filler_keys)
    l1.finish_write(filler_keys, tag="fill")

    l1_desc = L1ManagerDescriptor(index=l1.l1_manager_id, config=l1.config)
    ctrl = PrefetchController(
        l1_managers=[l1],
        l1_manager_descriptors=[l1_desc],
        l2_adapters=[adapter],
        adapter_descriptors=[adapter_desc],
        policy=DefaultPrefetchPolicy(),
        inflight_watermark=0.50,
        eviction_requesters={l1.l1_manager_id: evict_ctrl.request_eviction},
    )
    ctrl.start()
    try:
        t0 = time.perf_counter()
        req_id = ctrl.submit_prefetch_request(spec_for(target_keys, layout))
        result = wait_result(ctrl, req_id, timeout=2.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert result.l2_hit_count == 12
        assert elapsed_ms < 250.0  # Far below the old 1,000 ms periodic sleep
        l1.finish_read(target_keys)
    finally:
        ctrl.stop()
        t_stop = time.perf_counter()
        evict_ctrl.stop()
        stop_ms = (time.perf_counter() - t_stop) * 1000.0
        assert stop_ms < 250.0  # Instant wakeup on stop(), no 1s sleep
        adapter.close()
        l1.close()


def test_on_demand_eviction_returns_promptly_when_nothing_evictable():
    """When 100% of L1 is read-locked, on-demand eviction does not hang."""
    chunk = 262_144
    l1 = make_l1(chunk * 16)
    layout = make_layout(chunk)
    adapter, adapter_desc = make_mock_l2()

    target_keys = [make_key(900 + i) for i in range(4)]
    store_in_l2(l1, adapter, target_keys, layout)

    evict_ctrl = L1EvictionController(
        l1_manager=l1,
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
            trigger_watermark=0.80,
            eviction_ratio=0.20,
        ),
    )
    evict_ctrl.start()

    # Fill 100% of L1 and read-lock every object so nothing can be evicted.
    locked_keys = [make_key(2000 + i) for i in range(16)]
    res = l1.reserve_write(locked_keys, [False] * 16, layout, tag="lock")
    assert all(res[k][1] is not None for k in locked_keys)
    l1.finish_write(locked_keys, tag="lock")
    l1.reserve_read(locked_keys)

    l1_desc = L1ManagerDescriptor(index=l1.l1_manager_id, config=l1.config)
    ctrl = PrefetchController(
        l1_managers=[l1],
        l1_manager_descriptors=[l1_desc],
        l2_adapters=[adapter],
        adapter_descriptors=[adapter_desc],
        policy=DefaultPrefetchPolicy(),
        inflight_watermark=0.50,
        eviction_requesters={l1.l1_manager_id: evict_ctrl.request_eviction},
    )
    ctrl.start()
    try:
        t0 = time.perf_counter()
        req_id = ctrl.submit_prefetch_request(spec_for(target_keys, layout))
        result = wait_result(ctrl, req_id, timeout=2.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert result.l2_hit_count == 0
        assert elapsed_ms < 250.0
    finally:
        l1.finish_read(locked_keys)
        ctrl.stop()
        evict_ctrl.stop()
        adapter.close()
        l1.close()


def test_storage_manager_reserve_write_evicts_below_watermark():
    """Cold STORE (StorageManager.reserve_write) also triggers on-demand L1
    eviction when L1 sits below trigger_watermark (e.g. 75% < 80%) so large
    multi-chunk stores are not silently dropped."""
    chunk = 262_144  # 256 KiB
    # L1 = 32 objs = 8 MiB; trigger_watermark = 0.80 (25.6 objs)
    sm_cfg = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=chunk * 32,
                init_size_in_bytes=chunk * 32,
                use_lazy=False,
                align_bytes=4096,
                shm_name="",
            ),
            write_ttl_seconds=300,
            read_ttl_seconds=300,
        ),
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
            trigger_watermark=0.80,
            eviction_ratio=0.20,
        ),
        l2_adapter_config=L2AdaptersConfig(
            adapters=[MockL2AdapterConfig(max_size_gb=1.0, mock_bandwidth_gb=100.0)]
        ),
    )
    layout = make_layout(chunk)
    sm = StorageManager(sm_cfg)
    try:
        # 2 batches of 12 objs = 24/32 objs = 75% full (< 80% trigger_watermark)
        for batch in range(3):
            keys = [make_key(5000 + batch * 100 + i) for i in range(12)]
            reserved = sm.reserve_write(keys, layout)
            assert len(reserved) == 12
            sm.finish_write(list(reserved.keys()), l1_owners_of(reserved))
            # Wait briefly so StoreController finishes offloading & releases L1 locks
            time.sleep(0.1)
    finally:
        sm.close()
