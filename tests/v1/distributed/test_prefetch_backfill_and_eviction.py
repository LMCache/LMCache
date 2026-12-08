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
import pytest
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


def _make_storage_manager(
    size_bytes: int,
    *,
    align_bytes: int = 4096,
    trigger_watermark: float = 0.80,
) -> StorageManager:
    sm_cfg = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=size_bytes,
                init_size_in_bytes=size_bytes,
                use_lazy=False,
                align_bytes=align_bytes,
                shm_name="",
            ),
            write_ttl_seconds=300,
            read_ttl_seconds=300,
        ),
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
            trigger_watermark=trigger_watermark,
            eviction_ratio=0.20,
        ),
        l2_adapter_config=L2AdaptersConfig(
            adapters=[MockL2AdapterConfig(max_size_gb=1.0, mock_bandwidth_gb=100.0)]
        ),
    )
    return StorageManager(sm_cfg)


def test_oversized_store_does_not_empty_l1():
    """An oversized STORE (> L1 pool capacity) must fail without evicting
    existing resident data from L1."""
    chunk = 262_144  # 256 KiB; 32-block pool
    layout = make_layout(chunk)
    sm = _make_storage_manager(chunk * 32)
    try:
        # Populate 24 resident blocks (75% full).
        for batch in range(2):
            keys = [make_key(6000 + batch * 100 + i) for i in range(12)]
            reserved = sm.reserve_write(keys, layout)
            assert len(reserved) == 12
            sm.finish_write(list(reserved.keys()), l1_owners_of(reserved))
        time.sleep(0.1)

        l1 = sm.l1_managers()[0]
        used_before, _ = l1.get_memory_usage()
        assert used_before == 24 * chunk

        # Attempt to store 40 new blocks into a 32-block pool.
        oversized_keys = [make_key(6500 + i) for i in range(40)]
        reserved = sm.reserve_write(oversized_keys, layout)
        assert len(reserved) == 0

        # None of the 24 resident blocks may have been evicted.
        used_after, _ = l1.get_memory_usage()
        assert used_after == used_before
    finally:
        sm.close()


def test_duplicate_store_does_not_evict_resident_data():
    """Re-storing already-resident keys must return zero write reservations
    and evict nothing from a 75%-full pool."""
    chunk = 262_144  # 256 KiB; 32-block pool
    layout = make_layout(chunk)
    sm = _make_storage_manager(chunk * 32)
    try:
        first_batch = [make_key(7000 + i) for i in range(12)]
        second_batch = [make_key(7100 + i) for i in range(12)]
        for keys in (first_batch, second_batch):
            reserved = sm.reserve_write(keys, layout)
            assert len(reserved) == 12
            sm.finish_write(list(reserved.keys()), l1_owners_of(reserved))
        time.sleep(0.1)

        l1 = sm.l1_managers()[0]
        used_before, _ = l1.get_memory_usage()
        assert used_before == 24 * chunk

        # Re-storing the first 12 resident keys must not evict or re-reserve.
        dup_reserved = sm.reserve_write(first_batch, layout)
        assert len(dup_reserved) == 0

        used_after, _ = l1.get_memory_usage()
        assert used_after == used_before
    finally:
        sm.close()


def test_prefetch_does_not_evict_its_own_resident_l1_hits():
    """Admission must not evict unlocked keys before lookup read-locks them;
    a prefetch for 12 keys resident only in L1 must return all 12 hits."""
    chunk = 262_144
    # 32-block pool, inflight_watermark=0.5 (16-block budget), trigger=0.80.
    l1 = make_l1(chunk * 32)
    layout = make_layout(chunk)
    adapter, adapter_desc = make_mock_l2()

    holder_keys = [make_key(8000 + i) for i in range(4)]
    store_in_l2(l1, adapter, holder_keys, layout)

    evict_ctrl = L1EvictionController(
        l1_manager=l1,
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
            trigger_watermark=0.80,
            eviction_ratio=0.20,
        ),
    )
    evict_ctrl.start()

    # Seed 12 target keys directly in L1 ONLY (oldest LRU, zero copies in L2),
    # plus 8 newer filler keys (total 20/32 resident, 12 free before holder).
    target_keys = [make_key(8100 + i) for i in range(12)]
    filler_keys = [make_key(8200 + i) for i in range(8)]
    for keys, tag in ((target_keys, "t"), (filler_keys, "f")):
        res = l1.reserve_write(keys, [False] * len(keys), layout, tag=tag)
        assert all(res[k][1] is not None for k in keys)
        l1.finish_write(keys, tag=tag)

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
        # Holder loads 4 blocks from L2 -> 24/32 used (8 free < 12 target),
        # 4 locked (4 + 12 = 16 <= budget).
        holder_id = ctrl.submit_prefetch_request(spec_for(holder_keys, layout))
        assert wait_result(ctrl, holder_id).l2_hit_count == 4
        used_before, _ = l1.get_memory_usage()

        # Submit prefetch for the 12 L1-only target keys; admission protects
        # resident hits via _lock_l1_keys without evicting them.
        target_id = ctrl.submit_prefetch_request(spec_for(target_keys, layout))
        res = wait_result(ctrl, target_id, timeout=2.0)
        assert res.l1_hit_count == 12
        assert res.l2_hit_count == 0
        used_after, _ = l1.get_memory_usage()
        assert used_after == used_before

        l1.finish_read(holder_keys + target_keys)
    finally:
        ctrl.stop()
        evict_ctrl.stop()
        adapter.close()
        l1.close()


def test_multiple_overlapping_backfills_do_not_starve_watermark_head():
    """Aggregate outstanding backfill bytes (including finished requests whose
    readers still hold L1 locks) must stay within watermark_bytes - head_bytes."""
    chunk = 262_144
    # 32-block pool; inflight_watermark=0.5 => 16-block budget.
    # Holder=5, Head=12 (slack=4), three 3-block backfills (3 <= 4, 3+3=6 > 4).
    l1 = make_l1(chunk * 32)
    layout = make_layout(chunk)
    adapter, adapter_desc = make_mock_l2()

    holder_keys = [make_key(9000 + i) for i in range(5)]
    head_keys = [make_key(9100 + i) for i in range(12)]
    b1_keys = [make_key(9200 + i) for i in range(3)]
    b2_keys = [make_key(9300 + i) for i in range(3)]
    b3_keys = [make_key(9400 + i) for i in range(3)]
    store_in_l2(
        l1, adapter, holder_keys + head_keys + b1_keys + b2_keys + b3_keys, layout
    )

    l1_desc = L1ManagerDescriptor(index=l1.l1_manager_id, config=l1.config)
    ctrl = PrefetchController(
        l1_managers=[l1],
        l1_manager_descriptors=[l1_desc],
        l2_adapters=[adapter],
        adapter_descriptors=[adapter_desc],
        policy=DefaultPrefetchPolicy(),
        inflight_watermark=0.50,
    )
    ctrl.start()
    try:
        holder_id = ctrl.submit_prefetch_request(spec_for(holder_keys, layout))
        assert wait_result(ctrl, holder_id).l2_hit_count == 5

        head_id = ctrl.submit_prefetch_request(spec_for(head_keys, layout))
        assert wait_cond(lambda: ctrl.report_status()["pending_queue_size"] == 1)

        # Submit three 3-block requests; only b1 may backfill while b1's reader
        # keeps its read locks (3 <= 4 slack, but 3 + 3 = 6 > 4 slack).
        b1_id = ctrl.submit_prefetch_request(spec_for(b1_keys, layout))
        assert wait_result(ctrl, b1_id, timeout=2.0).l2_hit_count == 3

        b2_id = ctrl.submit_prefetch_request(spec_for(b2_keys, layout))
        b3_id = ctrl.submit_prefetch_request(spec_for(b3_keys, layout))
        assert wait_cond(lambda: ctrl.report_status()["pending_queue_size"] == 3)
        time.sleep(0.05)
        assert ctrl.query_prefetch_result(b2_id) is None
        assert ctrl.query_prefetch_result(b3_id) is None

        # Releasing holder (5 blocks) leaves only b1 (3 blocks) locked:
        # 3 + 12 = 15 <= 16 -> head starts immediately without waiting on b1!
        l1.finish_read(holder_keys)
        assert wait_result(ctrl, head_id, timeout=2.0).l2_hit_count == 12

        # Releasing b1 and head lets b2 and b3 complete.
        l1.finish_read(b1_keys + head_keys)
        assert wait_result(ctrl, b2_id, timeout=2.0).l2_hit_count == 3
        assert wait_result(ctrl, b3_id, timeout=2.0).l2_hit_count == 3
        l1.finish_read(b2_keys + b3_keys)
    finally:
        ctrl.stop()
        adapter.close()
        l1.close()


def test_on_demand_eviction_handles_mixed_object_sizes_without_false_oom():
    """With mixed large + small objects in L1, key-count LRU eviction must
    recheck actual free bytes and continue making progress until the target
    byte deficit is met instead of failing with a false OOM."""
    small_chunk = 4_096  # 4 KiB
    large_chunk = 262_144  # 256 KiB
    # 512 KiB pool = 128 x 4 KiB blocks.
    # Fill 28 oldest 4 KiB blocks (112 KiB) + 1 newer 256 KiB block = 368 KiB
    # (71.9% < 80% watermark), leaving 36 free 4 KiB blocks (144 KiB).
    # Storing 48 new 4 KiB blocks (192 KiB) requires reclaiming >= 12 small
    # 4 KiB blocks (48 KiB), which a single byte-ratio key-count pass under-evicts.
    sm = _make_storage_manager(512 * 1024, align_bytes=4096)
    small_layout = make_layout(small_chunk)
    large_layout = make_layout(large_chunk)
    try:
        small_old = [make_key(10000 + i) for i in range(28)]
        res_small = sm.reserve_write(small_old, small_layout)
        assert len(res_small) == 28
        sm.finish_write(list(res_small.keys()), l1_owners_of(res_small))

        large_key = [make_key(10100)]
        res_large = sm.reserve_write(large_key, large_layout)
        assert len(res_large) == 1
        sm.finish_write(list(res_large.keys()), l1_owners_of(res_large))
        time.sleep(0.1)

        new_48 = [make_key(10200 + i) for i in range(48)]
        reserved = sm.reserve_write(new_48, small_layout)
        assert len(reserved) == 48
        sm.finish_write(list(reserved.keys()), l1_owners_of(reserved))
    finally:
        sm.close()


def test_unrelated_reader_does_not_stall_eviction_above_or_below_watermark():
    """One unrelated read-locked chunk must not stall on-demand eviction for
    another L2 prefetch, whether L1 is below (75%) or above (90.6%) the
    trigger watermark."""
    chunk = 262_144
    # 32-block pool, inflight_watermark=0.5 (16-block budget), trigger=0.80.
    l1 = make_l1(chunk * 32)
    layout = make_layout(chunk)
    adapter, adapter_desc = make_mock_l2()

    below_wm_keys = [make_key(11000 + i) for i in range(12)]
    above_wm_keys = [make_key(11100 + i) for i in range(12)]
    store_in_l2(l1, adapter, below_wm_keys + above_wm_keys, layout)

    evict_ctrl = L1EvictionController(
        l1_manager=l1,
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
            trigger_watermark=0.80,
            eviction_ratio=0.20,
        ),
    )
    evict_ctrl.start()

    # 1 unrelated resident chunk + 23 unlocked filler chunks = 24/32 (75% < 80%).
    unrelated_key = [make_key(11200)]
    filler_keys = [make_key(11300 + i) for i in range(23)]
    for keys, tag in ((unrelated_key, "u"), (filler_keys, "f")):
        res = l1.reserve_write(keys, [False] * len(keys), layout, tag=tag)
        assert all(res[k][1] is not None for k in keys)
        l1.finish_write(keys, tag=tag)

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
        # Lock 1 unrelated chunk via prefetch so locked_bytes > 0 (not idle).
        u_id = ctrl.submit_prefetch_request(spec_for(unrelated_key, layout))
        assert wait_result(ctrl, u_id).l1_hit_count == 1

        # Case 1: Below watermark (75% full, 8 free < 12 needed) with 1 reader.
        t0 = time.perf_counter()
        id1 = ctrl.submit_prefetch_request(spec_for(below_wm_keys, layout))
        res1 = wait_result(ctrl, id1, timeout=2.0)
        elapsed1_ms = (time.perf_counter() - t0) * 1000.0
        assert res1.l2_hit_count == 12
        assert elapsed1_ms < 250.0
        l1.finish_read(below_wm_keys)

        # Top up to ~90.6% (29/32 used, 3 free < 12 needed) while unrelated
        # chunk stays read-locked.
        extra_keys = [make_key(11400 + i) for i in range(28)]
        res_extra = l1.reserve_write(extra_keys, [False] * len(extra_keys), layout)
        written = [k for k, (_, obj) in res_extra.items() if obj is not None]
        if written:
            l1.finish_write(written)

        # Case 2: Above watermark (~90% full) with 1 unrelated reader still held.
        t1 = time.perf_counter()
        id2 = ctrl.submit_prefetch_request(spec_for(above_wm_keys, layout))
        res2 = wait_result(ctrl, id2, timeout=2.0)
        elapsed2_ms = (time.perf_counter() - t1) * 1000.0
        assert res2.l2_hit_count == 12
        assert elapsed2_ms < 250.0
        l1.finish_read(above_wm_keys + unrelated_key)
    finally:
        ctrl.stop()
        evict_ctrl.stop()
        adapter.close()
        l1.close()


def test_aligned_physical_footprint_prevents_impossible_store_eviction():
    """63 objects of 2 KiB each require 63 aligned 4 KiB blocks (252 KiB) in a
    32-block (128 KiB) pool; the guard must use physical aligned size and skip
    eviction so all 24 existing residents remain intact."""
    align = 4_096
    sm = _make_storage_manager(32 * align, align_bytes=align)
    full_block_layout = make_layout(align)  # 4 KiB
    half_block_layout = make_layout(align // 2)  # 2 KiB logical -> 4 KiB physical
    try:
        residents = [make_key(12000 + i) for i in range(24)]
        res = sm.reserve_write(residents, full_block_layout)
        assert len(res) == 24
        sm.finish_write(list(res.keys()), l1_owners_of(res))
        time.sleep(0.1)

        l1 = sm.l1_managers()[0]
        used_before, _ = l1.get_memory_usage()
        assert used_before == 24 * align

        # 63 * 2 KiB = 126 KiB logical (< 128 KiB), but 63 * 4 KiB = 252 KiB phy.
        impossible = [make_key(12500 + i) for i in range(63)]
        reserved = sm.reserve_write(impossible, half_block_layout)
        assert len(reserved) == 0

        used_after, _ = l1.get_memory_usage()
        assert used_after == used_before
    finally:
        sm.close()


def test_priority_switch_preserves_normal_head_backfill_accounting():
    """Switching to a HIGH-priority queue and back must not reset a waiting
    NORMAL head's outstanding backfill accounting."""
    chunk = 262_144
    # 64-block pool; inflight_watermark=0.25 => 16-block budget (fits all 35
    # unique blocks in L1 without needing eviction).
    # Holder=5, NORMAL head=12 (slack=4), b1=3, b2=3.
    l1 = make_l1(chunk * 64)
    layout = make_layout(chunk)
    adapter, adapter_desc = make_mock_l2()

    holder_keys = [make_key(13000 + i) for i in range(5)]
    normal_head_keys = [make_key(13100 + i) for i in range(12)]
    b1_keys = [make_key(13200 + i) for i in range(3)]
    b2_keys = [make_key(13300 + i) for i in range(3)]
    high_head_keys = [make_key(13400 + i) for i in range(10)]
    high_small_keys = [make_key(13500 + i) for i in range(2)]
    store_in_l2(l1, adapter, holder_keys + normal_head_keys + b1_keys + b2_keys, layout)
    store_in_l2(l1, adapter, high_head_keys + high_small_keys, layout)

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
        assert wait_result(ctrl, holder_id).l2_hit_count == 5

        normal_head_id = ctrl.submit_prefetch_request(
            spec_for(normal_head_keys, layout)
        )
        assert wait_cond(lambda: ctrl.report_status()["pending_queue_size"] == 1)

        # Backfill b1 (3 <= 4 slack) and keep b1 read-locked.
        b1_id = ctrl.submit_prefetch_request(spec_for(b1_keys, layout))
        assert wait_result(ctrl, b1_id, timeout=2.0).l2_hit_count == 3

        # Switch to HIGH queue (5+3=8 held; HIGH head=10 blocked, HIGH small=2
        # backfills -> runs _try_backfill_request on HIGH head!).
        high_head_id = ctrl.submit_prefetch_request(
            spec_for(high_head_keys, layout, priority=PrefetchPriority.HIGH)
        )
        high_small_id = ctrl.submit_prefetch_request(
            spec_for(high_small_keys, layout, priority=PrefetchPriority.HIGH)
        )
        assert wait_result(ctrl, high_small_id, timeout=2.0).l2_hit_count == 2
        l1.finish_read(high_small_keys)

        # Drain high_head by releasing the first holder, then re-lock those 5
        # blocks via HIGH priority before releasing high_head so we return to
        # the same NORMAL head with holder (5) + b1 (3) still locked.
        l1.finish_read(holder_keys)
        assert wait_result(ctrl, high_head_id, timeout=2.0).l2_hit_count == 10

        holder2_id = ctrl.submit_prefetch_request(
            spec_for(holder_keys, layout, priority=PrefetchPriority.HIGH)
        )
        l1.finish_read(high_head_keys)
        assert wait_result(ctrl, holder2_id, timeout=2.0).l1_hit_count == 5

        # Now HIGH queue is empty, returning to the same NORMAL head (12 blocks)
        # with holder2 (5) + b1 (3) locked. b2 (3 blocks) MUST NOT backfill
        # because b1 (3) + b2 (3) = 6 > 4 slack!
        b2_id = ctrl.submit_prefetch_request(spec_for(b2_keys, layout))
        assert wait_cond(lambda: ctrl.report_status()["pending_queue_size"] == 2)
        time.sleep(0.05)
        assert ctrl.query_prefetch_result(b2_id) is None

        # Releasing holder2 (5) leaves only b1 (3) -> 3 + 12 = 15 <= 16 ->
        # NORMAL head starts immediately without waiting on b1!
        l1.finish_read(holder_keys)
        assert wait_result(ctrl, normal_head_id, timeout=2.0).l2_hit_count == 12

        l1.finish_read(b1_keys + normal_head_keys)
        assert wait_result(ctrl, b2_id, timeout=2.0).l2_hit_count == 3
        l1.finish_read(b2_keys)
    finally:
        ctrl.stop()
        adapter.close()
        l1.close()


def test_capacity_guard_counts_ordinary_read_locks_from_reserve_read():
    """Ordinary reserve_read locks (e.g. L2 store path) must count as
    non-evictable so an impossible STORE does not evict unlocked residents."""
    chunk = 262_144  # 256 KiB; 32-block pool
    layout = make_layout(chunk)
    sm = _make_storage_manager(chunk * 32)
    try:
        locked_16 = [make_key(14000 + i) for i in range(16)]
        unlocked_8 = [make_key(14100 + i) for i in range(8)]
        for keys in (locked_16, unlocked_8):
            res = sm.reserve_write(keys, layout)
            assert len(res) == len(keys)
            sm.finish_write(list(res.keys()), l1_owners_of(res))
        time.sleep(0.1)

        l1 = sm.l1_managers()[0]
        # Acquire ordinary read locks directly via reserve_read (not prefetch).
        read_res = l1.reserve_read(locked_16)
        assert all(obj is not None for _, obj in read_res.values())
        try:
            used_before, _ = l1.get_memory_usage()
            assert used_before == 24 * chunk

            # 20-block STORE needs 20 blocks, but 16 are read-locked -> max
            # unpinned capacity is 16 < 20. Must fail without evicting the 8
            # unlocked residents.
            store_20 = [make_key(14200 + i) for i in range(20)]
            reserved = sm.reserve_write(store_20, layout)
            assert len(reserved) == 0

            used_after, _ = l1.get_memory_usage()
            assert used_after == used_before
        finally:
            l1.finish_read(locked_16)
    finally:
        sm.close()


@pytest.mark.parametrize("resident_count", [0, 12])
def test_admission_uses_physical_aligned_sizes_for_l2_prefetches(
    resident_count: int,
) -> None:
    """Admission must charge allocator-aligned physical bytes (not logical
    bytes): 16 objects of 2 KiB each need 16 x 4 KiB blocks and must wait when
    only 15 physical blocks are available, then return all 16 hits once one
    ordinary read lock releases, including any reusable L1 prefix."""
    align = 4_096
    l1 = make_l1(32 * align)  # 32-block (128 KiB) pool, 4 KiB alignment
    full_layout = make_layout(align)  # 4 KiB
    half_layout = make_layout(align // 2)  # 2 KiB logical -> 4 KiB physical
    adapter, adapter_desc = make_mock_l2()

    # 16 target keys of 2 KiB each stored ONLY in L2 (64 KiB physical).
    target_16 = [make_key(15000 + i) for i in range(16)]
    store_in_l2(l1, adapter, target_16, half_layout)

    evict_ctrl = L1EvictionController(
        l1_manager=l1,
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
            trigger_watermark=1.0,
            eviction_ratio=0.20,
        ),
    )
    evict_ctrl.start()

    # Populate 17 resident 4 KiB blocks: 1 prefetch-locked + 16 ordinary
    # reserve_read locks -> 15 physical blocks (60 KiB) available (< 64 KiB).
    pf_holder = [make_key(15100)]
    ord_locked = [make_key(15200 + i) for i in range(16)]
    for keys, tag in ((pf_holder, "p"), (ord_locked, "o")):
        res = l1.reserve_write(keys, [False] * len(keys), full_layout, tag=tag)
        assert all(res[k][1] is not None for k in keys)
        l1.finish_write(keys, tag=tag)

    if resident_count:
        hits = target_16[:resident_count]
        copies = l1.reserve_write(hits, [False] * len(hits), half_layout)
        assert all(obj is not None for _, obj in copies.values())
        l1.finish_write(hits)

    read_res = l1.reserve_read(ord_locked)
    assert all(obj is not None for _, obj in read_res.values())

    l1_desc = L1ManagerDescriptor(index=l1.l1_manager_id, config=l1.config)
    ctrl = PrefetchController(
        l1_managers=[l1],
        l1_manager_descriptors=[l1_desc],
        l2_adapters=[adapter],
        adapter_descriptors=[adapter_desc],
        policy=DefaultPrefetchPolicy(),
        inflight_watermark=0.75,  # 24-block budget: 1 + 16 = 17 <= 24
        eviction_requesters={l1.l1_manager_id: evict_ctrl.request_eviction},
    )
    ctrl.start()
    try:
        # Hold 1 prefetch read lock so admission runs the headroom check.
        h_id = ctrl.submit_prefetch_request(spec_for(pf_holder, full_layout))
        assert wait_result(ctrl, h_id).l1_hit_count == 1

        # 16 x 2 KiB = 32 KiB logical, but 64 KiB physical > 60 KiB headroom.
        # Must stay pending rather than admitting into a 0/16 OOM.
        t_id = ctrl.submit_prefetch_request(spec_for(target_16, half_layout))
        assert wait_cond(lambda: ctrl.report_status()["pending_queue_size"] == 1)
        time.sleep(0.05)
        assert ctrl.query_prefetch_result(t_id) is None

        # Release a single ordinary read lock -> 16 blocks (64 KiB) available ->
        # the pending request can protect its prefix and stage the remaining cells.
        l1.finish_read([ord_locked[0]])
        res = wait_result(ctrl, t_id, timeout=2.0)
        assert res.l1_hit_count == resident_count
        assert res.l2_hit_count == 16 - resident_count
        l1.finish_read(target_16 + pf_holder + ord_locked[1:])
    finally:
        ctrl.stop()
        evict_ctrl.stop()
        adapter.close()
        l1.close()


def test_entirely_resident_lookup_does_not_wait_for_unrelated_read_locks():
    """A prefetch whose keys are already resident in L1 under shareable read
    locks allocates zero bytes and must complete immediately without waiting
    for unrelated read locks to release."""
    chunk = 262_144
    l1 = make_l1(chunk * 32)  # 32-block pool
    layout = make_layout(chunk)
    adapter, adapter_desc = make_mock_l2()

    evict_ctrl = L1EvictionController(
        l1_manager=l1,
        eviction_config=EvictionConfig(
            eviction_policy="LRU",
            trigger_watermark=0.80,
            eviction_ratio=0.20,
        ),
    )
    evict_ctrl.start()

    # 12 resident target keys + 1 prefetch holder + 12 unrelated read-locked
    # keys = 25/32 non-evictable (only 7 blocks headroom < 12 target).
    target_12 = [make_key(16000 + i) for i in range(12)]
    pf_holder = [make_key(16100)]
    unrelated_12 = [make_key(16200 + i) for i in range(12)]
    for keys, tag in ((target_12, "t"), (pf_holder, "p"), (unrelated_12, "u")):
        res = l1.reserve_write(keys, [False] * len(keys), layout, tag=tag)
        assert all(res[k][1] is not None for k in keys)
        l1.finish_write(keys, tag=tag)

    # Shareable read locks on target_12 and unrelated_12.
    assert all(obj is not None for _, obj in l1.reserve_read(target_12).values())
    assert all(obj is not None for _, obj in l1.reserve_read(unrelated_12).values())

    l1_desc = L1ManagerDescriptor(index=l1.l1_manager_id, config=l1.config)
    ctrl = PrefetchController(
        l1_managers=[l1],
        l1_manager_descriptors=[l1_desc],
        l2_adapters=[adapter],
        adapter_descriptors=[adapter_desc],
        policy=DefaultPrefetchPolicy(),
        inflight_watermark=0.75,
        eviction_requesters={l1.l1_manager_id: evict_ctrl.request_eviction},
    )
    ctrl.start()
    try:
        h_id = ctrl.submit_prefetch_request(spec_for(pf_holder, layout))
        assert wait_result(ctrl, h_id).l1_hit_count == 1
        used_before, _ = l1.get_memory_usage()

        # Must return 12/12 L1 hits immediately while unrelated_12 stays locked.
        t0 = time.perf_counter()
        t_id = ctrl.submit_prefetch_request(spec_for(target_12, layout))
        res = wait_result(ctrl, t_id, timeout=2.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert res.l1_hit_count == 12
        assert res.l2_hit_count == 0
        assert elapsed_ms < 250.0
        used_after, _ = l1.get_memory_usage()
        assert used_after == used_before

        l1.finish_read(target_12)  # release prefetch's shareable lock
        l1.finish_read(target_12)  # release original shareable lock
        l1.finish_read(unrelated_12 + pf_holder)
    finally:
        ctrl.stop()
        evict_ctrl.stop()
        adapter.close()
        l1.close()


@pytest.mark.parametrize("stage", [False, True])
def test_watermark_keeps_alignment_charge_after_lookup(stage: bool) -> None:
    """Staged and prefetched objects each occupy a whole allocator block."""
    block = 4096
    layout = make_layout(block // 2)
    l1 = make_l1(32 * block)
    adapter, desc = make_mock_l2()
    holder = [make_key(i) for i in range(10)]
    next_keys = [make_key(20 + i) for i in range(7)]
    store_in_l2(l1, adapter, holder + next_keys, layout)
    ctrl = PrefetchController(
        [l1],
        [L1ManagerDescriptor(index=l1.l1_manager_id, config=l1.config)],
        [adapter],
        [desc],
        DefaultPrefetchPolicy(),
        inflight_watermark=0.5,
    )
    ctrl.start()
    try:
        pinned = holder[:1] if stage else holder
        assert wait_result(
            ctrl, ctrl.submit_prefetch_request(spec_for(pinned, layout))
        ).l2_hit_count == len(pinned)
        if stage:
            result = l1.reserve_write(holder[1:], [False] * 9, layout, tag="store")
            assert all(obj is not None for _, obj in result.values())

        pending = ctrl.submit_prefetch_request(spec_for(next_keys, layout))
        assert not ctrl.wait_prefetch_result(pending, timeout=0.1)
        l1.finish_read(pinned)
        assert wait_result(ctrl, pending).l2_hit_count == len(next_keys)
        l1.finish_read(next_keys)
    finally:
        ctrl.stop()
        adapter.close()
        l1.close()
