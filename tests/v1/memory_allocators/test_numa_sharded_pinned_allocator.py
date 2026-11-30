# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for NUMA shard planning and NumaShardedPinnedAllocator."""

# Future
from __future__ import annotations

# Standard
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import argparse
import ctypes
import importlib.util
import logging
import os
import subprocess
import sys
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.cli.commands.server import ServerCommand
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.config import (
    DRAML1ManagerConfig,
    EvictionConfig,
    GdsL1Config,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
    get_arg_parser,
    l1_exposes_single_memory_region,
    parse_args_to_config,
    validate_l1_numa_sharding_compatibility,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mooncake_store_l2_adapter import (
    MooncakeStoreL2AdapterConfig,
)
from lmcache.v1.distributed.memory_manager.l1_memory_manager import L1MemoryManager
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.gpu_connector import gpu_ops
from lmcache.v1.memory_management import (
    MemoryAllocatorInterface,
    MemoryFormat,
    uses_native_pinned_dma,
)
from lmcache.v1.server_common.memory.allocators.lazy_memory_allocator import (
    LazyMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.mixed_memory_allocator import (
    MixedMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.numa_shard_planner import (
    NumaNodeInfo,
    discover_process_numa_nodes,
    plan_numa_shards,
    read_numa_memfree_bytes,
)
from lmcache.v1.server_common.memory.allocators.numa_sharded_pinned_allocator import (
    NumaShardedPinnedAllocator,
)
from lmcache.v1.server_common.memory.allocators.tensor_memory_allocator import (
    TensorMemoryAllocator,
)
from tests.import_utils import lmcache_subprocess_env

GiB = 1 << 30
MiB = 1 << 20


class _FakePinnedPool:
    _BASE_ALIGN = 65536

    def __init__(self, fail_on_call: int | None = None, misalign_by: int = 0) -> None:
        self._fail_on_call = fail_on_call
        self._misalign_by = misalign_by
        self._calls = 0
        self._buffers: dict[int, ctypes.Array[ctypes.c_uint8]] = {}
        self.allocated_ptrs: list[int] = []
        self.freed_ptrs: list[int] = []

    def alloc(self, size: int, flags: int = 0) -> int:
        self._calls += 1
        if self._fail_on_call == self._calls:
            raise RuntimeError("pinned host allocation failed")
        buf = (ctypes.c_uint8 * (size + self._BASE_ALIGN + abs(self._misalign_by)))()
        aligned = (ctypes.addressof(buf) + self._BASE_ALIGN - 1) & ~(
            self._BASE_ALIGN - 1
        )
        ptr = aligned + self._misalign_by
        self._buffers[ptr] = buf
        self.allocated_ptrs.append(ptr)
        return ptr

    def free(self, ptr: int) -> None:
        self.freed_ptrs.append(ptr)
        self._buffers.pop(ptr, None)


def _make_nodes(count: int = 8, cpus_per_node: int = 24) -> list[NumaNodeInfo]:
    return [
        NumaNodeInfo(
            node_id=i,
            cpus=frozenset(range(i * cpus_per_node, (i + 1) * cpus_per_node)),
            mem_total_bytes=256 * GiB,
        )
        for i in range(count)
    ]


@contextmanager
def _mock_numa_env(
    pool: _FakePinnedPool,
    nodes: list[NumaNodeInfo],
    memfree: dict[int, int] | None = None,
    free_fn=None,
    device_type: str = "cpu",
    reg_span: int | None = None,
):
    mem_map = memfree or {n.node_id: 128 * GiB for n in nodes}
    affinity_log: list[frozenset[int]] = []
    dev_events: list[tuple[str, int]] = []
    fake_ops = SimpleNamespace(
        ensure_native=lambda: None,
        alloc_pinned_ptr=pool.alloc,
        free_pinned_ptr=free_fn or pool.free,
        pinned_registration_span=(
            (lambda size: reg_span) if reg_span is not None else (lambda size: size)
        ),
    )
    fake_torch_dev = SimpleNamespace(
        is_available=lambda: device_type != "cpu",
        current_device=lambda: 3,
        set_device=lambda dev: dev_events.append(("set_device", dev)),
        synchronize=lambda dev: dev_events.append(("synchronize", dev)),
    )
    mod = "lmcache.v1.server_common.memory.allocators.numa_sharded_pinned_allocator"
    with (
        patch(f"{mod}.device_ops", fake_ops),
        patch(f"{mod}.torch_dev", fake_torch_dev),
        patch(f"{mod}.torch_device_type", device_type),
        patch(f"{mod}.discover_process_numa_nodes", return_value=nodes),
        patch(
            f"{mod}.read_numa_memfree_bytes",
            side_effect=lambda nids: {n: mem_map[n] for n in nids},
        ),
        patch(f"{mod}.os.sched_getaffinity", return_value=set(range(32)), create=True),
        patch(
            f"{mod}.os.sched_setaffinity",
            side_effect=lambda _pid, cpus: affinity_log.append(frozenset(cpus)),
            create=True,
        ),
    ):
        yield affinity_log, dev_events


def test_discover_process_numa_nodes_respects_cpuset_and_mems(
    tmp_path: Path,
) -> None:
    (tmp_path / "online").write_text("0-3\n", encoding="utf-8")
    for nid, (cpulist, mem_kb, free_kb) in {
        0: ("0-7", 256 * 1024 * 1024, 180 * 1024 * 1024),
        1: ("8-15", 256 * 1024 * 1024, 170 * 1024 * 1024),
        2: ("16-23", 0, 0),
        3: ("24-31", 256 * 1024 * 1024, 160 * 1024 * 1024),
    }.items():
        ndir = tmp_path / f"node{nid}"
        ndir.mkdir()
        (ndir / "cpulist").write_text(f"{cpulist}\n", encoding="utf-8")
        (ndir / "meminfo").write_text(
            f"Node {nid} MemTotal: {mem_kb} kB\nNode {nid} MemFree: {free_kb} kB\n",
            encoding="utf-8",
        )

    status_all = tmp_path / "status_all"
    status_all.write_text("Mems_allowed_list:\t0-3\n", encoding="utf-8")
    nodes = discover_process_numa_nodes(
        sysfs_root=tmp_path,
        allowed_cpus=frozenset(range(16)),
        status_path=status_all,
    )
    assert [n.node_id for n in nodes] == [0, 1]

    status_subset = tmp_path / "status_subset"
    status_subset.write_text("Mems_allowed_list:\t1,3\n", encoding="utf-8")
    nodes = discover_process_numa_nodes(
        sysfs_root=tmp_path,
        allowed_cpus=frozenset(range(16)),
        status_path=status_subset,
    )
    assert [n.node_id for n in nodes] == [1]

    with pytest.raises(ValueError, match="No online NUMA node"):
        discover_process_numa_nodes(
            sysfs_root=tmp_path,
            allowed_cpus=frozenset(range(8)),
            status_path=status_subset,
        )
    assert read_numa_memfree_bytes([0, 3], sysfs_root=tmp_path)[0] == 180 * GiB

    # Directory in place of meminfo triggers OSError reliably even under root.
    bad_dir = tmp_path / "node9" / "meminfo"
    bad_dir.mkdir(parents=True)
    records: list[logging.LogRecord] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    planner_logger = logging.getLogger(
        "lmcache.v1.server_common.memory.allocators.numa_shard_planner"
    )
    handler = _ListHandler(level=logging.WARNING)
    planner_logger.addHandler(handler)
    try:
        assert read_numa_memfree_bytes([9], sysfs_root=tmp_path) == {}
    finally:
        planner_logger.removeHandler(handler)
    assert any("Failed to read NUMA meminfo" in r.getMessage() for r in records)


def test_planner_water_filling_and_fallbacks() -> None:
    nodes = _make_nodes(8)
    even = plan_numa_shards(480 * GiB, 4096, nodes, {i: 180 * GiB for i in range(8)})
    assert [p.size_bytes for p in even] == [60 * GiB] * 8

    skew_mem = {
        0: 184 * GiB,
        1: 145 * GiB,
        2: 8 * GiB,
        3: 12 * GiB,
        4: 173 * GiB,
        5: 147 * GiB,
        6: 14 * GiB,
        7: 9 * GiB,
    }
    skew = {
        p.node_id: p.size_bytes
        for p in plan_numa_shards(480 * GiB, 4096, nodes, skew_mem)
    }
    assert sum(skew.values()) == 480 * GiB
    assert set(skew) == {0, 1, 4, 5}
    post = [skew_mem[n] - skew[n] for n in (0, 1, 4, 5)]
    assert max(post) - min(post) <= 65536 and min(post) >= 42 * GiB

    block = 65536
    capped = plan_numa_shards(
        10 * block, block, _make_nodes(4), dict.fromkeys(range(4), 3 * block)
    )
    assert [s.size_bytes // block for s in capped] == [3, 3, 2, 2]

    low = plan_numa_shards(480 * GiB, 4096, nodes, {i: 30 * GiB for i in range(8)})
    assert [p.size_bytes for p in low] == [60 * GiB] * 8


def test_sharded_allocator_batch_integrity_oom_rollback_and_device_sync() -> None:
    pool = _FakePinnedPool()
    nodes = _make_nodes(4, cpus_per_node=4)
    with _mock_numa_env(pool, nodes, device_type="npu") as (affinity_log, dev_events):
        alloc = NumaShardedPinnedAllocator(16 * MiB, align_bytes=4096)
        try:
            assert isinstance(alloc, MemoryAllocatorInterface)
            assert not isinstance(alloc, LazyMemoryAllocator)
            assert uses_native_pinned_dma(alloc) is True
            assert affinity_log[:4] == [n.cpus for n in nodes]
            assert affinity_log[-1] == frozenset(range(32))

            shape = torch.Size([1024, 1024])
            batch = alloc.batched_allocate(
                shape, torch.uint8, batch_size=10, fmt=MemoryFormat.KV_2LTD
            )
            assert batch is not None and len(batch) == 10
            for idx, obj in enumerate(batch):
                assert obj.parent() is alloc and obj.data_ptr % 4096 == 0
                assert obj.tensor is not None
                obj.tensor.fill_(idx + 1)
            for idx, obj in enumerate(batch):
                assert obj.tensor is not None
                assert int(obj.tensor[0, 0].item()) == idx + 1

            assert alloc.get_memory_usage() == (10 * MiB, 16 * MiB)
            assert alloc.batched_allocate(shape, torch.uint8, batch_size=7) is None
            assert alloc.get_memory_usage() == (10 * MiB, 16 * MiB)

            rem = alloc.batched_allocate(shape, torch.uint8, batch_size=6)
            assert rem is not None and alloc.get_memory_usage() == (16 * MiB, 16 * MiB)

            alloc.batched_free(batch)
            for obj in rem:
                alloc.free(obj)
            assert alloc.get_memory_usage() == (0, 16 * MiB)
            assert alloc.memcheck() is True
        finally:
            alloc.close()
        assert pool.freed_ptrs == list(reversed(pool.allocated_ptrs))
        assert ("synchronize", 3) in dev_events
        assert ("set_device", 3) in dev_events


def test_native_pinned_dma_contract_and_gpu_ops_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert uses_native_pinned_dma(MagicMock(spec=LazyMemoryAllocator)) is True
    assert uses_native_pinned_dma(MagicMock(spec=NumaShardedPinnedAllocator)) is True
    assert uses_native_pinned_dma(MagicMock(spec=MixedMemoryAllocator)) is False
    backing = torch.zeros(64 * 1024, dtype=torch.uint8)
    tensor_alloc = TensorMemoryAllocator(backing)
    assert uses_native_pinned_dma(tensor_alloc) is False
    assert uses_native_pinned_dma(object()) is False
    assert uses_native_pinned_dma(None) is False

    pool = _FakePinnedPool()
    with _mock_numa_env(pool, _make_nodes(2)):
        alloc = NumaShardedPinnedAllocator(4 * MiB, align_bytes=4096)
        try:
            obj = alloc.allocate(torch.Size([4096]), torch.uint8, MemoryFormat.KV_2LTD)
            assert obj is not None
            calls: list[tuple[object, ...]] = []
            monkeypatch.setattr(
                gpu_ops,
                "device_ops",
                SimpleNamespace(
                    lmcache_memcpy_async=lambda *args: calls.append(args),
                ),
            )
            fake_gpu = torch.zeros(4096, dtype=torch.uint8)
            gpu_ops.lmcache_memcpy_async_h2d(obj, fake_gpu)
            gpu_ops.lmcache_memcpy_async_d2h(fake_gpu, obj)
            assert len(calls) == 2
            assert calls[0][0] == fake_gpu.data_ptr()
            assert calls[0][1] == obj.data_ptr
            assert calls[0][5] == LazyMemoryAllocator.PIN_CHUNK_SIZE
            assert calls[1][0] == obj.data_ptr
            assert calls[1][1] == fake_gpu.data_ptr()
            alloc.free(obj)
        finally:
            alloc.close()

    # Chunked host-registration span (< shard size) prevents cross-segment slices.
    seg_pool = _FakePinnedPool()
    with _mock_numa_env(seg_pool, _make_nodes(1), reg_span=1 * MiB):
        seg_alloc = NumaShardedPinnedAllocator(2 * MiB, align_bytes=4096)
        try:
            assert (
                seg_alloc.allocate(
                    torch.Size([1 * MiB + 4096]), torch.uint8, MemoryFormat.KV_2LTD
                )
                is None
            )
            a = seg_alloc.allocate(
                torch.Size([768 * 1024]), torch.uint8, MemoryFormat.KV_2LTD
            )
            b = seg_alloc.allocate(
                torch.Size([512 * 1024]), torch.uint8, MemoryFormat.KV_2LTD
            )
            assert a is not None and b is not None
            assert a.meta.address == 0
            assert b.meta.address == 1 * MiB
            seg_alloc.batched_free([a, b])
        finally:
            seg_alloc.close()


def test_init_wrap_alignment_failures_and_close_retry() -> None:
    pool_oom = _FakePinnedPool(fail_on_call=3)
    with _mock_numa_env(pool_oom, _make_nodes(4)) as (affinity_log, _):
        with pytest.raises(RuntimeError, match="pinned host allocation failed"):
            NumaShardedPinnedAllocator(16 * MiB, align_bytes=4096)
    assert len(pool_oom.allocated_ptrs) == 2
    assert pool_oom.freed_ptrs == list(reversed(pool_oom.allocated_ptrs))
    assert affinity_log[-1] == frozenset(range(32))

    pool_wrap = _FakePinnedPool()
    with (
        _mock_numa_env(pool_wrap, _make_nodes(2)),
        patch.object(torch, "frombuffer", side_effect=RuntimeError("wrap failed")),
        pytest.raises(RuntimeError, match="wrap failed"),
    ):
        NumaShardedPinnedAllocator(2 * MiB, align_bytes=4096)
    assert pool_wrap.freed_ptrs == pool_wrap.allocated_ptrs

    pool_align = _FakePinnedPool(misalign_by=64)
    with (
        _mock_numa_env(pool_align, _make_nodes(2)),
        pytest.raises(RuntimeError, match="not aligned to align_bytes=4096"),
    ):
        NumaShardedPinnedAllocator(4 * MiB, align_bytes=4096)
    assert pool_align.freed_ptrs == pool_align.allocated_ptrs

    # Public close() contract: retain only the shard whose free_pinned_ptr
    # raised, block new allocations, and release it on a retry close().
    pool_close = _FakePinnedPool()
    attempts: list[int] = []

    def flaky_free(ptr: int) -> None:
        attempts.append(ptr)
        if len(attempts) == 1:
            raise RuntimeError("free failed once")
        pool_close.free(ptr)

    with _mock_numa_env(pool_close, _make_nodes(2), free_fn=flaky_free):
        alloc = NumaShardedPinnedAllocator(2 * MiB, align_bytes=4096)
        first, second = pool_close.allocated_ptrs
        with pytest.raises(RuntimeError, match="free failed once"):
            alloc.close()
        assert alloc.allocate(torch.Size([1]), torch.uint8) is None
        assert alloc.get_memory_usage() == (0, 1 * MiB)
        alloc.close()
        assert alloc.get_memory_usage() == (0, 0)
        alloc.close()
    assert attempts == [second, first, second]
    assert pool_close.freed_ptrs == [first, second]


def test_l1_memory_manager_and_thread_safety() -> None:
    pool = _FakePinnedPool()
    fake_spec = SimpleNamespace(
        device_type="cuda", backend_name="cuda", is_pin_supported=True
    )
    with (
        patch("lmcache.v1.distributed.config.current_device_spec", fake_spec),
        _mock_numa_env(pool, _make_nodes(4, cpus_per_node=4)),
    ):
        mem_cfg = L1MemoryManagerConfig(
            size_in_bytes=32 * MiB,
            use_lazy=True,
            align_bytes=4096,
            use_numa_sharding=True,
        )
        mgr = L1MemoryManager(mem_cfg)
        try:
            assert mgr.get_l1_memory_desc() is None
            layout = MemoryLayoutDesc(
                shapes=[torch.Size([256, 1024])], dtypes=[torch.uint8]
            )
            errors: list[BaseException] = []

            def _worker(seed: int) -> None:
                try:
                    for step in range(25):
                        err, objs = mgr.allocate(layout, count=4)
                        if err == L1Error.SUCCESS:
                            for obj in objs:
                                assert obj.tensor is not None
                                obj.tensor.fill_((seed + step) % 251)
                            mgr.free(objs)
                except BaseException as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors
            assert mgr.get_memory_usage() == (0, 32 * MiB)
        finally:
            mgr.close()

        sm_cfg = StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(memory_config=mem_cfg),
            eviction_config=EvictionConfig(eviction_policy="LRU"),
            l2_adapter_config=L2AdaptersConfig(adapters=[]),
        )
        assert l1_exposes_single_memory_region(sm_cfg) is False
        if sys.platform != "win32":
            sm = StorageManager(sm_cfg)
            sm.close()


def test_non_users_default_off_zero_regression() -> None:
    """Verify callers not enabling --l1-numa-sharding are completely unaffected."""
    pin_spec = SimpleNamespace(
        device_type="cuda", backend_name="cuda", is_pin_supported=True
    )
    cpu_spec = SimpleNamespace(
        device_type="cpu", backend_name="cpu", is_pin_supported=False
    )
    parser = get_arg_parser()

    # 1. Programmatic L1MemoryManagerConfig ignores LMCACHE_L1_NUMA_SHARDING env.
    with (
        patch("lmcache.v1.distributed.config.current_device_spec", pin_spec),
        patch.dict(os.environ, {"LMCACHE_L1_NUMA_SHARDING": "true"}, clear=False),
    ):
        prog_cfg = L1MemoryManagerConfig(size_in_bytes=64 * MiB, use_lazy=True)
        assert prog_cfg.use_numa_sharding is False

    # 2. Sharding OFF + single-region L2 adapters (mooncake_store RDMA & nixl_store),
    #    P2P, engine_driven, GDS L1, and hand-crafted Namespace all succeed cleanly.
    with (
        patch("lmcache.v1.distributed.config.current_device_spec", pin_spec),
        patch.dict(os.environ, {}, clear=False),
    ):
        os.environ.pop("LMCACHE_L1_NUMA_SHARDING", None)
        cfg_mc_off = parse_args_to_config(
            parser.parse_args(
                [
                    "--l1-size-gb",
                    "16",
                    "--eviction-policy",
                    "LRU",
                    "--l2-adapter",
                    '{"type": "mooncake_store", "protocol": "rdma"}',
                ]
            )
        )
        assert cfg_mc_off.l1_manager_config.memory_config.use_numa_sharding is False
        assert l1_exposes_single_memory_region(cfg_mc_off) is True
        validate_l1_numa_sharding_compatibility(
            cfg_mc_off, p2p_enabled=True, transfer_mode="engine_driven"
        )

        # Simulate nixl_store single-region L2 with sharding OFF.
        dram_mc_off = MooncakeStoreL2AdapterConfig.from_dict(
            {"type": "mooncake_store", "protocol": "rdma"}
        )
        with patch(
            "lmcache.v1.distributed.config.requires_single_l1_memory_region",
            return_value="nixl_store",
        ):
            cfg_nixl_off = StorageManagerConfig(
                l1_manager_config=L1ManagerConfig(
                    memory_config=L1MemoryManagerConfig(
                        size_in_bytes=64 * MiB, use_lazy=True
                    )
                ),
                eviction_config=EvictionConfig(eviction_policy="LRU"),
                l2_adapter_config=L2AdaptersConfig(adapters=[dram_mc_off]),
            )
            validate_l1_numa_sharding_compatibility(cfg_nixl_off)

        cfg_gds_off = parse_args_to_config(
            parser.parse_args(
                [
                    "--l1-size-gb",
                    "16",
                    "--eviction-policy",
                    "LRU",
                    "--gds-l1-path",
                    "/tmp/gds_slab",
                ]
            )
        )
        assert cfg_gds_off.l1_manager_config.gds_l1_config is not None

        # Hand-crafted Namespace without l1_numa_sharding attribute stays compatible.
        manual_ns = argparse.Namespace(
            l2_prefetch_max_in_flight=None,
            l2_prefetch_inflight_watermark=0.5,
            eviction_policy="LRU",
            eviction_trigger_watermark=0.8,
            eviction_ratio=0.2,
            l1_manager=[],
            l1_size_gb=4.0,
            l1_use_lazy=True,
            l1_init_size_gb=1,
            l1_align_bytes=4096,
            l1_devdax_path=None,
            l1_mlock=False,
            l1_write_ttl_seconds=600,
            l1_read_ttl_seconds=300,
            l2_store_policy="default",
            l2_prefetch_policy="default",
            periodic_notifier_interval_ms=5,
        )
        assert (
            parse_args_to_config(
                manual_ns
            ).l1_manager_config.memory_config.use_numa_sharding
            is False
        )

    # 3. CPU-only backend with sharding OFF auto-disables lazy without raising.
    with (
        patch("lmcache.v1.distributed.config.current_device_spec", cpu_spec),
        patch.dict(os.environ, {}, clear=False),
    ):
        os.environ.pop("LMCACHE_L1_NUMA_SHARDING", None)
        cfg_cpu_off = parse_args_to_config(
            parser.parse_args(["--l1-size-gb", "4", "--eviction-policy", "LRU"])
        )
        assert cfg_cpu_off.l1_manager_config.memory_config.use_lazy is False
        assert cfg_cpu_off.l1_manager_config.memory_config.use_numa_sharding is False


def test_opt_in_cli_env_precedence_compatibility_and_subprocess_cli(
    tmp_path: Path,
) -> None:
    pin_spec = SimpleNamespace(
        device_type="npu", backend_name="npu", is_pin_supported=True
    )
    cpu_spec = SimpleNamespace(
        device_type="cpu", backend_name="cpu", is_pin_supported=False
    )
    parser = get_arg_parser()
    with (
        patch("lmcache.v1.distributed.config.current_device_spec", pin_spec),
        patch.dict(os.environ, {}, clear=False),
    ):
        os.environ.pop("LMCACHE_L1_NUMA_SHARDING", None)
        cfg_on = parse_args_to_config(
            parser.parse_args(
                [
                    "--l1-size-gb",
                    "480",
                    "--eviction-policy",
                    "LRU",
                    "--l1-numa-sharding",
                ]
            )
        )
        assert cfg_on.l1_manager_config.memory_config.use_numa_sharding is True
        assert l1_exposes_single_memory_region(cfg_on) is False

        with pytest.raises(ValueError, match="incompatible with: P2P"):
            validate_l1_numa_sharding_compatibility(cfg_on, p2p_enabled=True)
        with pytest.raises(ValueError, match="supported_transfer_mode"):
            validate_l1_numa_sharding_compatibility(
                cfg_on, transfer_mode="engine_driven"
            )

        # Single-region L2 adapter (mooncake_store RDMA & nixl_store) + sharding ON.
        with pytest.raises(
            ValueError, match="incompatible with: L2 adapter 'mooncake_store'"
        ):
            parse_args_to_config(
                parser.parse_args(
                    [
                        "--l1-size-gb",
                        "64",
                        "--eviction-policy",
                        "LRU",
                        "--l1-numa-sharding",
                        "--l2-adapter",
                        '{"type": "mooncake_store", "protocol": "rdma"}',
                    ]
                )
            )

        dram_mc = MooncakeStoreL2AdapterConfig.from_dict(
            {"type": "mooncake_store", "protocol": "rdma"}
        )
        with patch(
            "lmcache.v1.distributed.config.requires_single_l1_memory_region",
            return_value="nixl_store",
        ):
            with pytest.raises(
                ValueError, match="incompatible with: L2 adapter 'nixl_store'"
            ):
                StorageManagerConfig(
                    l1_manager_config=L1ManagerConfig(
                        memory_config=L1MemoryManagerConfig(
                            size_in_bytes=64 * MiB,
                            use_lazy=True,
                            use_numa_sharding=True,
                        )
                    ),
                    eviction_config=EvictionConfig(eviction_policy="LRU"),
                    l2_adapter_config=L2AdaptersConfig(adapters=[dram_mc]),
                )

            # Programmatic multi-L1: single-region adapter binds to the first
            # matching DRAM pool in placement order, so an earlier unsharded
            # DRAM pool must NOT falsely reject a sibling sharded DRAM pool.
            unsharded_dram = DRAML1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=64 * MiB,
                    use_lazy=True,
                ),
                tag="dram_primary",
                eviction=EvictionConfig(eviction_policy="LRU"),
            )
            sharded_dram = DRAML1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=64 * MiB,
                    use_lazy=True,
                    use_numa_sharding=True,
                ),
                tag="dram_sharded",
                eviction=EvictionConfig(eviction_policy="LRU"),
            )
            multi_cfg = StorageManagerConfig(
                l1_manager_config=unsharded_dram,
                l1_manager_configs=[unsharded_dram, sharded_dram],
                eviction_config=EvictionConfig(eviction_policy="LRU"),
                l2_adapter_config=L2AdaptersConfig(adapters=[dram_mc]),
            )
            validate_l1_numa_sharding_compatibility(multi_cfg)

            with pytest.raises(
                ValueError, match="incompatible with: L2 adapter 'nixl_store'"
            ):
                StorageManagerConfig(
                    l1_manager_config=sharded_dram,
                    l1_manager_configs=[sharded_dram, unsharded_dram],
                    eviction_config=EvictionConfig(eviction_policy="LRU"),
                    l2_adapter_config=L2AdaptersConfig(adapters=[dram_mc]),
                )

        with pytest.raises(ValueError, match="GDS L1"):
            StorageManagerConfig(
                l1_manager_config=L1ManagerConfig(
                    memory_config=L1MemoryManagerConfig(
                        size_in_bytes=64 * MiB,
                        use_lazy=True,
                        use_numa_sharding=True,
                    ),
                    gds_l1_config=GdsL1Config(
                        file_location="/tmp/gds_slab", size_in_bytes=64 * MiB
                    ),
                ),
                eviction_config=EvictionConfig(eviction_policy="LRU"),
                l2_adapter_config=L2AdaptersConfig(adapters=[]),
            )

        with pytest.raises(ValueError, match="requires --l1-use-lazy"):
            parse_args_to_config(
                parser.parse_args(
                    [
                        "--l1-size-gb",
                        "16",
                        "--eviction-policy",
                        "LRU",
                        "--no-l1-use-lazy",
                        "--l1-numa-sharding",
                    ]
                )
            )

    with (
        patch("lmcache.v1.distributed.config.current_device_spec", cpu_spec),
        pytest.raises(ValueError, match="supports memory pinning"),
    ):
        parse_args_to_config(
            parser.parse_args(
                [
                    "--l1-size-gb",
                    "16",
                    "--eviction-policy",
                    "LRU",
                    "--l1-numa-sharding",
                ]
            )
        )

    l1_json = (
        '{"type": "DRAM", "tag": "main", "size_gb": 16, '
        '"eviction": {"eviction_policy": "LRU"}}'
    )
    with (
        patch("lmcache.v1.distributed.config.current_device_spec", pin_spec),
        patch.dict(os.environ, {"LMCACHE_L1_NUMA_SHARDING": "true"}, clear=False),
    ):
        assert (
            parse_args_to_config(
                parser.parse_args(["--l1-size-gb", "64", "--eviction-policy", "LRU"])
            ).l1_manager_config.memory_config.use_numa_sharding
            is True
        )
        assert (
            parse_args_to_config(
                parser.parse_args(
                    [
                        "--l1-size-gb",
                        "64",
                        "--eviction-policy",
                        "LRU",
                        "--no-l1-numa-sharding",
                    ]
                )
            ).l1_manager_config.memory_config.use_numa_sharding
            is False
        )
        with pytest.raises(
            ValueError, match="LMCACHE_L1_NUMA_SHARDING is not supported"
        ):
            parse_args_to_config(parser.parse_args(["--l1-manager", l1_json]))

    # End-to-end CLI dispatch through `lmcache server` command verifying P2P guard.
    srv_parser = argparse.ArgumentParser()
    srv_cmd = ServerCommand()
    srv_cmd.register(srv_parser.add_subparsers())
    srv_args = srv_parser.parse_args(
        [
            "server",
            "--l1-size-gb",
            "4",
            "--eviction-policy",
            "LRU",
            "--l1-numa-sharding",
            "--p2p-advertise-url",
            "127.0.0.1:8700",
            "--coordinator-url",
            "http://127.0.0.1:8800",
        ]
    )
    with (
        patch("lmcache.v1.distributed.config.current_device_spec", pin_spec),
        pytest.raises(ValueError, match="incompatible with: P2P"),
    ):
        srv_cmd.execute(srv_args)


@pytest.mark.skipif(
    importlib.util.find_spec("lmcache.lmcache_native") is None,
    reason="Fresh CLI process requires the native extension",
)
def test_server_cli_subprocess_rejects_conflicting_flags(tmp_path: Path) -> None:
    l1_json = (
        '{"type": "DRAM", "tag": "main", "size_gb": 16, '
        '"eviction": {"eviction_policy": "LRU"}}'
    )
    env = {
        **lmcache_subprocess_env(),
        "LMCACHE_TRACK_USAGE": "false",
        "LMCACHE_DISABLE_BANNER": "1",
    }
    env.pop("LMCACHE_L1_NUMA_SHARDING", None)
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "lmcache.cli.main",
            "server",
            "--l1-manager",
            l1_json,
            "--l1-numa-sharding",
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode != 0
    assert "Use either --l1-manager or legacy L1 flags" in proc.stderr
