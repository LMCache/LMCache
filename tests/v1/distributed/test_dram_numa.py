# SPDX-License-Identifier: Apache-2.0
"""Tagged DRAM NUMA placement through the MP CLI and L1 manager."""

# Standard
from pathlib import Path
from unittest.mock import MagicMock, Mock, call
import json
import mmap
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.system_detection import resolve_numa_sizes
from lmcache.v1.distributed.config import (
    L1MemoryManagerConfig,
    l1_exposes_single_memory_region,
    parse_args,
)
from lmcache.v1.distributed.memory_manager import L1MemoryManager, l1_memory_manager
from lmcache.v1.platform.devices.cuda import CudaDeviceSpec
from lmcache.v1.platform.devices.npu import NpuDeviceSpec
from lmcache.v1.platform.devices.npu import pin_memory as npu_pin
import lmcache.v1.distributed.config as config
import lmcache.v1.server_common.memory.allocators.lazy_memory_allocator as lazy

CHUNK = 1 << 26


def _parse(**options: object) -> L1MemoryManagerConfig:
    pool = {"type": "DRAM", "tag": "dram", "size_gb": 1, **options}
    args = ["--eviction-policy", "LRU", "--l1-manager", json.dumps(pool)]
    return parse_args(args).l1_manager_config.memory_config


@pytest.mark.parametrize("selector", [{"0": 0.1875}, "auto"])
def test_ascend_lazy_numa_keeps_background_registration_on_failure(
    monkeypatch: pytest.MonkeyPatch, selector: object
) -> None:
    """Use the upstream fallback on failure and unpin only successful chunks."""
    rt = Mock()
    rt.host_unregister.return_value = 0
    failed = threading.Event()
    backing = torch.empty(3 * CHUNK + mmap.PAGESIZE, dtype=torch.uint8)
    start = -backing.data_ptr() % mmap.PAGESIZE
    buffer = backing[start : start + 3 * CHUNK]
    ptr = buffer.data_ptr()

    def register(base: int, size: int, flags: int) -> tuple[int, int]:
        if base != ptr + CHUNK:
            return 0xDEAD0000, 0
        failed.set()
        return 0, 207001

    rt.host_register.side_effect = register
    monkeypatch.setattr(npu_pin, "_load_acl_rt", lambda: rt)
    monkeypatch.setattr(torch, "npu", Mock(current_device=lambda: 0), raising=False)
    spec = NpuDeviceSpec()
    monkeypatch.setattr(config, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "torch_dev", Mock(is_available=lambda: False))
    monkeypatch.setattr(lazy, "alloc_numa_buffer", Mock(return_value=buffer))
    monkeypatch.setattr(lazy, "resolve_numa_sizes", Mock(return_value={0: 3 * CHUNK}))
    pool = _parse(size_gb=0.1875, init_size_gb=0.0625, numa_sizes_gb=selector)
    monkeypatch.setattr(
        "platform.release", Mock(side_effect=AssertionError("unexpected kernel check"))
    )
    manager = L1MemoryManager(pool)
    try:
        assert failed.wait(5)
        assert isinstance(manager._allocator, lazy.LazyMemoryAllocator)
        manager._allocator._expand_thread.join(5)
        assert not manager._allocator._expand_thread.is_alive()
        assert manager._allocator.get_address_manager().get_heap_size() == 3 * CHUNK
    finally:
        manager.close()
    assert rt.host_register.call_args_list == [
        call(ptr, CHUNK, 0),
        call(ptr + CHUNK, CHUNK, 0),
        call(ptr + 2 * CHUNK, CHUNK, 0),
    ]
    assert rt.host_unregister.call_args_list == [call(ptr + 2 * CHUNK), call(ptr)]


def test_unconfigured_ascend_skips_numa(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    spec = NpuDeviceSpec()
    pin = Mock(is_pin_supported=True)
    monkeypatch.setattr(spec, "_pin_backend_cache", pin)
    monkeypatch.setattr(lazy, "current_device_spec", spec)
    reserve = Mock(side_effect=AssertionError("unexpected NUMA allocation"))
    monkeypatch.setattr(lazy, "alloc_numa_buffer", reserve)
    pool = lazy.LazyMemoryAllocator(CHUNK, CHUNK, 4096)
    pool.close()
    reserve.assert_not_called()
    pin.pin_memory.assert_called_once()
    pin.unpin_memory.assert_called_once()


def test_off_keeps_lazy_pinning_and_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The default pool skips NUMA and continues pinning after a failed chunk."""
    spec = Mock(is_pin_supported=True)
    spec.pin_memory.side_effect = [True, False, True]
    monkeypatch.setattr(config, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "current_device_spec", spec)
    forbidden = Mock(side_effect=AssertionError("unexpected NUMA probe"))
    monkeypatch.setattr(lazy, "resolve_numa_sizes", forbidden)
    monkeypatch.setattr(lazy, "alloc_numa_buffer", forbidden)
    monkeypatch.setattr(lazy, "torch_dev", Mock(is_available=forbidden))
    pool = l1_memory_manager.create_memory_allocator(
        _parse(size_gb=0.1875, init_size_gb=0.0625)
    )
    try:
        assert isinstance(pool, lazy.LazyMemoryAllocator)
        pool._expand_thread.join(5)
        assert not pool._expand_thread.is_alive()
        ptr = pool.get_underlying_buffer().data_ptr()
        assert pool.get_address_manager().get_heap_size() == 3 * CHUNK
    finally:
        pool.close()
    assert spec.pin_memory.call_args_list == [
        call(ptr + i * CHUNK, CHUNK, 2) for i in range(3)
    ]
    assert spec.unpin_memory.call_args_list == [call(ptr), call(ptr + 2 * CHUNK)]
    forbidden.assert_not_called()


@pytest.mark.parametrize("device", [CudaDeviceSpec, NpuDeviceSpec])
def test_cli_keeps_one_contiguous_l1_and_releases_it(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    device: type[CudaDeviceSpec] | type[NpuDeviceSpec],
) -> None:
    spec = device()
    pin = Mock(is_pin_supported=True)
    monkeypatch.setattr(spec, "_pin_backend_cache", pin)
    monkeypatch.setattr(config, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "torch_dev", Mock(is_available=lambda: False))
    _host(monkeypatch, tmp_path, [1, 1], [0, 0], [[10, 15], [15, 10]])
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-1\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    backing = torch.empty(2 * CHUNK + 4096, dtype=torch.uint8)
    start = -backing.data_ptr() % 4096
    buffer = backing[start : start + 2 * CHUNK]
    reserve = Mock(return_value=buffer)
    monkeypatch.setattr(lazy, "alloc_numa_buffer", reserve)
    pool = _parse(size_gb=0.125, numa_sizes_gb={"0": 0.0625, "1": 0.0625})
    manager = L1MemoryManager(pool)
    try:
        desc = manager.get_l1_memory_desc()
        assert desc.ptr == buffer.data_ptr()
        assert desc.size == desc.stable_registration_size == 2 * CHUNK
        reserve.assert_called_once_with({0: CHUNK, 1: CHUNK}, 4096)
    finally:
        manager.close()
    pin.pin_memory.assert_called_once_with(buffer.data_ptr(), 2 * CHUNK, 2)
    pin.unpin_memory.assert_called_once_with(buffer.data_ptr())
    with pytest.raises(RuntimeError, match="closed"):
        manager.get_l1_memory_desc()


def _host(
    monkeypatch: pytest.MonkeyPatch,
    root: Path,
    budgets: list[int],
    packages: list[int],
    distances: list[list[int]],
) -> None:
    """Model Linux sysfs with per-node free memory in whole pin chunks."""
    monkeypatch.setattr("lmcache.v1.common.system_detection.SYSTEM", root)
    (root / "node").mkdir()
    (root / "node" / "online").write_text(f"0-{len(budgets) - 1}")
    for i, units in enumerate(budgets):
        node = root / "node" / f"node{i}"
        node.mkdir()
        (node / "meminfo").write_text(
            f"Node {i} MemTotal: {320 << 20} kB\n"
            f"Node {i} MemFree: {units * (CHUNK >> 10)} kB\n"
        )
        (node / "cpulist").write_text(f"{2 * i}-{2 * i + 1}")
        (node / "distance").write_text(" ".join(map(str, distances[i])))
        cpu = root / "cpu" / f"cpu{2 * i}" / "topology"
        cpu.mkdir(parents=True)
        (cpu / "physical_package_id").write_text(str(packages[i]))


@pytest.mark.parametrize("first_budget", [2, 1])
def test_auto_preserves_lazy_heap_growth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, first_budget: int
) -> None:
    """Hold the second pin in flight while inspecting the initial descriptor."""
    _host(monkeypatch, tmp_path, [first_budget, 2], [0, 0], [[10, 15], [15, 10]])
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-1\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    monkeypatch.setattr("lmcache.v1.common.system_detection.PCI_DEVICES", tmp_path)
    for node in (0, 1):
        (tmp_path / str(node)).mkdir()
        (tmp_path / str(node) / "numa_node").write_text(str(node))
    device = MagicMock()
    device.current_device.return_value = 1
    device.device_count.return_value = 2
    spec = Mock(is_pin_supported=True)
    waiting, resume, committed = threading.Event(), threading.Event(), threading.Event()
    backing = torch.empty(3 * CHUNK + 4096, dtype=torch.uint8)
    start = -backing.data_ptr() % 4096
    buffer = backing[start : start + 3 * CHUNK]
    reserve = Mock(return_value=buffer)

    def pin(ptr: int, size: int, flags: int) -> bool:
        if ptr == buffer.data_ptr() + CHUNK:
            waiting.set()
            return resume.wait(5)
        return True

    spec.pin_memory.side_effect = pin
    monkeypatch.setattr(config, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "torch_dev", device)
    monkeypatch.setattr(
        lazy,
        "device_ops",
        Mock(get_gpu_pci_bus_id=str),
    )
    monkeypatch.setattr(lazy, "alloc_numa_buffer", reserve)
    original = lazy.AddressManager.sbrk

    def publish(addresses: lazy.AddressManager, size: int) -> None:
        original(addresses, size)
        committed.set()

    monkeypatch.setattr(lazy.AddressManager, "sbrk", publish)
    manager = L1MemoryManager(
        _parse(size_gb=0.1875, init_size_gb=0.0625, numa_sizes_gb="auto")
    )
    try:
        assert waiting.wait(5)
        reserve.assert_called_once_with(
            {0: first_budget * CHUNK, 1: (3 - first_budget) * CHUNK}, 4096
        )
        assert manager.get_l1_memory_desc().stable_registration_size == CHUNK
        resume.set()
        assert committed.wait(5)
        assert manager.get_l1_memory_desc().stable_registration_size == 3 * CHUNK
    finally:
        resume.set()
        manager.close()
    device.synchronize.assert_called_once_with(1)
    assert spec.unpin_memory.call_count == 3


def test_selector_and_legacy_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "current_device_spec", Mock(is_pin_supported=True))
    assert _parse().numa_sizes is None
    assert _parse(numa_sizes_gb="auto").numa_sizes == "auto"
    assert _parse(numa_sizes_gb={"0": 0.25, "2": 0.75}).numa_sizes == {
        0: 4 * CHUNK,
        2: 12 * CHUNK,
    }
    placed = '{"type":"DRAM","tag":"a","size_gb":1,"numa_sizes_gb":"auto"}'
    other = '{"type":"DRAM","tag":"b","size_gb":1}'
    args = ["--eviction-policy", "LRU", "--l1-manager", placed]
    assert l1_exposes_single_memory_region(parse_args(args))
    pools = parse_args([*args, "--l1-manager", other]).l1_manager_configs
    assert [pool.memory_config.numa_sizes for pool in pools] == ["auto", None]


@pytest.mark.parametrize(
    "value",
    [
        None,
        {},
        "on",
        {"-1": 1},
        {"01": 1},
        {"1": True},
        {"1": -1},
        {"1": float("nan")},
        {"0": 0.5},
        {"0": 0.1, "2": 0.9},
    ],
)
def test_invalid_quotas(monkeypatch: pytest.MonkeyPatch, value: object) -> None:
    monkeypatch.setattr(config, "current_device_spec", Mock(is_pin_supported=True))
    with pytest.raises(ValueError, match="numa_sizes_gb must"):
        _parse(numa_sizes_gb=value)


def test_reject_unsupported_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "current_device_spec", Mock(is_pin_supported=False))
    with pytest.raises(ValueError, match="numa_sizes_gb requires"):
        _parse(numa_sizes_gb="auto")
    with pytest.raises(ValueError, match="numa_sizes_gb requires"):
        _parse(numa_sizes_gb={"0": 1}, use_lazy=False)
    monkeypatch.setattr(config, "current_device_spec", Mock(is_pin_supported=True))
    with pytest.raises(ValueError, match="align_bytes"):
        _parse(numa_sizes_gb="auto", align_bytes=2 * CHUNK)


def test_auto_weights_visible_devices_and_filters_mems(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    status = tmp_path / "status"
    _host(monkeypatch, tmp_path, [8] * 5, [0] * 5, [[10] * 5] * 5)
    status.write_text("Mems_allowed_list:\t0-1,4\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    monkeypatch.setattr("lmcache.v1.common.system_detection.PCI_DEVICES", tmp_path)
    # Synthetic PCI directory names also work on filesystems without ':'.
    ids = [f"device{i}" for i in range(4)]
    for pci, node in zip(ids, [0, 0, 2, 4], strict=True):
        (tmp_path / pci).mkdir()
        (tmp_path / pci / "numa_node").write_text(str(node))
    assert resolve_numa_sizes("auto", 8 * CHUNK, CHUNK, lambda: 4, ids.__getitem__) == {
        0: 5 * CHUNK,
        4: 3 * CHUNK,
    }
    with pytest.raises(ValueError, match="allowed"):
        resolve_numa_sizes({2: CHUNK}, CHUNK, CHUNK, Mock(), Mock())
    even = {0: 3 * CHUNK, 1: 3 * CHUNK, 4: 2 * CHUNK}
    assert (
        resolve_numa_sizes("auto", 8 * CHUNK, CHUNK, lambda: 1, lambda _: None) == even
    )
    # Incomplete topology must not bias placement toward known devices.
    (tmp_path / ids[1] / "numa_node").write_text("-1\n")
    assert (
        resolve_numa_sizes("auto", 8 * CHUNK, CHUNK, lambda: 4, ids.__getitem__) == even
    )
    quotas = {0: 5 * CHUNK, 4: 3 * CHUNK}
    explicit = resolve_numa_sizes(quotas, 8 * CHUNK, CHUNK, lambda: 4, ids.__getitem__)
    assert explicit == quotas


@pytest.mark.parametrize(
    ("budgets", "devices", "expected"),
    [
        # Node 2 shares a socket with 0, despite a closer remote distance.
        ([1, 10, 9, 10], [0, 1, 2, 3], [1, 4, 7, 4]),
        # Protect both remote shares, then split the remaining shortfall.
        ([1, 8, 5, 8], [0, 1, 2, 3], [1, 5, 5, 5]),
        # Share only the deficit in proportion to spare capacity.
        ([1, 9, 5, 7], [0, 1, 2, 3], [1, 5, 5, 5]),
        # A node without a device can absorb its socket's shortfall.
        ([2, 10, 9, 10], [0, 0, 1, 3], [2, 4, 6, 4]),
        # All local shortfalls take priority over any remote request.
        ([0, 2, 4, 14], [0, 1, 2, 3], [0, 2, 4, 10]),
    ],
)
def test_auto_keeps_local_shares_before_overflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    budgets: list[int],
    devices: list[int],
    expected: list[int],
) -> None:
    _host(
        monkeypatch,
        tmp_path,
        budgets,
        [0, 1, 0, 1],
        [[10, 20, 25, 20], [20, 10, 20, 15], [25, 20, 10, 20], [20, 15, 20, 10]],
    )
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-3\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    monkeypatch.setattr("lmcache.v1.common.system_detection.PCI_DEVICES", tmp_path)
    for i, node in enumerate(devices):
        (tmp_path / str(i)).mkdir()
        (tmp_path / str(i) / "numa_node").write_text(str(node))
    assert resolve_numa_sizes("auto", 16 * CHUNK, CHUNK, lambda: 4, str) == {
        n: size * CHUNK for n, size in enumerate(expected) if size
    }


def test_auto_uses_online_distance_columns_and_respects_allowed_capacity(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _host(monkeypatch, tmp_path, [1, 8, 9, 8], [0, 1, 2, 3], [[10, 40, 30, 20]] * 4)
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0,2-3\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    monkeypatch.setattr("lmcache.v1.common.system_detection.PCI_DEVICES", tmp_path)
    (tmp_path / "0").mkdir()
    (tmp_path / "0" / "numa_node").write_text("0")
    assert resolve_numa_sizes("auto", 6 * CHUNK, CHUNK, lambda: 1, str) == {
        0: CHUNK,
        3: 5 * CHUNK,
    }
    with pytest.raises(ValueError, match="Insufficient.*MemFree"):
        resolve_numa_sizes("auto", 19 * CHUNK, CHUNK, lambda: 1, str)


def test_auto_uses_unambiguous_cpu_affinity_or_equal_shares(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _host(monkeypatch, tmp_path, [2, 8, 6], [0, 0, 1], [[10, 15, 20]] * 3)
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-2\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    monkeypatch.setattr("lmcache.v1.common.system_detection.PCI_DEVICES", tmp_path)
    (tmp_path / "0").mkdir()
    (tmp_path / "0" / "numa_node").write_text("-1")
    args = (6 * CHUNK, CHUNK, lambda: 1, str)
    assert resolve_numa_sizes("auto", *args, lambda _: "2-3") == {1: 6 * CHUNK}
    even = {0: 2 * CHUNK, 1: 2 * CHUNK, 2: 2 * CHUNK}
    assert resolve_numa_sizes("auto", *args, lambda _: "0-5") == even
    assert resolve_numa_sizes("auto", *args, lambda _: "") == even
    status.write_text("Mems_allowed_list:\t0,2\n")
    assert resolve_numa_sizes("auto", *args, lambda _: "0-3") == {
        0: 2 * CHUNK,
        2: 4 * CHUNK,
    }
    with pytest.raises(ValueError, match="No visible device"):
        resolve_numa_sizes("auto", CHUNK, CHUNK, lambda: 0, str)


@pytest.mark.parametrize(
    ("budgets", "chunks", "expected"),
    [
        # The fullest node still fits its share. Never shift it preemptively.
        ([4, 50, 30, 80], 16, [4, 4, 4, 4]),
        ([4, 50, 30, 80], 15, [4, 4, 4, 3]),
        # Nodes 0 and 2 share a socket. Protect the other socket's shares.
        ([1, 50, 8, 80], 16, [1, 4, 7, 4]),
        # After local relief there are three chunks to share remotely, 2:1.
        ([0, 10, 5, 7], 16, [0, 6, 5, 5]),
    ],
)
def test_uniform_affinity_starts_equal_and_only_moves_overflow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    budgets: list[int],
    chunks: int,
    expected: list[int],
) -> None:
    _host(monkeypatch, tmp_path, budgets, [0, 1, 0, 1], [[10, 20, 15, 20]] * 4)
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-3\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    result = resolve_numa_sizes(
        "auto",
        chunks * CHUNK,
        CHUNK,
        lambda: 16,
        Mock(side_effect=RuntimeError("no PCI")),
    )
    assert [result.get(n, 0) // CHUNK for n in range(4)] == expected
    assert sum(result.values()) == chunks * CHUNK


def test_auto_uses_all_whole_chunks_of_free_memory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _host(monkeypatch, tmp_path, [2], [0], [[10]])
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    monkeypatch.setattr("lmcache.v1.common.system_detection.PCI_DEVICES", tmp_path)
    (tmp_path / "0").mkdir()
    (tmp_path / "0" / "numa_node").write_text("0")
    # An exact fit is valid. A partial chunk cannot satisfy the same request.
    exact = {0: 2 * CHUNK}
    assert resolve_numa_sizes("auto", 2 * CHUNK, CHUNK, lambda: 1, str) == exact
    (tmp_path / "node/node0/meminfo").write_text(
        f"Node 0 MemTotal: {320 << 20} kB\nNode 0 MemFree: {(2 * CHUNK >> 10) - 1} kB\n"
    )
    with pytest.raises(ValueError, match="Insufficient.*MemFree"):
        resolve_numa_sizes("auto", 2 * CHUNK, CHUNK, lambda: 1, str)
    # Explicit quotas are strict even if another node has room.
    with pytest.raises(ValueError, match="Insufficient.*MemFree"):
        resolve_numa_sizes(exact, 2 * CHUNK, CHUNK, Mock(), Mock())


def test_explicit_does_not_borrow_and_auto_skips_memoryless_nodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _host(monkeypatch, tmp_path, [1, 4, 0], [0, 0, 1], [[10, 15, 20]] * 3)
    status = tmp_path / "status"
    status.write_text("Mems_allowed_list:\t0-3\n")
    monkeypatch.setattr("lmcache.v1.common.system_detection.THREAD_STATUS", status)
    (tmp_path / "node/node2/meminfo").write_text(
        "Node 2 MemTotal: 0 kB\nNode 2 MemFree: 0 kB\n"
    )
    forbidden = Mock(side_effect=AssertionError("unexpected device lookup"))
    with pytest.raises(ValueError, match="Insufficient.*MemFree"):
        resolve_numa_sizes({0: 2 * CHUNK}, 2 * CHUNK, CHUNK, forbidden, forbidden)
    with pytest.raises(ValueError, match="allowed"):
        resolve_numa_sizes({3: CHUNK}, CHUNK, CHUNK, forbidden, forbidden)
    assert resolve_numa_sizes("auto", 2 * CHUNK, CHUNK, lambda: 2, lambda _: None) == {
        0: CHUNK,
        1: CHUNK,
    }


def test_placed_pool_retries_failed_unpin(monkeypatch: pytest.MonkeyPatch) -> None:
    spec = Mock(is_pin_supported=True)
    spec.unpin_memory.side_effect = [False, True]
    monkeypatch.setattr(config, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "current_device_spec", spec)
    monkeypatch.setattr(lazy, "torch_dev", Mock(is_available=lambda: False))
    monkeypatch.setattr(lazy, "resolve_numa_sizes", Mock(return_value={0: 4 * CHUNK}))
    backing = torch.empty(4 * CHUNK + 4096, dtype=torch.uint8)
    offset = -backing.data_ptr() % 4096
    buf = backing[offset : offset + 4 * CHUNK]
    monkeypatch.setattr(lazy, "alloc_numa_buffer", Mock(return_value=buf))
    pool = _parse(size_gb=0.25, init_size_gb=0.25, numa_sizes_gb={"0": 0.25})
    manager = L1MemoryManager(pool)
    with pytest.raises(RuntimeError, match="unpin"):
        manager.close()
    with pytest.raises(RuntimeError, match="closed"):
        manager.get_l1_memory_desc()
    manager.close()
    manager.close()
    assert spec.unpin_memory.call_args_list == [call(buf.data_ptr())] * 2
    spec.pin_memory.assert_called_once_with(buf.data_ptr(), 4 * CHUNK, 2)
