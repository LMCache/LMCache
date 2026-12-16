# SPDX-License-Identifier: Apache-2.0
"""CPU checks for Linux placement and visible Ascend device numbering."""

# Standard
from pathlib import Path
from unittest.mock import Mock
import ctypes
import errno
import mmap
import sys
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache import lmcache_native
from lmcache.v1.common.system_detection import _allowed_nodes
from lmcache.v1.platform import numa
from lmcache.v1.platform.devices.npu.device_ops import NpuDeviceOps


def test_contiguous_native_buffer_and_error_propagation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = mmap.PAGESIZE
    monkeypatch.setattr(numa, "PIN_CHUNK_BYTES", chunk)
    storage = bytearray(2 * chunk)
    allocate = Mock(return_value=memoryview(storage))
    monkeypatch.setattr(lmcache_native, "alloc_numa_ptr_multi", allocate, raising=False)
    buf = numa.alloc_numa_buffer({1: chunk, 65: chunk}, 2 << 20)
    allocate.assert_called_once_with([(1, chunk), (65, chunk)], 2 << 20)
    assert buf.numel() == 2 * chunk and buf.dtype == torch.uint8
    buf[chunk - 1 : chunk + 1].fill_(7)
    assert storage[chunk - 1 : chunk + 1] == bytes([7, 7])
    allocate.side_effect = OSError("mbind node 1")
    with pytest.raises(OSError, match="mbind node 1"):
        numa.alloc_numa_buffer({0: chunk, 1: chunk}, chunk)


def test_uneven_quotas_cover_one_range_and_spread_the_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunk = 4096
    monkeypatch.setattr(numa, "PIN_CHUNK_BYTES", chunk)
    monkeypatch.setattr(numa, "_MAX_RUN_BYTES", 16 * chunk)
    quotas = {0: 16 * chunk, 2: 48 * chunk, 4: 32 * chunk}
    allocate = Mock(return_value=memoryview(bytearray(sum(quotas.values()))))
    monkeypatch.setattr(lmcache_native, "alloc_numa_ptr_multi", allocate, raising=False)
    buf = numa.alloc_numa_buffer(quotas, chunk)
    counts = dict.fromkeys(quotas, 0)
    runs, alignment = allocate.call_args.args
    assert alignment == chunk
    for i, (node, length) in enumerate(runs):
        assert 0 < length <= 16 * chunk and length % chunk == 0
        counts[node] += length
        if i == 2:
            assert all(counts.values()) and sum(counts.values()) < buf.numel()
    assert sum(counts.values()) == buf.numel() and counts == quotas


@pytest.mark.skipif(sys.platform != "linux", reason="Linux mbind")
def test_native_checks_runs_before_mapping() -> None:
    page = mmap.PAGESIZE
    for runs in ([], [(-1, page)], [(0, 0)], [(0, page - 1)]):
        with pytest.raises(ValueError):
            lmcache_native.alloc_numa_ptr_multi(runs, page)
    with pytest.raises(ValueError):
        lmcache_native.alloc_numa_ptr_multi([(0, page)], page + 1)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux mbind")
def test_native_view_retains_the_aligned_mapping() -> None:
    page, alignment = mmap.PAGESIZE, 2 << 20
    node = min(_allowed_nodes())
    try:
        view = lmcache_native.alloc_numa_ptr_multi([(node, page)] * 2, alignment)
    except OSError as exc:
        if exc.errno in (errno.EPERM, errno.ENOSYS):
            pytest.skip(f"mbind unavailable: {exc}")
        raise
    owner = weakref.ref(view.obj)
    tensor = torch.frombuffer(view, dtype=torch.uint8)
    assert tensor.data_ptr() % alignment == 0 and tensor.numel() == 2 * page
    boundary = tensor[page - 1 : page + 1]
    del view, tensor
    assert owner() is not None
    boundary.fill_(7)
    assert boundary.tolist() == [7, 7]
    del boundary
    assert owner() is None


def test_npu_uses_physical_card_and_chip_for_pci(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runtime = Mock()
    dcmi = Mock()
    dcmi.dcmi_init.return_value = 0

    def physical(user: int, output: ctypes.c_void_p) -> int:
        assert user == 0
        ctypes.cast(output, ctypes.POINTER(ctypes.c_int))[0] = 7
        return 0

    def lookup(card: ctypes.c_void_p, chip: ctypes.c_void_p, phy: int) -> int:
        assert phy == 7
        ctypes.cast(card, ctypes.POINTER(ctypes.c_int))[0] = 3
        ctypes.cast(chip, ctypes.POINTER(ctypes.c_int))[0] = 1
        return 0

    def pci(card: int, chip: int, info: ctypes.c_void_p) -> int:
        assert (card, chip) == (3, 1)
        data = ctypes.cast(info, ctypes.POINTER(ctypes.c_uint))
        data[4], data[5], data[6], data[7] = 0, 0xAF, 2, 1
        return 0

    runtime.aclrtGetPhyDevIdByUserDevId.side_effect = physical
    dcmi.dcmi_get_card_id_device_id_from_phyid.side_effect = lookup
    dcmi.dcmi_get_device_pcie_info_v2.side_effect = pci
    monkeypatch.setattr(
        ctypes,
        "CDLL",
        Mock(
            side_effect={
                "libascendcl.so": runtime,
                "libdcmi.so": dcmi,
            }.__getitem__
        ),
    )
    ops = NpuDeviceOps()
    assert ops.get_gpu_pci_bus_id(0) == "0000:af:02.1"
    dcmi.dcmi_get_device_pcie_info_v2.side_effect = [1]
    with pytest.raises(RuntimeError, match="dcmi_get_device_pcie_info_v2"):
        ops.get_gpu_pci_bus_id(0)

    product = tmp_path / "product_name"
    monkeypatch.setattr("lmcache.v1.platform.devices.npu.device_ops.PRODUCT", product)
    topo = Mock(
        return_value="  NPU0 NPU3 CPU Affinity\nNPU0 X SYS 0-3\nNPU3 SYS X 8-11\n"
    )
    monkeypatch.setattr("subprocess.check_output", topo)
    assert ops.get_numa_cpu_affinity(0) == "8-11"
    assert ops.get_numa_cpu_affinity(0) == "8-11"
    topo.assert_called_once()
    topo.return_value = "Phy-ID7 CPU Affinity\nPhy-ID7 X 16-19\n"
    assert NpuDeviceOps().get_numa_cpu_affinity(0) == "16-19"
    product.write_text("A200T A3 Box8\n")
    assert not NpuDeviceOps().has_uniform_numa_affinity()
    topo.return_value = "  NPU0 NPU3\nNPU0 X SYS\nNPU3 SYS X\n"
    with pytest.raises(RuntimeError, match="explicit numa_sizes_gb"):
        NpuDeviceOps().get_numa_cpu_affinity(0)
    topo.side_effect = PermissionError()
    with pytest.raises(RuntimeError, match="explicit numa_sizes_gb"):
        NpuDeviceOps().get_numa_cpu_affinity(0)
    product.write_text("Atlas 900 A3 SuperPoD Compute Node\n")
    assert NpuDeviceOps().has_uniform_numa_affinity()
