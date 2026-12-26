# SPDX-License-Identifier: Apache-2.0
"""Validate Lazy L1 host memory on multi-device NPUs."""

# Standard
import ctypes
import time

# Third Party
import pytest
import torch

pytestmark = pytest.mark.npu


def _require_npu() -> None:
    if not hasattr(torch, "npu") or not torch.npu.is_available():
        pytest.skip("requires NPU")


def _make_manager():
    # First Party
    from lmcache.v1.distributed.config import L1MemoryManagerConfig
    from lmcache.v1.distributed.memory_manager.l1_memory_manager import (
        L1MemoryManager,
    )

    return L1MemoryManager(
        L1MemoryManagerConfig(
            size_in_bytes=64 << 20,
            init_size_in_bytes=64 << 20,
            use_lazy=True,
            shm_name="",
        )
    )


def test_lazy_l1_background_expansion_stays_multidevice() -> None:
    """Chunks pinned by the expansion thread work on every visible NPU."""
    _require_npu()
    if torch.npu.device_count() < 2:
        pytest.skip("requires at least two visible NPUs")
    # First Party
    from lmcache.v1.distributed.config import L1MemoryManagerConfig
    from lmcache.v1.distributed.memory_manager.l1_memory_manager import (
        L1MemoryManager,
    )

    size = 128 << 20
    init_size = 64 << 20
    torch.npu.set_device(1)
    manager = L1MemoryManager(
        L1MemoryManagerConfig(
            size_in_bytes=size,
            init_size_in_bytes=init_size,
            use_lazy=True,
            shm_name="",
        )
    )
    host_view = None
    try:
        deadline = time.monotonic() + 15.0
        desc = manager.get_l1_memory_desc()
        while desc.stable_registration_size != size and time.monotonic() < deadline:
            time.sleep(0.05)
            desc = manager.get_l1_memory_desc()
        assert desc.stable_registration_size == size
        length = 4 << 20
        offset = size - length
        pattern = torch.randint(0, 251, (length,), dtype=torch.uint8)
        host_view = torch.frombuffer(
            (ctypes.c_ubyte * length).from_address(desc.ptr + offset),
            dtype=torch.uint8,
        )
        for device_index in (0, 1):
            torch.npu.set_device(device_index)
            device_tensor = torch.empty(
                length,
                dtype=torch.uint8,
                device=f"npu:{device_index}",
            )
            host_view.copy_(pattern)
            device_tensor.copy_(host_view, non_blocking=True)
            torch.npu.synchronize()
            assert torch.equal(device_tensor.cpu(), pattern)
            host_view.zero_()
            torch.npu.synchronize()
            host_view.copy_(device_tensor, non_blocking=True)
            torch.npu.synchronize()
            assert torch.equal(host_view, pattern)
            del device_tensor
    finally:
        del host_view
        manager.close()
        assert torch.npu.current_device() == 1


def test_lazy_l1_multidevice_async_copy() -> None:
    """Lazy L1 chunks must be usable by async H2D/D2H on multiple cards."""
    _require_npu()
    if torch.npu.device_count() < 2:
        pytest.skip("requires at least two visible NPUs")
    manager = _make_manager()
    host_view = None
    try:
        desc = manager.get_l1_memory_desc()
        length = 4 << 20
        pattern = torch.randint(0, 251, (length,), dtype=torch.uint8)
        host_view = torch.frombuffer(
            (ctypes.c_ubyte * length).from_address(desc.ptr),
            dtype=torch.uint8,
        )
        for device_index in (0, 1):
            torch.npu.set_device(device_index)
            device_tensor = torch.empty(
                length,
                dtype=torch.uint8,
                device=f"npu:{device_index}",
            )
            host_view.copy_(pattern)
            device_tensor.copy_(host_view, non_blocking=True)
            torch.npu.synchronize()
            assert torch.equal(device_tensor.cpu(), pattern)

            host_view.zero_()
            torch.npu.synchronize()
            host_view.copy_(device_tensor, non_blocking=True)
            torch.npu.synchronize()
            assert torch.equal(host_view, pattern)
            del device_tensor
    finally:
        del host_view
        manager.close()
