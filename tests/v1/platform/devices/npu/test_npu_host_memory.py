# SPDX-License-Identifier: Apache-2.0
"""Exercise NPU ACL Host allocation contracts and boundary checks."""

# Standard
from types import SimpleNamespace
from unittest.mock import Mock
import ctypes
import sys

# Third Party
import numpy as np
import pytest
import torch

# First Party
from lmcache.v1.platform.devices.npu.device_ops import NpuDeviceOps


def test_pure_host_allocation_and_native_error_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    buffer = ctypes.create_string_buffer(64)
    address = ctypes.addressof(buffer)
    # Only allocation and release are available: registering this range here
    # would interfere with the communication backend's own registration.
    rt = SimpleNamespace(
        malloc_host=Mock(side_effect=[(address, 0), (0, 91)]),
        free_host=Mock(side_effect=[73, 0]),
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(init=Mock()), raising=False)
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=rt))
    ops = NpuDeviceOps()
    ptr = ops.alloc_pinned_ptr(64)
    assert ptr == address
    ctypes.c_ubyte.from_address(ptr + 63).value = 19
    assert buffer.raw[63] == 19

    with pytest.raises(RuntimeError, match=rf"aclrtFreeHost.*{ptr:#x}.*73"):
        ops.free_pinned_ptr(ptr)
    ops.free_pinned_ptr(ptr)
    rt.free_host.assert_called_with(ptr)
    with pytest.raises(RuntimeError, match=r"aclrtMallocHost.*127.*91"):
        ops.alloc_pinned_ptr(127, 0)
    with pytest.raises(ValueError):
        ops.alloc_pinned_ptr(0, 0)
    assert rt.malloc_host.call_count == 2


def test_host_allocation_boundary_checks_and_scalar_coercion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate size/pointer bounds before ACL calls and coerce scalar returns."""
    init = Mock()
    rt = SimpleNamespace(
        malloc_host=Mock(
            side_effect=[
                (0, 0),
                (np.uint64(0x2000), np.int32(0)),
                (np.uint64(0), np.int32(42)),
            ]
        ),
        free_host=Mock(return_value=np.int32(0)),
    )
    monkeypatch.setattr(torch, "npu", SimpleNamespace(init=init), raising=False)
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=rt))
    ops = NpuDeviceOps()

    with pytest.raises(ValueError, match="positive size"):
        ops.alloc_pinned_ptr(-1)
    with pytest.raises(OverflowError, match="size_t"):
        ops.alloc_pinned_ptr(ctypes.c_size_t(-1).value + 1)
    init.assert_not_called()
    rt.malloc_host.assert_not_called()

    with pytest.raises(RuntimeError, match="null pointer"):
        ops.alloc_pinned_ptr(64)

    ptr = ops.alloc_pinned_ptr(64)
    assert ptr == 0x2000
    assert type(ptr) is int
    ops.free_pinned_ptr(ptr)
    rt.free_host.assert_called_once_with(0x2000)

    with pytest.raises(RuntimeError, match="42"):
        ops.alloc_pinned_ptr(64)

    with pytest.raises(ValueError, match="native address range"):
        ops.free_pinned_ptr(-1)
    with pytest.raises(ValueError, match="native address range"):
        ops.free_pinned_ptr(1 << (8 * ctypes.sizeof(ctypes.c_void_p)))
    assert rt.free_host.call_count == 1
