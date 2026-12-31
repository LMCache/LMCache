# SPDX-License-Identifier: Apache-2.0
"""Objects of a host pool registered in several ranges transfer on a real device.

The CUDA runtime rejects a host<->device copy whose host range spans two
registrations (``cudaErrorInvalidValue``), so an allocator over such a pool has
to keep every object inside one registered range.
"""

# Standard
import ctypes
import mmap

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.gpu_connector.gpu_ops import (
    lmcache_memcpy_async_d2h,
    lmcache_memcpy_async_h2d,
)
from lmcache.v1.platform import current_device_spec
from lmcache.v1.server_common.memory.allocators.tensor_memory_allocator import (
    TensorMemoryAllocator,
)

pytestmark = pytest.mark.cuda

if not (torch_dev.is_available() and torch_device_type == "cuda"):
    pytest.skip("requires available CUDA-compatible runtime", allow_module_level=True)

MIB = 1 << 20
SPAN = 8 * MIB
OBJECT_BYTES = 3 * MIB


def test_objects_beside_a_registration_boundary_round_trip() -> None:
    """Every object of a pool pinned as two ranges copies to the device and back."""
    mapping = mmap.mmap(-1, 2 * SPAN)
    base = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
    host = torch.frombuffer(mapping, dtype=torch.uint8)
    for offset in (0, SPAN):
        assert current_device_spec.pin_memory(base + offset, SPAN)
    try:
        allocator = TensorMemoryAllocator(host, segment_bytes=SPAN)
        objects = []
        while (
            obj := allocator.allocate(torch.Size([OBJECT_BYTES]), torch.uint8)
        ) is not None:
            objects.append(obj)

        # Two per registered range. Packed back to back, the third object
        # would lie across the boundary at SPAN.
        assert [obj.meta.address for obj in objects] == [
            0,
            OBJECT_BYTES,
            SPAN,
            SPAN + OBJECT_BYTES,
        ]
        for obj in objects:
            expected = torch.randint(0, 256, (OBJECT_BYTES,), dtype=torch.uint8)
            obj.raw_tensor.copy_(expected)
            on_device = torch.empty(
                OBJECT_BYTES, dtype=torch.uint8, device=torch_device_type
            )

            lmcache_memcpy_async_h2d(obj, on_device)
            torch_dev.synchronize()
            assert torch.equal(on_device.cpu(), expected)

            obj.raw_tensor.zero_()
            lmcache_memcpy_async_d2h(on_device, obj)
            torch_dev.synchronize()
            assert torch.equal(obj.raw_tensor, expected)
    finally:
        torch_dev.synchronize()
        for offset in (SPAN, 0):
            assert current_device_spec.unpin_memory(base + offset)
