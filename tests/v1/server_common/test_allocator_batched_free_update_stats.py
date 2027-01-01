# SPDX-License-Identifier: Apache-2.0
"""Regression tests for ``update_stats`` forwarding in allocator ``batched_free``."""

# Standard
from typing import Any

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.memory_management import (
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
)
from lmcache.v1.server_common.memory.allocators.gpu_memory_allocator import (
    GPUMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.mixed_memory_allocator import (
    MixedMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.paged_tensor_memory_allocator import (
    PagedTensorMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.pin_memory_allocator import (
    PinMemoryAllocator,
)

WrapperAllocatorCls = (
    type[PinMemoryAllocator] | type[MixedMemoryAllocator] | type[GPUMemoryAllocator]
)


def _make_wrapper(
    allocator_cls: WrapperAllocatorCls,
    num_pages: int = 3,
    page_bytes: int = 256,
) -> MemoryAllocatorInterface:
    shape = torch.Size([page_bytes])
    return allocator_cls(
        size=num_pages * page_bytes,
        use_paging=True,
        shapes=[shape],
        dtypes=[torch.uint8],
        fmt=MemoryFormat.KV_2LTD,
    )


@pytest.mark.parametrize(
    "allocator_cls",
    [PinMemoryAllocator, MixedMemoryAllocator, GPUMemoryAllocator],
    ids=["pin", "mixed", "gpu"],
)
def test_batched_free_forwards_update_stats_false(
    allocator_cls: WrapperAllocatorCls,
) -> None:
    """Calling ``batched_free(..., update_stats=False)`` must recycle pages
    without updating the inner allocator's debug statistics."""
    page_bytes = 256
    shape = torch.Size([page_bytes])
    allocator = _make_wrapper(allocator_cls, num_pages=2, page_bytes=page_bytes)
    try:
        objs = allocator.batched_allocate(
            shape, torch.uint8, batch_size=2, fmt=MemoryFormat.KV_2LTD
        )
        assert objs is not None and len(objs) == 2

        inner = getattr(allocator, "allocator", None) or getattr(
            allocator, "pin_allocator", None
        )
        assert isinstance(inner, PagedTensorMemoryAllocator)
        assert inner.num_active_allocations == 2
        assert inner.total_allocated_size == 2 * page_bytes

        allocator.batched_free(objs, update_stats=False)

        # Pages were returned to the inner free list and can be reallocated,
        # while debug counters stayed untouched.
        assert inner.num_active_allocations == 2
        assert inner.total_allocated_size == 2 * page_bytes
        assert len(inner.free_blocks) == 2
        reallocated = allocator.batched_allocate(
            shape, torch.uint8, batch_size=2, fmt=MemoryFormat.KV_2LTD
        )
        assert reallocated is not None and len(reallocated) == 2
        assert inner.num_active_allocations == 4
        assert inner.total_allocated_size == 4 * page_bytes

        allocator.batched_free(reallocated, update_stats=True)
        assert inner.num_active_allocations == 2
        assert inner.total_allocated_size == 2 * page_bytes
        assert len(inner.free_blocks) == 2
        del objs, reallocated
    finally:
        allocator.close()


def test_mixed_allocator_batched_free_forwards_update_stats_to_buffer_allocator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ``BINARY_BUFFER`` branch of ``MixedMemoryAllocator.batched_free``
    must forward ``allocator_type`` and ``update_stats`` to ``buffer_allocator``."""
    allocator = MixedMemoryAllocator(size=4096)
    recorded: list[tuple[list[MemoryObj], str | None, bool]] = []

    def _spy_batched_free(
        self: MemoryAllocatorInterface,
        memory_objs: list[MemoryObj],
        allocator_type: str | None = None,
        update_stats: bool = True,
    ) -> None:
        del self
        recorded.append((memory_objs, allocator_type, update_stats))

    monkeypatch.setattr(
        allocator.buffer_allocator,
        "batched_free",
        lambda objs, allocator_type=None, update_stats=True: _spy_batched_free(
            allocator.buffer_allocator, objs, allocator_type, update_stats
        ),
    )
    try:
        objs: Any = allocator.batched_allocate(
            torch.Size([64]),
            torch.uint8,
            batch_size=2,
            fmt=MemoryFormat.BINARY_BUFFER,
        )
        assert objs is not None and len(objs) == 2

        allocator.batched_free(objs, allocator_type="custom-buffer", update_stats=False)
        assert len(recorded) == 1
        assert recorded[0] == (objs, "custom-buffer", False)
        del objs
    finally:
        allocator.close()


@pytest.mark.parametrize(
    "allocator_cls,inner_attr",
    [
        (PinMemoryAllocator, "allocator"),
        (MixedMemoryAllocator, "pin_allocator"),
        (GPUMemoryAllocator, "allocator"),
    ],
    ids=["pin", "mixed", "gpu"],
)
def test_batched_free_forwards_allocator_type_and_update_stats(
    monkeypatch: pytest.MonkeyPatch,
    allocator_cls: WrapperAllocatorCls,
    inner_attr: str,
) -> None:
    """Wrapper allocators must forward both ``allocator_type`` and
    ``update_stats`` to the wrapped inner allocator."""
    allocator = _make_wrapper(allocator_cls, num_pages=2, page_bytes=256)
    recorded: list[tuple[list[MemoryObj], str | None, bool]] = []

    def _spy(
        memory_objs: list[MemoryObj],
        allocator_type: str | None = None,
        update_stats: bool = True,
    ) -> None:
        recorded.append((memory_objs, allocator_type, update_stats))

    inner_alloc = getattr(allocator, inner_attr)
    monkeypatch.setattr(inner_alloc, "batched_free", _spy)
    try:
        shape = torch.Size([256])
        objs = allocator.batched_allocate(
            shape, torch.uint8, batch_size=1, fmt=MemoryFormat.KV_2LTD
        )
        assert objs is not None
        allocator.batched_free(objs, allocator_type="custom-tag", update_stats=False)
        assert recorded == [(objs, "custom-tag", False)]
        del objs
    finally:
        allocator.close()
