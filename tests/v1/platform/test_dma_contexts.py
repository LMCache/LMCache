# SPDX-License-Identifier: Apache-2.0
"""The staging and streams a cache context gives a DMA, and the DMA contexts
it holds until it closes."""

# Standard
from collections.abc import Iterator
from typing import cast

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.platform.base.dma_resources import SlotStaging
from lmcache.v1.platform.base.ipc_wrapper import KVCache
from lmcache.v1.platform.devices.cpu.cache_context import CPUCacheContext
from lmcache.v1.platform.devices.cpu.shm import migrate_to_shm_and_wrap
from lmcache.v1.platform.posix_shm import shm_unlink

CHUNK = 16


@pytest.fixture
def context() -> Iterator[CPUCacheContext]:
    tensors = [torch.zeros((2, 4, 16, 2, 8), dtype=torch.float16) for _ in range(2)]
    wrappers = [migrate_to_shm_and_wrap(tensor) for tensor in tensors]
    cache_context = CPUCacheContext(
        cast(KVCache, wrappers), lmcache_tokens_per_chunk=CHUNK
    )
    try:
        yield cache_context
    finally:
        cache_context.close()
        for wrapper in wrappers:
            shm_unlink(wrapper.shm_name)


def test_dma_staging_holds_what_the_contexts_own_slots_hold(context):
    staging = context.allocate_dma_staging(3)
    for slot in range(3):
        own = staging.get_temp_object_group_buffer(slot, 0)
        assert own.numel() == context.get_temp_object_group_buffer(0, 0).numel()
        shape, dtype = context.get_kernel_group_shape_dtype(CHUNK, 0)
        kernel_view = staging.get_temp_kernel_group_buffer(slot, 0)
        assert (kernel_view.shape, kernel_view.dtype) == (shape, dtype)
        assert kernel_view.data_ptr() == own.data_ptr()
    with pytest.raises(ValueError):
        staging.get_temp_object_group_buffer(3, 0)
    # Memory of its own, in one allocation a driver can register.
    start, size = staging.buffer.data_ptr(), staging.buffer.numel()
    first = staging.get_temp_object_group_buffer(0, 0)
    assert first.data_ptr() == start
    assert size == 3 * first.numel()
    assert staging.get_temp_staging_buffer(size).data_ptr() == start
    assert staging.get_temp_staging_buffer(size + 1) is None


def test_dma_staging_slots_start_on_the_alignment(context):
    slot_bytes = context.get_temp_object_group_buffer(0, 0).numel()
    alignment = 10000
    assert slot_bytes % alignment
    staging = context.allocate_dma_staging(2, alignment=alignment)
    start = staging.buffer.data_ptr()
    offsets = [
        staging.get_temp_object_group_buffer(slot, 0).data_ptr() - start
        for slot in range(2)
    ]
    assert offsets == [0, -(-slot_bytes // alignment) * alignment]
    assert staging.get_temp_object_group_buffer(1, 0).numel() == slot_bytes
    # A driver that registers the whole buffer needs both ends aligned.
    assert start % alignment == 0
    assert staging.buffer.numel() % alignment == 0


def test_every_object_group_starts_on_the_alignment():
    # A transfer engine addresses its reads in whole aligned pages, one read
    # per object group, so a group packed right after another would start
    # inside a page (hybrid models have several object groups).
    views = [
        (torch.Size([3, 5]), torch.float16),
        (torch.Size([7]), torch.float32),
        (torch.Size([2, 3]), torch.float16),
    ]
    alignment = 64
    staging = SlotStaging(
        views, [[0], [1, 2]], torch.device("cpu"), slots=2, alignment=alignment
    )
    start = staging.buffer.data_ptr()
    end = start + staging.buffer.numel()
    regions = []
    for slot in range(2):
        for group, size in ((0, 30), (1, 40)):
            region = staging.get_temp_object_group_buffer(slot, group)
            assert (region.data_ptr() - start) % alignment == 0
            assert region.numel() == size
            # A read rounded up to whole pages stays inside the buffer.
            assert region.data_ptr() + -(-size // alignment) * alignment <= end
            regions.append((region.data_ptr(), region.data_ptr() + size))
    regions.sort()
    pairs = zip(regions, regions[1:], strict=False)
    assert all(a_end <= b_start for (_, a_end), (b_start, _) in pairs)
    # Kernel groups of one object group stay packed inside its region.
    group = staging.get_temp_object_group_buffer(0, 1).data_ptr()
    assert staging.get_temp_kernel_group_buffer(0, 1).data_ptr() == group
    assert staging.get_temp_kernel_group_buffer(0, 2).data_ptr() == group + 28


def test_a_dma_stream_is_not_the_contexts_stream(context):
    first, second = context.create_dma_stream(), context.create_dma_stream()
    assert len({id(first), id(second), id(context.stream)}) == 3


class _Attached:
    def __init__(self) -> None:
        self.closed = 0

    def close(self) -> None:
        self.closed += 1


def test_a_context_holds_its_dmas_and_closes_them_once(context):
    first, second = _Attached(), _Attached()
    context.attach_dma_contexts({"a": first, "b": second})
    assert context.dma_context("a") is first
    assert context.dma_context("b") is second
    with pytest.raises(LookupError):
        context.dma_context("c")
    context.close()
    context.close()
    assert (first.closed, second.closed) == (1, 1)
    with pytest.raises(LookupError):
        context.dma_context("a")


def test_a_second_set_of_dmas_is_refused(context):
    first = _Attached()
    context.attach_dma_contexts({"a": first})
    with pytest.raises(RuntimeError):
        context.attach_dma_contexts({"a": _Attached()})
    assert context.dma_context("a") is first


def test_a_dma_that_fails_to_close_does_not_keep_the_others_open(context):
    class _Failing(_Attached):
        def close(self) -> None:
            raise RuntimeError("driver says no")

    first, last = _Attached(), _Attached()
    context.attach_dma_contexts({"a": first, "b": _Failing(), "c": last})
    with pytest.raises(RuntimeError):
        context.close()
    assert (first.closed, last.closed) == (1, 1)
