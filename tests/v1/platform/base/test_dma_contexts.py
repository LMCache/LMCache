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


def test_buffer_alignment_preserves_object_group_stride(
    context: CPUCacheContext,
) -> None:
    """Keep the context's KV stride when the chunk spans multiple file pages."""
    slot_bytes = context.get_temp_object_group_buffer(0, 0).nbytes
    assert slot_bytes > 4096 and slot_bytes % 4096 == 0
    staging = context.allocate_dma_staging(3, alignment=4096, buffer_alignment=65536)
    start = staging.buffer.data_ptr()
    assert start % 65536 == 0
    assert staging.buffer.nbytes == 65536
    assert [
        staging.get_temp_object_group_buffer(slot, 0).data_ptr() - start
        for slot in range(3)
    ] == [0, slot_bytes, 2 * slot_bytes]


def test_invalid_buffer_alignment(context: CPUCacheContext) -> None:
    """Invalid registration boundaries fail before allocation."""
    with pytest.raises(ValueError, match="buffer_alignment"):
        context.allocate_dma_staging(1, buffer_alignment=0)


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


def _two_object_groups(slots: int, alignment: int) -> SlotStaging:
    """Object group 0 holds kernel groups 0 and 1, object group 1 holds 2."""
    views = [
        (torch.Size([3, 5]), torch.float16),
        (torch.Size([7]), torch.uint8),
        (torch.Size([11]), torch.float32),
    ]
    return SlotStaging(views, [[0, 1], [2]], torch.device("cpu"), slots, alignment)


def test_dma_staging_aligns_every_object_group_in_memory():
    """Each object group starts on the alignment, as an address; a driver
    that registers the whole buffer finds both of its ends aligned too."""
    alignment = 4096
    staging = _two_object_groups(3, alignment)
    for slot in range(3):
        for group, size in ((0, 3 * 5 * 2 + 7), (1, 11 * 4)):
            region = staging.get_temp_object_group_buffer(slot, group)
            assert region.data_ptr() % alignment == 0
            assert region.numel() == size
    assert staging.buffer.data_ptr() % alignment == 0
    assert staging.buffer.numel() == 3 * 2 * alignment
    # Kernel groups of one object group stay back to back.
    first = staging.get_temp_object_group_buffer(0, 0).data_ptr()
    assert staging.get_temp_kernel_group_buffer(0, 0).data_ptr() == first
    assert staging.get_temp_kernel_group_buffer(0, 1).data_ptr() == first + 30


def test_dma_staging_without_alignment_is_packed():
    staging = _two_object_groups(2, 1)
    start = staging.buffer.data_ptr()
    offsets = [
        staging.get_temp_object_group_buffer(slot, group).data_ptr() - start
        for slot in range(2)
        for group in range(2)
    ]
    assert offsets == [0, 37, 81, 118]
    assert staging.buffer.numel() == 162


def test_a_dma_staging_slot_is_one_range_holding_its_object_groups():
    staging = _two_object_groups(3, 4096)
    end = staging.buffer.data_ptr()
    for slot in range(3):
        whole = staging.slot_buffer(slot)
        last = staging.get_temp_object_group_buffer(slot, 1)
        # The slots follow each other and fill the buffer.
        assert whole.data_ptr() == end
        assert (
            whole.data_ptr() == staging.get_temp_object_group_buffer(slot, 0).data_ptr()
        )
        end = whole.data_ptr() + whole.numel()
        assert end >= last.data_ptr() + last.numel()
    assert end == staging.buffer.data_ptr() + staging.buffer.numel()
    with pytest.raises(ValueError, match="slot"):
        staging.slot_buffer(3)
