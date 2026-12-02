# SPDX-License-Identifier: Apache-2.0
"""What a cache context allocates for a DMA, and the DMA contexts it holds."""

# Standard
from collections.abc import Iterator
from typing import cast

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.platform.base.dma_resources import DMAContextSpec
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


def test_a_spec_of_zeros_shares_the_contexts_stream_and_slots(context):
    streams, staging, buffers = context.allocate_dma_resources(DMAContextSpec(0, 0))
    assert streams == (context.stream,)
    assert staging is context
    assert buffers == ()


def test_a_dma_gets_the_streams_and_slots_its_spec_asks_for(context):
    streams, staging, buffers = context.allocate_dma_resources(DMAContextSpec(2, 3))
    assert len(streams) == 2
    assert len({id(stream) for stream in streams} | {id(context.stream)}) == 3
    assert staging is not context
    # Slots hold what the context's own slots hold, in memory of their own.
    for slot in range(3):
        own = staging.get_temp_object_group_buffer(slot, 0)
        assert own.numel() == context.get_temp_object_group_buffer(0, 0).numel()
        shape, dtype = context.get_kernel_group_shape_dtype(CHUNK, 0)
        kernel_view = staging.get_temp_kernel_group_buffer(slot, 0)
        assert (kernel_view.shape, kernel_view.dtype) == (shape, dtype)
        assert kernel_view.data_ptr() == own.data_ptr()
    with pytest.raises(ValueError):
        staging.get_temp_object_group_buffer(3, 0)
    num_bytes = 3 * staging.get_temp_object_group_buffer(0, 0).numel()
    whole = staging.get_temp_staging_buffer(num_bytes)
    assert whole.data_ptr() == staging.get_temp_object_group_buffer(0, 0).data_ptr()
    assert staging.get_temp_staging_buffer(num_bytes + 1) is None
    # No driver registers CPU memory.
    assert buffers == ()


def test_a_registering_device_hands_the_dma_its_buffer(context, monkeypatch):
    monkeypatch.setattr(type(context), "registers_dma_slots", True)
    _, staging, (buffer,) = context.allocate_dma_resources(DMAContextSpec(1, 2))
    first = staging.get_temp_object_group_buffer(0, 0)
    assert buffer.data_ptr() == first.data_ptr()
    assert buffer.numel() == 2 * first.numel()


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
