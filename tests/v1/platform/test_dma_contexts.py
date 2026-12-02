# SPDX-License-Identifier: Apache-2.0
"""The DMA contexts a cache context holds until it closes."""

# Standard
from collections.abc import Iterator
from typing import cast

# Third Party
import pytest
import torch

# First Party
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
