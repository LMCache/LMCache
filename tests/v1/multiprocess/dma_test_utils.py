# SPDX-License-Identifier: Apache-2.0
"""Shared setup for tests that transfer through a mocked cache context."""

# Standard
from typing import Any, Callable

# First Party
from lmcache.v1.distributed.api import MemoryTags
from lmcache.v1.platform.devices.cuda.cache_context import GPUCacheContext
from lmcache.v1.server_common.dma_contexts import build_dma_contexts


def no_l1(l1_manager_id: int) -> MemoryTags:
    """A lookup for tests whose objects no L1 owns."""
    raise LookupError(f"No L1 manager {l1_manager_id} in this test")


def attach_dma_contexts(
    cache_context: Any,
    get_l1_memory_tags: Callable[[int], MemoryTags] = no_l1,
    *,
    include_gds: bool = False,
) -> Any:
    """Give a mocked cache context its DMA contexts and return it.

    Args:
        cache_context: A mock or stub cache context.
        get_l1_memory_tags: The storage manager's lookup; default: no L1.
        include_gds: Use the CUDA device's GDS path with this test context.
    """
    attached: dict[Any, Any] = {}
    cache_context.attach_dma_contexts = attached.update
    cache_context.dma_context = attached.__getitem__
    cache_context.create_device_dma_contexts = (
        lambda: GPUCacheContext.create_device_dma_contexts(cache_context)
        if include_gds
        else {}
    )
    build_dma_contexts(cache_context, get_l1_memory_tags)
    return cache_context
