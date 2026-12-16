# SPDX-License-Identifier: Apache-2.0
"""Shared setup for tests that transfer through a mocked cache context."""

# Standard
from typing import Any

# First Party
from lmcache.v1.distributed.api import MemoryTags
from lmcache.v1.multiprocess.object_group_transfer import build_dma_contexts

no_l1: dict[int, MemoryTags] = {}
"""The L1 tags of tests whose objects no L1 owns."""


def attach_dma_contexts(
    cache_context: Any, l1_memory_tags: dict[int, MemoryTags] = no_l1
) -> Any:
    """Give a mocked cache context its DMA contexts and return it.

    Args:
        cache_context: A mock or stub cache context.
        l1_memory_tags: The storage manager's L1 tags by id; default: no L1.
    """
    attached: dict[Any, Any] = {}
    cache_context.attach_dma_contexts = attached.update
    cache_context.dma_context = attached.__getitem__
    build_dma_contexts(cache_context, l1_memory_tags)
    return cache_context
