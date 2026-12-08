# SPDX-License-Identifier: Apache-2.0
"""Shared setup for tests that transfer through a mocked cache context."""

# Standard
from typing import Any, Mapping

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.multiprocess.object_group_transfer import build_dma_contexts

# L1s whose engines stage on the stream; none of them registers staging.
# The ids are ones no test object is owned by.
ON_STREAM_L1_TAGS = {
    -1: MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL),
    -2: MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL),
}


def attach_dma_contexts(
    cache_context: Any,
    l1_memory_tags: Mapping[int, MemoryTags] = ON_STREAM_L1_TAGS,
) -> Any:
    """Give a mocked cache context its DMA contexts and return it.

    Args:
        cache_context: A mock or stub cache context.
        l1_memory_tags: Tags of the server's L1s by id; default: on-stream
            ones that own no object.
    """
    attached: dict[Any, Any] = {}
    cache_context.attach_dma_contexts = attached.update
    cache_context.dma_context = attached.__getitem__
    build_dma_contexts(cache_context, l1_memory_tags)
    return cache_context
