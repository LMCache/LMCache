# SPDX-License-Identifier: Apache-2.0
"""Shared setup for tests that transfer through a mocked cache context."""

# Standard
from typing import Any

# First Party
from lmcache.v1.multiprocess.object_group_transfer import build_dma_contexts


def attach_dma_contexts(cache_context: Any, monkeypatch: object = None) -> Any:
    """Give a mocked cache context its DMA contexts and return it."""
    attached: dict[Any, Any] = {}
    cache_context.attach_dma_contexts = attached.update
    cache_context.dma_context = attached.__getitem__
    build_dma_contexts(cache_context)
    return cache_context
