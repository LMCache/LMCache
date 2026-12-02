# SPDX-License-Identifier: Apache-2.0
"""Helpers for tests that run transfers against a mocked cache context."""

# Standard
from contextlib import nullcontext
from typing import Any

# Third Party
import pytest

# First Party
from lmcache.v1.multiprocess.object_group_transfer import build_dma_contexts, nvme_dma
from lmcache.v1.platform.base.dma_resources import AttachedDMA


def attach_dma_contexts(cache_context: Any, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Give a mocked cache context one context per registered DMA.

    Each one shares the mock's stream and slots.

    Args:
        cache_context: A mock or stub with a stream attribute.
        monkeypatch: Restores the patched GDS probe.

    Returns:
        cache_context.
    """
    attached: dict[Any, AttachedDMA] = {}
    cache_context.allocate_dma_resources = lambda spec: (
        (cache_context.stream,),
        cache_context,
        (),
    )
    cache_context.attach_dma_contexts = attached.update
    cache_context.dma_context = attached.__getitem__
    monkeypatch.setattr(nvme_dma, "gds_l1_enabled", lambda: True)
    monkeypatch.setattr(nvme_dma.torch_dev, "stream", lambda stream: nullcontext())
    build_dma_contexts(cache_context)
    return cache_context
