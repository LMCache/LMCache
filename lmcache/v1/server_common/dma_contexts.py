# SPDX-License-Identifier: Apache-2.0
"""Compose device, storage, and transport DMA paths for the server."""

# Standard
from collections.abc import Callable, Hashable
from contextlib import ExitStack

# First Party
from lmcache.v1.distributed.api import MemoryTags
from lmcache.v1.distributed.transfer_channel.impl.nic_dma import (
    NicDmaContext,
    NicDmaEngine,
)
from lmcache.v1.gpu_connector.gds_context import live_gds_contexts
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.mp_observability.event_bus import (
    get_event_bus,
    is_observability_enabled,
)
from lmcache.v1.platform.base.base_dma import TransferEngine
from lmcache.v1.platform.base.cache_context import AttachedDMA, BaseCacheContext
from lmcache.v1.platform.devices.cuda.gds_dma import NvmeDmaContext, NvmeDmaEngine
from lmcache.v1.platform.dma.host_dma import GpuDmaContext, GpuDmaEngine


class L1TagLookup(AttachedDMA):
    """The storage manager's L1 tag lookup, held with the DMA contexts."""

    def __init__(self, get_l1_memory_tags: Callable[[int], MemoryTags]) -> None:
        self.get_l1_memory_tags = get_l1_memory_tags

    def close(self) -> None:
        """Nothing to release."""


def _phase_timing_enabled() -> bool:
    """Return whether the MP server currently consumes transfer phase samples."""
    return is_observability_enabled() and get_event_bus().has_subscribers(
        EventType.MP_TRANSFER_PHASE_SAMPLES
    )


def build_dma_contexts(
    cache_context: BaseCacheContext,
    get_l1_memory_tags: Callable[[int], MemoryTags],
) -> None:
    """Attach shared and device-provided DMA contexts before the first transfer.

    Args:
        cache_context: The newly built context for a serving instance.
        get_l1_memory_tags: Storage manager lookup used to route each object.

    Raises:
        RuntimeError: If contexts are already attached or device initialization
            fails. Newly built DMA contexts are closed before propagating.
    """
    contexts: dict[Hashable, AttachedDMA] = {
        L1TagLookup: L1TagLookup(get_l1_memory_tags),
    }
    with ExitStack() as rollback:
        for kind, context in cache_context.create_device_dma_contexts().items():
            rollback.callback(context.close)
            contexts[kind] = context
        if TransferEngine.GPU_DMA not in contexts:
            host = GpuDmaContext(
                GpuDmaEngine(),
                cache_context,
                phase_timing_enabled=_phase_timing_enabled,
            )
            rollback.callback(host.close)
            contexts[TransferEngine.GPU_DMA] = host
        if TransferEngine.NIC_DMA not in contexts:
            peer = NicDmaContext(NicDmaEngine(), cache_context)
            rollback.callback(peer.close)
            contexts[TransferEngine.NIC_DMA] = peer
        # A storage backend can provide GDS on additional accelerators.
        if TransferEngine.NVME_DMA not in contexts and live_gds_contexts():
            nvme = NvmeDmaContext(NvmeDmaEngine(), cache_context)
            rollback.callback(nvme.close)
            contexts[TransferEngine.NVME_DMA] = nvme
        cache_context.attach_dma_contexts(contexts)
        rollback.pop_all()
