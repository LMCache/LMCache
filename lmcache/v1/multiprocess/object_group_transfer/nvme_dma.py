# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab."""

# Standard
from contextlib import ExitStack
from typing import Sequence, cast

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.gpu_connector.gds_context import (
    SlabDirection,
    deregister_gds_gpu_buffer,
    gds_l1_enabled,
    get_l1_gds_context,
    register_gds_gpu_buffer,
)
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
from lmcache.v1.multiprocess.object_group_transfer.transfer_step import StagingBuffer
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import DMAContextSpec
import lmcache.lmcache_native as lmcache_native
import lmcache.v1.platform.stream as platform_stream


class NvmeDmaEngine:
    """Stages slab-backed objects with GDS reads and writes."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Queue one slab read or write per object on the current stream.

        Args:
            memory_objs: Slab-backed objects (``GDSMemoryObject``).
            buffers: One registered staging region per object.
            direction: H2D reads the slab into the regions, D2H writes the
                regions to the slab.
        """
        slab_direction = (
            SlabDirection.READ
            if direction == lmcache_native.TransferDirection.H2D
            else SlabDirection.WRITE
        )
        for memory_obj, buffer in zip(memory_objs, buffers, strict=True):
            slab_obj = cast(GDSMemoryObject, memory_obj)
            get_l1_gds_context(slab_obj.get_l1_manager()).transfer_async(
                slab_obj, buffer, slab_direction
            )


class NvmeDmaContext(DMAContext):
    """Owns staging slots registered with the GDS driver."""

    def __init__(
        self,
        engine: NvmeDmaEngine,
        cache_context: BaseCacheContext,
        staging: StagingBuffer,
        buffers: tuple[torch.Tensor, ...],
    ) -> None:
        """Register the buffers with the GDS driver.

        Args:
            engine: Stages the objects.
            cache_context: The cache context the steps fill or read.
            staging: Its staging slots.
            buffers: The allocations behind the slots.
        """
        super().__init__(engine, cache_context, staging, buffers)
        self._registered: list[torch.Tensor] = []
        with torch_dev.stream(cache_context.stream), ExitStack() as rollback:
            rollback.callback(self._deregister)
            for buffer in buffers:
                register_gds_gpu_buffer(buffer)
                self._registered.append(buffer)
            rollback.pop_all()

    @classmethod
    def spec(cls, cache_context: BaseCacheContext) -> DMAContextSpec | None:
        """One batch of slots of its own, if a GDS L1 is enabled."""
        if not gds_l1_enabled():
            return None
        return DMAContextSpec(slots=cache_context.max_batch_size)

    def close(self) -> None:
        """Drain the stream, then deregister the slots."""
        stream = self._cache_context.stream
        platform_stream.synchronize_stream(self._cache_context.device, stream)
        with torch_dev.stream(stream):
            self._deregister()

    def _deregister(self) -> None:
        """Release every buffer registered so far."""
        while self._registered:
            deregister_gds_gpu_buffer(self._registered.pop())
