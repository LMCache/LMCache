# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab."""

# Standard
from contextlib import ExitStack
from typing import Any, Sequence, cast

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
    """Owns a stream and staging slots registered with the GDS driver."""

    def __init__(
        self,
        engine: NvmeDmaEngine,
        cache_context: BaseCacheContext,
        streams: tuple[Any, ...],
        staging: StagingBuffer,
        buffers: tuple[torch.Tensor, ...],
    ) -> None:
        """Register the buffers with the GDS driver, on its own stream.

        Args:
            engine: Stages the objects.
            cache_context: The cache context the steps fill or read.
            streams: Its streams.
            staging: Its staging slots.
            buffers: The allocations behind the slots.
        """
        super().__init__(engine, cache_context, streams, staging, buffers)
        self._registered: list[torch.Tensor] = []
        with torch_dev.stream(streams[0]), ExitStack() as rollback:
            rollback.callback(self._deregister)
            for buffer in buffers:
                register_gds_gpu_buffer(buffer)
                self._registered.append(buffer)
            rollback.pop_all()

    @classmethod
    def spec(cls, cache_context: BaseCacheContext) -> DMAContextSpec | None:
        """One stream and one batch of slots, if a GDS L1 is enabled."""
        if not gds_l1_enabled():
            return None
        return DMAContextSpec(streams=1, slots=cache_context.max_batch_size)

    def close(self) -> None:
        """Drain the stream, then deregister the slots."""
        super().close()
        with torch_dev.stream(self._streams[0]):
            self._deregister()

    def _deregister(self) -> None:
        """Release every buffer registered so far."""
        while self._registered:
            deregister_gds_gpu_buffer(self._registered.pop())
