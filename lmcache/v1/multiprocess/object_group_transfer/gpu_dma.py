# SPDX-License-Identifier: Apache-2.0
"""GPU DMA engine: objects held in host memory (DRAM, DevDAX)."""

# Standard
from typing import Sequence

# Third Party
import torch

# First Party
from lmcache.v1.gpu_connector.gpu_ops import (
    lmcache_memcpy_async_d2h,
    lmcache_memcpy_async_h2d,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StagingBuffer,
    StepTransfer,
    UnfullChunkBulkyTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.base_dma import DMAEngine
from lmcache.v1.multiprocess.object_group_transfer.direct_copy import (
    batch_memcpy_available,
    direct_transfer_supported,
    run_direct_transfer,
    run_unfull_chunk_direct_transfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
from lmcache.v1.multiprocess.object_group_transfer.staged_copy import (
    native_plan_available,
    run_object_group_transfer_plan,
)
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import SlotStaging
import lmcache.lmcache_native as lmcache_native


class GpuDmaEngine(DMAEngine):
    """Stages host-memory objects with host/GPU copies."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Queue one host/GPU copy per object on the current stream.

        Args:
            memory_objs: Host-memory objects.
            buffers: One staging region per object.
            direction: H2D fills the regions, D2H fills the objects.

        Raises:
            ValueError: If an object and its region differ in size.
        """
        is_h2d = direction == lmcache_native.TransferDirection.H2D
        for memory_obj, buffer in zip(memory_objs, buffers, strict=True):
            if is_h2d:
                lmcache_memcpy_async_h2d(memory_obj, buffer)
            else:
                lmcache_memcpy_async_d2h(buffer, memory_obj)


class GpuDmaContext(DMAContext):
    """Host memory is addressable, so a run or an unfull-chunk object can
    skip the staged path.

    When the cache context exposes a dedicated ``retrieve_stream`` distinct from
    its store ``stream``, staged H2D transfers lazily allocate their own
    :class:`SlotStaging` so concurrent D2H stores and H2D retrieves never share
    staging memory. Direct-copy H2D transfers bypass staging completely and
    allocate no extra GPU memory.
    """

    def __init__(
        self,
        engine: "GpuDmaEngine",
        cache_context: BaseCacheContext,
    ) -> None:
        super().__init__(engine, cache_context)
        self._retrieve_staging: SlotStaging | None = None

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Move the run by the direct copy if usable, else the native plan.

        Args:
            transfer: A run of host-memory objects.

        Returns:
            False if the build has neither path.

        Raises:
            ValueError: If a retrieve finds a None object.
        """
        start, end = transfer.chunk_range
        if batch_memcpy_available() and direct_transfer_supported(
            self._cache_context,
            transfer.object_group_id,
            transfer.memory_objs[start:end],
            transfer.block_ids_host,
        ):
            run_direct_transfer(
                self._cache_context,
                transfer.block_ids_host,
                transfer.memory_objs,
                transfer.object_group_id,
                transfer.skip_first_n_tokens,
                transfer.direction,
                chunk_range=transfer.chunk_range,
            )
            return True
        if native_plan_available():
            run_object_group_transfer_plan(
                self._cache_context,
                transfer.block_ids_gpu,
                transfer.memory_objs,
                transfer.object_group_id,
                transfer.batch_size,
                transfer.skip_first_n_tokens,
                transfer.direction,
                transfer_key=transfer.transfer_key,
                chunk_range=transfer.chunk_range,
                staging=self._staging_for(transfer.direction),
            )
            return True
        return False

    def maybe_execute_unfull_chunk_transfer(
        self, transfer: UnfullChunkBulkyTransfer
    ) -> int | None:
        """Move an unfull-chunk object by the direct copy a full chunk takes.

        The same conditions as for a run of full chunks: the build has the
        batched copy and every kernel group's layout is eligible.

        Args:
            transfer: A host-memory unfull-chunk object.

        Returns:
            The bytes copied, or None if the direct copy cannot serve it.
        """
        if batch_memcpy_available() and direct_transfer_supported(
            self._cache_context,
            transfer.object_group_id,
            [transfer.memory_obj],
            transfer.block_ids_host,
        ):
            return run_unfull_chunk_direct_transfer(self._cache_context, transfer)
        return None

    def run_step(self, step: StepTransfer) -> None:
        """Run one staged step using direction-isolated staging slots."""
        staging = self._staging_for(step.direction)
        if step.direction == lmcache_native.TransferDirection.H2D:
            self._engine.stage(
                step.memory_objs, step.staging_regions(staging), step.direction
            )
            step.launch_kernels(staging, step.block_ids)
        else:
            step.launch_kernels(staging, step.block_ids)
            self._engine.stage(
                step.memory_objs, step.staging_regions(staging), step.direction
            )

    def close(self) -> None:
        """Release any lazily allocated retrieve staging slots."""
        self._retrieve_staging = None

    def _staging_for(
        self, direction: "lmcache_native.TransferDirection"
    ) -> StagingBuffer:
        """Return staging slots isolated for H2D when dual-stream is active."""
        if (
            direction != lmcache_native.TransferDirection.H2D
            or getattr(self._cache_context, "has_separate_retrieve_stream", False)
            is not True
        ):
            return self._cache_context
        if self._retrieve_staging is None:
            self._retrieve_staging = self._cache_context.allocate_dma_staging(
                self._cache_context.max_batch_size
            )
        return self._retrieve_staging
