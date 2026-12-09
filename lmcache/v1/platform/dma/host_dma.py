# SPDX-License-Identifier: Apache-2.0
"""Shared device copy path for objects held in host memory (DRAM, DevDAX)."""

# Standard
from typing import Callable, Sequence

# Third Party
import torch

# First Party
from lmcache.v1.common.memory_management import MemoryObj
from lmcache.v1.platform.base.base_dma import DMAContext, DMAEngine
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_types import (
    BulkyTransfer,
    UnfullChunkBulkyTransfer,
)
from lmcache.v1.platform.dma.direct_copy import (
    batch_memcpy_available,
    direct_transfer_supported,
    run_direct_transfer,
    run_unfull_chunk_direct_transfer,
)
from lmcache.v1.platform.dma.host_copy import (
    lmcache_memcpy_async_d2h,
    lmcache_memcpy_async_h2d,
)
from lmcache.v1.platform.dma.staged_copy import (
    native_plan_available,
    run_object_group_transfer_plan,
)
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
    skip the staged path."""

    def __init__(
        self,
        engine: DMAEngine,
        cache_context: BaseCacheContext,
        *,
        phase_timing_enabled: Callable[[], bool] | None = None,
    ) -> None:
        """Keep the caller's native transfer timing policy with this context."""
        super().__init__(engine, cache_context)
        self._phase_timing_enabled = phase_timing_enabled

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
                phase_timing_enabled=self._phase_timing_enabled,
                chunk_range=transfer.chunk_range,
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

    def close(self) -> None:
        """Nothing to release: it uses the cache context's stream and slots."""
