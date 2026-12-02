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
from lmcache.v1.multiprocess.object_group_transfer.direct_copy import (
    batch_memcpy_available,
    direct_transfer_supported,
    run_direct_transfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    TransferRun,
)
from lmcache.v1.multiprocess.object_group_transfer.staged import (
    native_plan_available,
    run_object_group_transfer_plan,
)
import lmcache.lmcache_native as lmcache_native


class GpuDmaEngine:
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
    """Host memory is addressable, so a run can skip the staged loop."""

    def transfer_run(self, run: TransferRun) -> bool:
        """Move the run by the direct copy if usable, else the native plan.

        Args:
            run: A run of host-memory objects.

        Returns:
            False if the build has neither path.

        Raises:
            ValueError: If a retrieve finds a None object.
        """
        start, end = run.chunk_range
        if batch_memcpy_available() and direct_transfer_supported(
            self._cache_context,
            run.object_group_id,
            run.memory_objs[start:end],
            run.block_ids_host,
        ):
            run_direct_transfer(
                self._cache_context,
                run.block_ids_host,
                run.memory_objs,
                run.object_group_id,
                run.skip_first_n_tokens,
                run.direction,
                chunk_range=run.chunk_range,
            )
            return True
        if native_plan_available():
            run_object_group_transfer_plan(
                self._cache_context,
                run.block_ids_gpu,
                run.memory_objs,
                run.object_group_id,
                run.batch_size,
                run.skip_first_n_tokens,
                run.direction,
                transfer_key=run.transfer_key,
                chunk_range=run.chunk_range,
            )
            return True
        return False
