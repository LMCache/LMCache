# SPDX-License-Identifier: Apache-2.0
"""Transfer engines: which one moves an object, decided from its L1 type.

An engine only moves bytes between objects and staging regions; what the
regions hold (a full chunk, an unfull chunk) is the caller's business.
"""

# Standard
from contextlib import ExitStack
from typing import Hashable, Protocol, Sequence, cast
import enum

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.l1_manager import get_l1_memory_tags
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    TransferRun,
)
from lmcache.v1.multiprocess.object_group_transfer.gpu_dma import (
    GpuDmaContext,
    GpuDmaEngine,
)
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import (
    NicDmaContext,
    NicDmaEngine,
)
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import (
    NvmeDmaContext,
    NvmeDmaEngine,
)
from lmcache.v1.multiprocess.object_group_transfer.transfer_step import (
    TransferStep,
    current_dma_contexts,
)
from lmcache.v1.platform.base.cache_context import BaseCacheContext
import lmcache.lmcache_native as lmcache_native


class TransferEngine(enum.Enum):
    """How an L1 object's bytes travel to or from GPU memory."""

    GPU_DMA = "gpu_dma"
    """Host memory (DRAM, DevDAX): a host/GPU copy."""
    NVME_DMA = "nvme_dma"
    """Storage-backed object: a file read or write against GPU memory."""
    NIC_DMA = "nic_dma"
    """Object a peer owns: a transfer-channel read into GPU memory. Not
    implemented yet."""


# Where an L1's bytes are decides the engine, not the object's class.
ENGINE_BY_MEMORY_TAGS: dict[MemoryTags, TransferEngine] = {
    MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL): TransferEngine.GPU_DMA,
    MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL): TransferEngine.GPU_DMA,
    MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL): TransferEngine.NVME_DMA,
    MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW): TransferEngine.NIC_DMA,
    # A borrow from shared CXL memory has a host pointer.
    MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW): TransferEngine.GPU_DMA,
}


def select_engine(memory_obj: MemoryObj) -> TransferEngine:
    """Return the engine for the memory tags of the object's L1.

    Args:
        memory_obj: An L1 object.

    Returns:
        The engine that moves objects of that L1; GPU DMA for an object no
        L1 owns (host memory).

    Raises:
        LookupError: The owning L1 is closed.
        KeyError: No engine moves objects with the L1's tags.
    """
    l1_manager_id = memory_obj.get_l1_manager()
    if l1_manager_id is None:
        return TransferEngine.GPU_DMA
    return ENGINE_BY_MEMORY_TAGS[get_l1_memory_tags(l1_manager_id)]


class DMAEngine(Protocol):
    """What every transfer engine implements.

    An engine only moves bytes between objects and staging regions; it
    knows nothing about chunks, block ids or kernels.
    """

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Move objects to or from their staging regions.

        Args:
            memory_objs: Objects of this engine's type.
            buffers: One staging region per object.
            direction: H2D fills the regions, D2H fills the objects.
        """
        ...


_ENGINES: dict[TransferEngine, DMAEngine] = {
    TransferEngine.GPU_DMA: GpuDmaEngine(),
    TransferEngine.NVME_DMA: NvmeDmaEngine(),
    TransferEngine.NIC_DMA: NicDmaEngine(),
}


def stage(
    engine: TransferEngine,
    memory_objs: Sequence[MemoryObj],
    buffers: Sequence[torch.Tensor],
    direction: "lmcache_native.TransferDirection",
) -> None:
    """Move objects to or from their staging regions with ``engine``.

    On return the copies are queued on the stream ahead of anything queued
    later.

    Args:
        engine: The engine of every object in ``memory_objs``.
        memory_objs: The objects.
        buffers: One staging region per object.
        direction: H2D fills the regions, D2H fills the objects.

    Raises:
        ValueError: If a host-memory object and its region differ in size.
        NotImplementedError: If an object is owned by a peer.
    """
    _ENGINES[engine].stage(memory_objs, buffers, direction)


DMA_CONTEXT_TYPES: dict[TransferEngine, type[DMAContext]] = {
    TransferEngine.GPU_DMA: GpuDmaContext,
    TransferEngine.NVME_DMA: NvmeDmaContext,
    TransferEngine.NIC_DMA: NicDmaContext,
}
"""Each engine's context class."""


def build_dma_contexts(cache_context: BaseCacheContext) -> None:
    """Build and attach one context per engine with an enabled L1.

    Call once, before the first transfer. register_kv_cache does, for
    whatever cache context its hook returns.

    Args:
        cache_context: A cache context without DMA contexts.

    Raises:
        RuntimeError: If an engine cannot register its slots, or the cache
            context has DMA contexts already. The ones built by this call
            are closed and none is attached.
    """
    contexts: dict[Hashable, DMAContext] = {}
    with ExitStack() as rollback:
        for engine, context_type in DMA_CONTEXT_TYPES.items():
            spec = context_type.spec(cache_context)
            if spec is not None:
                contexts[engine] = context_type(
                    _ENGINES[engine],
                    cache_context,
                    *cache_context.allocate_dma_resources(spec),
                )
                rollback.callback(contexts[engine].close)
        cache_context.attach_dma_contexts(contexts)
        rollback.pop_all()


def get_dma_context(
    cache_context: BaseCacheContext, engine: TransferEngine
) -> DMAContext:
    """Return an engine's context for cache_context.

    Raises:
        LookupError: If build_dma_contexts did not run for cache_context,
            or the engine had no enabled L1 when it did.
    """
    return cast(DMAContext, cache_context.dma_context(engine))


def transfer_run(
    engine: TransferEngine, cache_context: BaseCacheContext, run: TransferRun
) -> bool:
    """Let an engine's context move a whole run by a path of its own.

    Args:
        engine: The engine of the run's objects.
        cache_context: The transfer's cache context.
        run: The run.

    Returns:
        False if nothing was done: the run is then staged per batch.
    """
    return get_dma_context(cache_context, engine).transfer_run(run)


def run_step(
    engine: TransferEngine, cache_context: BaseCacheContext, step: TransferStep
) -> None:
    """Run one step with its engine's context.

    Args:
        engine: The engine of the step's objects.
        cache_context: The transfer's cache context.
        step: The step.

    Raises:
        ValueError: If an object and its region differ in size.
        NotImplementedError: If an object is owned by a peer.
        RuntimeError: Outside retrieve_dma_contexts, if the kernels are not
            queued on return.
    """
    context = get_dma_context(cache_context, engine)
    contexts = current_dma_contexts()
    if contexts is not None:
        contexts.get(engine, lambda: context).run_step(step)
        return
    context.run_step(step)
    queued: list[bool] = []
    context.flush(queued.append)
    if queued != [True]:
        raise RuntimeError(
            "This step's kernels are not queued when its transfer returns: "
            "call the transfer inside retrieve_dma_contexts()"
        )


def split_into_runs(
    memory_objs: Sequence[MemoryObj | None],
) -> list[tuple[TransferEngine, int, int]]:
    """Split a group's chunks into consecutive same-engine runs.

    Args:
        memory_objs: One object per chunk; a None entry joins the next
            object's run, or the previous run at the end.

    Returns:
        ``(engine, start, end)`` per run, in chunk order.
    """
    engines: list[TransferEngine | None] = [
        None if memory_obj is None else select_engine(memory_obj)
        for memory_obj in memory_objs
    ]
    following: TransferEngine | None = None
    for index in range(len(engines) - 1, -1, -1):
        if engines[index] is None:
            engines[index] = following
        following = engines[index]
    runs: list[tuple[TransferEngine, int, int]] = []
    for index, engine in enumerate(engines):
        # Trailing None entries have no following object.
        current = engine or (runs[-1][0] if runs else TransferEngine.GPU_DMA)
        if runs and runs[-1][0] is current:
            runs[-1] = (current, runs[-1][1], index + 1)
        else:
            runs.append((current, index, index + 1))
    return runs
