# SPDX-License-Identifier: Apache-2.0
"""Select transfer paths from L1 memory tags and schedule them."""

# Standard
from typing import Sequence, cast

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    current_dma_contexts,
)
from lmcache.v1.platform.base.base_dma import DMAContext, TransferEngine
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_types import (
    BulkyTransfer,
    StepTransfer,
    UnfullChunkBulkyTransfer,
)
from lmcache.v1.server_common.dma_contexts import L1TagLookup

# Where an L1's bytes are decides the engine, not the object's class.
ENGINE_BY_MEMORY_TAGS: dict[MemoryTags, TransferEngine] = {
    MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL): TransferEngine.GPU_DMA,
    MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL): TransferEngine.GPU_DMA,
    MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL): TransferEngine.NVME_DMA,
    MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW): TransferEngine.NIC_DMA,
    # A borrow from shared CXL memory has a host pointer.
    MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW): TransferEngine.GPU_DMA,
}


def select_engine(
    cache_context: BaseCacheContext, memory_obj: MemoryObj
) -> TransferEngine:
    """Return the engine for the memory tags of the object's L1.

    Args:
        cache_context: The transfer's cache context.
        memory_obj: An L1 object.

    Returns:
        The engine that moves objects of that L1; GPU DMA for an object no
        L1 owns (host memory).

    Raises:
        LookupError: The storage manager has no L1 with the owner's id.
        KeyError: No engine moves objects with the L1's tags.
    """
    l1_manager_id = memory_obj.get_l1_manager()
    if l1_manager_id is None:
        return TransferEngine.GPU_DMA
    lookup = cast(L1TagLookup, cache_context.dma_context(L1TagLookup))
    return ENGINE_BY_MEMORY_TAGS[lookup.get_l1_memory_tags(l1_manager_id)]


def get_dma_context(
    cache_context: BaseCacheContext, engine: TransferEngine
) -> DMAContext:
    """Return an engine's context for cache_context.

    Raises:
        LookupError: If build_dma_contexts did not run for cache_context.
    """
    return cast(DMAContext, cache_context.dma_context(engine))


def maybe_execute_bulky_transfer(
    engine: TransferEngine, cache_context: BaseCacheContext, transfer: BulkyTransfer
) -> bool:
    """Let an engine's context move a whole run by a path of its own.

    Args:
        engine: The engine of the run's objects.
        cache_context: The transfer's cache context.
        transfer: The run.

    Returns:
        False if nothing was done: the run is then staged per batch.
    """
    return get_dma_context(cache_context, engine).maybe_execute_bulky_transfer(transfer)


def maybe_execute_unfull_chunk_transfer(
    engine: TransferEngine,
    cache_context: BaseCacheContext,
    transfer: UnfullChunkBulkyTransfer,
) -> int | None:
    """Let an engine's context move an unfull-chunk object by a path of its own.

    Args:
        engine: The engine of the object.
        cache_context: The transfer's cache context.
        transfer: The object.

    Returns:
        The bytes that crossed, or None if nothing was done: the object is
        then staged as one step.
    """
    return get_dma_context(cache_context, engine).maybe_execute_unfull_chunk_transfer(
        transfer
    )


def run_step(
    engine: TransferEngine, cache_context: BaseCacheContext, step: StepTransfer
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
    cache_context: BaseCacheContext,
    memory_objs: Sequence[MemoryObj | None],
) -> list[tuple[TransferEngine, int, int]]:
    """Split a group's chunks into consecutive same-engine runs.

    Args:
        cache_context: The transfer's cache context.
        memory_objs: One object per chunk; a None entry joins the next
            object's run, or the previous run at the end.

    Returns:
        ``(engine, start, end)`` per run, in chunk order.
    """
    engines: list[TransferEngine | None] = [
        None if memory_obj is None else select_engine(cache_context, memory_obj)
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
