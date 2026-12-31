# SPDX-License-Identifier: Apache-2.0
"""Transfer engines: which one moves an object, decided from its L1 type.

An engine only moves bytes between objects and staging regions; what the
regions hold (a full chunk, an unfull chunk) is the caller's business.
"""

# Standard
from contextlib import ExitStack
from types import MappingProxyType
from typing import Hashable, Mapping, Sequence, cast
import enum

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
)
from lmcache.v1.distributed.internal_api import L1MemoryInfo
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
    UnfullChunkBulkyTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.base_dma import DMAEngine
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    DMAFlushResult,
    current_dma_contexts,
)
from lmcache.v1.multiprocess.object_group_transfer.file_dma import FileDmaContext
from lmcache.v1.multiprocess.object_group_transfer.gpu_dma import (
    GpuDmaContext,
    GpuDmaEngine,
)
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import (
    LocalNicDmaContext,
    NicDmaContext,
    NicDmaEngine,
    open_local_l1_channel,
)
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import (
    NvmeDmaContext,
    NvmeDmaEngine,
)
from lmcache.v1.platform.base.cache_context import AttachedDMA, BaseCacheContext
import lmcache.lmcache_native as lmcache_native


class TransferEngine(enum.Enum):
    """How an L1 object's bytes travel to or from GPU memory."""

    GPU_DMA = "gpu_dma"
    """Host memory (DRAM, DevDAX): a host/GPU copy."""
    NVME_DMA = "nvme_dma"
    """GDS slab object: a file read or write against GPU memory."""
    FILE_DMA = "file_dma"
    """Borrowed file, on any file system: a read into staging, then a scatter."""
    NIC_DMA = "nic_dma"
    """Object a peer owns: a transfer-channel read into GPU memory."""
    LOCAL_NIC_DMA = "local_nic_dma"
    """Object of the server's own DRAM L1, by choice: a transfer-channel
    read into, or write from, GPU memory."""


# Where an L1's bytes are decides the engine, not the object's class.
ENGINE_BY_MEMORY_TAGS: dict[MemoryTags, TransferEngine] = {
    MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL): TransferEngine.GPU_DMA,
    MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL): TransferEngine.GPU_DMA,
    MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL): TransferEngine.NVME_DMA,
    MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW): TransferEngine.NIC_DMA,
    # A borrow from shared CXL memory has a host pointer.
    MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW): TransferEngine.GPU_DMA,
    MemoryTags(MemorySegment.STORAGE, MemoryResidency.SHADOW): TransferEngine.FILE_DMA,
}


class _L1TagLookup(AttachedDMA):
    """The memory tags of the server's L1s and the engines chosen for some
    of them, held with the DMA contexts."""

    def __init__(
        self,
        l1_memory_tags: Mapping[L1ManagerId, MemoryTags],
        l1_engines: Mapping[L1ManagerId, "TransferEngine"],
    ) -> None:
        self.l1_memory_tags = l1_memory_tags
        self.l1_engines = l1_engines

    def close(self) -> None:
        """Nothing to release."""


_L1_TAG_LOOKUP = "l1_tag_lookup"


def select_engine(
    cache_context: BaseCacheContext, memory_obj: MemoryObj
) -> TransferEngine:
    """Return the engine chosen for the object's L1, else the engine for
    the L1's memory tags.

    Args:
        cache_context: The transfer's cache context.
        memory_obj: An L1 object.

    Returns:
        The engine that moves objects of that L1; GPU DMA for an object no
        L1 owns (host memory).

    Raises:
        KeyError: The server has no L1 with the owner's id, or no engine
            moves objects with the L1's tags.
    """
    l1_manager_id = memory_obj.get_l1_manager()
    if l1_manager_id is None:
        return TransferEngine.GPU_DMA
    lookup = cast(_L1TagLookup, cache_context.dma_context(_L1_TAG_LOOKUP))
    chosen = lookup.l1_engines.get(l1_manager_id)
    if chosen is not None:
        return chosen
    return ENGINE_BY_MEMORY_TAGS[lookup.l1_memory_tags[l1_manager_id]]


# Its one watcher thread serves both.
_BORROWED_DMA = NicDmaEngine()
_ENGINES: dict[TransferEngine, DMAEngine] = {
    TransferEngine.GPU_DMA: GpuDmaEngine(),
    TransferEngine.NVME_DMA: NvmeDmaEngine(),
    TransferEngine.FILE_DMA: _BORROWED_DMA,
    TransferEngine.NIC_DMA: _BORROWED_DMA,
    TransferEngine.LOCAL_NIC_DMA: _BORROWED_DMA,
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
        NotImplementedError: If a store has an object a peer owns.
    """
    _ENGINES[engine].stage(memory_objs, buffers, direction)


DMA_CONTEXT_TYPES: dict[TransferEngine, type[DMAContext]] = {
    TransferEngine.GPU_DMA: GpuDmaContext,
    TransferEngine.NVME_DMA: NvmeDmaContext,
    TransferEngine.FILE_DMA: FileDmaContext,
    TransferEngine.NIC_DMA: NicDmaContext,
    TransferEngine.LOCAL_NIC_DMA: LocalNicDmaContext,
}
"""Each engine's context class."""


def build_dma_contexts(
    cache_context: BaseCacheContext,
    l1_memory_tags: Mapping[L1ManagerId, MemoryTags],
    l1_engines: Mapping[L1ManagerId, TransferEngine] = MappingProxyType({}),
) -> None:
    """Build and attach GPU DMA and each engine the server's L1s select.

    Call once, before the first transfer. register_kv_cache does, for
    whatever cache context its hook returns.

    Args:
        cache_context: A cache context without DMA contexts.
        l1_memory_tags: The memory tags of the server's L1s by L1 manager
            id; select_engine looks an object's L1 up in it.
        l1_engines: The engine of each L1 that does not use the engine of
            its memory tags, by L1 manager id.

    Raises:
        RuntimeError: If contexts are attached already; what this call
            built is closed.
    """
    engines = {TransferEngine.GPU_DMA, *l1_engines.values()} | {
        ENGINE_BY_MEMORY_TAGS[tags]
        for owner, tags in l1_memory_tags.items()
        if owner not in l1_engines and tags in ENGINE_BY_MEMORY_TAGS
    }
    contexts: dict[Hashable, AttachedDMA] = {
        _L1_TAG_LOOKUP: _L1TagLookup(l1_memory_tags, dict(l1_engines))
    }
    with ExitStack() as rollback:
        for engine, context_type in DMA_CONTEXT_TYPES.items():
            if engine not in engines:
                continue
            context = context_type(_ENGINES[engine], cache_context)
            contexts[engine] = context
            rollback.callback(context.close)
        cache_context.attach_dma_contexts(contexts)
        rollback.pop_all()


def dram_l1_over_nic(
    l1_memory: Mapping[L1ManagerId, L1MemoryInfo],
) -> dict[L1ManagerId, TransferEngine]:
    """Choose local NIC DMA for the server's DRAM L1.

    The L1 is registered with a nixl transfer channel, created here unless
    P2P already created one.

    Args:
        l1_memory: The server's L1s, in write-placement order.

    Returns:
        The l1_engines for build_dma_contexts: local NIC DMA for the first
        local DRAM L1 with a registerable buffer. Other L1s keep the engine
        of their memory tags.

    Raises:
        ValueError: If no local DRAM L1 has a registerable buffer.
        RuntimeError: If nixl is not available.
    """
    owner = open_local_l1_channel(l1_memory, "nixl")
    return {owner: TransferEngine.LOCAL_NIC_DMA}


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
    context = get_dma_context(cache_context, engine)
    contexts = current_dma_contexts()
    if contexts is not None:
        # Noted before the call, so the request's flush reaches the context.
        context = contexts.get(engine, lambda: context)
    return context.maybe_execute_bulky_transfer(transfer)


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
        NotImplementedError: If a store has an object a peer owns.
        RuntimeError: Outside retrieve_dma_contexts, if the kernels are not
            queued on return; or if a store's write failed.
        UnconfirmedDMAError: If a store's write may still be running.
    """
    context = get_dma_context(cache_context, engine)
    contexts = current_dma_contexts()
    if contexts is not None:
        contexts.get(engine, lambda: context).run_step(step)
        return
    context.run_step(step)
    queued: list[DMAFlushResult] = []
    context.flush(queued.append)
    if queued != [DMAFlushResult.OK]:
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
