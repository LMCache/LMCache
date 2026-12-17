# SPDX-License-Identifier: Apache-2.0
"""Transfer engines: which one moves an object, decided from its L1 type.

An engine only moves bytes between objects and staging regions; what the
regions hold (a full chunk, an unfull chunk) is the caller's business.
"""

# Standard
from contextlib import ExitStack
from typing import Callable, Hashable, Sequence, cast
import enum

# Third Party
import torch

# First Party
from lmcache.v1.common.assembled_chunk import AssembledChunk, ChunkSource
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
    UnfullChunkBulkyTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.assembled_dma import (
    AssembledDmaContext,
    AssembledDmaEngine,
)
from lmcache.v1.multiprocess.object_group_transfer.base_dma import DMAEngine
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    DMAFlushResult,
    current_dma_contexts,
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
from lmcache.v1.platform.base.cache_context import AttachedDMA, BaseCacheContext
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
    ASSEMBLED_DMA = "assembled_dma"
    """Chunk built from row spans of host-memory objects: strided host/GPU
    copies. Read only."""


# Where an L1's bytes are decides the engine, not the object's class.
ENGINE_BY_MEMORY_TAGS: dict[MemoryTags, TransferEngine] = {
    MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL): TransferEngine.GPU_DMA,
    MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL): TransferEngine.GPU_DMA,
    MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL): TransferEngine.NVME_DMA,
    MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW): TransferEngine.NIC_DMA,
    # A borrow from shared CXL memory has a host pointer.
    MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW): TransferEngine.GPU_DMA,
}


class _L1TagLookup(AttachedDMA):
    """The storage manager's L1 tag lookup, held with the DMA contexts."""

    def __init__(self, get_l1_memory_tags: Callable[[int], MemoryTags]) -> None:
        self.get_l1_memory_tags = get_l1_memory_tags

    def close(self) -> None:
        """Nothing to release."""


_L1_TAG_LOOKUP = "l1_tag_lookup"


def select_engine(
    cache_context: BaseCacheContext, memory_obj: ChunkSource
) -> TransferEngine:
    """Return the engine for the memory tags of the object's L1.

    Args:
        cache_context: The transfer's cache context.
        memory_obj: An L1 object or an assembled chunk.

    Returns:
        The engine that moves objects of that L1; GPU DMA for an object no
        L1 owns (host memory); assembled DMA for an assembled chunk.

    Raises:
        LookupError: The storage manager has no L1 with the owner's id.
        KeyError: No engine moves objects with the L1's tags.
    """
    if isinstance(memory_obj, AssembledChunk):
        return TransferEngine.ASSEMBLED_DMA
    l1_manager_id = memory_obj.get_l1_manager()
    if l1_manager_id is None:
        return TransferEngine.GPU_DMA
    lookup = cast(_L1TagLookup, cache_context.dma_context(_L1_TAG_LOOKUP))
    return ENGINE_BY_MEMORY_TAGS[lookup.get_l1_memory_tags(l1_manager_id)]


def has_local_host_bytes(tags: MemoryTags) -> bool:
    """Whether objects of an L1 with these tags have host bytes on this node:
    GPU DMA moves them and they are not borrowed. An assembled chunk reads
    only such sources.

    Args:
        tags: An L1's memory tags.

    Returns:
        True for local DRAM or Device-DAX; False for a borrow (no local
        bytes), GDS, a peer's objects, or tags no engine moves.
    """
    return (
        ENGINE_BY_MEMORY_TAGS.get(tags) is TransferEngine.GPU_DMA
        and tags.residency is MemoryResidency.LOCAL
    )


def can_assemble_from(cache_context: BaseCacheContext, memory_obj: MemoryObj) -> bool:
    """Whether an assembled chunk can read ``memory_obj``.

    Args:
        cache_context: The transfer's cache context.
        memory_obj: A source object.

    Returns:
        True if no L1 owns it (host memory) or its L1 has local host bytes
        (:func:`has_local_host_bytes`).

    Raises:
        LookupError: The storage manager has no L1 with the owner's id.
    """
    l1_manager_id = memory_obj.get_l1_manager()
    if l1_manager_id is None:
        return True
    lookup = cast(_L1TagLookup, cache_context.dma_context(_L1_TAG_LOOKUP))
    return has_local_host_bytes(lookup.get_l1_memory_tags(l1_manager_id))


_ENGINES: dict[TransferEngine, DMAEngine] = {
    TransferEngine.GPU_DMA: GpuDmaEngine(),
    TransferEngine.NVME_DMA: NvmeDmaEngine(),
    TransferEngine.NIC_DMA: NicDmaEngine(),
    # Its runs hold only assembled chunks: select_engine maps nothing else to it.
    TransferEngine.ASSEMBLED_DMA: cast(DMAEngine, AssembledDmaEngine()),
}


def stage(
    engine: TransferEngine,
    memory_objs: Sequence[ChunkSource],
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
    # A run holds only chunks that select_engine maps to its engine.
    _ENGINES[engine].stage(cast(Sequence[MemoryObj], memory_objs), buffers, direction)


DMA_CONTEXT_TYPES: dict[TransferEngine, type[DMAContext]] = {
    TransferEngine.GPU_DMA: GpuDmaContext,
    TransferEngine.NVME_DMA: NvmeDmaContext,
    TransferEngine.NIC_DMA: NicDmaContext,
    TransferEngine.ASSEMBLED_DMA: AssembledDmaContext,
}
"""Each engine's context class."""


def build_dma_contexts(
    cache_context: BaseCacheContext,
    get_l1_memory_tags: Callable[[int], MemoryTags],
) -> None:
    """Build and attach one context per engine.

    Call once, before the first transfer. register_kv_cache does, for
    whatever cache context its hook returns.

    Args:
        cache_context: A cache context without DMA contexts.
        get_l1_memory_tags: StorageManager.get_l1_memory_tags of the server's
            storage manager; select_engine asks it.

    Raises:
        RuntimeError: If contexts are attached already; what this call
            built is closed.
    """
    contexts: dict[Hashable, AttachedDMA] = {
        _L1_TAG_LOOKUP: _L1TagLookup(get_l1_memory_tags)
    }
    with ExitStack() as rollback:
        for engine, context_type in DMA_CONTEXT_TYPES.items():
            context = context_type(_ENGINES[engine], cache_context)
            contexts[engine] = context
            rollback.callback(context.close)
        cache_context.attach_dma_contexts(contexts)
        rollback.pop_all()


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
    queued: list[DMAFlushResult] = []
    context.flush(queued.append)
    if queued != [DMAFlushResult.OK]:
        raise RuntimeError(
            "This step's kernels are not queued when its transfer returns: "
            "call the transfer inside retrieve_dma_contexts()"
        )


def split_into_runs(
    cache_context: BaseCacheContext,
    memory_objs: Sequence[ChunkSource | None],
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
