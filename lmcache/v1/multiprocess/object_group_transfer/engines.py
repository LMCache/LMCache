# SPDX-License-Identifier: Apache-2.0
"""Transfer engines: which one moves an object, decided from its L1 type.

An engine only moves bytes between objects and staging regions; what the
regions hold (a full chunk, an unfull chunk) is the caller's business.
"""

# Standard
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable, Hashable, Mapping, Sequence, cast
import enum

# Third Party
import torch

# First Party
from lmcache.v1.common.memory_management import clear_l1_region_transfers
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
)
from lmcache.v1.distributed.internal_api import L1MemoryInfo
from lmcache.v1.distributed.transfer_channel.local_region import register_local_l1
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
    """GDS slab object: a file read or write against GPU memory."""
    FILE_DMA = "file_dma"
    """Borrowed file, on any file system: a read into staging, then a scatter."""
    NIC_DMA = "nic_dma"
    """Object a peer owns: a transfer-channel read into GPU memory. By
    choice also the server's own DRAM L1, which it can write too."""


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


# The L1s the server gave another engine than that of their memory tags.
# Process-wide, like the transfer channel: one server per process sets it at
# start and resets it at close.
_l1_engine_choices: dict[L1ManagerId, TransferEngine] = {}


class _L1TagLookup(AttachedDMA):
    """The memory tags of the server's L1s, held with the DMA contexts."""

    def __init__(self, l1_memory_tags: Mapping[L1ManagerId, MemoryTags]) -> None:
        self.l1_memory_tags = l1_memory_tags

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
    chosen = _l1_engine_choices.get(l1_manager_id)
    if chosen is not None:
        return chosen
    lookup = cast(_L1TagLookup, cache_context.dma_context(_L1_TAG_LOOKUP))
    return ENGINE_BY_MEMORY_TAGS[lookup.l1_memory_tags[l1_manager_id]]


# Its one watcher thread serves both.
_BORROWED_DMA = NicDmaEngine()
_ENGINES: dict[TransferEngine, DMAEngine] = {
    TransferEngine.GPU_DMA: GpuDmaEngine(),
    TransferEngine.NVME_DMA: NvmeDmaEngine(),
    TransferEngine.FILE_DMA: _BORROWED_DMA,
    TransferEngine.NIC_DMA: _BORROWED_DMA,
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
}
"""Each engine's context class."""


def build_dma_contexts(
    cache_context: BaseCacheContext,
    l1_memory_tags: Mapping[L1ManagerId, MemoryTags],
) -> None:
    """Build and attach GPU DMA and each engine the server's L1s select.

    Call once, before the first transfer. register_kv_cache does, for
    whatever cache context its hook returns.

    Args:
        cache_context: A cache context without DMA contexts.
        l1_memory_tags: The memory tags of the server's L1s by L1 manager
            id; select_engine looks an object's L1 up in it.

    Raises:
        RuntimeError: If contexts are attached already; what this call
            built is closed.
    """
    engines = {TransferEngine.GPU_DMA} | {
        _l1_engine_choices.get(owner) or ENGINE_BY_MEMORY_TAGS[tags]
        for owner, tags in l1_memory_tags.items()
        if owner in _l1_engine_choices or tags in ENGINE_BY_MEMORY_TAGS
    }
    contexts: dict[Hashable, AttachedDMA] = {
        _L1_TAG_LOOKUP: _L1TagLookup(l1_memory_tags)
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


@dataclass(frozen=True)
class L1Registration:
    """How an engine gets at the memory of an L1 the server chose it for.

    Attributes:
        registers_with_device: Whether the L1 must be allocated as
            device-registered (pinned) memory, for host/device copies.
            False: register locks and registers it for the engine.
        register: Registers one L1 (its id and description) with the
            engine, at server startup.
    """

    registers_with_device: bool
    register: Callable[[L1ManagerId, L1MemoryInfo], None]


# The engines an L1 can choose with transfer_engine.
L1_REGISTRATIONS: dict[TransferEngine, L1Registration] = {
    # The pinned allocation is the device's registration.
    TransferEngine.GPU_DMA: L1Registration(True, lambda owner, info: None),
    TransferEngine.NIC_DMA: L1Registration(False, register_local_l1),
}


def l1_registration(engine_name: str) -> L1Registration:
    """Return how the named engine registers an L1.

    Args:
        engine_name: A TransferEngine value, as an L1's transfer_engine.

    Raises:
        ValueError: If no such engine exists or an L1 cannot choose it.
    """
    try:
        return L1_REGISTRATIONS[TransferEngine(engine_name)]
    except KeyError:
        raise ValueError(f"An L1 cannot choose transfer_engine {engine_name}") from None


def choose_l1_engine(
    engine_name: str, l1_manager_id: L1ManagerId, l1_memory: L1MemoryInfo
) -> None:
    """Register an L1 with the named engine and use that engine for its
    objects, in the cache contexts built from now on.

    Args:
        engine_name: A TransferEngine value, as the L1's transfer_engine.
        l1_manager_id: The L1.
        l1_memory: Its description.

    Raises:
        ValueError: If the L1 cannot choose the engine, or the engine cannot
            register this L1.
        NotImplementedError, RuntimeError: From the engine's registration.
    """
    l1_registration(engine_name).register(l1_manager_id, l1_memory)
    _l1_engine_choices[l1_manager_id] = TransferEngine(engine_name)


def reset_l1_engine_choices() -> None:
    """Forget the engines chosen for single L1s; a server calls it at close."""
    _l1_engine_choices.clear()
    clear_l1_region_transfers()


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
