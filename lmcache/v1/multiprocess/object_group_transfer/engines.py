# SPDX-License-Identifier: Apache-2.0
"""Transfer engines: which one moves an object, decided from its L1 type.

Ordered staging moves bytes between objects and staging regions. Engines can
also implement overlapped staging for full-chunk runs.
"""

# Standard
from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable
import enum

# Third Party
import torch

# First Party
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    GDSMemoryObject,
    MemoryObj,
)
from lmcache.v1.multiprocess.object_group_transfer.gpu_dma import GpuDmaEngine
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import NicDmaEngine
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import NvmeDmaEngine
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


def select_engine(memory_obj: MemoryObj) -> TransferEngine:
    """Return the engine for ``memory_obj``'s type.

    Args:
        memory_obj: An L1 object.

    Returns:
        The engine that moves objects of that type.
    """
    if isinstance(memory_obj, GDSMemoryObject):
        return TransferEngine.NVME_DMA
    if isinstance(memory_obj, BorrowedMemoryObj):
        return TransferEngine.NIC_DMA
    return TransferEngine.GPU_DMA


class DMAEngine(Protocol):
    """What every transfer engine implements.

    Ordered staging moves bytes between objects and staging regions.
    The caller queues the corresponding kernel launches.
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


@runtime_checkable
class OverlappedStager(Protocol):
    """Optional engine operation for a full-chunk run."""

    def stage_overlapped(
        self,
        cache_context: BaseCacheContext,
        memory_objs: Sequence[MemoryObj | None],
        object_group_id: int,
        chunk_range: tuple[int, int],
        skip_first_n_tokens: int,
        direction: "lmcache_native.TransferDirection",
        *,
        launch_kernels: Callable[[int, int, int], None],
        scatter_is_order_free: Callable[[], bool],
    ) -> bool:
        """Handle the run, or return False before submitting any work.

        The caller supplies an absolute chunk range and a kernel callback
        taking (absolute object index, tokens to skip, staging slot).
        An engine reordering scatters must first check scatter_is_order_free().
        Errors after submission propagate to the caller without an ordered retry.
        """
        ...


_ENGINES: dict[TransferEngine, DMAEngine] = {
    TransferEngine.GPU_DMA: GpuDmaEngine(),
    TransferEngine.NVME_DMA: NvmeDmaEngine(),
    TransferEngine.NIC_DMA: NicDmaEngine(),
}


def get_engine(engine: TransferEngine) -> DMAEngine:
    """Return the registered implementation for this transfer engine."""
    return _ENGINES[engine]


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
    get_engine(engine).stage(memory_objs, buffers, direction)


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
