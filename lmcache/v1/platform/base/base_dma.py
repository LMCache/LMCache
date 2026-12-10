# SPDX-License-Identifier: Apache-2.0
"""DMA interfaces shared by the platform and transfer scheduler."""

# Standard
from abc import ABC, abstractmethod
from typing import Callable, Protocol, Sequence
import enum

# Third Party
import torch

# First Party
from lmcache.v1.common.memory_management import MemoryObj
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_types import (
    BulkyTransfer,
    StagingBuffer,
    StepTransfer,
    UnfullChunkBulkyTransfer,
)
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


class UnconfirmedDMAError(RuntimeError):
    """A DMA may still be running. The caller must not report the transfer
    finished, and must keep the locks and blocks the DMA uses."""


class DMAContext(ABC):
    """One engine's side of a cache context, having the same lifecycle as
    the owning cache context.

    It stages in the cache context's slots. An engine that needs streams or
    slots of its own creates them in __init__ and releases them in close.

    Every engine says how it moves a bulky transfer and what it releases;
    it may also move an unfull-chunk object by a path of its own. run_step
    and flush default to on-stream: a step's kernels are queued when
    run_step returns. An off-stream engine overrides both.
    """

    def __init__(
        self,
        engine: DMAEngine,
        cache_context: BaseCacheContext,
    ) -> None:
        """
        Args:
            engine: Stages the objects.
            cache_context: The cache context the steps fill or read.
        """
        self._engine = engine
        self._cache_context = cache_context
        self._staging: StagingBuffer = cache_context

    @abstractmethod
    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Move a whole run by a path of this engine's own.

        Args:
            transfer: The run.

        Returns:
            False if nothing was done: the run is then staged per batch.
        """

    def maybe_execute_unfull_chunk_transfer(
        self, transfer: UnfullChunkBulkyTransfer
    ) -> int | None:
        """Move an unfull-chunk object by a path of this engine's own.

        Args:
            transfer: The object and where its blocks sit in it.

        Returns:
            The bytes that crossed, or None if nothing was done: the object
            is then staged as one step. The default does nothing.
        """
        return None

    def run_step(self, step: StepTransfer) -> None:
        """Run one step: stage then kernels on retrieve, the reverse on store.

        Args:
            step: A step of this engine's objects.

        Raises:
            ValueError: If an object and its region differ in size.
        """
        if step.direction == lmcache_native.TransferDirection.H2D:
            self._stage(step)
            step.launch_kernels(self._staging, step.block_ids)
        else:
            step.launch_kernels(self._staging, step.block_ids)
            self._stage(step)

    def flush(self, on_done: Callable[[bool], None]) -> None:
        """Report when every step's kernels are queued; once per retrieve.

        Args:
            on_done: Called once, on the thread that called flush, possibly
                after it returns: True if all were queued.
        """
        on_done(True)

    @abstractmethod
    def close(self) -> None:
        """Release what the engine holds; called once, by the cache context."""

    def _stage(self, step: StepTransfer) -> None:
        """Move the step's objects to or from their staging regions."""
        self._engine.stage(
            step.memory_objs, step.staging_regions(self._staging), step.direction
        )
