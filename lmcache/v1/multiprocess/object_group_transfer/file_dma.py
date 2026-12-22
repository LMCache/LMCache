# SPDX-License-Identifier: Apache-2.0
"""File DMA engine: objects that read themselves from a file system into pinned
host staging, which the kernels read directly. It only reads.

The engine knows no file system. Any L2 adapter, local or remote, can use it by
binding STORAGE shadow L1 views with a read_many that takes a host address as
its region id.
"""

# Standard
from collections.abc import Callable, Sequence
from typing import Any, Protocol, cast
import time

# Third Party
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.memory_management import MemoryObj, PendingRead
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.base_dma import DMAEngine
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import SlotStaging
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)

# Covers the disk block a read's length is rounded up to.
STAGING_ALIGNMENT = 64 * 1024

# Reads, and the kernels after them, must finish within this.
TIMEOUT_S = 60.0

# Slots a read or kernel may still use: kept, never freed.
_abandoned_slots: list[SlotStaging] = []


class _SelfReading(Protocol):
    """An object that can read its file into host memory."""

    def get_size(self) -> int: ...

    def read_many(
        self, region_id: int, targets: Sequence[tuple[Any, int]]
    ) -> PendingRead: ...


class _StalledReads(RuntimeError):
    """Reads that may still write to their regions."""

    def __init__(self, reads: list[PendingRead]) -> None:
        super().__init__("File reads did not finish")
        self.reads = reads


def _wait(checks: Sequence[Callable[[], bool]]) -> None:
    """Poll until every check is true; RuntimeError after TIMEOUT_S."""
    deadline = time.monotonic() + TIMEOUT_S
    pause = 20e-6
    while not all(check() for check in checks):
        if time.monotonic() > deadline:
            raise RuntimeError("File staging is still in use")
        time.sleep(pause)
        pause = min(2 * pause, 500e-6)


class FileDmaEngine(DMAEngine):
    """Stages objects by having each read itself into its region."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Read the objects into host regions and wait for the reads.

        Args:
            memory_objs: Objects with a read_many.
            buffers: One host staging region per object.
            direction: Must be H2D.

        Raises:
            NotImplementedError: For D2H.
            ValueError: If an object and its region differ in size.
            RuntimeError: If a read failed or did not finish in time.
        """
        if direction != lmcache_native.TransferDirection.H2D:
            raise NotImplementedError("The file DMA engine only reads")
        reads: list[PendingRead] = []
        try:
            objs = cast(Sequence[_SelfReading], memory_objs)
            for obj, buffer in zip(objs, buffers, strict=True):
                if obj.get_size() != buffer.numel():
                    raise ValueError("An object and its region differ in size")
                reads.append(obj.read_many(buffer.data_ptr(), [(obj, 0)]))
            _wait([read.is_finished for read in reads])
        except Exception as error:
            if not all(read.is_finished() for read in reads):
                raise _StalledReads(reads) from error
            raise
        if not all(read.succeeded() for read in reads):
            raise RuntimeError("A file read failed")


class FileDmaContext(DMAContext):
    """Objects staged in pinned host slots of its own, allocated on first use.

    Two sets of slots take turns, so a step's reads overlap the last step's
    kernels.
    """

    needs_unified_memory = True

    def __init__(self, engine: FileDmaEngine, cache_context: BaseCacheContext) -> None:
        """
        Args:
            engine: Reads the objects.
            cache_context: The cache context the steps fill.
        """
        super().__init__(engine, cache_context)
        # Each set with checks for what may still use it: true once over.
        self._slot_sets: list[tuple[SlotStaging, list[Callable[[], bool]]]] = []

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Take no run whole: each batch is a step."""
        return False

    def run_step(self, step: StepTransfer) -> None:
        """Run one step in the slots the last step did not use.

        Args:
            step: A retrieve step.

        Raises:
            RuntimeError: If the slots stayed in use, or a read failed.
        """
        context = self._cache_context
        while len(self._slot_sets) < 2:
            slots = context.allocate_dma_staging(
                context.max_batch_size, STAGING_ALIGNMENT, torch.device("cpu")
            )
            self._slot_sets.append((slots, []))
        self._slot_sets.reverse()
        self._staging, uses = self._slot_sets[0]
        _wait(uses)
        uses.clear()
        try:
            super().run_step(step)
        except _StalledReads as error:
            uses.extend(read.is_finished for read in error.reads)
            raise
        kernels = platform_stream.record_completion_event(
            context.device, platform_stream.current_stream(context.device)
        )
        uses.append(kernels.is_complete)

    def close(self) -> None:
        """Free the slots, except those still in use."""
        for slots, uses in self._slot_sets:
            try:
                _wait(uses)
            except RuntimeError:
                _abandoned_slots.append(slots)
                logger.exception("File DMA host staging slots kept")
        self._slot_sets = []
