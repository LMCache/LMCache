# SPDX-License-Identifier: Apache-2.0
"""DMAContext: runs one engine's retrieve steps."""

# Standard
from dataclasses import replace
from typing import Callable, Protocol, Sequence

# Third Party
import torch

# First Party
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.transfer_step import (
    StagingBuffer,
    TransferStep,
)
import lmcache.lmcache_native as lmcache_native


class DMAEngine(Protocol):
    """A transfer engine: moves bytes between objects and staging regions."""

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


class DMAContext:
    """Runs one engine's retrieve steps.

    Default: on-stream, a step's kernels are queued when run_step returns.
    An off-stream engine overrides run_step and flush.
    """

    def __init__(self, engine: DMAEngine, staging: StagingBuffer) -> None:
        """
        Args:
            engine: Stages the objects.
            staging: Where steps are staged.
        """
        self._engine = engine
        self._staging = staging

    def run_step(self, step: TransferStep) -> None:
        """Run one retrieve step.

        Args:
            step: A step of this engine's objects.

        Raises:
            ValueError: If an object and its region differ in size.
        """
        self._engine.stage(
            step.memory_objs,
            step.staging_regions(self._staging),
            lmcache_native.TransferDirection.H2D,
        )
        step.launch_kernels(self._staging, step.block_ids)

    def flush(self, on_done: Callable[[bool], None]) -> None:
        """Report when every step's kernels are queued; once per retrieve.

        A failure is on_done(False). A retrieve fails if on_done has not
        been called when flush returns.

        Args:
            on_done: Called once, on the calling thread: True if all were
                queued.
        """
        on_done(True)


class PendingSteps:
    """Steps waiting for a flush. They stay valid after the buffer of
    their block ids is restaged."""

    def __init__(self) -> None:
        self._steps: list[TransferStep] = []
        # The staged block ids last kept, and their copy.
        self._block_id_copy: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None

    def add(self, step: TransferStep) -> None:
        """Add a step.

        Args:
            step: A step not yet staged or launched.
        """
        copied = self._block_id_copy
        if copied is None or copied[0] is not step.block_ids:
            copied = (step.block_ids, [ids.clone() for ids in step.block_ids])
            self._block_id_copy = copied
        self._steps.append(replace(step, block_ids=copied[1]))

    def drain(self) -> list[TransferStep]:
        """Return the pending steps and forget them.

        Returns:
            The steps, in order.
        """
        steps, self._steps = self._steps, []
        self._block_id_copy = None
        return steps
