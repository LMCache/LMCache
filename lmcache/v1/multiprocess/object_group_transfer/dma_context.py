# SPDX-License-Identifier: Apache-2.0
"""One engine's side of a retrieve: when its steps' kernels are queued.

Each transfer engine has a :class:`DMAContext`. Shared code gives it every
step of its objects (:meth:`DMAContext.run_step`) and, after the retrieve's
last transfer, asks it to report when its kernels are queued
(:meth:`DMAContext.flush`). The base class is the stream-ordered default; an
engine whose bytes reach GPU memory outside the stream overrides both.
"""

# Standard
from dataclasses import replace
from typing import Callable, Protocol, Sequence

# Third Party
import torch

# First Party
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.transfer_step import (
    Staging,
    TransferStep,
)
import lmcache.lmcache_native as lmcache_native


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


class DMAContext:
    """Runs one engine's retrieve steps; this class is the on-stream default.

    The engine's copies are queued on the GPU stream, so each step's kernels
    are queued right behind them and nothing is pending at :meth:`flush`.
    """

    def __init__(self, engine: DMAEngine, staging: Staging) -> None:
        """
        Args:
            engine: Moves the bytes of this context's objects.
            staging: Where the steps are staged.
        """
        self._engine = engine
        self._staging = staging

    def run_step(self, step: TransferStep) -> None:
        """Stage the step's objects, then queue its kernels.

        Args:
            step: A step whose objects are all of this context's engine.

        Raises:
            ValueError: If a host-memory object and its region differ in size.
        """
        self._engine.stage(
            step.memory_objs,
            step.targets(self._staging),
            lmcache_native.TransferDirection.H2D,
        )
        step.launch(self._staging, step.block_ids)

    def flush(self, on_done: Callable[[bool], None]) -> None:
        """Report when the kernels of every step since the last flush are queued.

        Called once per retrieve, after its last transfer.

        Args:
            on_done: Called exactly once, on the calling thread: True when
                the last kernels are queued, False if a step could not be
                staged. The default has nothing pending and calls it now.
        """
        on_done(True)


class KeptSteps:
    """Steps a context keeps until its flush, with their own block ids.

    The next transfer restages the buffer a step's block ids live in, so a
    kept step gets a copy. Steps that pass the same ``block_ids`` list share
    one copy.
    """

    def __init__(self) -> None:
        self._steps: list[TransferStep] = []
        # The staged block ids last kept, and their copy.
        self._block_id_copy: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None

    def keep(self, step: TransferStep) -> None:
        """Keep ``step`` with a copy of its block ids.

        Args:
            step: A step that was neither staged nor launched.
        """
        copied = self._block_id_copy
        if copied is None or copied[0] is not step.block_ids:
            copied = (step.block_ids, [ids.clone() for ids in step.block_ids])
            self._block_id_copy = copied
        self._steps.append(replace(step, block_ids=copied[1]))

    def take(self) -> list[TransferStep]:
        """Return the kept steps, in the order kept, and keep none of them.

        Returns:
            The steps; their ``block_ids`` are the copies.
        """
        steps, self._steps = self._steps, []
        self._block_id_copy = None
        return steps
