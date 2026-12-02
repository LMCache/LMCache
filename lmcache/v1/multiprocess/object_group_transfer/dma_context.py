# SPDX-License-Identifier: Apache-2.0
"""DMAContext: runs one engine's retrieve steps."""

# Standard
from typing import TYPE_CHECKING, Callable

# First Party
from lmcache.v1.multiprocess.object_group_transfer.transfer_step import (
    StagingBuffer,
    TransferStep,
)
import lmcache.lmcache_native as lmcache_native

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.object_group_transfer.engines import DMAEngine


class DMAContext:
    """Runs one engine's retrieve steps.

    Default: on-stream, a step's kernels are queued when run_step returns.
    An off-stream engine overrides run_step and flush.
    """

    def __init__(self, engine: "DMAEngine", staging: StagingBuffer) -> None:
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

        Args:
            on_done: Called once, on the thread that called flush, possibly
                after it returns: True if all were queued.
        """
        on_done(True)
