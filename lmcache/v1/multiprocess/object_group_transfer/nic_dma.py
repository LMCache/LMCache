# SPDX-License-Identifier: Apache-2.0
"""NIC DMA engine: objects a peer owns. Not implemented yet.

Placeholder so a peer-owned object selects its own engine and fails
clearly. The engine will read such objects into the staging buffer over
the transfer channel (RFC #6399).
"""

# Standard
from typing import Callable, Sequence

# Third Party
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    DMAEngine,
    KeptSteps,
)
from lmcache.v1.multiprocess.object_group_transfer.transfer_step import (
    Staging,
    TransferStep,
)
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)


class NicDmaEngine:
    """Placeholder for staging objects a peer owns."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Reject the transfer: objects a peer owns cannot be staged yet.

        Args:
            memory_objs: Objects a peer owns.
            buffers: One staging region per object.
            direction: H2D or D2H.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "The NIC DMA engine is not implemented: objects a peer owns cannot "
            "be transferred to or from GPU memory"
        )


class NicDmaContext(DMAContext):
    """Placeholder for retrieving objects a peer owns: off-stream.

    The bytes will reach GPU memory outside the stream, so a step's kernels
    cannot be queued when it runs. The steps are kept for one batched read at
    the flush; until that exists, the flush fails the retrieve.
    """

    def __init__(self, engine: DMAEngine, staging: Staging) -> None:
        """
        Args:
            engine: Moves the bytes of objects a peer owns.
            staging: Where the steps are staged.
        """
        super().__init__(engine, staging)
        self._kept = KeptSteps()

    def run_step(self, step: TransferStep) -> None:
        """Keep the step; nothing is staged or queued.

        Args:
            step: A step whose objects a peer owns.
        """
        self._kept.keep(step)

    def flush(self, on_done: Callable[[bool], None]) -> None:
        """Drop the kept steps and report that they were not queued.

        Args:
            on_done: Called now with False.
        """
        logger.error(
            "Cannot retrieve: the NIC DMA engine is not implemented, so %d "
            "steps of objects a peer owns were not run",
            len(self._kept.take()),
        )
        on_done(False)
