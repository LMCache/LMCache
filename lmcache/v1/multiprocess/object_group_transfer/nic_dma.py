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
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
from lmcache.v1.multiprocess.object_group_transfer.transfer_step import TransferStep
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
    """Context for objects a peer owns. Not implemented yet: a retrieve
    that uses it fails at the flush."""

    def run_step(self, step: TransferStep) -> None:
        """Accept the step; its kernels are not queued.

        Args:
            step: A step of objects a peer owns.
        """

    def flush(self, on_done: Callable[[bool], None]) -> None:
        """Report that the steps were not run.

        Args:
            on_done: Called with False.
        """
        logger.error(
            "Cannot retrieve: the NIC DMA engine is not implemented, so steps "
            "of objects a peer owns were not run"
        )
        on_done(False)
