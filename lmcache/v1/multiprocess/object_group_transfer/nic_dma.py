# SPDX-License-Identifier: Apache-2.0
"""NIC DMA engine: objects a peer owns, read straight into GPU memory.

Off-stream: the bytes arrive over the transfer channel, which no stream
waits for. The context keeps a retrieve's steps, reads them in waves into
staging slots of its own, and queues each wave's kernels only after the
host saw its reads finish. See
docs/design/v1/distributed/l2_adapters/gdr_peer_l2_adapter.md.
"""

# Standard
from typing import Callable, Sequence

# Third Party
import torch

# First Party
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
import lmcache.lmcache_native as lmcache_native

# Slot bytes per context: 384-512 MiB in flight filled a 400 Gb/s link for
# 6 MiB and 80 MiB chunks alike.
NIC_STAGING_BYTES = 512 << 20


class NicDmaEngine:
    """Watches the reads and kernel events of every NIC DMA context, on one
    thread started on first use."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Reject the call: a peer's bytes cannot be staged on the stream.

        Args:
            memory_objs: Objects a peer owns.
            buffers: One staging region per object.
            direction: H2D or D2H.

        Raises:
            NotImplementedError: Always; NicDmaContext reads them.
        """
        raise NotImplementedError(
            "Objects a peer owns are not staged on the stream: NicDmaContext reads them"
        )

    def close(self) -> None:
        """Stop the watcher thread; reads in flight are no longer watched."""
        raise NotImplementedError


class NicDmaContext(DMAContext):
    """Reads a retrieve's borrowed objects into its own staging slots.

    The slots are max(2 * max_batch_size, NIC_STAGING_BYTES / chunk bytes),
    in two halves, allocated and registered with the transfer channel on
    the first step. A wave of steps fills at most one half, so the next
    wave's reads overlap the previous wave's kernels. A half is reused once
    the kernels reading it finished.

    Every method but close runs on the cache context's affinity worker.
    """

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Take no run as a whole: run_step keeps each step for flush."""
        return False

    def run_step(self, step: StepTransfer) -> None:
        """Keep a retrieve step for flush; nothing is read or queued yet.

        The step's block ids are copied: their buffer may be restaged before
        the kernels are queued.

        Args:
            step: A step of bound objects a peer owns.

        Raises:
            NotImplementedError: If the step is a store.
            RuntimeError: Outside retrieve_dma_contexts, or after close.
            ValueError: If an object and its region differ in size, or the
                step does not fit half the slots.
        """
        raise NotImplementedError(
            "The NIC DMA engine is not implemented: objects a peer owns cannot "
            "be transferred to or from GPU memory"
        )

    def flush(self, on_done: Callable[[bool], None]) -> None:
        """Read the kept steps and queue their kernels; return at once.

        Per wave: one read_many per source, then, once every read finished,
        the wave's kernels on the affinity worker.

        Args:
            on_done: Called once on the calling affinity worker. True after
                the last wave's kernels are queued, at once if no step was
                kept. False once a read failed, a lease ended while its
                read was unfinished, or the context was closed; later waves
                are then not read, and kernels of earlier waves may already
                be queued.

        Raises:
            RuntimeError: If the caller is not an affinity worker.
        """
        raise NotImplementedError

    def abort(self) -> None:
        """Drop the kept steps; no read was started for them."""
        raise NotImplementedError

    def close(self) -> None:
        """Stop reading, then release the slots. Any thread may call it.

        Waits until each read in flight finished or its leases ended. The
        slots are deregistered and freed only if every read finished; else
        they stay registered, since late bytes may still land in them.
        Pending flushes report False.
        """
