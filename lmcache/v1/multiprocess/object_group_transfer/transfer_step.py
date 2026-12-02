# SPDX-License-Identifier: Apache-2.0
"""Retrieve steps: one staged copy plus the kernels that follow it.

On-stream: the copy is queued on the GPU stream, the kernels right behind.
Off-stream: the bytes arrive outside the stream, so the kernels wait.
Each engine's DMAContext decides which.
"""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Protocol, Sequence

# Third Party
import torch

# First Party
from lmcache.v1.memory_management import MemoryObj
import lmcache.lmcache_native as lmcache_native

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext
    from lmcache.v1.multiprocess.object_group_transfer.engines import TransferEngine


class StagingBuffer(Protocol):
    """Where a step is staged; chunk i is in slot i. A cache context is one."""

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        """Flat uint8 region of one object group of chunk batch_idx."""
        ...

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        """One kernel group of chunk batch_idx, shaped for the kernel."""
        ...

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        """The first num_bytes bytes as one flat region; None if too many."""
        ...


@dataclass
class TransferStep:
    """One transfer step: objects to stage and the kernels of the same batch.

    Attributes:
        memory_objs: Objects to stage, in chunk order; all of one engine.
        block_ids: Block ids for the kernels.
        staging_regions: staging -> one region per object.
        launch_kernels: (staging, block_ids) -> queues the kernels.
        direction: H2D stages before the kernels, D2H after them.
    """

    memory_objs: Sequence[MemoryObj]
    block_ids: list[torch.Tensor]
    staging_regions: Callable[[StagingBuffer], list[torch.Tensor]]
    launch_kernels: Callable[[StagingBuffer, list[torch.Tensor]], None]
    direction: "lmcache_native.TransferDirection" = lmcache_native.TransferDirection.H2D


class RetrieveDMAContexts:
    """The DMAContexts one retrieve uses: one per engine."""

    def __init__(self) -> None:
        self._contexts: dict[TransferEngine, DMAContext] = {}

    def get(
        self, engine: "TransferEngine", create: Callable[[], "DMAContext"]
    ) -> "DMAContext":
        """Return this retrieve's context of an engine.

        Args:
            engine: The engine kind.
            create: Makes the context on first use.

        Returns:
            The context, the same on every call.
        """
        if engine not in self._contexts:
            self._contexts[engine] = create()
        return self._contexts[engine]

    def flush(self, transfers_ran: bool, on_done: Callable[[bool], None]) -> None:
        """Flush the contexts, then call on_done once. Call after the last
        transfer.

        Args:
            transfers_ran: Whether every transfer ran; if not, nothing is
                flushed.
            on_done: Called once, on the calling thread: True if every step
                was queued.
        """
        contexts = list(self._contexts.values())
        if not transfers_ran or not contexts:
            on_done(transfers_ran)
            return
        results: list[bool] = []

        def context_done(result: bool) -> None:
            results.append(result)
            if len(results) == len(contexts):
                on_done(all(results))

        for context in contexts:
            context.flush(context_done)


_current_dma_contexts: ContextVar[RetrieveDMAContexts | None] = ContextVar(
    "lmcache_current_dma_contexts", default=None
)


@contextmanager
def retrieve_dma_contexts() -> Iterator[RetrieveDMAContexts]:
    """Open the contexts of one retrieve; its transfers run inside, on this
    thread.

    Yields:
        The retrieve's contexts.
    """
    contexts = RetrieveDMAContexts()
    token = _current_dma_contexts.set(contexts)
    try:
        yield contexts
    finally:
        _current_dma_contexts.reset(token)


def current_dma_contexts() -> RetrieveDMAContexts | None:
    """Return the contexts of this thread's retrieve.

    Returns:
        The contexts, or None outside retrieve_dma_contexts.
    """
    return _current_dma_contexts.get()
