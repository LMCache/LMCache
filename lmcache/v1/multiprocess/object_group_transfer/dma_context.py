# SPDX-License-Identifier: Apache-2.0
"""DMAContext: one engine's side of a cache context's transfers, and the
contexts one retrieve uses.

On-stream: the copy is queued on the GPU stream, the kernels right behind.
Off-stream: the bytes arrive outside the stream, so the kernels wait.
Each engine's DMAContext decides which.
"""

# Standard
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Callable
import enum
import functools
import threading

# First Party
from lmcache.v1.distributed.api import MemoryTags
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StagingBuffer,
    StepTransfer,
    UnfullChunkBulkyTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.base_dma import DMAEngine
from lmcache.v1.platform.base.cache_context import AttachedDMA, BaseCacheContext
import lmcache.lmcache_native as lmcache_native

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.object_group_transfer.engines import TransferEngine


class UnconfirmedDMAError(RuntimeError):
    """A DMA may still be running. The caller must not report the transfer
    finished, and must keep the locks and blocks the DMA uses."""


class DMAFlushResult(enum.IntEnum):
    """How a request's transfers ended; a higher value is worse."""

    OK = 0
    """Every step's kernels are queued behind its bytes."""
    FAILED = 1
    """A transfer failed; the cache context's stream waits for anything
    still in flight."""
    UNCONFIRMED = 2
    """A DMA may still be running."""


class DMAContext(ABC, AttachedDMA):
    """One engine's side of a cache context, having the same lifecycle as
    the owning cache context.

    It stages in the cache context's slots. An engine that needs streams or
    slots of its own creates them in __init__ and releases them in close.

    Every engine says how it moves a bulky transfer and what it releases;
    it may also move an unfull-chunk object by a path of its own. run_step
    and flush default to on-stream: a step's kernels are queued when
    run_step returns. An off-stream engine overrides both, and inside
    retrieve_dma_contexts may finish a bulky transfer after the call.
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

    def serve_l1s(self, tags: set[MemoryTags]) -> None:
        """Learn which L1s select this engine; called once, before any step.

        Args:
            tags: The memory tags of those L1s.

        Raises:
            ValueError: If the engine cannot serve them on this device.
        """

    @abstractmethod
    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Move a whole run by a path of this engine's own.

        Args:
            transfer: The run.

        Returns:
            False if nothing was done: the run is then staged per batch.
            True if it moved the run, or will before its flush reports.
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

    def flush(self, on_done: Callable[[DMAFlushResult], None]) -> None:
        """Report how the transfers since the last flush ended; once per
        request.

        Args:
            on_done: Called once, on any thread, possibly after flush
                returns.
        """
        on_done(DMAFlushResult.OK)

    def settle(self) -> None:
        """Return once nothing of the transfers so far is in flight. The
        default has only on-stream work, which is queued already."""
        return None

    def requests_may_overlap(self) -> bool:
        """Whether the client's next request may start before this
        context's flush reported; True only if the engine keeps the
        requests' work apart itself."""
        return False

    @abstractmethod
    def close(self) -> None:
        """Release what the engine holds; called once, by the cache context."""

    def _stage(self, step: StepTransfer) -> None:
        """Move the step's objects to or from their staging regions."""
        self._engine.stage(
            step.memory_objs, step.staging_regions(self._staging), step.direction
        )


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

    def flush(
        self, handler_outcome: DMAFlushResult, on_done: Callable[[DMAFlushResult], None]
    ) -> None:
        """Flush the contexts, then call on_done once with the worst result.
        Call after the last transfer, also when one raised.

        Args:
            handler_outcome: OK if no transfer raised.
            on_done: Called once, on any thread, possibly after flush
                returns.
        """
        contexts = list(self._contexts.values())
        if not contexts:
            on_done(handler_outcome)
            return
        unreported = set(range(len(contexts)))
        outcomes: list[DMAFlushResult] = [handler_outcome]
        lock = threading.Lock()

        def context_done(index: int, outcome: DMAFlushResult) -> None:
            # A context that reports twice must not stand in for another.
            with lock:
                if index not in unreported:
                    return
                unreported.discard(index)
                outcomes.append(outcome)
                last = not unreported
            if last:
                on_done(max(outcomes))

        for index, context in enumerate(contexts):
            context.flush(functools.partial(context_done, index))

    def settle(self) -> None:
        """Settle every context used so far; see DMAContext.settle."""
        for context in self._contexts.values():
            context.settle()

    def requests_may_overlap(self) -> bool:
        """Whether every context used lets the client's next request start
        before its flush reported."""
        return all(
            context.requests_may_overlap() for context in self._contexts.values()
        )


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
