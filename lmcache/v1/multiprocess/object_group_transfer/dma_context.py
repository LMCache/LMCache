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

# First Party
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StagingBuffer,
    StepTransfer,
)
from lmcache.v1.platform.base.cache_context import BaseCacheContext
import lmcache.lmcache_native as lmcache_native

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.object_group_transfer.engines import (
        DMAEngine,
        TransferEngine,
    )


class DMAContext(ABC):
    """One engine's side of a cache context, having the same lifecycle as
    the owning cache context.

    It stages in the cache context's slots. An engine that needs streams or
    slots of its own creates them in __init__ and releases them in close.

    Every engine says how it moves a bulky transfer and what it releases.
    run_step and flush default to on-stream: a step's kernels are queued
    when run_step returns. An off-stream engine overrides both.
    """

    def __init__(
        self,
        engine: "DMAEngine",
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

    @property
    def kernel_stream(self) -> object:
        """The stream this context queues a retrieve's kernels on.

        The cache context's stream for an on-stream context. A context that
        queues kernels after flush returns may use a stream of its own; that
        stream first waits for the work queued on the cache context's stream
        before the flush.
        """
        return self._cache_context.stream

    def abort(self) -> None:  # noqa: B027 -- on-stream contexts keep nothing
        """Drop the steps kept since the last flush; nothing to do on-stream.

        Called in place of flush when the retrieve failed.
        """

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

    def kernel_stream(self, default: object) -> object:
        """Return the stream the retrieve's last kernels are queued on.

        Args:
            default: The cache context's stream.

        Returns:
            The kernel stream of the context that has one of its own, else
            default. A retrieve uses at most one such context.
        """
        for context in self._contexts.values():
            if context.kernel_stream is not default:
                return context.kernel_stream
        return default

    def flush(self, transfers_ran: bool, on_done: Callable[[bool], None]) -> None:
        """Flush the contexts, then call on_done once. Call after the last
        transfer.

        Args:
            transfers_ran: Whether every transfer ran; if not, the contexts
                are aborted and nothing is flushed.
            on_done: Called once, on the calling thread: True if every step
                was queued.

        Raises:
            Exception: What a context's flush raised; the contexts not
                flushed yet are aborted first.
        """
        contexts = list(self._contexts.values())
        if not transfers_ran:
            for context in contexts:
                context.abort()
            on_done(False)
            return
        if not contexts:
            on_done(True)
            return
        results: list[bool] = []

        def context_done(result: bool) -> None:
            results.append(result)
            if len(results) == len(contexts):
                on_done(all(results))

        for index, context in enumerate(contexts):
            try:
                context.flush(context_done)
            except Exception:
                for unflushed in contexts[index + 1 :]:
                    unflushed.abort()
                raise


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
