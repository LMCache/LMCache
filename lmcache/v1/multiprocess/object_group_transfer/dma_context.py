# SPDX-License-Identifier: Apache-2.0
"""Coordinate the DMA contexts touched by a multiprocess retrieve."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable

# First Party
from lmcache.v1.platform.base.base_dma import DMAContext, TransferEngine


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
