# SPDX-License-Identifier: Apache-2.0
"""Retrieve steps and when their kernels run.

A retrieve copies chunks into a staging buffer, then runs kernels that move
them into the paged KV cache. One copy with its kernels is a
:class:`TransferStep`.

When the kernels can be queued depends on how the bytes reach the staging:

- **On-stream**: the copy is queued on the GPU stream, so the kernels are
  queued right behind it.
- **Off-stream**: the bytes arrive in GPU memory outside the stream, so the
  kernels wait until the bytes landed.

Each engine's ``DMAContext`` (``dma_context.py``) decides which. A caller
does not tell the two apart: it runs its transfers inside
:func:`retrieve_transfer` and gets one callback when everything is queued.
"""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Hashable, Protocol, Sequence

# Third Party
import torch

# First Party
from lmcache.v1.memory_management import MemoryObj

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.object_group_transfer.dma_context import DMAContext


class Staging(Protocol):
    """The buffer a step is staged in; chunk ``i`` of the step is in slot ``i``.

    A cache context is one; an off-stream engine may use a view of its own.
    """

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        """Flat uint8 region of one object group of chunk ``batch_idx``."""
        ...

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        """One kernel group of chunk ``batch_idx``, shaped for the kernel."""
        ...

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        """The first ``num_bytes`` bytes as one flat region; None if too many."""
        ...


@dataclass
class TransferStep:
    """One retrieve step: objects to stage and the kernels that follow.

    Attributes:
        memory_objs: The objects to stage, in chunk order; all of one engine.
        block_ids: The block ids the kernels use.
        targets: ``staging -> regions``: where each object lands.
        launch: ``(staging, block_ids) -> None``: queues the kernels.
        skipped: Leading chunks the kernels skip; they need no slot.
        spans_slots: The object may run past its slot into the next ones.
    """

    memory_objs: Sequence[MemoryObj]
    block_ids: list[torch.Tensor]
    targets: Callable[[Staging], list[torch.Tensor]]
    launch: Callable[[Staging, list[torch.Tensor]], None]
    skipped: int = 0
    spans_slots: bool = False


class RetrieveTransfer:
    """The device work of one retrieve.

    Holds one ``DMAContext`` per engine the retrieve's steps used, until
    :meth:`when_queued` flushes them.
    """

    def __init__(self) -> None:
        self._contexts: dict[Hashable, DMAContext] = {}

    def dma_context(
        self, engine: Hashable, create: Callable[[], "DMAContext"]
    ) -> "DMAContext":
        """Return this retrieve's context of ``engine``.

        Args:
            engine: The engine kind.
            create: Makes the context the first time the retrieve asks.

        Returns:
            The same context for every step of ``engine`` in this retrieve.
        """
        if engine not in self._contexts:
            self._contexts[engine] = create()
        return self._contexts[engine]

    def when_queued(self, succeeded: bool, on_done: Callable[[bool], None]) -> None:
        """Call ``on_done`` once all the retrieve's device work is queued.

        Flushes every context the retrieve used and waits for all of them:
        now with only on-stream steps, later otherwise. Call once, after the
        last transfer.

        Args:
            succeeded: Whether every transfer ran; if not, no context is
                flushed and the steps they kept are dropped.
            on_done: Called exactly once: True if the blocks will hold the
                cached bytes.
        """
        contexts = list(self._contexts.values())
        if not succeeded or not contexts:
            on_done(succeeded)
            return
        results: list[bool] = []

        def context_done(result: bool) -> None:
            results.append(result)
            if len(results) == len(contexts):
                on_done(all(results))

        for context in contexts:
            context.flush(context_done)


_current_retrieve: ContextVar[RetrieveTransfer | None] = ContextVar(
    "lmcache_current_retrieve_transfer", default=None
)


@contextmanager
def retrieve_transfer() -> Iterator[RetrieveTransfer]:
    """Scope the transfers of one retrieve, on this thread.

    A context variable carries the retrieve because ``transfer_object_group``
    returns nothing on every platform.
    """
    transfer = RetrieveTransfer()
    token = _current_retrieve.set(transfer)
    try:
        yield transfer
    finally:
        _current_retrieve.reset(token)


def current_retrieve() -> RetrieveTransfer | None:
    """Return the retrieve whose transfers run on this thread.

    Returns:
        The retrieve of the enclosing :func:`retrieve_transfer`, or None
        outside one.
    """
    return _current_retrieve.get()
