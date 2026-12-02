# SPDX-License-Identifier: Apache-2.0
"""DMAContext: one engine's side of a cache context's transfers."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Sequence

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.transfer_step import (
    StagingBuffer,
    TransferStep,
)
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import DMAContextSpec
import lmcache.lmcache_native as lmcache_native
import lmcache.v1.platform.stream as platform_stream

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.multiprocess.object_group_transfer.engines import DMAEngine


@dataclass(frozen=True)
class TransferRun:
    """Consecutive chunks of one object group, all of one engine.

    Attributes:
        memory_objs: One object per chunk of the whole group.
        object_group_id: Object group index.
        chunk_range: [start, end) chunks of the run.
        skip_first_n_tokens: Leading tokens not written.
        direction: H2D (retrieve) or D2H (store).
        batch_size: Chunks per batch.
        transfer_key: Operation id for phase timing.
        block_ids_gpu: Staged block ids per kernel group.
        block_ids_host: The same ids on the host; may be empty.
    """

    memory_objs: Sequence[MemoryObj | None]
    object_group_id: int
    chunk_range: tuple[int, int]
    skip_first_n_tokens: int
    direction: "lmcache_native.TransferDirection"
    batch_size: int
    transfer_key: str
    block_ids_gpu: list[torch.Tensor]
    block_ids_host: Sequence[Sequence[int]]


class DMAContext:
    """One engine's side of a cache context: its streams and staging slots.

    Default: on-stream, a step's kernels are queued when run_step returns.
    An off-stream engine overrides run_step and flush.
    """

    def __init__(
        self,
        engine: "DMAEngine",
        cache_context: BaseCacheContext,
        streams: tuple[Any, ...],
        staging: StagingBuffer,
        buffers: tuple[torch.Tensor, ...],
    ) -> None:
        """
        Args:
            engine: Stages the objects.
            cache_context: The cache context the steps fill or read.
            streams: The streams this engine queues on.
            staging: Where steps are staged.
            buffers: Its own allocations, for a subclass to register.
        """
        self._engine = engine
        self._cache_context = cache_context
        self._streams = streams
        self._staging = staging

    @classmethod
    def spec(cls, cache_context: BaseCacheContext) -> DMAContextSpec | None:
        """Return what this engine asks a cache context for.

        Args:
            cache_context: The cache context being registered.

        Returns:
            The spec; None if the engine has no enabled L1. Default: the
            cache context's own stream and slots.
        """
        return DMAContextSpec(streams=0, slots=0)

    def transfer_run(self, run: TransferRun) -> bool:
        """Move a whole run by a path of this engine's own.

        Args:
            run: The run.

        Returns:
            False if nothing was done: the run is then staged per batch.
        """
        return False

    def run_step(self, step: TransferStep) -> None:
        """Run one step: stage then kernels on retrieve, the reverse on store.

        Args:
            step: A step of this engine's objects.

        Raises:
            ValueError: If an object and its region differ in size.
        """
        with self._ordered_on_own_stream():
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

    def close(self) -> None:
        """Drain the streams this engine owns."""
        primary = self._cache_context.stream
        for stream in self._streams:
            if stream is not primary:
                platform_stream.synchronize_stream(self._cache_context.device, stream)

    def _stage(self, step: TransferStep) -> None:
        """Move the step's objects to or from their staging regions."""
        self._engine.stage(
            step.memory_objs, step.staging_regions(self._staging), step.direction
        )

    @contextmanager
    def _ordered_on_own_stream(self) -> Iterator[None]:
        """Run the enclosed work on this engine's stream, ordered by stream
        events against the cache context's stream."""
        stream, primary = self._streams[0], self._cache_context.stream
        if stream is primary:
            yield
            return
        device = self._cache_context.device
        platform_stream.record_completion_event(device, primary).wait_on(stream)
        try:
            with torch_dev.stream(stream):
                yield
        finally:
            # Also after a failure: queued work must finish before the
            # cache context's stream reports completion.
            platform_stream.record_completion_event(device, stream).wait_on(primary)
