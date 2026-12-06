# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab.

The context owns staging slots, each registered with the slab on its own.
With the slab's io_concurrency set, it reads or writes up to that many
chunks of a run at once, each on a slot stream of its own, in whole aligned
pages. The overlap scheduling, the aligned layout, the per-slot registration
and the byte check before a scatter are Dongjoo Seo's (DongDongJu), from
LMCache PR #5701.
"""

# Standard
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

# Third Party
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.gpu_connector.gds_context import (
    GDSContext,
    GdsIOError,
    SlabDirection,
    deregister_gds_gpu_buffer,
    get_l1_gds_context,
    live_gds_contexts,
    register_gds_gpu_buffer,
)
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    UnconfirmedDMAError,
)
from lmcache.v1.multiprocess.object_group_transfer.staged_copy import run_staged_loop
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform import torch_dev
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import SlotStaging
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)

STAGING_ALIGNMENT = 64 * 1024
"""Where each staged object starts. Aligned GDS I/O needs 4 KiB; #5701
measured with 64 KiB."""

_PAGE = 4096

# Slots whose streams a context could not drain: kept, never freed.
_abandoned_slots: list[SlotStaging] = []


class NvmeDmaEngine:
    """Stages slab-backed objects with GDS reads and writes."""

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Queue one slab read or write per object on the current stream.

        Args:
            memory_objs: Slab-backed objects (GDSMemoryObject).
            buffers: One registered staging region per object.
            direction: H2D reads the slab into the regions, D2H writes the
                regions to the slab.
        """
        slab_direction = (
            SlabDirection.READ
            if direction == lmcache_native.TransferDirection.H2D
            else SlabDirection.WRITE
        )
        for memory_obj, buffer in zip(memory_objs, buffers, strict=True):
            slab_obj = cast(GDSMemoryObject, memory_obj)
            get_l1_gds_context(slab_obj.get_l1_manager()).transfer_async(
                slab_obj, buffer, slab_direction
            )


class _OneSlot:
    """One slot of the context's staging, as a step's staging: chunk 0 of
    the step is in that slot."""

    def __init__(self, staging: SlotStaging, slot: int) -> None:
        self._staging = staging
        self._slot = slot

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        """Flat region of one object group of the slot."""
        self._check(batch_idx)
        return self._staging.get_temp_object_group_buffer(self._slot, object_group_idx)

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        """One kernel group of the slot, shaped for the kernel."""
        self._check(batch_idx)
        return self._staging.get_temp_kernel_group_buffer(self._slot, kernel_group_idx)

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        """num_bytes from the start of the slot; None if they do not fit."""
        flat = self._staging.buffer
        start = self._staging.get_temp_object_group_buffer(self._slot, 0).data_ptr()
        start -= flat.data_ptr()
        if start + num_bytes > flat.numel():
            return None
        return flat[start : start + num_bytes]

    def _check(self, batch_idx: int) -> None:
        if batch_idx != 0:
            raise ValueError(f"A one-chunk step has no chunk {batch_idx}")


@dataclass
class _Pending:
    """A chunk whose transfer is queued on its slot stream."""

    step: StepTransfer
    slot: int


class NvmeDmaContext(DMAContext):
    """Slab-backed objects, staged in slots of its own.

    Without a live slab it holds nothing. Otherwise it allocates
    max_batch_size slots, registers each on the cache context's stream, and
    stages every step there, so the cache context's own staging needs no GDS
    registration. With io_concurrency set it also opens that many slot
    streams, registered for aligned I/O, and takes eligible runs whole.
    """

    def __init__(
        self, engine: "NvmeDmaEngine", cache_context: BaseCacheContext
    ) -> None:
        """
        Args:
            engine: Stages the objects in order.
            cache_context: The cache context the steps fill or read.

        Raises:
            Exception: What allocating or registering the slots raised;
                nothing stays registered.
        """
        super().__init__(engine, cache_context)
        self._slots: SlotStaging | None = None
        self._slot_streams: list[Any] = []
        self._aligned_slabs: list[GDSContext] = []
        # Set when a slot stream could not be drained: its DMA may still
        # run, so the slots must not be used or freed again.
        self._abandoned = False
        slabs = live_gds_contexts()
        if not slabs:
            return
        slots = cache_context.allocate_dma_staging(
            cache_context.max_batch_size, STAGING_ALIGNMENT
        )
        self._register_slots(slots, cache_context.max_batch_size)
        self._slots = slots
        self._staging = slots
        concurrency = min(
            max(slab.io_concurrency for slab in slabs), cache_context.max_batch_size
        )
        if concurrency:
            try:
                self._open_slot_streams(
                    concurrency, [slab for slab in slabs if slab.io_concurrency]
                )
            except BaseException:
                self.close()
                raise

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Move a run on the slot streams if every chunk can be aligned I/O.

        Args:
            transfer: A run of slab-backed objects.

        Returns:
            False before any I/O if the run must be staged in order: no slot
            streams, objects of several slabs or not whole aligned pages, or
            on retrieve, missing host block ids or shared destinations.

        Raises:
            ValueError: If a retrieve finds a None object.
            GdsIOError: If a read or write fell short.
            UnconfirmedDMAError: If a slot stream could not be drained: its
                DMA may still run, and the slots are not used again.
        """
        if self._slots is None or not self._slot_streams or self._abandoned:
            return False
        steps: list[StepTransfer] = []
        run_staged_loop(
            self._cache_context,
            transfer.block_ids_gpu,
            transfer.memory_objs,
            transfer.object_group_id,
            1,
            transfer.skip_first_n_tokens,
            transfer.direction,
            run_step=steps.append,
            chunk_range=transfer.chunk_range,
        )
        slab = self._slab_for(transfer, steps, self._slots)
        if slab is None:
            return False
        self._run_overlapped(slab, steps, transfer.direction, self._slots)
        return True

    def run_step(self, step: StepTransfer) -> None:
        """Run one step in order, in the context's slots.

        Args:
            step: A step of slab-backed objects.

        Raises:
            RuntimeError: If the slots were abandoned after a failure.
        """
        if self._abandoned:
            raise RuntimeError(
                "The NVMe staging slots may still be in use by a failed DMA"
            )
        super().run_step(step)

    def close(self) -> None:
        """Drain and release the slot streams, then the slots.

        Slots a DMA may still use are neither deregistered nor freed.
        """
        slots, self._slots = self._slots, None
        if slots is None:
            return
        if self._abandoned:
            _abandoned_slots.append(slots)
            logger.error("NVMe staging slots kept: a slot DMA was not confirmed")
            return
        device = self._cache_context.device
        drained = True
        for slab in self._aligned_slabs:
            for stream in self._slot_streams:
                try:
                    slab.deregister_aligned_stream(device, stream)
                except Exception:
                    logger.exception("Could not drain an NVMe slot stream")
                    drained = False
        self._aligned_slabs = []
        self._slot_streams = []
        if not drained:
            _abandoned_slots.append(slots)
            return
        self._deregister_slots(slots, self._cache_context.max_batch_size)

    def _register_slots(self, slots: SlotStaging, count: int) -> None:
        """Register each slot as a buffer of its own; all or none.

        No registered region then spans two slots, so two slot streams never
        transfer into one region.
        """
        done = 0
        try:
            with torch_dev.stream(self._cache_context.stream):
                for slot in range(count):
                    register_gds_gpu_buffer(slots.slot_buffer(slot))
                    done += 1
        except BaseException:
            self._deregister_slots(slots, done)
            raise

    def _deregister_slots(self, slots: SlotStaging, count: int) -> None:
        """Deregister the first count slots."""
        with torch_dev.stream(self._cache_context.stream):
            for slot in range(count):
                deregister_gds_gpu_buffer(slots.slot_buffer(slot))

    def _open_slot_streams(self, count: int, slabs: list[GDSContext]) -> None:
        """Create count slot streams and register them with each slab.

        A stream that cannot be aligned (it is an ordinary one, or another
        owner's) turns overlap off instead of failing. Any failure leaves no
        stream registered.
        """
        device = self._cache_context.device
        streams = [self._cache_context.create_dma_stream() for _ in range(count)]
        registered: list[tuple[GDSContext, Any]] = []
        try:
            for slab in slabs:
                for stream in streams:
                    slab.register_aligned_stream(device, stream)
                    registered.append((slab, stream))
        except BaseException as error:
            for slab, stream in reversed(registered):
                try:
                    slab.deregister_aligned_stream(device, stream)
                except Exception:
                    logger.exception("Could not release an NVMe slot stream")
            if not isinstance(error, ValueError):
                raise
            logger.warning("NVMe transfers stay in order: %s", error)
            return
        self._aligned_slabs = list(slabs)
        self._slot_streams = streams

    def _slab_for(
        self,
        transfer: BulkyTransfer,
        steps: Sequence[StepTransfer],
        slots: SlotStaging,
    ) -> GDSContext | None:
        """Return the slab every step's object is in if the run can overlap,
        else None."""
        if not steps:
            return None
        slab: GDSContext | None = None
        owner: int | None = None
        view = _OneSlot(slots, 0)
        for step in steps:
            if len(step.memory_objs) != 1:
                return None
            obj = step.memory_objs[0]
            if not isinstance(obj, GDSMemoryObject):
                return None
            if slab is None:
                owner = obj.get_l1_manager()
                slab = get_l1_gds_context(owner)
                if not any(slab is aligned for aligned in self._aligned_slabs):
                    return None
            elif obj.get_l1_manager() != owner:
                return None
            (region,) = step.staging_regions(view)
            if obj.get_size() != region.numel() or not slab.supports_aligned_transfer(
                obj
            ):
                return None
        if transfer.direction == lmcache_native.TransferDirection.H2D:
            end = transfer.chunk_range[1]
            if not _destinations_are_distinct(
                self._cache_context,
                transfer.block_ids_host,
                transfer.object_group_id,
                end - len(steps),
                end,
            ):
                return None
        return slab

    def _run_overlapped(
        self,
        slab: GDSContext,
        steps: Sequence[StepTransfer],
        direction: "lmcache_native.TransferDirection",
        slots: SlotStaging,
    ) -> None:
        """Queue each step on slot stream i % n, retiring the oldest first.

        A retired read is checked, scattered on its slot stream and
        waited for; a retired write is checked. Nothing is in flight on
        return, so what the handler queues next needs no wait.
        """
        cache_stream = self._cache_context.stream
        streams = self._slot_streams
        is_h2d = direction == lmcache_native.TransferDirection.H2D
        slab_direction = SlabDirection.READ if is_h2d else SlabDirection.WRITE
        pending: deque[_Pending] = deque()
        for stream in streams[: len(steps)]:
            stream.wait_stream(cache_stream)
        try:
            for index, step in enumerate(steps):
                if len(pending) == len(streams):
                    self._retire(slab, pending[0], is_h2d, slots)
                    pending.popleft()
                slot = index % len(streams)
                pending.append(_Pending(step, slot))
                view = _OneSlot(slots, slot)
                (region,) = step.staging_regions(view)
                padded = _padded(slots.buffer, region)
                with torch_dev.stream(streams[slot]):
                    if not is_h2d:
                        step.launch_kernels(view, step.block_ids)
                    slab.transfer_aligned_async(
                        cast(GDSMemoryObject, step.memory_objs[0]),
                        padded,
                        slab_direction,
                    )
            while pending:
                self._retire(slab, pending[0], is_h2d, slots)
                pending.popleft()
        except BaseException as error:
            if self._drain(slab, pending):
                raise
            self._abandoned = True
            raise UnconfirmedDMAError(
                "An NVMe slot stream could not be drained; its slots are abandoned"
            ) from error

    def _retire(
        self, slab: GDSContext, item: _Pending, is_h2d: bool, slots: SlotStaging
    ) -> None:
        """Drain the chunk's slot stream and check its I/O; scatter a read
        and wait for it, so the slot is free and the blocks are written."""
        device = self._cache_context.device
        stream = self._slot_streams[item.slot]
        slab.synchronize_and_check(device, stream)
        if is_h2d:
            with torch_dev.stream(stream):
                item.step.launch_kernels(
                    _OneSlot(slots, item.slot), item.step.block_ids
                )
            platform_stream.synchronize_stream(device, stream)

    def _drain(self, slab: GDSContext, pending: deque[_Pending]) -> bool:
        """Drain what is still queued after a failure; errors are logged.

        Returns:
            False if a slot stream could not be drained.
        """
        drained = True
        for item in pending:
            try:
                slab.synchronize_and_check(
                    self._cache_context.device, self._slot_streams[item.slot]
                )
            except GdsIOError:
                logger.exception("NVMe slot %d fell short", item.slot)
            except Exception:
                logger.exception("NVMe slot %d did not drain", item.slot)
                drained = False
        return drained


def _padded(buffer: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """The region rounded up to a page, inside buffer."""
    start = region.data_ptr() - buffer.data_ptr()
    size = -(-region.numel() // _PAGE) * _PAGE
    return buffer[start : start + size]


def _destinations_are_distinct(
    cache_context: BaseCacheContext,
    block_ids_host: Sequence[Sequence[int]],
    object_group_id: int,
    first: int,
    end: int,
) -> bool:
    """Whether chunks first to end write disjoint blocks, so their scatters
    may run in any order.

    Args:
        cache_context: The transfer's cache context.
        block_ids_host: Downsampled host block ids per kernel group; empty
            means unknown.
        object_group_id: The object group.
        first: First chunk scattered.
        end: One past the last.

    Returns:
        False if a block repeats or the ids are unknown.
    """
    if not block_ids_host:
        return False
    chunk_size = cache_context.lmcache_tokens_per_chunk
    manager = cache_context.kv_layer_groups_manager
    for group in manager.object_groups[object_group_id].kernel_group_indices:
        window = min(chunk_size, manager.get_subchunk_sw_size_tokens(group))
        blocks = cache_context.calculate_num_blocks(window, group)
        destinations = block_ids_host[group][first * blocks : end * blocks]
        if len(destinations) != len(set(destinations)):
            return False
    return True
