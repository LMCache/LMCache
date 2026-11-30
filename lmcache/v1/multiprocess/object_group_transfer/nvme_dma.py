# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab."""

# Standard
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import cast

# Third Party
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.gpu_connector.gds_context import (
    GDSContext,
    SlabDirection,
    get_l1_gds_context,
)
from lmcache.v1.memory_management import GDSMemoryObject, MemoryObj
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.slot_streams import SlotStreamContext
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)


@dataclass
class _SlotGroup:
    slab: GDSContext
    slots: SlotStreamContext
    device: torch.device
    streams: list[object]
    launch: Callable[[int, int, int], None]
    read: bool
    pending: deque[tuple[int, int, int]] = field(default_factory=deque)

    def finish_oldest(self) -> int:
        """Check the I/O before scatter; keep the slot until GPU placement finishes."""
        slot, index, skip = self.pending[0]
        stream = self.streams[slot]
        self.slab.synchronize_and_check(self.device, stream)
        if self.read:
            with self.slots.use_slot_stream(stream):
                self.launch(index, skip, slot)
            platform_stream.synchronize_stream(self.device, stream)
        self.pending.popleft()
        return slot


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
            memory_objs: Slab-backed objects (``GDSMemoryObject``).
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

    def stage_overlapped(
        self,
        cache_context: BaseCacheContext,
        memory_objs: Sequence[MemoryObj | None],
        object_group_id: int,
        chunk_range: tuple[int, int],
        skip_first_n_tokens: int,
        direction: "lmcache_native.TransferDirection",
        *,
        launch_kernels: Callable[[int, int, int], None],
        scatter_is_order_free: Callable[[], bool],
    ) -> bool:
        """Transfer an eligible full-chunk run using leased slots in FIFO order.

        The range and callback indices are absolute. The caller maps each index
        and skip count to its block IDs. Only retrieves need the scatter check.
        Return False before submitting anything when ordered staging is needed.
        A missing object on retrieve raises ValueError. A failed I/O raises
        RuntimeError after cleanup of the accepted slots.
        """
        if (
            not isinstance(cache_context, SlotStreamContext)
            or not cache_context.slot_streams_enabled
        ):
            return False
        chunk_size = cache_context.lmcache_tokens_per_chunk
        start, end = chunk_range
        start = max(start, skip_first_n_tokens // chunk_size)
        slab = None
        owner = None
        for index in range(start, end):
            obj = memory_objs[index]
            if obj is None:
                continue
            if not isinstance(obj, GDSMemoryObject):
                return False
            obj_owner = obj.get_l1_manager()
            if slab is None:
                owner = obj_owner
                slab = get_l1_gds_context(owner)
                if not slab.io_concurrency:
                    return False
            elif obj_owner != owner:
                return False
        read = direction == lmcache_native.TransferDirection.H2D
        if slab is None or (read and not scatter_is_order_free()):
            return False
        with cache_context.slot_transfer_scope(), slab.io_scope():
            if not slab.has_aligned_slot(
                cache_context.get_temp_object_group_buffer(0, object_group_id)
            ):
                return False
            count = min(cache_context.max_batch_size, slab.io_concurrency)
            streams = [cache_context.get_slot_stream(slot) for slot in range(count)]
            for stream in streams:
                slab.register_stream(cache_context.device, stream)
            ready = cache_context.record_slot_inputs_ready()
            group = _SlotGroup(
                slab, cache_context, cache_context.device, streams, launch_kernels, read
            )
            try:
                for index in range(start, end):
                    obj = memory_objs[index]
                    if obj is None:
                        if read:
                            raise ValueError("Missing GDS object during retrieve")
                        continue
                    skip = max(0, skip_first_n_tokens - index * chunk_size)
                    slot = (
                        group.finish_oldest()
                        if len(group.pending) == count
                        else len(group.pending)
                    )
                    # A gather or segmented I/O can fail after partial submission.
                    group.pending.append((slot, index, skip))
                    with cache_context.use_slot_stream(streams[slot], ready):
                        if not read:
                            launch_kernels(index, skip, slot)
                        slab.transfer_async(
                            cast(GDSMemoryObject, obj),
                            cache_context.get_temp_object_group_buffer(
                                slot, object_group_id
                            ),
                            SlabDirection.READ if read else SlabDirection.WRITE,
                        )
                while group.pending:
                    group.finish_oldest()
            finally:
                for slot, _, _ in group.pending:
                    try:
                        slab.synchronize_and_check(cache_context.device, streams[slot])
                    except RuntimeError:
                        logger.exception("Failed to drain NVMe staging slot %d", slot)
        return True
