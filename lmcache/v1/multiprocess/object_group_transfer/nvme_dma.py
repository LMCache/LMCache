# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab.

With the slab's io_concurrency set, the context overlaps the chunks of a
run, each on its own slot stream in whole aligned pages. The overlap design
is Dongjoo Seo's (DongDongJu), from LMCache PR #5701.

The staging area decides the route. For GDS L1s it is GPU memory; for others
it is pinned host memory, which objects read themselves into and the kernels
read directly.
"""

# Standard
from collections import deque
from collections.abc import Sequence
from typing import Any, Callable, Protocol, cast
import time

# Third Party
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemorySegment, MemoryTags
from lmcache.v1.gpu_connector.gds_context import (
    GDSContext,
    GdsIOError,
    SlabDirection,
    deregister_gds_gpu_buffer,
    get_l1_gds_context,
    live_gds_contexts,
    register_gds_gpu_buffer,
)
from lmcache.v1.memory_management import (
    GDSMemoryObject,
    MemoryObj,
    PendingRead,
)
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StagingBuffer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.base_dma import DMAEngine
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    UnconfirmedDMAError,
)
from lmcache.v1.multiprocess.object_group_transfer.staged_copy import run_staged_loop
from lmcache.v1.platform import get_device_spec
from lmcache.v1.platform import stream as platform_stream
from lmcache.v1.platform import torch_dev
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import SlotStaging
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)

# Aligned GDS I/O needs 4 KiB; #5701 measured with 64 KiB.
STAGING_ALIGNMENT = 64 * 1024

# Slots a DMA may still use: kept, never freed.
_abandoned_slots: list[SlotStaging] = []

# Reads into host staging, and the kernels after them, must finish within this.
READ_TIMEOUT_S = 60.0


def _wait(uses: Sequence[Callable[[], bool]]) -> None:
    """Poll until every use of some host slots is over; RuntimeError after
    READ_TIMEOUT_S."""
    deadline = time.monotonic() + READ_TIMEOUT_S
    pause = 20e-6
    while not all(over() for over in uses):
        if time.monotonic() > deadline:
            raise RuntimeError("NVMe host staging is still in use")
        time.sleep(pause)
        pause = min(2 * pause, 500e-6)


class _HostReadable(Protocol):
    """An object that can read itself into host memory."""

    def get_size(self) -> int: ...

    def read_many(
        self, region_id: int, targets: Sequence[tuple[Any, int]]
    ) -> PendingRead: ...


class NvmeDmaEngine(DMAEngine):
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


class _OneSlot(StagingBuffer):
    """One slot of a SlotStaging, as the staging of a one-chunk step."""

    def __init__(self, staging: SlotStaging, slot: int) -> None:
        self._staging = staging
        self._slot = slot

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        """Flat region of one object group of the slot."""
        return self._staging.get_temp_object_group_buffer(self._slot, object_group_idx)

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        """One kernel group of the slot, shaped for the kernel."""
        return self._staging.get_temp_kernel_group_buffer(self._slot, kernel_group_idx)

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        """None: a full chunk stages in its object group."""
        return None


class NvmeDmaContext(DMAContext):
    """Slab-backed objects, staged in registered slots of its own.

    Without a live slab it holds nothing. With io_concurrency set it also
    opens slot streams and overlaps eligible runs on them.
    """

    def __init__(
        self, engine: "NvmeDmaEngine", cache_context: BaseCacheContext
    ) -> None:
        """
        Args:
            engine: Stages the objects in order.
            cache_context: The cache context the steps fill or read.
        """
        super().__init__(engine, cache_context)
        self._stage_in_host = False
        # Two sets of host slots, used in turn so a step's reads
        # overlap the last step's kernels. Each comes with a check per read
        # or kernel that may still use it: True once that is over.
        self._host_halves: list[tuple[SlotStaging, list[Callable[[], bool]]]] = []
        self._slots: SlotStaging | None = None
        self._slot_streams: list[Any] = []
        self._aligned_slabs: list[GDSContext] = []
        # A slot stream could not be drained: its DMA may still use the slots.
        self._abandoned = False
        slabs = live_gds_contexts()
        if not slabs:
            return
        count = cache_context.max_batch_size
        slots = cache_context.allocate_dma_staging(count, STAGING_ALIGNMENT)
        self._register_slots(slots, count)
        self._slots = self._staging = slots
        aligned = [slab for slab in slabs if slab.io_concurrency]
        if aligned:
            try:
                self._open_slot_streams(
                    min(count, max(slab.io_concurrency for slab in aligned)), aligned
                )
            except BaseException:
                self.close()
                raise

    def serve_l1s(self, tags: set[MemoryTags]) -> None:
        """Pick the staging area: GPU memory for GDS L1s, else host memory."""
        areas = {tag.segment is not MemorySegment.GDS for tag in tags}
        if len(areas) > 1:
            raise ValueError("NVMe L1s of one server must share a staging area")
        self._stage_in_host = True in areas
        device = self._cache_context.device
        spec = get_device_spec(device.type)
        if self._stage_in_host and not (spec and spec.has_unified_memory(device)):
            raise ValueError(
                "NVMe L1s without GDS stage in host memory, which needs unified "
                f"memory; {device} has none. Use a DRAM or GDS L1"
            )

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Overlap a run on the slot streams if every chunk can be aligned I/O.

        Args:
            transfer: A run of slab-backed objects.

        Returns:
            False, before any I/O, if the run must be staged in order.

        Raises:
            GdsIOError: If a read or write fell short.
            UnconfirmedDMAError: If a slot stream could not be drained.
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

        Raises:
            RuntimeError: If a DMA may still use the slots, or a read
                failed or timed out.
        """
        if self._stage_in_host:
            self._run_host_step(step)
            return
        if self._abandoned:
            raise RuntimeError("The NVMe staging slots may still be in use")
        super().run_step(step)

    def close(self) -> None:
        """Release the slot streams, then the slots, unless a DMA may still
        use them."""
        for host_slots, uses in self._host_halves:
            try:
                _wait(uses)
            except RuntimeError:
                _abandoned_slots.append(host_slots)
                logger.exception("Host staging slots kept")
        self._host_halves = []
        slots, self._slots = self._slots, None
        if slots is None:
            return
        drained = not self._abandoned
        device = self._cache_context.device
        for slab in self._aligned_slabs if drained else ():
            for stream in self._slot_streams:
                try:
                    slab.deregister_aligned_stream(device, stream)
                except Exception:
                    logger.exception("Could not drain an NVMe slot stream")
                    drained = False
        self._aligned_slabs = []
        self._slot_streams = []
        if drained:
            self._deregister_slots(slots, self._cache_context.max_batch_size)
        else:
            _abandoned_slots.append(slots)
            logger.error("NVMe staging slots kept: a DMA may still use them")

    def _run_host_step(self, step: StepTransfer) -> None:
        """Read the objects into free host slots, then queue the kernels.

        Args:
            step: A retrieve step.

        Raises:
            ValueError: If an object and its region differ in size.
            RuntimeError: If a read failed, or the slots stayed in use.
        """
        context = self._cache_context
        while len(self._host_halves) < 2:
            slots = context.allocate_dma_staging(
                context.max_batch_size, STAGING_ALIGNMENT, torch.device("cpu")
            )
            self._host_halves.append((slots, []))
        self._host_halves.reverse()
        slots, uses = self._host_halves[0]
        _wait(uses)
        uses.clear()
        reads = []
        objs = cast(Sequence[_HostReadable], step.memory_objs)
        for obj, region in zip(objs, step.staging_regions(slots), strict=True):
            if obj.get_size() != region.numel():
                raise ValueError("An object and its region differ in size")
            reads.append(obj.read_many(region.data_ptr(), [(obj, 0)]))
            uses.append(reads[-1].is_finished)
        _wait(uses)
        if not all(read.succeeded() for read in reads):
            raise RuntimeError("An NVMe read into host staging failed")
        step.launch_kernels(slots, step.block_ids)
        done = platform_stream.record_completion_event(
            context.device, platform_stream.current_stream(context.device)
        )
        uses.append(done.is_complete)

    def _register_slots(self, slots: SlotStaging, count: int) -> None:
        """Register each slot as its own buffer, so no registered region
        spans two slots; all or none."""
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
        with torch_dev.stream(self._cache_context.stream):
            for slot in range(count):
                deregister_gds_gpu_buffer(slots.slot_buffer(slot))

    def _open_slot_streams(self, count: int, slabs: list[GDSContext]) -> None:
        """Create count slot streams and register them with each slab.

        A stream a slab refuses (ValueError) turns overlap off. Any failure
        leaves no stream registered.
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
        self._aligned_slabs = slabs
        self._slot_streams = streams

    def _slab_for(
        self,
        transfer: BulkyTransfer,
        steps: Sequence[StepTransfer],
        slots: SlotStaging,
    ) -> GDSContext | None:
        """Return the one slab of the steps' objects if the run can overlap."""
        objs = [obj for step in steps for obj in step.memory_objs]
        if len(objs) != len(steps) or not steps:
            return None
        if not all(isinstance(obj, GDSMemoryObject) for obj in objs):
            return None
        owners = {obj.get_l1_manager() for obj in objs}
        slab = get_l1_gds_context(owners.pop())
        if owners or slab not in self._aligned_slabs:
            return None
        view = _OneSlot(slots, 0)
        for step, obj in zip(steps, objs, strict=True):
            (region,) = step.staging_regions(view)
            if obj.get_size() != region.numel() or not slab.supports_aligned_transfer(
                cast(GDSMemoryObject, obj)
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
        """Queue step i on slot stream i % n, retiring the oldest first.

        Nothing is in flight on return.
        """
        streams = self._slot_streams
        is_h2d = direction == lmcache_native.TransferDirection.H2D
        slab_direction = SlabDirection.READ if is_h2d else SlabDirection.WRITE
        pending: deque[tuple[StepTransfer, int]] = deque()
        for stream in streams[: len(steps)]:
            stream.wait_stream(self._cache_context.stream)
        try:
            for index, step in enumerate(steps):
                if len(pending) == len(streams):
                    self._retire(slab, pending[0], is_h2d, slots)
                    pending.popleft()
                slot = index % len(streams)
                pending.append((step, slot))
                view = _OneSlot(slots, slot)
                (region,) = step.staging_regions(view)
                with torch_dev.stream(streams[slot]):
                    if not is_h2d:
                        step.launch_kernels(view, step.block_ids)
                    slab.transfer_aligned_async(
                        cast(GDSMemoryObject, step.memory_objs[0]),
                        _padded(slots.buffer, region),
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
                "An NVMe slot stream could not be drained"
            ) from error

    def _retire(
        self,
        slab: GDSContext,
        item: tuple[StepTransfer, int],
        is_h2d: bool,
        slots: SlotStaging,
    ) -> None:
        """Check the chunk's I/O; scatter a read and wait for it."""
        step, slot = item
        device = self._cache_context.device
        stream = self._slot_streams[slot]
        slab.synchronize_and_check(device, stream)
        if is_h2d:
            with torch_dev.stream(stream):
                step.launch_kernels(_OneSlot(slots, slot), step.block_ids)
            platform_stream.synchronize_stream(device, stream)

    def _drain(
        self, slab: GDSContext, pending: deque[tuple[StepTransfer, int]]
    ) -> bool:
        """Drain the pending slot streams after a failure.

        Returns:
            False if one could not be drained.
        """
        drained = True
        for _, slot in pending:
            try:
                slab.synchronize_and_check(
                    self._cache_context.device, self._slot_streams[slot]
                )
            except GdsIOError:
                logger.exception("NVMe slot %d fell short", slot)
            except Exception:
                logger.exception("NVMe slot %d did not drain", slot)
                drained = False
        return drained


def _padded(buffer: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """The region rounded up to a page, inside buffer."""
    start = region.data_ptr() - buffer.data_ptr()
    return buffer[start : start - (-region.numel() // 4096) * 4096]


def _destinations_are_distinct(
    cache_context: BaseCacheContext,
    block_ids_host: Sequence[Sequence[int]],
    object_group_id: int,
    first: int,
    end: int,
) -> bool:
    """Whether chunks first to end write disjoint blocks, so their scatters
    may run in any order. False if the host block ids are unknown."""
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
