# SPDX-License-Identifier: Apache-2.0
"""NVMe DMA engine: objects held in a GDS slab.

With the slab's io_concurrency set, the context overlaps the chunks of a
run, each on its own slot stream in whole aligned pages. The overlap design
is Dongjoo Seo's (DongDongJu), from LMCache PR #5701.

The overlap runs on the context's pipeline thread, so a request handler
only queues its runs; the request's flush reports how they ended. The host
checks each read and write; a read's scatter is ordered by stream events.

The staging area decides the route. For GDS L1s it is GPU memory; for others
it is pinned host memory, which objects read themselves into and the kernels
read directly.
"""

# Standard
from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, replace
from typing import Any, Callable, Protocol, cast
import queue
import threading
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
    DMAFlushResult,
    UnconfirmedDMAError,
    current_dma_contexts,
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

# Slots a DMA may still use, and the steps whose kernels may still read
# their block ids: kept, never freed.
_abandoned_slots: list[SlotStaging] = []
_abandoned_steps: list[StepTransfer] = []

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


@dataclass
class _Job:
    """Steps for the pipeline: the chunks of one run, or one ordered step.

    Attributes:
        steps: One chunk per step for a run; else the one ordered step, or
            none to only settle.
        slab: The run's slab; None otherwise.
        ready: Recorded on the cache context's stream when the job was
            queued: its block ids and the engine's blocks are ready then.
        flushed: Whether a flush ends the job's request; else the job is a
            request of its own.
        result: For a caller that waits: done, or failed, once nothing of
            the job is in flight.
    """

    steps: Sequence[StepTransfer]
    slab: GDSContext | None
    ready: Any
    flushed: bool
    result: "Future[None] | None" = None


@dataclass
class _Flush:
    """Ends a request: on_done gets how its jobs ended."""

    on_done: Callable[[DMAFlushResult], None]


@dataclass
class _Chunk:
    """A chunk whose DMA is queued on its slot stream."""

    step: StepTransfer
    slot: int
    slab: GDSContext
    request: int


_STOP = object()


class _SlotPipeline:
    """The one thread that queues on a context's slot streams and drains
    them.

    Chunks take the slots round robin. A read is checked, then scattered
    before its slot is reused; a write is checked. A request ends when its
    own chunks left the slots; the next one's may be in them.

    The host does not wait for a scatter. The cache context's stream waits
    for a request's scatters when the request ends, so what its caller
    queues there next, such as a completion event, comes after them.
    """

    def __init__(
        self,
        cache_context: BaseCacheContext,
        slots: SlotStaging,
        streams: list[Any],
        run_in_order: Callable[[StepTransfer], None],
        abandoned: threading.Event,
    ) -> None:
        """
        Args:
            cache_context: The cache context of the slots.
            slots: The registered slots.
            streams: The slot streams, one per overlapped chunk.
            run_in_order: Runs an ordered step on the current stream.
            abandoned: Set when a slot stream could not be drained.
        """
        self._cache_context = cache_context
        self._slots = slots
        self._streams = streams
        self._run_in_order = run_in_order
        self._abandoned = abandoned
        self._queue: "queue.Queue[object]" = queue.Queue()
        # Nothing is queued behind the stop marker.
        self._stop_lock = threading.Lock()
        self._stopped = False
        # Pipeline thread only, from here on.
        self._pending: deque[_Chunk] = deque()
        self._next_slot = 0
        # Requests are numbered in flush order; _request is the one whose
        # jobs are arriving.
        self._request = 0
        self._not_ok: dict[int, DMAFlushResult] = {}
        self._flushes: deque[tuple[int, Callable[[DMAFlushResult], None]]] = deque()
        # Per request, the last event of each slot stream it must wait for.
        self._joins: dict[int, dict[int, Any]] = {}
        # Scatters that may not have run yet: their steps own what the
        # kernels read.
        self._scatters: deque[tuple[Any, StepTransfer]] = deque()
        # Requests that wait by event for a slot stream that did not drain.
        self._fenced: set[int] = set()
        # Started with the first item: an unused context holds no thread.
        self._thread = threading.Thread(
            target=self._run, name="nvme-dma-pipeline", daemon=True
        )
        self._started = False

    def submit(self, job: _Job) -> None:
        """Queue a job behind the earlier ones; any thread.

        Raises:
            RuntimeError: If the pipeline was stopped.
        """
        self._put(job)

    def flush(self, on_done: Callable[[DMAFlushResult], None]) -> None:
        """End the request.

        Args:
            on_done: Called on the pipeline thread with the request's
                worst result, once its reads and writes are checked and
                the cache context's stream waits for its scatters.

        Raises:
            RuntimeError: If the pipeline was stopped.
        """
        self._put(_Flush(on_done))

    def stop(self) -> None:
        """Finish what is queued, then end the thread; waits for it."""
        with self._stop_lock:
            if not self._stopped:
                self._stopped = True
                self._queue.put(_STOP)
            started = self._started
        if started:
            self._thread.join()

    def _put(self, item: object) -> None:
        with self._stop_lock:
            if self._stopped:
                raise RuntimeError("The NVMe DMA context is closed")
            self._queue.put(item)
            if not self._started:
                self._started = True
                self._thread.start()

    def _run(self) -> None:
        with torch_dev.device(self._cache_context.device):
            while True:
                item = self._next_item()
                if item is _STOP:
                    self._attempt(self._settle)
                    self._answer_flushed()
                    return
                if isinstance(item, _Flush):
                    self._flushes.append((self._request, item.on_done))
                    self._request += 1
                else:
                    job = cast(_Job, item)
                    try:
                        self._run_job(job)
                    except BaseException as error:
                        # Keep the thread: later requests still need it.
                        logger.exception("The NVMe pipeline failed on a job")
                        self._fail(self._request, DMAFlushResult.FAILED)
                        self._report(job, error)
                self._answer_flushed()

    def _next_item(self) -> object:
        """The next queued item; retires chunks while the queue is empty."""
        while True:
            try:
                return self._queue.get(block=not self._pending)
            except queue.Empty:
                self._attempt(self._retire_oldest)
                self._answer_flushed()

    def _run_job(self, job: _Job) -> None:
        if self._abandoned.is_set():
            # Queued before a slot stream was lost: it must not run.
            self._fail(self._request, DMAFlushResult.FAILED)
        if self._request in self._not_ok:
            # The request already failed: its later jobs are dropped.
            self._report(job, RuntimeError("An earlier NVMe transfer failed"))
            return
        if not job.steps:
            error = self._attempt(self._settle_for_request)
        elif job.slab is None:
            error = self._attempt(lambda: self._run_ordered(job.steps[0]))
        else:
            slab = job.slab
            error = self._attempt(lambda: self._queue_chunks(job, slab))
        if error is None and job.result is not None:
            error = self._attempt(self._settle)
        if error is not None:
            self._fail(self._request, DMAFlushResult.FAILED)
            self._report(job, error)
        elif job.result is not None:
            job.result.set_result(None)

    def _report(self, job: _Job, error: BaseException) -> None:
        """Raise a failed job's error in the caller that waits for it."""
        result = self._not_ok[self._request]
        if not job.flushed:
            # No flush ends it: the next request takes its number.
            del self._not_ok[self._request]
            self._joins.pop(self._request, None)
            self._fenced.discard(self._request)
        if job.result is None or job.result.done():
            return
        # A flushed request that waits by event completes behind the DMA.
        waits_by_event = job.flushed and self._request in self._fenced
        if result is DMAFlushResult.UNCONFIRMED and not waits_by_event:
            unconfirmed = UnconfirmedDMAError(
                "An NVMe slot stream could not be drained"
            )
            unconfirmed.__cause__ = error
            error = unconfirmed
        job.result.set_exception(error)

    def _fail(self, request: int, result: DMAFlushResult) -> None:
        self._not_ok[request] = max(self._not_ok.get(request, result), result)

    def _answer_flushed(self) -> None:
        """Answer each flushed request that has no chunk in the slots."""
        while self._flushes and not (
            self._pending and self._pending[0].request <= self._flushes[0][0]
        ):
            request, on_done = self._flushes.popleft()
            outcome = self._not_ok.pop(request, DMAFlushResult.OK)
            fenced = request in self._fenced
            self._fenced.discard(request)
            try:
                for event in self._joins.pop(request, {}).values():
                    self._cache_context.stream.wait_event(event)
            except Exception:
                logger.exception("Cannot wait for an NVMe slot stream")
                outcome = (
                    DMAFlushResult.FAILED
                    if self._device_is_idle()
                    else DMAFlushResult.UNCONFIRMED
                )
            else:
                if outcome is DMAFlushResult.UNCONFIRMED and fenced:
                    # Its completion comes after the DMA that may still run.
                    outcome = DMAFlushResult.FAILED
            try:
                on_done(outcome)
            except Exception:
                logger.exception("An NVMe flush callback failed")

    def _attempt(self, action: Callable[[], None]) -> BaseException | None:
        """Run action; on an error drain the window and fail every request
        with a chunk in it: their reads are lost with the drain.

        If a slot stream does not drain, the slots are not used again.
        Unless the whole device then synchronizes, those requests wait for
        the stream by event; one that cannot is UNCONFIRMED.

        Returns:
            The error, or None.
        """
        try:
            action()
        except BaseException as error:
            logger.exception("An NVMe transfer failed")
            lost = DMAFlushResult.FAILED
            requests = {chunk.request for chunk in self._pending}
            if not self._drain():
                self._abandoned.set()
                logger.error("An NVMe slot stream could not be drained")
                _abandoned_steps.extend(chunk.step for chunk in self._pending)
                _abandoned_steps.extend(step for _, step in self._scatters)
                if not self._device_is_idle():
                    lost = DMAFlushResult.UNCONFIRMED
                    if self._wait_for_pending_by_event():
                        self._fenced |= requests
            for request in requests:
                self._fail(request, lost)
            self._pending.clear()
            return error
        return None

    def _device_is_idle(self) -> bool:
        """Wait for everything queued on the device, after a stream call
        failed.

        Returns:
            False if the device cannot be synchronized either: a DMA may
            still run.
        """
        try:
            platform_stream.synchronize_device(self._cache_context.device)
        except Exception:
            logger.exception("The device could not be synchronized")
            return False
        return True

    def _wait_for_pending_by_event(self) -> bool:
        """Make each request with a chunk in the slots wait for that
        chunk's slot stream.

        Returns:
            False if a slot stream could not record the event.
        """
        events: dict[int, Any] = {}
        try:
            for chunk in self._pending:
                if chunk.slot not in events:
                    events[chunk.slot] = self._streams[chunk.slot].record_event()
        except Exception:
            logger.exception("Cannot record an event on an NVMe slot stream")
            return False
        for chunk in self._pending:
            self._joins.setdefault(chunk.request, {})[chunk.slot] = events[chunk.slot]
        return True

    def _queue_chunks(self, job: _Job, slab: GDSContext) -> None:
        """Queue each chunk on the next slot stream, retiring the oldest
        chunk first when every slot is taken."""
        waited: set[int] = set()
        for step in job.steps:
            if len(self._pending) == len(self._streams):
                self._for_request(self._retire_oldest)
                self._answer_flushed()
            slot = self._next_slot
            self._next_slot = (slot + 1) % len(self._streams)
            stream = self._streams[slot]
            if slot not in waited:
                # Not the whole cache context's stream: the next request
                # may have queued on it since.
                stream.wait_event(job.ready)
                waited.add(slot)
            is_h2d = step.direction == lmcache_native.TransferDirection.H2D
            self._pending.append(_Chunk(step, slot, slab, self._request))
            view = _OneSlot(self._slots, slot)
            (region,) = step.staging_regions(view)
            with torch_dev.stream(stream):
                if not is_h2d:
                    step.launch_kernels(view, step.block_ids)
                slab.transfer_aligned_async(
                    cast(GDSMemoryObject, step.memory_objs[0]),
                    _padded(self._slots.buffer, region),
                    SlabDirection.READ if is_h2d else SlabDirection.WRITE,
                )

    def _retire_oldest(self) -> None:
        """Check the oldest chunk's I/O and queue a read's scatter.

        The slot's next read is queued behind the scatter on its stream.
        """
        chunk = self._pending[0]
        stream = self._streams[chunk.slot]
        chunk.slab.synchronize_and_check(self._cache_context.device, stream)
        if chunk.step.direction == lmcache_native.TransferDirection.H2D:
            with torch_dev.stream(stream):
                chunk.step.launch_kernels(
                    _OneSlot(self._slots, chunk.slot), chunk.step.block_ids
                )
            scattered = stream.record_event()
            self._joins.setdefault(chunk.request, {})[chunk.slot] = scattered
            while self._scatters and self._scatters[0][0].query():
                self._scatters.popleft()
            self._scatters.append((scattered, chunk.step))
        self._pending.popleft()

    def _for_request(self, action: Callable[[], None]) -> None:
        """Run action on the slots for the arriving request.

        Another request's chunk may fail in it. That drains the slots,
        which is all this request needs unless it had a chunk in them.

        Raises:
            BaseException: The error, if this request lost work to it.
        """
        error = self._attempt(action)
        if error is not None and (
            self._request in self._not_ok or self._abandoned.is_set()
        ):
            raise error

    def _settle_for_request(self) -> None:
        self._for_request(self._settle)

    def _settle(self) -> None:
        """Retire every chunk and wait for the scatters: nothing is in
        flight on return."""
        while self._pending:
            self._retire_oldest()
        self._drain_scatters()

    def _drain_scatters(self) -> None:
        # Every stream: an answered request's scatters may still be queued.
        for stream in self._streams:
            platform_stream.synchronize_stream(self._cache_context.device, stream)
        self._joins.clear()
        self._scatters.clear()

    def _run_ordered(self, step: StepTransfer) -> None:
        """Run a step in order on the cache context's stream, with the
        slots idle."""
        self._settle_for_request()
        with torch_dev.stream(self._cache_context.stream):
            self._run_in_order(step)

    def _drain(self) -> bool:
        """Drain the pending slot streams after a failure.

        Returns:
            False if one could not be drained.
        """
        drained = True
        for chunk in self._pending:
            try:
                chunk.slab.synchronize_and_check(
                    self._cache_context.device, self._streams[chunk.slot]
                )
            except GdsIOError:
                logger.exception("NVMe slot %d fell short", chunk.slot)
            except Exception:
                logger.exception("NVMe slot %d did not drain", chunk.slot)
                drained = False
        if drained:
            try:
                self._drain_scatters()
            except Exception:
                logger.exception("An NVMe scatter did not drain")
                drained = False
        return drained


class NvmeDmaContext(DMAContext):
    """Slab-backed objects, staged in registered slots of its own.

    Without a live slab it holds nothing. With io_concurrency set it also
    opens slot streams and a pipeline thread that overlaps eligible runs on
    them: inside retrieve_dma_contexts a transfer is only queued and flush
    reports how it ended; outside, a transfer waits for the pipeline.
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
        self._pipeline: _SlotPipeline | None = None
        # A slot stream could not be drained: its DMA may still use the slots.
        self._abandoned = threading.Event()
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
        if self._slot_streams:
            self._pipeline = _SlotPipeline(
                cache_context,
                slots,
                self._slot_streams,
                super().run_step,
                self._abandoned,
            )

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

        Inside retrieve_dma_contexts the run is only queued, unless another
        chunk of the group writes one of its blocks.

        Args:
            transfer: A run of slab-backed objects.

        Returns:
            False, before any I/O, if the run must be staged in order.

        Raises:
            GdsIOError: Outside retrieve_dma_contexts, if a read or write
                fell short.
            UnconfirmedDMAError: Outside retrieve_dma_contexts, if a slot
                stream could not be drained.
            RuntimeError: If the context was closed meanwhile.
        """
        # Read once: close clears them on another thread.
        slots, pipeline = self._slots, self._pipeline
        if slots is None or pipeline is None or self._abandoned.is_set():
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
        slab = self._slab_for(transfer, steps, slots)
        if slab is None:
            return False
        is_h2d = transfer.direction == lmcache_native.TransferDirection.H2D
        # A chunk the caller queues next elsewhere may write the same block.
        in_order = is_h2d and not _destinations_are_unshared(
            self._cache_context,
            transfer.block_ids_host,
            transfer.object_group_id,
            transfer.chunk_range[1] - len(steps),
            transfer.chunk_range[1],
        )
        self._submit(pipeline, steps, slab, wait=in_order)
        return True

    def run_step(self, step: StepTransfer) -> None:
        """Run one step in order, in the context's slots.

        With slot streams it runs on the pipeline thread, after the runs
        queued before it, and the call waits for it.

        Raises:
            RuntimeError: If a DMA may still use the slots, the context is
                closed, or a read into host staging failed or timed out.
        """
        if self._stage_in_host:
            self._run_host_step(step)
            return
        if self._abandoned.is_set():
            raise RuntimeError("The NVMe staging slots may still be in use")
        pipeline = self._pipeline
        if pipeline is None:
            super().run_step(step)
        else:
            self._submit(pipeline, [step], None, wait=True)

    def settle(self) -> None:
        """Wait until the runs queued so far left the slots and their
        scatters ran.

        Raises:
            GdsIOError: If a read or write of the request fell short.
            UnconfirmedDMAError: If a slot stream could not be drained.
            RuntimeError: If the context is closed.
        """
        pipeline = self._pipeline
        if pipeline is not None:
            self._submit(pipeline, [], None, wait=True)

    def requests_may_overlap(self) -> bool:
        """True with slot streams: the pipeline keeps the requests' chunks
        apart."""
        return self._pipeline is not None

    def flush(self, on_done: Callable[[DMAFlushResult], None]) -> None:
        """Report how the request's transfers ended.

        Args:
            on_done: Called once: on the pipeline thread when the cache
                context's stream waits for what the request still has in
                flight, or at once with nothing queued.
        """
        pipeline = self._pipeline
        if pipeline is None or current_dma_contexts() is None:
            on_done(DMAFlushResult.OK)
        else:
            pipeline.flush(on_done)

    def close(self) -> None:
        """Finish what is queued, release the slot streams, then the slots,
        unless a DMA may still use them."""
        for host_slots, uses in self._host_halves:
            try:
                _wait(uses)
            except RuntimeError:
                _abandoned_slots.append(host_slots)
                logger.exception("Host staging slots kept")
        self._host_halves = []
        # The pipeline stays: a transfer during or after close is refused
        # by it, not staged in the slots beside it.
        if self._pipeline is not None:
            self._pipeline.stop()
        slots, self._slots = self._slots, None
        if slots is None:
            return
        drained = not self._abandoned.is_set()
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
            self._abandoned.set()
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

    def _submit(
        self,
        pipeline: _SlotPipeline,
        steps: Sequence[StepTransfer],
        slab: GDSContext | None,
        wait: bool,
    ) -> None:
        """Queue steps on the pipeline. With wait, or outside
        retrieve_dma_contexts, also wait for them and raise their error."""
        # The steps own their block ids: the cache context's buffer is
        # restaged while a queued run waits, and after a run whose slot
        # stream would not drain.
        owned: dict[int, list[torch.Tensor]] = {}
        kept: list[StepTransfer] = []
        for step in steps:
            key = id(step.block_ids)
            if key not in owned:
                owned[key] = [group.clone() for group in step.block_ids]
            kept.append(replace(step, block_ids=owned[key]))
        # After the copies: they are queued on that stream too.
        ready = self._cache_context.stream.record_event()
        flushed = current_dma_contexts() is not None
        if not wait and flushed:
            pipeline.submit(_Job(kept, slab, ready, flushed))
            return
        result: "Future[None]" = Future()
        pipeline.submit(_Job(kept, slab, ready, flushed, result))
        result.result()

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


def _padded(buffer: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
    """The region rounded up to a page, inside buffer."""
    start = region.data_ptr() - buffer.data_ptr()
    return buffer[start : start - (-region.numel() // 4096) * 4096]


def _destinations(
    cache_context: BaseCacheContext,
    block_ids_host: Sequence[Sequence[int]],
    object_group_id: int,
    first: int,
    end: int,
) -> Iterator[tuple[Sequence[int], Sequence[int]]]:
    """Per kernel group, the blocks chunks first to end write and the blocks
    the group's other chunks write."""
    chunk_size = cache_context.lmcache_tokens_per_chunk
    manager = cache_context.kv_layer_groups_manager
    for group in manager.object_groups[object_group_id].kernel_group_indices:
        window = min(chunk_size, manager.get_subchunk_sw_size_tokens(group))
        blocks = cache_context.calculate_num_blocks(window, group)
        ids = block_ids_host[group]
        lo, hi = first * blocks, end * blocks
        yield ids[lo:hi], [*ids[:lo], *ids[hi:]]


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
    return all(
        len(run) == len(set(run))
        for run, _ in _destinations(
            cache_context, block_ids_host, object_group_id, first, end
        )
    )


def _destinations_are_unshared(
    cache_context: BaseCacheContext,
    block_ids_host: Sequence[Sequence[int]],
    object_group_id: int,
    first: int,
    end: int,
) -> bool:
    """Whether no other chunk of the group writes a block that chunks first
    to end write, so their scatters may run after the chunks queued later."""
    return all(
        set(run).isdisjoint(others)
        for run, others in _destinations(
            cache_context, block_ids_host, object_group_id, first, end
        )
    )
