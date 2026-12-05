# SPDX-License-Identifier: Apache-2.0
"""NIC DMA engine: objects a peer owns, read straight into GPU memory.

Off-stream: the bytes arrive over the transfer channel, which no stream
waits for. The context keeps a retrieve's steps, reads them in waves into
staging slots of its own, and queues each wave's kernels only after the
host saw its reads finish. See
docs/design/v1/distributed/l2_adapters/gdr_peer_l2_adapter.md.
"""

# Standard
from collections import deque
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Callable, Sequence, cast
import threading
import time

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.transfer_channel import get_transfer_channel_context
from lmcache.v1.distributed.transfer_channel.abstract import TransferChannelContext
from lmcache.v1.memory_management import BorrowedMemoryObj, MemoryObj, PendingRead
from lmcache.v1.multiprocess.affinity_pool import current_worker_poster
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    current_dma_contexts,
)
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import SlotStaging
from lmcache.v1.platform.stream import CompletionEvent, record_completion_event
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)

# Slot bytes per context: 384-512 MiB in flight filled a 400 Gb/s link for
# 6 MiB and 80 MiB chunks alike.
NIC_STAGING_BYTES = 512 << 20
# The watcher's pause between polls: it doubles while nothing completes.
# A read lands within a few ms and every late look adds to the time to
# first token, so the pause stays short while something is watched.
_POLL_MIN_S = 50e-6
_POLL_MAX_S = 200e-6


class NicDmaEngine:
    """Watches every NIC DMA context's reads and kernel events, on one
    daemon thread started on first use."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jobs: list[tuple[Callable[[], bool], Callable[[], None]]] = []
        self._thread: threading.Thread | None = None

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Reject the call: a peer's bytes cannot be staged on the stream.

        Args:
            memory_objs: Objects a peer owns.
            buffers: One staging region per object.
            direction: H2D or D2H.

        Raises:
            NotImplementedError: Always; NicDmaContext reads them.
        """
        raise NotImplementedError(
            "Objects a peer owns are not staged on the stream: NicDmaContext reads them"
        )

    def watch(self, check: Callable[[], bool], on_ready: Callable[[], None]) -> None:
        """Call on_ready once check returns True.

        Args:
            check: Polled on the watcher thread; must not block or raise.
            on_ready: Called on the watcher thread; must not block or raise.
        """
        with self._cond:
            self._jobs.append((check, on_ready))
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._poll, daemon=True, name="lmcache-nic-dma"
                )
                self._thread.start()
            self._cond.notify()

    def _poll(self) -> None:
        delay = _POLL_MIN_S
        while True:
            with self._cond:
                while not self._jobs:
                    self._cond.wait()
                    delay = _POLL_MIN_S
                jobs = list(self._jobs)
            ready = [job for job in jobs if job[0]()]
            if not ready:
                time.sleep(delay)
                delay = min(delay * 2, _POLL_MAX_S)
                continue
            with self._cond:
                self._jobs = [job for job in self._jobs if job not in ready]
            for _, on_ready in ready:
                on_ready()
            delay = _POLL_MIN_S


class _SlotView:
    """One step's slots, as its StagingBuffer: its chunks get consecutive
    slots in the order it stages them. A chunk the kernels skip only fills
    their pointer list, so it shares the first slot."""

    def __init__(self, staging: SlotStaging, base: int) -> None:
        self._staging = staging
        self._base = base
        self._slots: dict[int, int] = {}

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        slot = self._slots.setdefault(batch_idx, self._base + len(self._slots))
        return self._staging.get_temp_object_group_buffer(slot, object_group_idx)

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        slot = self._slots.get(batch_idx, self._base)
        return self._staging.get_temp_kernel_group_buffer(slot, kernel_group_idx)

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        flat = self._staging.buffer
        start = _slot_start(self._staging, self._base) - flat.data_ptr()
        if start + num_bytes > flat.numel():
            return None
        return flat[start : start + num_bytes]


def _slot_start(staging: SlotStaging, slot: int) -> int:
    return staging.get_temp_object_group_buffer(slot, 0).data_ptr()


@dataclass
class _KeptStep:
    """A step waiting for its flush, with its own copy of the block ids and
    the number of consecutive slots its objects cover."""

    step: StepTransfer
    slots: int


@dataclass(eq=False)
class _Retrieve:
    """One flush: its report and its steps whose kernels are not queued.

    Attributes:
        on_done: The flush's report.
        start: Recorded on the cache context's stream at the flush, after
            the work the retrieve queued there.
        unqueued: Steps whose kernels are not queued yet.
        waited: Whether the NIC stream waits for start.
        reported: Whether on_done was called; its later steps are dropped.
    """

    on_done: Callable[[bool], None]
    start: CompletionEvent
    unqueued: int
    waited: bool = False
    reported: bool = False


@dataclass(eq=False)
class _WaveStep:
    """A step of a wave and the consecutive slots it was given."""

    retrieve: _Retrieve
    step: StepTransfer
    view: _SlotView
    first_slot: int
    slots: int


@dataclass(eq=False)
class _Wave:
    """Steps read together, possibly of several retrieves.

    Attributes:
        steps: The steps in the order they were queued.
        reads: One per source: (read, its objects, retrieves it reads for).
        event: Recorded after the wave's kernels; None if none were queued.
        abandoned: A read outlived its lease and has not stopped yet.
    """

    steps: list[_WaveStep]
    reads: list[tuple[PendingRead, list[BorrowedMemoryObj], set[_Retrieve]]] = field(
        default_factory=list
    )
    event: CompletionEvent | None = None
    abandoned: bool = False

    def reads_stopped(self) -> bool:
        """Whether the transport stopped every read."""
        return all(read.is_finished() for read, _, _ in self.reads)

    def reads_settled(self) -> bool:
        """Whether every read stopped or outlived a lease."""
        return all(
            read.is_finished() or not all(obj.is_valid() for obj in objs)
            for read, objs, _ in self.reads
        )

    def kernels_finished(self) -> bool:
        return self.event is None or self.event.is_complete()

    def retrieves(self) -> list[_Retrieve]:
        """The retrieves with a step in the wave, in step order."""
        return list(dict.fromkeys(step.retrieve for step in self.steps))


class NicDmaContext(DMAContext):
    """Reads borrowed objects of the engine's retrieves into its own slots.

    The slots are max(2 * max_batch_size, NIC_STAGING_BYTES / chunk bytes),
    allocated and registered with the transfer channel when the context is
    built, i.e. when the engine registers its KV cache. Flushed steps of
    every retrieve wait in one queue. Whenever slots are free, a wave takes
    steps from its head, of any retrieve, each into consecutive free slots,
    at most half the slots per wave, so a wave's reads overlap the previous
    wave's kernels. A wave reads with one read_many per source. Its slots
    are reused once the kernels reading them finished.

    The kernels go on a stream of the context's own, so a retrieve's late
    kernels and its completion do not wait for what the engine's next
    retrieve queued on the cache context's stream.

    Every method but close and kernel_stream runs on the cache context's
    affinity worker.
    """

    def __init__(self, engine: "NicDmaEngine", cache_context: BaseCacheContext) -> None:
        """
        Args:
            engine: Watches this context's reads and kernel events.
            cache_context: The cache context the steps fill.

        Raises:
            Exception: What allocating or registering the staging raised;
                nothing stays registered.
        """
        super().__init__(engine, cache_context)
        self._watcher = engine
        self._stream = cache_context.create_dma_stream()
        self._slots: SlotStaging | None = None
        self._half_slots = 0
        # Bytes from one slot's start to the next one's.
        self._slot_stride = 0
        self._free: list[bool] = []
        self._transfer_channel: TransferChannelContext | None = None
        self._region_id = -1
        self._kept: list[_KeptStep] = []
        # The block ids last kept and their copy: the batches of one
        # staging share it.
        self._ids_copy: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
        self._queue: deque[tuple[_Retrieve, _KeptStep]] = deque()
        self._post: Callable[[Callable[[], None]], None] | None = None
        # Guards _closed and _waves against close, which also must not
        # overlap a kernel launch.
        self._lock = threading.Lock()
        self._closed = False
        self._waves: list[_Wave] = []
        self._create_slots()

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Take no run as a whole: run_step keeps each step for flush."""
        return False

    @property
    def kernel_stream(self) -> object:
        """The context's own stream: the kernels are queued after flush."""
        return self._stream

    def run_step(self, step: StepTransfer) -> None:
        """Keep a retrieve step for flush; nothing is read or queued yet.

        The step's block ids are copied: their buffer may be restaged before
        the kernels are queued.

        Args:
            step: A step of bound objects a peer owns.

        Raises:
            NotImplementedError: If the step is a store.
            RuntimeError: Outside retrieve_dma_contexts, or after close.
            ValueError: If an object and its region differ in size, or the
                step does not fit half the slots.
        """
        if step.direction != lmcache_native.TransferDirection.H2D:
            raise NotImplementedError(
                "The NIC DMA engine does not store: objects a peer owns are read only"
            )
        if current_dma_contexts() is None:
            raise RuntimeError(
                "A step of objects a peer owns is queued after its transfer "
                "returns: call the transfer inside retrieve_dma_contexts()"
            )
        if self._closed:
            raise RuntimeError("The NIC DMA context is closed")
        slots = cast(SlotStaging, self._slots)
        regions = step.staging_regions(_SlotView(slots, 0))
        for memory_obj, region in zip(step.memory_objs, regions, strict=True):
            if memory_obj.get_size() != region.nbytes:
                raise ValueError(
                    f"Object of {memory_obj.get_size()} bytes, staging region "
                    f"of {region.nbytes}"
                )
        end = max(region.data_ptr() + region.nbytes for region in regions)
        covered = -(-(end - _slot_start(slots, 0)) // self._slot_stride)
        if covered > self._half_slots:
            raise ValueError(
                f"A step of {covered} staging slots, {self._half_slots} per wave"
            )
        if self._ids_copy is None or self._ids_copy[0] is not step.block_ids:
            self._ids_copy = (step.block_ids, [ids.clone() for ids in step.block_ids])
        self._kept.append(
            _KeptStep(replace(step, block_ids=self._ids_copy[1]), covered)
        )

    def flush(self, on_done: Callable[[bool], None]) -> None:
        """Queue the kept steps for reading; return at once.

        It may be called for the next retrieve before this one reported.
        The steps are read when slots are free, with the queued steps of
        other retrieves; their kernels are queued on kernel_stream once
        their reads finished, after the work queued on the cache context's
        stream before this call.

        Args:
            on_done: Called once on the calling affinity worker. True after
                the retrieve's last kernels are queued, at once if no step
                was kept. False once a wave's reads settled and one of its
                reads for it failed or outlived its lease, no slots can
                become free, or the context was closed; its later steps are
                then not read, and kernels of its earlier steps may already
                be queued. Other retrieves of that wave go on.

        Raises:
            RuntimeError: If steps were kept and the caller is not an
                affinity worker.
        """
        kept, self._kept, self._ids_copy = self._kept, [], None
        cache_context = self._cache_context
        start = record_completion_event(cache_context.device, cache_context.stream)
        post = current_worker_poster()
        if not kept or post is None:
            # The retrieve completes on kernel_stream.
            start.queue_wait(self._stream)
        if not kept:
            on_done(True)
            return
        if post is None:
            raise RuntimeError(
                "The NIC DMA context queues its kernels on the affinity worker "
                "that flushed it: flush it on one"
            )
        self._post = post
        retrieve = _Retrieve(on_done, start, len(kept))
        self._queue.extend((retrieve, step) for step in kept)
        self._start_waves()

    def abort(self) -> None:
        """Drop the kept steps; no read was started for them.

        The retrieve still completes on kernel_stream, so that stream waits
        for the work queued on the cache context's stream.
        """
        self._kept, self._ids_copy = [], None
        cache_context = self._cache_context
        record_completion_event(cache_context.device, cache_context.stream).queue_wait(
            self._stream
        )

    def close(self) -> None:
        """Stop reading, then release the slots. Any thread may call it.

        Queued retrieves report False on the affinity worker. Waits until
        each read in flight finished or outlived a lease, and the kernels
        already queued finished. The slots are deregistered and freed only
        if every read finished; else they stay registered, since late bytes
        may still land in them. Retrieves in flight report False.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            waves = list(self._waves)
            post = self._post
        if post is not None:
            post(self._start_waves)
        if waves:
            settled = threading.Event()
            self._watcher.watch(
                lambda: all(w.reads_settled() and w.kernels_finished() for w in waves),
                settled.set,
            )
            settled.wait()
        if self._transfer_channel is None:
            return
        if not all(wave.reads_stopped() for wave in waves):
            logger.error(
                "A peer read did not stop: its NIC staging slots stay registered"
            )
            return
        self._transfer_channel.deregister_memory_region(self._region_id)
        self._transfer_channel = None
        self._slots = None

    def _create_slots(self) -> None:
        """Allocate the slots and register them with the transfer channel."""
        cache_context = self._cache_context
        groups = range(cache_context.kv_layer_groups_manager.num_object_groups)
        chunk_bytes = sum(
            cache_context.get_temp_object_group_buffer(0, g).nbytes for g in groups
        )
        self._half_slots = max(
            cache_context.max_batch_size, NIC_STAGING_BYTES // chunk_bytes // 2
        )
        transfer_channel = get_transfer_channel_context()
        slots = cache_context.allocate_dma_staging(
            2 * self._half_slots, transfer_channel.align_bytes
        )
        self._region_id = transfer_channel.register_memory_region(
            slots.buffer.data_ptr(), slots.buffer.numel(), slots.buffer.device.index
        )
        self._transfer_channel = transfer_channel
        self._slot_stride = _slot_start(slots, 1) - _slot_start(slots, 0)
        self._slots = slots
        self._free = [True] * (2 * self._half_slots)
        logger.info(
            "NIC staging: %d slots, %d MiB on %s",
            2 * self._half_slots,
            slots.buffer.numel() >> 20,
            cache_context.device,
        )

    def _start_waves(self) -> None:
        """Start waves from the queue's head while their steps find slots."""
        while self._queue:
            if self._closed:
                for retrieve, _ in self._queue:
                    self._report(retrieve, False)
                self._queue.clear()
                return
            steps: list[tuple[_Retrieve, _KeptStep, int]] = []
            used = 0
            while self._queue:
                retrieve, kept = self._queue[0]
                if retrieve.reported:
                    self._queue.popleft()
                    continue
                if used + kept.slots > self._half_slots:
                    break
                first = self._allocate(kept.slots)
                if first is None:
                    break
                self._queue.popleft()
                steps.append((retrieve, kept, first))
                used += kept.slots
            if steps:
                self._start_wave(steps)
            elif self._queue and all(wave.abandoned for wave in self._waves):
                # Only reads that outlived their lease hold slots, and they
                # may never stop.
                self._report(self._queue.popleft()[0], False)
            else:
                return

    def _start_wave(self, steps: list[tuple[_Retrieve, _KeptStep, int]]) -> None:
        """Start one read per source for steps, each in its slots."""
        slots = cast(SlotStaging, self._slots)
        base = slots.buffer.data_ptr()
        wave = _Wave([])
        per_source: dict[
            str, tuple[list[tuple[BorrowedMemoryObj, int]], set[_Retrieve]]
        ] = {}
        for retrieve, kept, first in steps:
            view = _SlotView(slots, first)
            wave.steps.append(_WaveStep(retrieve, kept.step, view, first, kept.slots))
            regions = kept.step.staging_regions(view)
            for memory_obj, region in zip(kept.step.memory_objs, regions, strict=True):
                obj = cast(BorrowedMemoryObj, memory_obj)
                targets, retrieves = per_source.setdefault(obj.source, ([], set()))
                targets.append((obj, region.data_ptr() - base))
                retrieves.add(retrieve)
        started = False
        # Under the lock, so close either sees the wave with its reads or
        # stops it here.
        with self._lock:
            closed = self._closed
            if not closed:
                self._waves.append(wave)
                try:
                    for targets, retrieves in per_source.values():
                        # One adapter serves a source, so any of its objects
                        # reads them all.
                        read = targets[0][0].read_many(self._region_id, targets)
                        wave.reads.append((read, [o for o, _ in targets], retrieves))
                    started = True
                except Exception:
                    # Transport errors have many types; the reads already
                    # started still land in the slots.
                    logger.exception("Cannot start reading objects a peer owns")
        if closed:
            self._release(wave)
        if not started:
            for retrieve in wave.retrieves():
                self._report(retrieve, False)
        if closed:
            return
        self._watch(wave.reads_settled, partial(self._wave_settled, wave))

    def _wave_settled(self, wave: _Wave) -> None:
        """Queue the kernels of the wave's retrieves whose bytes landed; fail
        the others. The slots are freed once nothing reads or writes them."""
        for read, _, retrieves in wave.reads:
            if not (read.is_finished() and read.succeeded()):
                logger.warning("A peer read failed; its blocks are recomputed")
                for retrieve in retrieves:
                    self._report(retrieve, False)
        cache_context = self._cache_context
        queued: list[_Retrieve] = []
        broken: list[_Retrieve] = []
        with self._lock:
            closed = self._closed
            if not closed:
                with (
                    torch_dev.device(cache_context.device),
                    torch_dev.stream(self._stream),
                ):
                    launched = False
                    for item in wave.steps:
                        retrieve = item.retrieve
                        if retrieve.reported or retrieve in broken:
                            continue
                        if not retrieve.waited:
                            retrieve.start.queue_wait(self._stream)
                            retrieve.waited = True
                        launched = True
                        try:
                            item.step.launch_kernels(item.view, item.step.block_ids)
                        except Exception:
                            # Kernel errors have many types; the kernels
                            # queued before it still read the slots.
                            logger.exception("Cannot queue the kernels of a peer read")
                            broken.append(retrieve)
                            continue
                        retrieve.unqueued -= 1
                        if retrieve.unqueued == 0:
                            queued.append(retrieve)
                    if launched:
                        wave.event = record_completion_event(
                            cache_context.device, self._stream
                        )
        if closed:
            broken = wave.retrieves()
        for retrieve in broken:
            self._report(retrieve, False)
        for retrieve in queued:
            self._report(retrieve, True)
        if wave.event is not None:
            self._watch(wave.event.is_complete, partial(self._free_wave, wave))
        elif wave.reads_stopped():
            self._free_wave(wave)
        else:
            wave.abandoned = True
            self._watch(wave.reads_stopped, partial(self._free_wave, wave))
            self._start_waves()

    def _free_wave(self, wave: _Wave) -> None:
        self._release(wave)
        self._start_waves()

    def _allocate(self, count: int) -> int | None:
        """Take the first count consecutive free slots; None if there are
        none."""
        run = 0
        for slot, free in enumerate(self._free):
            run = run + 1 if free else 0
            if run == count:
                first = slot - count + 1
                self._free[first : slot + 1] = [False] * count
                return first
        return None

    def _release(self, wave: _Wave) -> None:
        """Give the wave's slots back and forget it."""
        with self._lock:
            if wave in self._waves:
                self._waves.remove(wave)
        for item in wave.steps:
            self._free[item.first_slot : item.first_slot + item.slots] = [
                True
            ] * item.slots

    def _report(self, retrieve: _Retrieve, succeeded: bool) -> None:
        if retrieve.reported:
            return
        retrieve.reported = True
        if not retrieve.waited:
            # The retrieve completes on the NIC stream even if none of its
            # kernels ran.
            retrieve.start.queue_wait(self._stream)
            retrieve.waited = True
        retrieve.on_done(succeeded)

    def _watch(self, check: Callable[[], bool], then: Callable[[], None]) -> None:
        """Run then on the affinity worker once check holds."""
        post = cast(Callable[[Callable[[], None]], None], self._post)
        self._watcher.watch(check, lambda: post(then))
