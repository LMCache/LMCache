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
    """Watches the reads and kernel events of every NIC DMA context, on one
    thread started on first use."""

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

    def close(self) -> None:
        """Stop the watcher thread; what it watched is dropped."""
        with self._cond:
            thread, self._thread = self._thread, None
            self._jobs.clear()
            self._cond.notify()
        if thread is not None:
            thread.join()

    def _poll(self) -> None:
        me = threading.current_thread()
        delay = _POLL_MIN_S
        while True:
            with self._cond:
                while not self._jobs and self._thread is me:
                    self._cond.wait()
                    delay = _POLL_MIN_S
                if self._thread is not me:
                    return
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
    """The slots one step got, as its StagingBuffer: the step's first
    staged chunk is in the first slot."""

    def __init__(self, staging: SlotStaging, base: int, skipped: int) -> None:
        self._staging = staging
        self._base = base
        self._skipped = skipped

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        return self._staging.get_temp_object_group_buffer(
            self._slot(batch_idx), object_group_idx
        )

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        return self._staging.get_temp_kernel_group_buffer(
            self._slot(batch_idx), kernel_group_idx
        )

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        flat = self._staging.buffer
        start = _slot_start(self._staging, self._base) - flat.data_ptr()
        if start + num_bytes > flat.numel():
            return None
        return flat[start : start + num_bytes]

    def _slot(self, batch_idx: int) -> int:
        # The kernels skip the chunks before the first staged one; their
        # pointers only fill the list.
        return self._base + max(0, batch_idx - self._skipped)


class _Probe(_SlotView):
    """A view at slot 0 that notes the first chunk a step stages."""

    def __init__(self, staging: SlotStaging) -> None:
        super().__init__(staging, 0, 0)
        self.first_chunk: int | None = None

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        if self.first_chunk is None or batch_idx < self.first_chunk:
            self.first_chunk = batch_idx
        return super().get_temp_object_group_buffer(batch_idx, object_group_idx)


def _slot_start(staging: SlotStaging, slot: int) -> int:
    return staging.get_temp_object_group_buffer(slot, 0).data_ptr()


@dataclass
class _KeptStep:
    """A step waiting for its flush.

    Attributes:
        step: The step, with its own copy of the block ids.
        skipped: Leading chunks of the batch that are not staged.
        slots: Consecutive slots the staged objects cover.
    """

    step: StepTransfer
    skipped: int
    slots: int


@dataclass(eq=False)
class _Retrieve:
    """One flush: its waves and its report."""

    on_done: Callable[[bool], None]
    waiting: "deque[list[_KeptStep]]"
    unqueued: int
    failed: bool = False
    reported: bool = False


@dataclass(eq=False)
class _Wave:
    """Steps read together into one half of the slots.

    Attributes:
        retrieve: The flush the wave belongs to.
        half: Index of the half it fills.
        steps: Each step with its slot view.
        reads: One per source; (read, its objects).
        event: Recorded after the wave's kernels; None if none were queued.
        abandoned: A read outlived its lease and has not stopped yet.
    """

    retrieve: _Retrieve
    half: int
    steps: list[tuple[StepTransfer, _SlotView]]
    reads: list[tuple[PendingRead, list[BorrowedMemoryObj]]] = field(
        default_factory=list
    )
    event: CompletionEvent | None = None
    abandoned: bool = False

    def reads_stopped(self) -> bool:
        """Whether the transport stopped every read."""
        return all(read.is_finished() for read, _ in self.reads)

    def reads_settled(self) -> bool:
        """Whether every read stopped or outlived a lease."""
        return all(
            read.is_finished() or not all(obj.is_valid() for obj in objs)
            for read, objs in self.reads
        )

    def kernels_finished(self) -> bool:
        return self.event is None or self.event.is_complete()


class NicDmaContext(DMAContext):
    """Reads a retrieve's borrowed objects into its own staging slots.

    The slots are max(2 * max_batch_size, NIC_STAGING_BYTES / chunk bytes),
    in two halves, allocated and registered with the transfer channel when
    the context is built, i.e. when the engine registers its KV cache. A
    wave of steps fills at most one half, so the next wave's reads overlap
    the previous wave's kernels. A half is reused once the kernels reading
    it finished.

    Every method but close runs on the cache context's affinity worker.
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
        self._slots: SlotStaging | None = None
        self._half_slots = 0
        # Bytes from one slot's start to the next one's.
        self._slot_stride = 0
        self._transfer_channel: TransferChannelContext | None = None
        self._region_id = -1
        self._kept: list[_KeptStep] = []
        # The block ids last kept and their copy: the batches of one
        # staging share it.
        self._ids_copy: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
        self._retrieve: _Retrieve | None = None
        self._post: Callable[[Callable[[], None]], None] | None = None
        # Guards _closed and _halves against close, which also must not
        # overlap a kernel launch.
        self._lock = threading.Lock()
        self._closed = False
        self._halves: list[_Wave | None] = [None, None]
        self._create_slots()

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Take no run as a whole: run_step keeps each step for flush."""
        return False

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
        probe = _Probe(slots)
        regions = step.staging_regions(probe)
        for memory_obj, region in zip(step.memory_objs, regions, strict=True):
            if memory_obj.get_size() != region.nbytes:
                raise ValueError(
                    f"Object of {memory_obj.get_size()} bytes, staging region "
                    f"of {region.nbytes}"
                )
        skipped = probe.first_chunk or 0
        end = max(region.data_ptr() + region.nbytes for region in regions)
        first = _slot_start(slots, 0) + skipped * self._slot_stride
        covered = -(-(end - first) // self._slot_stride)
        if covered > self._half_slots:
            raise ValueError(
                f"A step of {covered} staging slots, {self._half_slots} per wave"
            )
        if self._ids_copy is None or self._ids_copy[0] is not step.block_ids:
            self._ids_copy = (step.block_ids, [ids.clone() for ids in step.block_ids])
        self._kept.append(
            _KeptStep(replace(step, block_ids=self._ids_copy[1]), skipped, covered)
        )

    def flush(self, on_done: Callable[[bool], None]) -> None:
        """Read the kept steps and queue their kernels; return at once.

        Per wave: one read_many per source, then, once every read finished,
        the wave's kernels on the affinity worker.

        Args:
            on_done: Called once on the calling affinity worker. True after
                the last wave's kernels are queued, at once if no step was
                kept. False once a read failed, a lease ended while its
                read was unfinished, no half of the slots can become free,
                or the context was closed; later waves are then not read,
                and kernels of earlier waves may already be queued.

        Raises:
            RuntimeError: If steps were kept and the caller is not an
                affinity worker.
        """
        kept, self._kept, self._ids_copy = self._kept, [], None
        if not kept:
            on_done(True)
            return
        post = current_worker_poster()
        if post is None:
            raise RuntimeError(
                "The NIC DMA context queues its kernels on the affinity worker "
                "that flushed it: flush it on one"
            )
        self._post = post
        waves: deque[list[_KeptStep]] = deque()
        used = self._half_slots
        for step in kept:
            if used + step.slots > self._half_slots:
                waves.append([])
                used = 0
            waves[-1].append(step)
            used += step.slots
        self._retrieve = _Retrieve(on_done, waves, len(waves))
        self._start_waves()

    def abort(self) -> None:
        """Drop the kept steps; no read was started for them."""
        self._kept, self._ids_copy = [], None

    def close(self) -> None:
        """Stop reading, then release the slots. Any thread may call it.

        Waits until each read in flight finished or outlived a lease, and
        the kernels already queued finished. The slots are deregistered and
        freed only if every read finished; else they stay registered, since
        late bytes may still land in them. Pending flushes report False.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
            waves = [wave for wave in self._halves if wave is not None]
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
        logger.info(
            "NIC staging: %d slots, %d MiB on %s",
            2 * self._half_slots,
            slots.buffer.numel() >> 20,
            cache_context.device,
        )

    def _start_waves(self) -> None:
        """Start the current flush's waves that find a free half."""
        retrieve = self._retrieve
        while retrieve is not None and not retrieve.reported and retrieve.waiting:
            busy = [wave for wave in self._halves if wave is not None]
            if len(busy) == len(self._halves):
                # A read that outlived its lease may never stop.
                if all(wave.abandoned for wave in busy):
                    self._fail(retrieve)
                return
            self._start_wave(retrieve, self._halves.index(None))

    def _start_wave(self, retrieve: _Retrieve, half: int) -> None:
        """Start one read per source for the next wave, into half."""
        wave = _Wave(retrieve, half, [])
        slots = cast(SlotStaging, self._slots)
        base = slots.buffer.data_ptr()
        per_source: dict[str, list[tuple[BorrowedMemoryObj, int]]] = {}
        slot = half * self._half_slots
        for kept in retrieve.waiting.popleft():
            view = _SlotView(slots, slot, kept.skipped)
            slot += kept.slots
            wave.steps.append((kept.step, view))
            regions = kept.step.staging_regions(view)
            for memory_obj, region in zip(kept.step.memory_objs, regions, strict=True):
                obj = cast(BorrowedMemoryObj, memory_obj)
                per_source.setdefault(obj.source, []).append(
                    (obj, region.data_ptr() - base)
                )
        started = False
        # Under the lock, so close either sees the wave with its reads or
        # stops it here.
        with self._lock:
            closed = self._closed
            if not closed:
                self._halves[half] = wave
                try:
                    for targets in per_source.values():
                        # One adapter serves a source, so any of its objects
                        # reads them all.
                        read = targets[0][0].read_many(self._region_id, targets)
                        wave.reads.append((read, [obj for obj, _ in targets]))
                    started = True
                except Exception:
                    # Transport errors have many types; the reads already
                    # started still land in the half.
                    logger.exception("Cannot start reading objects a peer owns")
        if not started:
            self._fail(retrieve)
        if closed:
            return
        self._watch(wave.reads_settled, partial(self._wave_settled, wave))

    def _wave_settled(self, wave: _Wave) -> None:
        """Queue the wave's kernels if its bytes landed; else fail its
        flush. The half is freed once nothing reads or writes it."""
        retrieve = wave.retrieve
        landed = wave.reads_stopped() and all(r.succeeded() for r, _ in wave.reads)
        cache_context = self._cache_context
        with self._lock:
            queue = landed and not retrieve.failed and not self._closed
            if queue:
                with (
                    torch_dev.device(cache_context.device),
                    torch_dev.stream(cache_context.stream),
                ):
                    try:
                        for step, view in wave.steps:
                            step.launch_kernels(view, step.block_ids)
                    except Exception:
                        # Kernel errors have many types; the kernels queued
                        # before it still read the half.
                        logger.exception("Cannot queue the kernels of a peer read")
                        queue = False
                    wave.event = record_completion_event(
                        cache_context.device, cache_context.stream
                    )
        if queue:
            retrieve.unqueued -= 1
            if retrieve.unqueued == 0:
                self._report(retrieve, True)
        else:
            if not landed:
                logger.warning("A peer read failed; the blocks are recomputed")
            self._fail(retrieve)
        if wave.event is not None:
            self._watch(wave.event.is_complete, partial(self._free_half, wave))
        elif wave.reads_stopped():
            self._free_half(wave)
        else:
            wave.abandoned = True
            self._watch(wave.reads_stopped, partial(self._free_half, wave))
            self._start_waves()

    def _free_half(self, wave: _Wave) -> None:
        with self._lock:
            self._halves[wave.half] = None
        self._start_waves()

    def _fail(self, retrieve: _Retrieve) -> None:
        retrieve.failed = True
        retrieve.waiting.clear()
        self._report(retrieve, False)

    def _report(self, retrieve: _Retrieve, succeeded: bool) -> None:
        if retrieve.reported:
            return
        retrieve.reported = True
        if self._retrieve is retrieve:
            self._retrieve = None
        retrieve.on_done(succeeded)

    def _watch(self, check: Callable[[], bool], then: Callable[[], None]) -> None:
        """Run then on the affinity worker once check holds."""
        post = cast(Callable[[Callable[[], None]], None], self._post)
        self._watcher.watch(check, lambda: post(then))
