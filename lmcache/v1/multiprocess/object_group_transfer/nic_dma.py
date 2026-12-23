# SPDX-License-Identifier: Apache-2.0
"""NIC DMA engine: reads objects a peer owns straight into GPU memory.

No stream waits for the reads: a wave's kernels are queued once the host
sees its reads finish. See docs/design/v1/distributed/l2_adapters/.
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
from lmcache.v1.memory_management import BorrowedMemoryObj, MemoryObj, PendingRead
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.base_dma import DMAEngine
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    DMAFlushResult,
    current_dma_contexts,
)
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import SlotStaging
from lmcache.v1.platform.stream import CompletionEvent, record_completion_event
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)

# Staging per context; 512 MiB in flight fills the link.
NIC_STAGING_BYTES = 512 << 20
# Poll pause, doubling while nothing completes; short, since it adds to TTFT.
_POLL_MIN_S = 50e-6
_POLL_MAX_S = 200e-6
# Staging that a closed context could not release: a read or kernel may still
# use it, so it is never freed.
_UNRELEASED_STAGING: list[SlotStaging] = []


class NicDmaEngine(DMAEngine):
    """Polls all NIC DMA contexts' reads and events on one daemon thread."""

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
        """Raise NotImplementedError: NicDmaContext reads peer objects."""
        raise NotImplementedError("Objects a peer owns are read by NicDmaContext")

    def watch(self, check: Callable[[], bool], on_ready: Callable[[], None]) -> None:
        """Call on_ready once check returns True or raises; neither may block.

        An exception of either is logged and does not stop the thread.

        Args:
            check: Polled on the watcher thread.
            on_ready: Called on the watcher thread.
        """
        with self._cond:
            self._jobs.append((check, on_ready))
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._poll, daemon=True, name="lmcache-nic-dma"
                )
                self._thread.start()
            self._cond.notify()

    def on_watcher_thread(self) -> bool:
        """Whether the caller is the watcher thread."""
        return threading.current_thread() is self._thread

    def _poll(self) -> None:
        delay = _POLL_MIN_S
        while True:
            with self._cond:
                while not self._jobs:
                    self._cond.wait()
                    delay = _POLL_MIN_S
                jobs = list(self._jobs)
            ready = [job for job in jobs if self._is_ready(job[0])]
            if not ready:
                time.sleep(delay)
                delay = min(delay * 2, _POLL_MAX_S)
                continue
            with self._cond:
                self._jobs = [job for job in self._jobs if job not in ready]
            for _, on_ready in ready:
                try:
                    on_ready()
                except Exception:
                    # One context's failure must not stop every context's reads.
                    logger.exception("A NIC DMA callback failed")
            delay = _POLL_MIN_S

    @staticmethod
    def _is_ready(check: Callable[[], bool]) -> bool:
        try:
            return check()
        except Exception:
            # Its on_ready decides what the failed check means.
            logger.exception("A NIC DMA check failed")
            return True


class _SlotView:
    """A step's StagingBuffer: its chunks take consecutive slots from base.
    A chunk the kernels skip shares the first slot."""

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
        # run_step rejects a step that does not fit a half.
        flat = self._staging.buffer
        start = _slot_start(self._staging, self._base) - flat.data_ptr()
        if start + num_bytes > flat.numel():
            return None
        return flat[start : start + num_bytes]


def _slot_start(staging: SlotStaging, slot: int) -> int:
    return staging.get_temp_object_group_buffer(slot, 0).data_ptr()


@dataclass
class _KeptStep:
    """A kept step, with copied block ids, and the slots it covers."""

    step: StepTransfer
    slots: int


@dataclass(eq=False)
class _Retrieve:
    """One flush."""

    on_done: Callable[[DMAFlushResult], None]
    waiting: "deque[list[_KeptStep]]"
    unqueued: int
    failed: bool = False
    reported: bool = False


@dataclass(eq=False)
class _Wave:
    """Steps read together into one half of the slots.

    Attributes:
        retrieve: Its flush.
        half: The half it fills.
        steps: Each step with its slot view.
        reads: (read, objects), one per source.
        unconfirmed: Reads whose poll raised. Keep their resources alive
            without replaying an uncertain submission.
        drained: All pollable reads stopped. Only the watcher advances reads.
        event: Recorded after its kernels; None if none were queued.
        abandoned: A read outlived its lease and has not stopped, or the
            wave failed on the watcher thread.
        retired: Its reads or kernels are in an unknown state: the half is
            never reused and the staging stays registered.
    """

    retrieve: _Retrieve
    half: int
    steps: list[tuple[StepTransfer, _SlotView]]
    reads: list[tuple[PendingRead, list[BorrowedMemoryObj]]] = field(
        default_factory=list
    )
    unconfirmed: set[int] = field(default_factory=set)
    drained: bool = False
    event: CompletionEvent | None = None
    abandoned: bool = False
    retired: bool = False

    def reads_drained(self) -> bool:
        """Whether every pollable read stopped. A retired half remains unsafe."""
        return self._poll_reads(allow_expired=False)

    def reads_settled(self) -> bool:
        """Report an unknown transfer immediately; drain other reads separately."""
        return self._poll_reads(allow_expired=True) or self.retired

    def kernels_finished(self) -> bool:
        return self.event is None or self.event.is_complete()

    def _poll_reads(self, *, allow_expired: bool) -> bool:
        # A poll can submit a transfer or release a peer's staging. Short
        # circuiting on one busy source can strand another source's slots.
        if self.drained:
            return True
        drained = ready = True
        for index, (read, objs) in enumerate(self.reads):
            if index in self.unconfirmed:
                continue
            try:
                stopped = read.is_finished()
            except Exception:
                # The watcher must keep driving the other sources to completion.
                logger.exception(
                    "Cannot confirm a peer read stopped; retiring its half"
                )
                self.unconfirmed.add(index)
                self.retired = True
                continue
            if not stopped:
                drained = False
                if not allow_expired or all(obj.is_valid() for obj in objs):
                    ready = False
        self.drained = drained
        return ready


class NicDmaContext(DMAContext):
    """Reads a retrieve's borrowed objects into staging, then scatters them.

    The staging (two halves of max(max_batch_size, NIC_STAGING_BYTES /
    chunk bytes / 2) slots) is registered with the transfer channel when the
    engine registers its KV cache. A wave fills one half, so its reads
    overlap the other half's kernels. run_step and flush run on the cache
    context's affinity worker; a wave's kernels are queued on the engine's
    watcher thread.
    """

    def __init__(self, engine: "NicDmaEngine", cache_context: BaseCacheContext) -> None:
        """Allocate the staging and register it with the transfer channel.

        Args:
            engine: Watches this context's reads and kernel events.
            cache_context: The cache context the steps fill.

        Raises:
            Exception: What allocating or registering the staging raised.
        """
        super().__init__(engine, cache_context)
        self._watcher = engine
        groups = range(cache_context.kv_layer_groups_manager.num_object_groups)
        chunk_bytes = sum(
            cache_context.get_temp_object_group_buffer(0, g).nbytes for g in groups
        )
        self._half_slots = max(
            cache_context.max_batch_size, NIC_STAGING_BYTES // chunk_bytes // 2
        )
        self._transfer_channel = get_transfer_channel_context()
        self._slots = cache_context.allocate_dma_staging(
            2 * self._half_slots, self._transfer_channel.align_bytes
        )
        buffer = self._slots.buffer
        self._region_id = self._transfer_channel.register_memory_region(
            buffer.data_ptr(), buffer.numel(), buffer.device.index
        )
        self._slot_stride = _slot_start(self._slots, 1) - _slot_start(self._slots, 0)
        self._kept: list[_KeptStep] = []
        # Block ids last kept and their copy, shared by one staging's batches.
        self._ids_copy: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None
        self._retrieve: _Retrieve | None = None
        # Guards the waves and _closed: flush starts waves on the affinity
        # worker, the watcher thread continues them, and close must not
        # overlap a kernel launch.
        self._lock = threading.RLock()
        self._closed = False
        self._halves: list[_Wave | None] = [None, None]
        # Whether the "no half can be reused" warning was logged since a
        # half was last freed.
        self._no_half_warned = False

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Return False: run_step keeps each step."""
        return False

    def run_step(self, step: StepTransfer) -> None:
        """Keep a retrieve step, with a copy of its block ids, for flush.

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
        slots = self._slots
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

    def flush(self, on_done: Callable[[DMAFlushResult], None]) -> None:
        """Read the kept steps in waves and queue their kernels; return at once.

        Args:
            on_done: Called once, on the watcher thread (on the caller's if
                the first wave cannot start): OK after the last wave's
                kernels are queued; FAILED once a read fails, a lease ends
                mid-read, no half can free up, or the context closes.
                Earlier waves' kernels may already be queued, later ones
                never are; a read still running lands in the staging only.
                It runs under the context's lock, so it must not wait for
                the affinity worker.
        """
        kept, self._kept, self._ids_copy = self._kept, [], None
        if not kept:
            on_done(DMAFlushResult.OK)
            return
        waves: deque[list[_KeptStep]] = deque()
        used = self._half_slots
        for step in kept:
            if used + step.slots > self._half_slots:
                waves.append([])
                used = 0
            waves[-1].append(step)
            used += step.slots
        with self._lock:
            retrieve = _Retrieve(on_done, waves, len(waves))
            self._retrieve = retrieve
            try:
                self._start_waves()
            except Exception:
                # Waves already being read must queue no kernels.
                logger.exception("Cannot read the objects a peer owns")
                self._fail(retrieve)

    def settle(self) -> None:
        """Read the steps kept so far and wait until their kernels are
        queued on the cache context's stream.

        Raises:
            RuntimeError: If they could not all be read.
        """
        settled = threading.Event()
        results: list[DMAFlushResult] = []

        def on_done(result: DMAFlushResult) -> None:
            results.append(result)
            settled.set()

        self.flush(on_done)
        settled.wait()
        if results != [DMAFlushResult.OK]:
            raise RuntimeError("Cannot read the objects a peer owns")

    def close(self) -> None:
        """Wait for reads and queued kernels, then deregister the staging.

        A read that has not stopped keeps the staging registered, since bytes
        may still land in it, until it stops; a wave in an unknown state keeps
        it until the process exits.

        Raises:
            RuntimeError: On the watcher thread, which the wait needs.
        """
        if self._watcher.on_watcher_thread():
            raise RuntimeError("Close the NIC DMA context off the watcher thread")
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
        # Polling can submit DMA. Never race the watcher from the closing thread.
        stopped = all(wave.drained and not wave.retired for wave in waves)
        if not stopped:
            logger.error("A peer read did not stop: NIC staging stays registered")
            _UNRELEASED_STAGING.append(self._slots)
            if not any(wave.retired for wave in waves):
                self._watcher.watch(
                    lambda: all(wave.reads_drained() for wave in waves),
                    partial(self._release_after_close, waves),
                )
            return
        self._transfer_channel.deregister_memory_region(self._region_id)

    def _release_after_close(self, waves: list[_Wave]) -> None:
        """Deregister and free the staging once the reads close left
        running stopped."""
        if all(wave.drained and not wave.retired for wave in waves):
            self._transfer_channel.deregister_memory_region(self._region_id)
            _UNRELEASED_STAGING.remove(self._slots)

    def _start_waves(self) -> None:
        """Start waves of the current flush while a half is free."""
        retrieve = self._retrieve
        while retrieve is not None and not retrieve.reported and retrieve.waiting:
            busy = [wave for wave in self._halves if wave is not None]
            if len(busy) == len(self._halves):
                # Reads that outlived their lease may never stop.
                if all(wave.abandoned for wave in busy):
                    if not self._no_half_warned:
                        self._no_half_warned = True
                        logger.warning(
                            "No NIC staging half can be reused; blocks are "
                            "recomputed until one is"
                        )
                    self._fail(retrieve)
                return
            self._start_wave(retrieve, self._halves.index(None))

    def _start_wave(self, retrieve: _Retrieve, half: int) -> None:
        """Start the next wave into half: one read per source."""
        wave = _Wave(retrieve, half, [])
        slots = self._slots
        base = slots.buffer.data_ptr()
        per_source: dict[str, list[tuple[BorrowedMemoryObj, int]]] = {}
        slot = half * self._half_slots
        for kept in retrieve.waiting.popleft():
            view = _SlotView(slots, slot)
            slot += kept.slots
            wave.steps.append((kept.step, view))
            regions = kept.step.staging_regions(view)
            for memory_obj, region in zip(kept.step.memory_objs, regions, strict=True):
                obj = cast(BorrowedMemoryObj, memory_obj)
                per_source.setdefault(obj.source, []).append(
                    (obj, region.data_ptr() - base)
                )
        started = False
        # Under the lock, so close sees either no wave or all its reads.
        with self._lock:
            closed = self._closed
            if not closed:
                self._halves[half] = wave
                try:
                    for targets in per_source.values():
                        # Any object of a source reads for all of them.
                        read = targets[0][0].read_many(self._region_id, targets)
                        wave.reads.append((read, [obj for obj, _ in targets]))
                    started = True
                except Exception:
                    # Transport errors vary; started reads still land.
                    logger.exception("Cannot start reading objects a peer owns")
        if not started:
            self._fail(retrieve)
        if closed:
            return
        self._watch(wave, wave.reads_settled, partial(self._wave_settled, wave))

    def _wave_settled(self, wave: _Wave) -> None:
        """Queue the wave's kernels if its reads succeeded, else fail its
        flush; free the half once nothing uses it."""
        retrieve = wave.retrieve
        # A wave whose reads could not start has none.
        landed = (
            bool(wave.reads)
            and wave.drained
            and not wave.retired
            and all(r.succeeded() for r, _ in wave.reads)
        )
        cache_context = self._cache_context
        with self._lock:
            queue = landed and not retrieve.failed and not self._closed
            if queue:
                with (
                    torch_dev.device(cache_context.device),
                    torch_dev.stream(cache_context.stream),
                ):
                    # An error here fails the flush and retires the wave.
                    for step, view in wave.steps:
                        step.launch_kernels(view, step.block_ids)
                    wave.event = record_completion_event(
                        cache_context.device, cache_context.stream
                    )
        if queue:
            retrieve.unqueued -= 1
            if retrieve.unqueued == 0:
                self._report(retrieve, DMAFlushResult.OK)
        else:
            if not landed:
                logger.warning("A peer read failed; the blocks are recomputed")
            self._fail(retrieve)
        if wave.event is not None:
            self._watch(wave, wave.event.is_complete, partial(self._free_half, wave))
        elif wave.drained:
            self._free_half(wave)
        else:
            wave.abandoned = True
            self._watch(wave, wave.reads_drained, partial(self._free_half, wave))
            self._start_waves()

    def _free_half(self, wave: _Wave) -> None:
        with self._lock:
            if wave.retired:
                wave.abandoned = True
            elif self._halves[wave.half] is wave:
                self._halves[wave.half] = None
                self._no_half_warned = False
        self._start_waves()

    def _retire(self, wave: _Wave) -> None:
        """Free the half of a wave that failed once its reads stopped and
        the stream passed whatever kernels it queued; if that cannot be
        told, never."""
        cache_context = self._cache_context

        def free() -> None:
            with self._lock:
                try:
                    ended = wave.drained and wave.kernels_finished()
                except Exception:
                    logger.exception("Cannot tell whether a failed NIC DMA wave ended")
                    ended = False
                if not ended:
                    wave.retired = True
                    return
                try:
                    self._free_half(wave)
                except Exception:
                    # The freed half started the current flush's next wave.
                    logger.exception("A NIC DMA wave failed")
                    if self._retrieve is not None:
                        self._fail(self._retrieve)

        try:
            with (
                torch_dev.device(cache_context.device),
                torch_dev.stream(cache_context.stream),
            ):
                # Behind any kernel the wave queued.
                wave.event = record_completion_event(
                    cache_context.device, cache_context.stream
                )
        except Exception:
            logger.exception(
                "Cannot tell when a failed NIC DMA wave's kernels end; its "
                "staging half is not reused"
            )
            wave.retired = True
            return
        event = wave.event
        self._watcher.watch(lambda: wave.reads_drained() and event.is_complete(), free)

    def _fail(self, retrieve: _Retrieve) -> None:
        retrieve.failed = True
        retrieve.waiting.clear()
        self._report(retrieve, DMAFlushResult.FAILED)

    def _report(self, retrieve: _Retrieve, result: DMAFlushResult) -> None:
        if retrieve.reported:
            return
        retrieve.reported = True
        if self._retrieve is retrieve:
            self._retrieve = None
        retrieve.on_done(result)

    def _watch(
        self, wave: _Wave, check: Callable[[], bool], then: Callable[[], None]
    ) -> None:
        """Run then on the watcher thread, under the lock, once check holds.

        If then raises, the flushes in progress fail and the wave's half
        is reused only once the wave is known to have ended."""

        def locked() -> None:
            with self._lock:
                try:
                    then()
                except Exception:
                    logger.exception("A NIC DMA wave failed")
                    wave.abandoned = True
                    for retrieve in (wave.retrieve, self._retrieve):
                        if retrieve is not None:
                            self._fail(retrieve)
                    self._retire(wave)

        self._watcher.watch(check, locked)
