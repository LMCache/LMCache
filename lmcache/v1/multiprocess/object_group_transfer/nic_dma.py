# SPDX-License-Identifier: Apache-2.0
"""NIC DMA engine: reads objects a peer owns straight into GPU memory.

No stream waits for the reads: a wave's kernels are queued once the host
sees its reads finish. See docs/design/v1/distributed/l2_adapters/.

LocalNicDmaContext moves the server's own DRAM L1 objects the same way,
through a transfer channel whose local client targets that L1, and also
stores: a store gathers into staging, writes, and waits for both. See
docs/design/v1/multiprocess/object_group_transfer/local_nic_dma.md.
"""

# Standard
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import partial
from typing import Callable, Hashable, Sequence, cast
import threading
import time

# Third Party
import torch

# First Party
from lmcache import torch_dev
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
)
from lmcache.v1.distributed.internal_api import L1MemoryInfo
from lmcache.v1.distributed.transfer_channel import (
    get_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.distributed.transfer_channel.abstract import TransferChannelClient
from lmcache.v1.memory_management import BorrowedMemoryObj, MemoryObj, PendingRead
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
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
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.dma_resources import SlotStaging
from lmcache.v1.platform.stream import (
    CompletionEvent,
    record_completion_event,
    synchronize_stream,
)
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
# A local read or write is cancelled after this long.
LOCAL_TRANSFER_TIMEOUT_S = 30.0
# A store gives up waiting this long after the cancel was first tried.
_UNCONFIRMED_AFTER_S = 5.0
# Pause between a store's polls of its write or of a busy staging half.
_STORE_POLL_S = 20e-6

_LOCAL_DRAM = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
_channel_lock = threading.Lock()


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
        event: Recorded after its kernels; None if none were queued.
        abandoned: A read outlived its lease and has not stopped, or the
            wave failed on the watcher thread.
        retired: Its reads or kernels are in an unknown state: the half is
            never reused and the staging stays registered.
    """

    retrieve: _Retrieve
    half: int
    steps: list[tuple[StepTransfer, _SlotView]]
    reads: list[tuple[PendingRead, list[MemoryObj]]] = field(default_factory=list)
    event: CompletionEvent | None = None
    abandoned: bool = False
    retired: bool = False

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
        self._slots = self._allocate_staging(2 * self._half_slots)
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
            step: A step of bound borrowed objects.

        Raises:
            NotImplementedError: If the step is a store.
            RuntimeError: Outside retrieve_dma_contexts, or after close.
            ValueError: If an object and its region differ in size, or the
                step does not fit half the slots.
        """
        if step.direction != lmcache_native.TransferDirection.H2D:
            raise NotImplementedError(
                "This engine does not store: borrowed objects are read only"
            )
        if current_dma_contexts() is None:
            raise RuntimeError(
                "A step of borrowed objects is queued after its transfer "
                "returns: call the transfer inside retrieve_dma_contexts()"
            )
        self._keep(step)

    def _covered_slots(self, step: StepTransfer) -> int:
        """Return how many staging slots a step covers.

        Raises:
            RuntimeError: After close.
            ValueError: If an object and its region differ in size, or the
                step does not fit half the slots.
        """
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
        return covered

    def _keep(self, step: StepTransfer) -> None:
        """Keep a retrieve step, with a copy of its block ids, for flush."""
        covered = self._covered_slots(step)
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
                logger.exception("Cannot read the borrowed objects")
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
            raise RuntimeError("Cannot read the borrowed objects")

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
        try:
            stopped = all(not wave.retired and wave.reads_stopped() for wave in waves)
        except Exception:
            # Transport errors vary.
            logger.exception("Cannot tell whether the reads stopped")
            stopped = False
        if not stopped:
            logger.error("A read did not stop: its staging stays registered")
            _UNRELEASED_STAGING.append(self._slots)
            if not any(wave.retired for wave in waves):
                self._watcher.watch(
                    lambda: all(wave.reads_stopped() for wave in waves),
                    partial(self._release_after_close, waves),
                )
            return
        self._deregister_staging()

    def _allocate_staging(self, slots: int) -> SlotStaging:
        """Allocate the slots and register them with what reads into them."""
        self._transfer_channel = get_transfer_channel_context()
        staging = self._cache_context.allocate_dma_staging(
            slots, self._transfer_channel.align_bytes
        )
        buffer = staging.buffer
        self._region_id = self._transfer_channel.register_memory_region(
            buffer.data_ptr(), buffer.numel(), buffer.device.index
        )
        return staging

    def _deregister_staging(self) -> None:
        """Undo the registration; no read may be running."""
        self._transfer_channel.deregister_memory_region(self._region_id)

    def _source_of(self, memory_obj: MemoryObj) -> Hashable:
        """Return what groups a wave's objects into reads: one per source."""
        return cast(BorrowedMemoryObj, memory_obj).source

    def _start_read(self, targets: Sequence[tuple[MemoryObj, int]]) -> PendingRead:
        """Start reading objects of one source to their staging offsets."""
        borrowed = cast(Sequence[tuple[BorrowedMemoryObj, int]], targets)
        # Any object of a source reads for all of them.
        return borrowed[0][0].read_many(self._region_id, borrowed)

    def _release_after_close(self, waves: list[_Wave]) -> None:
        """Deregister and free the staging once the reads close left
        running stopped."""
        try:
            stopped = all(wave.reads_stopped() for wave in waves)
        except Exception:
            # The check raised; whether a read still lands is unknown.
            logger.exception("Cannot tell whether the reads stopped")
            return
        if stopped:
            self._deregister_staging()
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
        per_source: dict[Hashable, list[tuple[MemoryObj, int]]] = {}
        slot = half * self._half_slots
        for kept in retrieve.waiting.popleft():
            view = _SlotView(slots, slot)
            slot += kept.slots
            wave.steps.append((kept.step, view))
            regions = kept.step.staging_regions(view)
            for memory_obj, region in zip(kept.step.memory_objs, regions, strict=True):
                per_source.setdefault(self._source_of(memory_obj), []).append(
                    (memory_obj, region.data_ptr() - base)
                )
        started = False
        # Under the lock, so close sees either no wave or all its reads.
        with self._lock:
            closed = self._closed
            if not closed:
                self._halves[half] = wave
                try:
                    for targets in per_source.values():
                        read = self._start_read(targets)
                        wave.reads.append((read, [obj for obj, _ in targets]))
                    started = True
                except Exception:
                    # Transport errors vary; started reads still land.
                    logger.exception("Cannot start reading borrowed objects")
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
            and wave.reads_stopped()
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
                logger.warning("A read into staging failed; the blocks are recomputed")
            self._fail(retrieve)
        if wave.event is not None:
            self._watch(wave, wave.event.is_complete, partial(self._free_half, wave))
        elif wave.reads_stopped():
            self._free_half(wave)
        else:
            wave.abandoned = True
            self._watch(wave, wave.reads_stopped, partial(self._free_half, wave))
            self._start_waves()

    def _free_half(self, wave: _Wave) -> None:
        with self._lock:
            if self._halves[wave.half] is wave:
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
                    ended = wave.reads_stopped() and wave.kernels_finished()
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
        self._watcher.watch(lambda: wave.reads_stopped() and event.is_complete(), free)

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


def open_local_l1_channel(
    l1_memory: Mapping[L1ManagerId, L1MemoryInfo], transfer_channel_type: str
) -> L1ManagerId:
    """Make sure a transfer channel has the server's DRAM L1 registered.

    P2P registers the same L1 when it is enabled; otherwise a channel without
    a server is created here. The server deletes it at shutdown.

    Args:
        l1_memory: The server's L1s, in write-placement order.
        transfer_channel_type: The implementation to create if there is none.

    Returns:
        The id of the registered L1: the first local DRAM L1 with a buffer.

    Raises:
        ValueError: If no local DRAM L1 has a registerable buffer.
    """
    for owner, info in l1_memory.items():
        memory_desc = info.memory_desc
        if info.memory_tags != _LOCAL_DRAM or memory_desc is None:
            continue
        with _channel_lock:
            try:
                get_transfer_channel_context()
            except RuntimeError:
                initialize_transfer_channel_context(
                    transfer_channel_type, memory_desc, listen_url="", advertise_url=""
                )
        return owner
    raise ValueError("NIC DMA needs a local DRAM L1 with a registerable buffer")


class _LocalTransfer:
    """One submitted read or write of the local L1.

    Past its deadline it is cancelled, and it is finished only once the
    transport confirms it stopped: one still running could land in staging
    that is reused.
    """

    def __init__(self, client: TransferChannelClient, task_id: int) -> None:
        self._client = client
        self._task_id = task_id
        self._deadline = time.monotonic() + LOCAL_TRANSFER_TIMEOUT_S
        self._succeeded: bool | None = None
        # A finished task can be queried only once: one poller at a time.
        self._lock = threading.Lock()

    def is_finished(self) -> bool:
        """Return whether the transfer stopped; any thread may call it."""
        with self._lock:
            if self._succeeded is not None:
                return True
            try:
                result = self._client.query_status(self._task_id)
            except KeyError:
                # The client was closed, which released the transfer.
                self._succeeded = False
                return True
            if result.is_finished():
                late = time.monotonic() > self._deadline
                self._succeeded = not late and all(result.succeeded_mask)
            elif time.monotonic() > self._deadline:
                if self._client.cancel(self._task_id):
                    self._succeeded = False
            return self._succeeded is not None

    def succeeded(self) -> bool:
        """Return whether every byte arrived; only meaningful once finished."""
        return self._succeeded is True


class LocalNicDmaContext(NicDmaContext):
    """The NIC DMA's waves for objects of the server's own DRAM L1, and a
    store.

    A store takes one half of the staging: each step's kernels gather into
    it on the cache context's stream, then one write per filled half moves
    it to the objects, and the call waits for the stream and the write.
    """

    def __init__(self, engine: "NicDmaEngine", cache_context: BaseCacheContext) -> None:
        """Allocate and register the staging, and get the local client.

        Args:
            engine: Watches this context's reads and kernel events.
            cache_context: The cache context the steps fill or read.

        Raises:
            Exception: What allocating or registering the staging, or
                creating the local client, raised.
        """
        super().__init__(engine, cache_context)
        try:
            self._client = self._transfer_channel.get_local_transfer_channel_client()
        except Exception:
            self._deregister_staging()
            raise
        # The store in progress: its half, and what was gathered into it.
        self._store: _Wave | None = None
        self._gathered: list[tuple[MemoryObj, int]] = []
        self._gathered_slots = 0

    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Store a whole run with one write per filled staging half.

        Args:
            transfer: A run of this L1's objects.

        Returns:
            False for a retrieve: run_step keeps each step.

        Raises:
            RuntimeError: If a write failed or no staging half frees up.
            UnconfirmedDMAError: If a write may still be running.
        """
        if transfer.direction != lmcache_native.TransferDirection.D2H:
            return False
        try:
            run_staged_loop(
                self._cache_context,
                transfer.block_ids_gpu,
                transfer.memory_objs,
                transfer.object_group_id,
                transfer.batch_size,
                transfer.skip_first_n_tokens,
                transfer.direction,
                run_step=self._gather,
                chunk_range=transfer.chunk_range,
            )
        except Exception:
            self._abandon_store()
            raise
        self._write_gathered()
        return True

    def run_step(self, step: StepTransfer) -> None:
        """Gather a store step into staging; keep or read a retrieve step.

        A store step is written by the flush that follows. A retrieve step
        outside retrieve_dma_contexts is read before the call returns.

        Args:
            step: A step of this L1's objects.

        Raises:
            RuntimeError: After close, or if a read or write failed.
            ValueError: If an object and its region differ in size, or the
                step does not fit half the slots.
            UnconfirmedDMAError: If a write may still be running.
        """
        if step.direction == lmcache_native.TransferDirection.D2H:
            self._gather(step)
            return
        self._keep(step)
        if current_dma_contexts() is None:
            self.settle()

    def flush(self, on_done: Callable[[DMAFlushResult], None]) -> None:
        """Write what the store steps gathered and wait for it, then read
        the kept retrieve steps as the base class does.

        Args:
            on_done: See NicDmaContext.flush.

        Raises:
            RuntimeError: If a write failed.
            UnconfirmedDMAError: If a write may still be running.
        """
        self._write_gathered()
        super().flush(on_done)

    def _source_of(self, memory_obj: MemoryObj) -> Hashable:
        return ""

    def _start_read(self, targets: Sequence[tuple[MemoryObj, int]]) -> PendingRead:
        staging, objects = self._addresses(targets)
        task_id = self._client.submit_read(
            staging, objects, local_region=self._region_id
        )
        return _LocalTransfer(self._client, task_id)

    def _start_write(self, targets: Sequence[tuple[MemoryObj, int]]) -> PendingRead:
        """Start writing staging offsets to their objects."""
        staging, objects = self._addresses(targets)
        task_id = self._client.submit_write(
            staging, objects, local_region=self._region_id
        )
        return _LocalTransfer(self._client, task_id)

    @staticmethod
    def _addresses(
        targets: Sequence[tuple[MemoryObj, int]],
    ) -> tuple[list[TransferChannelAddress], list[TransferChannelAddress]]:
        """Return the staging and the L1 address of each target."""
        return (
            [
                TransferChannelAddress(offset=offset, size=obj.get_size())
                for obj, offset in targets
            ],
            [
                TransferChannelAddress(offset=obj.shm_offset, size=obj.get_size())
                for obj, _ in targets
            ],
        )

    def _gather(self, step: StepTransfer) -> None:
        """Queue a store step's kernels into the next free slots of the
        store's half, writing the half first if the step does not fit."""
        try:
            covered = self._covered_slots(step)
            if self._gathered_slots + covered > self._half_slots:
                self._write_gathered()
            store = self._store or self._take_half()
            slot = store.half * self._half_slots + self._gathered_slots
            view = _SlotView(self._slots, slot)
            base = self._slots.buffer.data_ptr()
            # Regions first: they assign the step's chunks their slots.
            regions = step.staging_regions(view)
            step.launch_kernels(view, step.block_ids)
        except Exception:
            # Nothing gathered for a failed store may be written later.
            self._abandon_store()
            raise
        self._gathered_slots += covered
        for memory_obj, region in zip(step.memory_objs, regions, strict=True):
            self._gathered.append((memory_obj, region.data_ptr() - base))

    def _take_half(self) -> _Wave:
        """Take a free staging half for a store, waiting for a retrieve's
        kernels to leave one."""
        # A store reports through exceptions, not through a flush.
        store = _Wave(_Retrieve(lambda result: None, deque(), 0), 0, [])
        deadline = time.monotonic() + LOCAL_TRANSFER_TIMEOUT_S
        while True:
            with self._lock:
                if self._closed:
                    raise RuntimeError("The NIC DMA context is closed")
                if None in self._halves:
                    store.half = self._halves.index(None)
                    self._halves[store.half] = store
                    self._store = store
                    return store
            if time.monotonic() > deadline:
                raise RuntimeError("No NIC staging half is free for a store")
            time.sleep(_STORE_POLL_S)

    def _write_gathered(self) -> None:
        """Wait for the gather kernels, write the half to the objects and
        wait for the write; the half is free on return unless the write may
        still be running."""
        store, gathered = self._store, self._gathered
        if store is None:
            return
        cache_context = self._cache_context
        try:
            synchronize_stream(cache_context.device, cache_context.stream)
            # Under the lock, so close sees either no write or a started one.
            with self._lock:
                if self._closed:
                    raise RuntimeError("The NIC DMA context is closed")
                write = self._start_write(gathered)
                store.reads.append((write, [obj for obj, _ in gathered]))
        except Exception:
            self._abandon_store()
            raise
        self._store, self._gathered, self._gathered_slots = None, [], 0
        deadline = time.monotonic() + LOCAL_TRANSFER_TIMEOUT_S + _UNCONFIRMED_AFTER_S
        while not write.is_finished():
            if time.monotonic() > deadline:
                # The half is reused only once the write stopped.
                store.abandoned = True
                self._watch(store, store.reads_stopped, partial(self._free_half, store))
                raise UnconfirmedDMAError("A write to the L1 may still be running")
            time.sleep(_STORE_POLL_S)
        self._free_half(store)
        if not write.succeeded():
            raise RuntimeError("Cannot write the staged chunks to the L1")

    def _abandon_store(self) -> None:
        """Drop a store that failed before its write started; its half is
        reused once the stream passed the kernels it queued."""
        store, self._store = self._store, None
        self._gathered, self._gathered_slots = [], 0
        if store is not None:
            store.abandoned = True
            self._retire(store)
