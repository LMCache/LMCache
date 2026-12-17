# SPDX-License-Identifier: Apache-2.0
"""The NVMe DMA context: its own registered staging slots, and runs of
aligned GDS transfers overlapped on slot streams (from #5701).

Everything runs on the CPU: the GDS backend, the slab file and the streams
are fakes, and a step's kernels copy between a KV tensor and its slot."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
import ctypes
import gc
import threading
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.config import GdsL1Config
from lmcache.v1.gpu_connector import gds_context
from lmcache.v1.gpu_connector.gds_context import GdsIOError
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    GDSMemoryObject,
    MemoryObjMetadata,
)
from lmcache.v1.multiprocess.object_group_transfer import (
    dispatch,
    nvme_dma,
    transfer_kv_per_object_group,
)
from lmcache.v1.multiprocess.object_group_transfer.api import (
    BulkyTransfer,
    StepTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAFlushResult,
    UnconfirmedDMAError,
    retrieve_dma_contexts,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    get_dma_context,
)
from lmcache.v1.platform.base.dma_resources import SlotStaging
from tests.v1.gpu_connector.gds_fakes import FakeBackend, Streams, use_fake_streams
from tests.v1.multiprocess.dma_test_utils import attach_dma_contexts
import lmcache.lmcache_native as lmcache_native

H2D = lmcache_native.TransferDirection.H2D
D2H = lmcache_native.TransferDirection.D2H
OWNER = 31
GDS = MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)
FILES = MemoryTags(MemorySegment.STORAGE, MemoryResidency.SHADOW)
CHUNK = 16
CHUNK_BYTES = 5000  # not a whole page: the aligned path pads it
PAGE = 4096
MAIN = 1
WAIT_S = 10


class FakeStream:
    """A stream that logs what it waits on."""

    def __init__(self, handle: int, log: "Log") -> None:
        self.handle = handle
        self._log = log

    def record_event(self) -> "FakeEvent":
        if self.handle in self._log.unrecordable:
            raise RuntimeError("record failed")
        return FakeEvent(self.handle, threading.current_thread(), self._log)

    def wait_event(self, event: "FakeEvent") -> None:
        if self.handle in self._log.unwaiting:
            raise RuntimeError("wait failed")
        self._log.events.append(("wait", self.handle, event.stream, event.thread))


@dataclass
class FakeEvent:
    """Where a stream was when the event was recorded, and by whom."""

    stream: int
    thread: threading.Thread
    log: "Log"

    def query(self) -> bool:
        return self.stream not in self.log.unfinished


class Log:
    """What the streams did; unrecordable streams cannot record an event,
    unwaiting ones cannot wait for one, and the events of unfinished ones
    have not signalled."""

    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []
        self.unrecordable: set[int] = set()
        self.unwaiting: set[int] = set()
        self.unfinished: set[int] = set()


class LoggedStreams(Streams):
    """Fake streams whose drains show up in the log, between the kernels.

    The current stream is per thread, as on a device. A held stream does
    not drain until release. A lost device cannot be synchronized.
    """

    def __init__(self, log: Log) -> None:
        self._local = threading.local()
        super().__init__()
        self._log = log
        self.held: set[int] = set()
        self.release = threading.Event()
        self.waiting = threading.Event()
        self.lost = False

    @property
    def current(self) -> Any:
        return getattr(self._local, "stream", None)

    @current.setter
    def current(self, stream: Any) -> None:
        self._local.stream = stream

    def synchronize(self, device: object, stream: Any) -> None:
        if stream.handle in self.held:
            self.waiting.set()
            if not self.release.wait(WAIT_S):
                raise AssertionError("the held stream was never released")
        super().synchronize(device, stream)
        self._log.events.append(("sync", stream.handle))

    def synchronize_device(self, device: object) -> None:
        if self.lost:
            raise RuntimeError("the device is lost")
        self._log.events.append(("device_sync",))


class FakeDevice:
    """Stands in for torch_dev: switching streams moves the fake current one."""

    def __init__(self, streams: Streams) -> None:
        self._streams = streams

    @contextmanager
    def device(self, device: object) -> Iterator[None]:
        yield

    @contextmanager
    def stream(self, stream: FakeStream) -> Iterator[None]:
        previous, self._streams.current = self._streams.current, stream
        try:
            yield
        finally:
            self._streams.current = previous


class Setup:
    def __init__(self, backend: FakeBackend, streams: Streams, log: Log) -> None:
        self.backend = backend
        self.streams = streams
        self.log = log
        self.main = FakeStream(MAIN, log)
        self.next_handle = 100
        self.kv = torch.zeros(8, CHUNK_BYTES, dtype=torch.uint8)
        self.ordered: list[tuple[int, int]] = []
        self.stagings: list[SlotStaging] = []
        self.gathered_ids: list[weakref.ReferenceType[torch.Tensor]] = []
        self.contexts: list[Any] = []

    def allocate(self, slots: int, alignment: int, device: Any = None) -> SlotStaging:
        staging = SlotStaging(
            [(torch.Size([CHUNK_BYTES]), torch.uint8)],
            [[0]],
            torch.device("cpu"),
            slots,
            alignment,
        )
        self.stagings.append(staging)
        return staging

    def new_stream(self) -> FakeStream:
        self.next_handle += 1
        return FakeStream(self.next_handle, self.log)

    def cache_context(self, tags: MemoryTags = GDS) -> MagicMock:
        context = MagicMock()
        context.device = torch.device("cpu")
        context.stream = self.main
        context.max_batch_size = 4
        context.lmcache_tokens_per_chunk = CHUNK
        context.create_dma_stream.side_effect = self.new_stream
        context.allocate_dma_staging.side_effect = self.allocate
        manager = context.kv_layer_groups_manager
        manager.object_groups = [MagicMock(kernel_group_indices=[0])]
        manager.get_subchunk_sw_size_tokens.return_value = CHUNK
        context.calculate_num_blocks.side_effect = lambda tokens, group: (
            -(-tokens // CHUNK)
        )
        attach_dma_contexts(context, {OWNER: tags})
        self.contexts.append(context)
        return context


@pytest.fixture
def setup(monkeypatch: pytest.MonkeyPatch) -> Iterator[Setup]:
    log = Log()
    streams = LoggedStreams(log)
    streams.current = None
    use_fake_streams(monkeypatch, streams)
    monkeypatch.setattr(
        nvme_dma.platform_stream, "synchronize_device", streams.synchronize_device
    )
    monkeypatch.setattr(nvme_dma, "torch_dev", FakeDevice(streams))
    backend = FakeBackend()
    result = Setup(backend, streams, log)

    def ordered(*args: Any, **kwargs: Any) -> None:
        result.ordered.append(kwargs["chunk_range"])

    monkeypatch.setattr(dispatch, "run_staged_loop", ordered)
    monkeypatch.setattr(nvme_dma, "run_staged_loop", _make_steps(result))
    monkeypatch.setattr(gds_context, "create_backend", lambda name: backend)
    yield result
    # Before the slab goes: a pipeline thread may still use it.
    streams.release.set()
    streams.lost = False
    for context in result.contexts:
        get_dma_context(context, TransferEngine.NVME_DMA).close()
    gds_context.close_l1_gds_context(OWNER)
    assert not [t for t in threading.enumerate() if t.name == "nvme-dma-pipeline"]


def _start_slab(io_concurrency: int = 4) -> None:
    gds_context.initialize_l1_gds_context(
        OWNER, GdsL1Config("fake://slab", 1 << 26, io_concurrency=io_concurrency)
    )


def _make_steps(setup: Setup):
    """A staged loop of one chunk per step whose kernels copy between the KV
    tensor and the step's slot."""

    def run_staged_loop(
        cache_context,
        block_ids_gpu,
        memory_objs,
        object_group_id,
        batch_size,
        skip_first_n_tokens,
        direction,
        *,
        run_step,
        chunk_range,
    ) -> None:
        start, end = chunk_range
        if direction == H2D:
            start = max(start, skip_first_n_tokens // CHUNK)
        for index in range(start, end):
            obj = memory_objs[index]
            if obj is None:
                if direction == H2D:
                    raise ValueError("missing object")
                continue
            run_step(_step(setup, index, obj, block_ids_gpu, direction))

    return run_staged_loop


def _step(setup: Setup, index: int, obj, block_ids, direction) -> StepTransfer:
    def regions(staging) -> list[torch.Tensor]:
        return [staging.get_temp_object_group_buffer(0, 0)]

    def launch(staging, ids) -> None:
        region = staging.get_temp_object_group_buffer(0, 0)
        setup.log.events.append(("kernel", index, setup.streams.current.handle))
        if direction == H2D:
            setup.kv[index] = region
        else:
            setup.gathered_ids.extend(weakref.ref(group) for group in ids)
            region.copy_(setup.kv[index])

    return StepTransfer([obj], block_ids, regions, launch, direction)


def _objects(count: int, offset_step: int = 2 * PAGE) -> list[GDSMemoryObject]:
    objects = []
    for index in range(count):
        meta = MemoryObjMetadata(
            torch.Size([CHUNK_BYTES]), torch.uint8, index * offset_step, 2 * PAGE, 1
        )
        obj = GDSMemoryObject(meta)
        obj.set_l1_manager(OWNER)
        objects.append(obj)
    return objects


def _transfer(context, objects, direction, block_ids_host=None, skip=0) -> None:
    if block_ids_host is None:
        block_ids_host = [list(range(len(objects)))]
    transfer_kv_per_object_group(
        context,
        block_ids_gpu=[torch.arange(len(objects))],
        memory_objs=objects,
        object_group_id=0,
        batch_size=4,
        skip_first_n_tokens=skip,
        direction=direction,
        transfer_key="test",
        block_ids_host=block_ids_host,
    )


def _kernels(log: Log) -> list[tuple[int, int]]:
    return [(event[1], event[2]) for event in log.events if event[0] == "kernel"]


def _waits(log: Log, waiter: int) -> set[int]:
    return {e[2] for e in log.events if e[0] == "wait" and e[1] == waiter}


def test_a_run_round_trips_through_overlapped_slots(setup):
    """Six chunks stored and read back on four slot streams, never in order
    on the context's stream."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    setup.kv.copy_(torch.randint(0, 256, setup.kv.shape, dtype=torch.uint8))
    stored = setup.kv[:6].clone()
    _transfer(context, objects, D2H)
    setup.kv.zero_()
    _transfer(context, objects, H2D)
    assert torch.equal(setup.kv[:6], stored)
    assert setup.ordered == []
    # Chunk i on slot stream i % 4, the slots after the context's stream.
    slots = sorted({stream for _, stream in _kernels(setup.log)})
    assert len(slots) == 4 and MAIN not in slots
    assert [stream for _, stream in _kernels(setup.log)][:6] == [
        slots[i % 4] for i in range(6)
    ]
    assert all(_waits(setup.log, slot) == {MAIN} for slot in slots)


def test_a_read_is_copied_out_before_its_slot_is_reused_or_the_run_returns(setup):
    """Nothing is in flight when the run returns, so what the handler queues
    on the context's stream next needs no wait."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    _transfer(context, objects, D2H)
    setup.log.events.clear()
    _transfer(context, objects, H2D)
    events = setup.log.events
    scatters = [at for at, event in enumerate(events) if event[0] == "kernel"]
    assert len(scatters) == 6
    after = events[scatters[-1] + 1 :]
    drained = {event[1] for event in after if event[0] == "sync"}
    assert drained == {stream for _, stream in _kernels(setup.log)}


def test_a_read_is_checked_before_it_is_scattered(setup):
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    _transfer(context, objects, D2H)
    setup.log.events.clear()
    setup.backend.slab.short_by = 100
    setup.backend.slab.short_at = {objects[2].slab_offset}
    with pytest.raises(GdsIOError):
        _transfer(context, objects, H2D)
    assert [index for index, _ in _kernels(setup.log)] == [0, 1]
    # Every slot drained, so the slots are fit for the next run.
    setup.backend.slab.short_by = 0
    _transfer(context, objects, H2D)
    assert setup.ordered == []


def test_a_slot_that_cannot_be_drained_is_reported_and_never_used_again(setup):
    """Its DMA may still run: the caller must not signal completion, nothing
    may stage in the slots again, and close neither deregisters nor frees
    them."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    setup.streams.lost = True
    setup.streams.failing.add(102)
    with pytest.raises(UnconfirmedDMAError):
        _transfer(context, objects, H2D)
    setup.streams.failing.clear()
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    assert not nvme.maybe_execute_bulky_transfer(MagicMock())
    with pytest.raises(RuntimeError, match="slots"):
        nvme.run_step(_step(setup, 0, objects[0], [], H2D))
    calls = len(setup.backend.calls)
    nvme.close()
    assert setup.backend.calls[calls:] == []


@pytest.mark.parametrize("owner", ["another context", "the context's stream"])
def test_a_slot_stream_owned_elsewhere_turns_overlap_off(setup, owner):
    """A shared stream would mix two owners' transfers."""
    _start_slab()
    first = setup.cache_context()
    if owner == "another context":
        setup.next_handle = 100  # the same handles again
    else:
        setup.new_stream = lambda: setup.main  # type: ignore[method-assign]
    second = setup.cache_context()
    _transfer(second, _objects(2), H2D)
    assert setup.ordered == [(0, 2)]
    _transfer(first, _objects(2), D2H)
    assert setup.ordered == [(0, 2)]


def test_a_failed_stream_registration_leaves_nothing_registered(setup):
    _start_slab()
    setup.backend.failing_aligned.add(103)
    with pytest.raises(RuntimeError, match="registration failed"):
        setup.cache_context()
    calls = setup.backend.calls
    streams = [c[1] for c in calls if c[0] in ("aligned_stream", "stream")]
    assert sorted(streams) == [MAIN, 101, 102]
    assert sorted(c[1] for c in calls if c[0] == "deregister_stream") == sorted(streams)
    assert sorted(c[1] for c in calls if c[0] == "deregister_buffer") == sorted(
        c[1] for c in calls if c[0] == "buffer"
    )


def test_each_slot_is_registered_on_its_own(setup):
    """No registered region spans two slots, so two slot streams never
    transfer into one region."""
    _start_slab()
    setup.cache_context()
    (staging,) = setup.stagings
    assert [c[1] for c in setup.backend.calls if c[0] == "buffer"] == [
        staging.slot_buffer(slot).data_ptr() for slot in range(4)
    ]


@pytest.mark.parametrize(
    "case",
    [
        "overlap off",
        "aliased destinations",
        "no host block ids",
        "unaligned slab offset",
        "object of another size",
    ],
)
def test_a_run_that_cannot_overlap_is_staged_in_order(setup, case):
    """Declined before any I/O is submitted."""
    _start_slab(0 if case == "overlap off" else 4)
    context = setup.cache_context()
    objects = _objects(4)
    block_ids_host: list[list[int]] = [[0, 1, 2, 3]]
    if case == "aliased destinations":
        block_ids_host = [[0, 1, 1, 3]]
    elif case == "no host block ids":
        block_ids_host = []
    elif case == "unaligned slab offset":
        objects = _objects(4, offset_step=2 * PAGE + 512)
    elif case == "object of another size":
        meta = MemoryObjMetadata(torch.Size([100]), torch.uint8, 0, PAGE, 1)
        objects[3] = GDSMemoryObject(meta)
        objects[3].set_l1_manager(OWNER)
    _transfer(context, objects, H2D, block_ids_host=block_ids_host)
    assert setup.ordered == [(0, 4)]
    assert setup.backend.slab.submitted == []


def test_a_store_does_not_need_distinct_destinations(setup):
    """Gathers only read the KV cache, so they may share blocks."""
    _start_slab()
    context = setup.cache_context()
    _transfer(context, _objects(4), D2H, block_ids_host=[[0, 0, 0, 0]])
    assert setup.ordered == []


def test_the_ordered_path_stages_in_the_contexts_own_registered_slots(setup):
    _start_slab(0)
    context = setup.cache_context()
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    staged: list[Any] = []

    def regions(staging) -> list[torch.Tensor]:
        staged.append(staging)
        return [staging.get_temp_object_group_buffer(0, 0)]

    step = StepTransfer(_objects(1), [], regions, lambda staging, ids: None, D2H)
    setup.streams.current = setup.main
    nvme.run_step(step)
    (staging,) = staged
    assert isinstance(staging, SlotStaging) and staging is not context
    assert staging.buffer.data_ptr() % (64 * 1024) == 0
    assert ("buffer", staging.buffer.data_ptr()) in setup.backend.calls
    assert ("stream", MAIN) in setup.backend.calls


def test_without_a_slab_the_context_holds_nothing(setup):
    context = setup.cache_context()
    context.allocate_dma_staging.assert_not_called()
    context.create_dma_stream.assert_not_called()
    get_dma_context(context, TransferEngine.NVME_DMA).close()


def test_close_releases_the_slot_streams_then_the_slots(setup):
    _start_slab()
    context = setup.cache_context()
    staging_ptrs = [c[1] for c in setup.backend.calls if c[0] == "buffer"]
    get_dma_context(context, TransferEngine.NVME_DMA).close()
    released = [c for c in setup.backend.calls if c[0].startswith("deregister")]
    assert released[:4] == [("deregister_stream", h) for h in range(101, 105)]
    assert [c[1] for c in released if c[0] == "deregister_buffer"] == staging_ptrs
    assert released[4:].count(("deregister_stream", MAIN)) == 1


class Borrower:
    """A fake borrower of files filled with one value; a read or a kernel
    event stays pending while its step is in stalled."""

    def __init__(self, setup: Setup, monkeypatch: pytest.MonkeyPatch) -> None:
        self.stalled: set[int] = set()
        self.reads: list[int] = []
        self._setup = setup
        self._step = 0
        setup.streams.current = setup.main
        monkeypatch.setattr(nvme_dma, "READ_TIMEOUT_S", 0.01)
        monkeypatch.setattr(nvme_dma, "get_device_spec", lambda t: MagicMock())
        monkeypatch.setattr(
            nvme_dma.platform_stream,
            "record_completion_event",
            lambda *a: SimpleNamespace(is_complete=self._ready(-self._step)),
        )
        self.dma = get_dma_context(setup.cache_context(FILES), TransferEngine.NVME_DMA)

    def _ready(self, step: int):
        return lambda: step not in self.stalled

    def _read_many(self, region_id, targets):
        self.reads.append(self._step)
        for obj, offset in targets:
            ctypes.memset(region_id + offset, obj.meta.address, obj.get_size())
        ready = self._ready(self._step)
        return SimpleNamespace(is_finished=ready, succeeded=lambda: True)

    def run(self, step: int, size: int = CHUNK_BYTES) -> None:
        """Read a file of step into KV row step."""
        self._step = step
        meta = MemoryObjMetadata(torch.Size([size]), torch.uint8, 0, size, 0)
        obj = BorrowedMemoryObj(meta)
        lease = (lambda: True, lambda: None)
        obj.bind(lease, read_many=self._read_many, address=step, source="file://x")
        self.dma.run_step(_step(self._setup, step, obj, torch.arange(1), H2D))


def test_borrowed_files_are_read_into_host_slots_then_copied(setup, monkeypatch):
    borrower = Borrower(setup, monkeypatch)
    for step in (1, 2, 3):
        borrower.run(step)
    borrower.dma.close()
    assert setup.kv[1:4, [0, -1]].tolist() == [[1, 1], [2, 2], [3, 3]]
    with pytest.raises(ValueError):
        Borrower(setup, monkeypatch).run(4, size=CHUNK_BYTES + 1)


@pytest.mark.parametrize("pending", [2, -2], ids=["read", "kernels"])
def test_host_slots_in_use_are_neither_reused_nor_freed(setup, monkeypatch, pending):
    """Step 2's read, or its kernels, never finish: step 4 may not read into
    the same slots, and close keeps them."""
    monkeypatch.setattr(nvme_dma, "_abandoned_slots", [])
    borrower = Borrower(setup, monkeypatch)
    borrower.stalled = {pending}
    borrower.run(1)
    if pending > 0:
        with pytest.raises(RuntimeError):
            borrower.run(2)
    else:
        borrower.run(2)
    borrower.run(3)
    with pytest.raises(RuntimeError):
        borrower.run(4)
    assert borrower.reads == [1, 2, 3]
    borrower.dma.close()
    assert len(nvme_dma._abandoned_slots) == 1


# ------------------------------------------------------------------ #
#  Inside retrieve_dma_contexts: the handler only queues
# ------------------------------------------------------------------ #


class Flushed:
    """What a flush reported, and a wait for it."""

    def __init__(self) -> None:
        self.outcomes: list[DMAFlushResult] = []
        self.thread: threading.Thread | None = None
        self._done = threading.Event()

    def __call__(self, outcome: DMAFlushResult) -> None:
        self.outcomes.append(outcome)
        self.thread = threading.current_thread()
        self._done.set()

    def wait(self) -> DMAFlushResult:
        assert self._done.wait(WAIT_S), "the flush never reported"
        (outcome,) = self.outcomes
        return outcome


def _stored(setup: Setup, context, objects) -> torch.Tensor:
    """Store random chunks; return them and clear the KV tensor and log."""
    setup.kv.copy_(torch.randint(0, 256, setup.kv.shape, dtype=torch.uint8))
    stored = setup.kv[: len(objects)].clone()
    _transfer(context, objects, D2H)
    setup.kv.zero_()
    setup.log.events.clear()
    return stored


def test_a_queued_run_returns_before_its_io_and_the_flush_reports_after(setup):
    """The handler does not wait for a read. The flush reports on another
    thread once every scatter is queued: the host does not wait for them,
    the cache context's stream does."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    stored = _stored(setup, context, objects)
    setup.streams.held = {101, 102, 103, 104}
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.OK, flushed)
    # Both calls returned with the first read still undrained.
    assert setup.streams.waiting.wait(WAIT_S)
    assert flushed.outcomes == [] and _kernels(setup.log) == []
    setup.streams.release.set()
    assert flushed.wait() is DMAFlushResult.OK
    assert flushed.thread is not threading.current_thread()
    assert torch.equal(setup.kv[:6], stored)
    events = setup.log.events
    # One drain per read, none for a scatter.
    assert len([e for e in events if e[0] == "sync"]) == 6
    assert _waits(setup.log, MAIN) == {101, 102, 103, 104}
    last_scatter = max(at for at, e in enumerate(events) if e[0] == "kernel")
    joins = [at for at, e in enumerate(events) if e[:2] == ("wait", MAIN)]
    assert min(joins) > last_scatter


def test_a_queued_short_read_fails_the_request_with_nothing_scattered_after(setup):
    """The flush reports FAILED after every slot drained; the next request
    overlaps again."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    _stored(setup, context, objects)
    setup.backend.slab.short_by = 100
    setup.backend.slab.short_at = {objects[2].slab_offset}
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.OK, flushed)
    assert flushed.wait() is DMAFlushResult.FAILED
    assert [index for index, _ in _kernels(setup.log)] == [0, 1]
    setup.backend.slab.short_by = 0
    again = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.OK, again)
    assert again.wait() is DMAFlushResult.OK
    assert setup.ordered == []


def test_a_queued_run_whose_slot_cannot_be_drained_completes_behind_it(setup):
    """The request fails with the cache context's stream waiting for that
    slot stream, so its completion event cannot signal before the DMA ran.
    Nothing stages in the slots again and close neither deregisters nor
    frees them."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    setup.streams.lost = True
    setup.streams.failing.add(102)
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.OK, flushed)
    assert flushed.wait() is DMAFlushResult.FAILED
    assert 102 in _waits(setup.log, MAIN)
    setup.streams.failing.clear()
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    assert not nvme.maybe_execute_bulky_transfer(MagicMock())
    with pytest.raises(RuntimeError, match="slots"):
        nvme.run_step(_step(setup, 0, objects[0], [], H2D))
    calls = len(setup.backend.calls)
    nvme.close()
    assert setup.backend.calls[calls:] == []


def test_an_undrained_slot_that_cannot_be_waited_for_is_unconfirmed(setup):
    """No event orders the completion behind its DMA."""
    _start_slab()
    context = setup.cache_context()
    setup.streams.lost = True
    setup.streams.failing.add(102)
    setup.log.unrecordable.add(102)
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, _objects(6), H2D)
        contexts.flush(DMAFlushResult.OK, flushed)
    assert flushed.wait() is DMAFlushResult.UNCONFIRMED


def test_an_undrained_slot_is_failed_once_the_device_synchronized(setup):
    """Nothing can write the blocks after it, so the engine may have them
    back. The slots are still never used again."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    setup.streams.failing.add(102)
    setup.log.unrecordable.add(102)
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.OK, flushed)
    assert flushed.wait() is DMAFlushResult.FAILED
    assert ("device_sync",) in setup.log.events
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    assert not nvme.maybe_execute_bulky_transfer(MagicMock())
    with pytest.raises(RuntimeError, match="slots"):
        nvme.run_step(_step(setup, 0, objects[0], [], H2D))


def test_a_waited_run_fails_plainly_once_the_device_synchronized(setup):
    _start_slab()
    context = setup.cache_context()
    setup.streams.failing.add(102)
    with pytest.raises(RuntimeError, match="synchronize failed"):
        _transfer(context, _objects(6), H2D)


@pytest.mark.parametrize(
    "lost, outcome",
    [(True, DMAFlushResult.UNCONFIRMED), (False, DMAFlushResult.FAILED)],
)
def test_a_completion_that_cannot_wait_for_the_scatters(setup, lost, outcome):
    """It is unconfirmed only if the device cannot be synchronized either."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    _stored(setup, context, objects)
    setup.log.unwaiting.add(MAIN)
    setup.streams.lost = lost
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.OK, flushed)
    assert flushed.wait() is outcome


def test_a_scattered_chunk_keeps_its_block_ids_until_the_scatter_ran(setup):
    """The flush reported, but the scatters are still queued."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(2)
    _stored(setup, context, objects)
    setup.log.unfinished = {101, 102, 103, 104}
    seen: list[weakref.ReferenceType[torch.Tensor]] = []
    step = nvme_dma.run_staged_loop

    def run_staged_loop(*args, run_step, **kwargs) -> None:
        def kept(transfer: StepTransfer) -> None:
            launch = transfer.launch_kernels

            def logged(staging, ids) -> None:
                seen.extend(weakref.ref(group) for group in ids)
                launch(staging, ids)

            transfer.launch_kernels = logged
            run_step(transfer)

        step(*args, run_step=kept, **kwargs)

    nvme_dma.run_staged_loop = run_staged_loop
    try:
        flushed = Flushed()
        with retrieve_dma_contexts() as contexts:
            _transfer(context, objects, H2D)
            contexts.flush(DMAFlushResult.OK, flushed)
        assert flushed.wait() is DMAFlushResult.OK
        # The pipeline thread moves on to the next request.
        after = Flushed()
        with retrieve_dma_contexts() as contexts:
            _transfer(context, objects, H2D)
            contexts.flush(DMAFlushResult.OK, after)
        assert after.wait() is DMAFlushResult.OK
    finally:
        nvme_dma.run_staged_loop = step
    gc.collect()
    assert len(seen) == 4 and all(ref() is not None for ref in seen)


def test_a_retrieve_after_an_undrained_slot_has_nothing_in_flight(setup):
    """It never used the slots, so it fails with its read locks released
    and its completion waits for no slot stream."""
    _start_slab()
    context = setup.cache_context()
    setup.streams.lost = True
    setup.streams.failing.add(102)
    with pytest.raises(UnconfirmedDMAError):
        _transfer(context, _objects(6), H2D)
    setup.streams.failing.clear()
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        contexts.get(TransferEngine.NVME_DMA, lambda: nvme)
        contexts.flush(DMAFlushResult.FAILED, flushed)
    assert flushed.wait() is DMAFlushResult.FAILED
    assert _waits(setup.log, MAIN) == set()


def test_the_runs_of_one_request_share_the_slots(setup):
    """A later run's chunks take slots as they free up; one flush covers
    every run."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(8)
    stored = _stored(setup, context, objects)
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects[:3], H2D)
        _transfer(context, [None] * 3 + objects[3:], H2D, skip=3 * CHUNK)
        contexts.flush(DMAFlushResult.OK, flushed)
    assert flushed.wait() is DMAFlushResult.OK
    assert torch.equal(setup.kv, stored)
    slots = [stream for _, stream in _kernels(setup.log)]
    assert len(set(slots)) == 4 and MAIN not in slots


def _queue_two_requests(
    setup: Setup, context, objects, each: int = 2
) -> tuple[Flushed, Flushed]:
    """each chunks per request: the first request on the first slot streams.

    Both are queued while the pipeline thread is kept busy, so it finds the
    second request queued when it gets to the first one's chunks."""
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    busy, go_on = threading.Event(), threading.Event()

    def keep_busy(outcome: DMAFlushResult) -> None:
        busy.set()
        assert go_on.wait(WAIT_S)

    with retrieve_dma_contexts() as contexts:
        contexts.get(TransferEngine.NVME_DMA, lambda: nvme)
        contexts.flush(DMAFlushResult.OK, keep_busy)
    assert busy.wait(WAIT_S)
    first, second = Flushed(), Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects[:each], H2D)
        contexts.flush(DMAFlushResult.OK, first)
    with retrieve_dma_contexts() as contexts:
        _transfer(context, [None] * each + objects[each:], H2D, skip=each * CHUNK)
        contexts.flush(DMAFlushResult.OK, second)
    go_on.set()
    return first, second


def test_the_next_request_starts_while_the_previous_one_is_in_the_slots(setup):
    """Its chunks take the free slots; each request reports for itself."""
    _start_slab()
    context = setup.cache_context()
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    assert nvme.requests_may_overlap()
    objects = _objects(4)
    stored = _stored(setup, context, objects)
    setup.streams.held = {101, 102}
    first, second = _queue_two_requests(setup, context, objects)
    assert setup.streams.waiting.wait(WAIT_S)
    assert first.outcomes == []
    assert _waits(setup.log, 103) == {MAIN} and _waits(setup.log, 104) == {MAIN}
    setup.streams.release.set()
    assert first.wait() is DMAFlushResult.OK and second.wait() is DMAFlushResult.OK
    assert torch.equal(setup.kv[:4], stored)


def test_a_failed_read_fails_every_request_with_a_chunk_in_the_slots(setup):
    """The slots are drained, so the next request's reads are lost with it:
    nothing of either is scattered. The request after them overlaps again."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(4)
    _stored(setup, context, objects)
    setup.backend.slab.short_by = 100
    setup.backend.slab.short_at = {objects[0].slab_offset}
    setup.streams.held = {101, 102}
    first, second = _queue_two_requests(setup, context, objects)
    assert setup.streams.waiting.wait(WAIT_S)
    setup.streams.release.set()
    assert first.wait() is DMAFlushResult.FAILED
    assert second.wait() is DMAFlushResult.FAILED
    assert _kernels(setup.log) == []
    setup.backend.slab.short_by = 0
    setup.streams.held = set()
    again = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.OK, again)
    assert again.wait() is DMAFlushResult.OK
    assert setup.ordered == []


def test_a_failed_read_does_not_fail_a_request_with_nothing_in_the_slots(setup):
    """One slot: the next request finds the failed chunk in it. The slot
    drained and the request lost nothing, so it runs."""
    _start_slab(1)
    context = setup.cache_context()
    objects = _objects(2)
    stored = _stored(setup, context, objects)
    setup.backend.slab.short_by = 100
    setup.backend.slab.short_at = {objects[0].slab_offset}
    first, second = _queue_two_requests(setup, context, objects, each=1)
    assert first.wait() is DMAFlushResult.FAILED
    assert second.wait() is DMAFlushResult.OK
    assert torch.equal(setup.kv[1], stored[1])
    assert [index for index, _ in _kernels(setup.log)] == [1]


def test_a_transfer_during_close_is_refused(setup):
    """The pipeline thread still uses the slots while close waits for it:
    a step must not stage in them beside it, nor after close."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(4)
    _stored(setup, context, objects)
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    setup.streams.held = {101, 102, 103, 104}
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.OK, flushed)
    assert setup.streams.waiting.wait(WAIT_S)
    closing = threading.Thread(target=nvme.close, daemon=True)
    closing.start()
    closing.join(0.2)
    assert closing.is_alive()
    setup.streams.current = setup.main
    step = _step(setup, 0, objects[0], [], D2H)
    with pytest.raises(RuntimeError, match="closed"):
        nvme.run_step(step)
    setup.streams.release.set()
    closing.join(WAIT_S)
    assert not closing.is_alive()
    assert flushed.wait() is DMAFlushResult.OK
    with pytest.raises(RuntimeError, match="closed"):
        nvme.run_step(step)
    assert [index for index, _ in _kernels(setup.log)] == [0, 1, 2, 3]


def test_settling_returns_once_the_queued_scatters_ran(setup):
    """What the handler queues next on another stream may write the same
    blocks: it must come after them."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(4)
    stored = _stored(setup, context, objects)
    setup.streams.held = {101, 102, 103, 104}
    flushed = Flushed()
    settled: list[int] = []

    def retrieve() -> None:
        with retrieve_dma_contexts() as contexts:
            _transfer(context, objects, H2D)
            contexts.settle()
            settled.append(len(_kernels(setup.log)))
            contexts.flush(DMAFlushResult.OK, flushed)

    thread = threading.Thread(target=retrieve, daemon=True)
    thread.start()
    assert setup.streams.waiting.wait(WAIT_S)
    thread.join(0.2)
    assert thread.is_alive() and settled == []
    setup.streams.release.set()
    assert flushed.wait() is DMAFlushResult.OK
    assert settled == [4]
    assert torch.equal(setup.kv[:4], stored)


def test_a_context_that_never_transferred_runs_no_thread(setup):
    """A registration that fails after the contexts are built closes
    nothing: it must not leave a thread behind."""
    _start_slab()
    setup.cache_context()
    assert not [t for t in threading.enumerate() if t.name == "nvme-dma-pipeline"]


def test_a_queued_run_keeps_its_own_block_ids(setup, monkeypatch):
    """The cache context restages its block id buffer while the run waits."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(2)
    _stored(setup, context, objects)
    seen: list[list[int]] = []

    def run_staged_loop(
        cache_context, block_ids_gpu, memory_objs, *args, run_step, chunk_range
    ) -> None:
        for index in range(*chunk_range):
            step = _step(setup, index, memory_objs[index], block_ids_gpu, H2D)
            launch = step.launch_kernels

            def logged(staging, ids, launch=launch) -> None:
                seen.append(ids[0].tolist())
                launch(staging, ids)

            step.launch_kernels = logged
            run_step(step)

    monkeypatch.setattr(nvme_dma, "run_staged_loop", run_staged_loop)
    setup.streams.held = {101, 102, 103, 104}
    block_ids = torch.tensor([7, 8])
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        transfer_kv_per_object_group(
            context,
            block_ids_gpu=[block_ids],
            memory_objs=objects,
            object_group_id=0,
            batch_size=4,
            skip_first_n_tokens=0,
            direction=H2D,
            transfer_key="test",
            block_ids_host=[[7, 8]],
        )
        contexts.flush(DMAFlushResult.OK, flushed)
    assert setup.streams.waiting.wait(WAIT_S)
    block_ids.fill_(-1)
    setup.streams.release.set()
    assert flushed.wait() is DMAFlushResult.OK
    assert seen == [[7, 8], [7, 8]]


def test_the_slots_wait_for_the_copies_of_the_block_ids_too(setup, monkeypatch):
    """The copies are queued on the cache context's stream, so the event the
    slots wait for is recorded after them."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(2)
    _stored(setup, context, objects)
    order: list[str] = []
    clone = torch.Tensor.clone
    record = FakeStream.record_event

    def logged_clone(tensor: torch.Tensor) -> torch.Tensor:
        order.append("copy")
        return clone(tensor)

    def logged_record(stream: FakeStream) -> FakeEvent:
        order.append("record")
        return record(stream)

    monkeypatch.setattr(torch.Tensor, "clone", logged_clone)
    monkeypatch.setattr(FakeStream, "record_event", logged_record)
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        queued = list(order)
        contexts.flush(DMAFlushResult.OK, flushed)
    assert flushed.wait() is DMAFlushResult.OK
    assert queued == ["copy", "record"]


def test_an_ordered_step_waits_for_the_slots_it_stages_in(setup):
    """It uses the same slots, so it runs once the queued run left them, on
    the cache context's stream."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(4)
    _stored(setup, context, objects)
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    ran: list[tuple[int, list[tuple[Any, ...]]]] = []

    def launch(staging, ids) -> None:
        ran.append((setup.streams.current.handle, list(setup.log.events)))

    ordered = StepTransfer(
        _objects(1),
        [],
        lambda staging: [staging.get_temp_object_group_buffer(0, 0)],
        launch,
        D2H,
    )
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.get(TransferEngine.NVME_DMA, lambda: nvme).run_step(ordered)
        # In order with what the handler queues next elsewhere.
        assert len(ran) == 1
        contexts.flush(DMAFlushResult.OK, flushed)
    assert flushed.wait() is DMAFlushResult.OK
    ((stream, before),) = ran
    assert stream == MAIN
    assert [index for index, _ in _kernels(setup.log)] == [0, 1, 2, 3]
    assert len([event for event in before if event[0] == "kernel"]) == 4


def test_a_slot_waits_only_for_what_was_queued_before_its_run(setup):
    """The next request's work on the cache context's stream, queued while
    the run waited, does not hold the run's reads back."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    _stored(setup, context, objects)
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.OK, flushed)
    assert flushed.wait() is DMAFlushResult.OK
    waits = [e for e in setup.log.events if e[0] == "wait" and e[1] != MAIN]
    assert {event[2] for event in waits} == {MAIN}
    assert {event[3] for event in waits} == {threading.current_thread()}


def test_a_run_whose_blocks_another_chunk_writes_is_not_left_queued(setup):
    """The handler queues that chunk next, on another stream: the run's
    scatters must be done first, or they overwrite it."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(3)
    _stored(setup, context, objects)
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    transfer = BulkyTransfer(
        memory_objs=objects,
        object_group_id=0,
        chunk_range=(0, 2),
        skip_first_n_tokens=0,
        direction=H2D,
        batch_size=4,
        transfer_key="test",
        block_ids_gpu=[torch.arange(3)],
        block_ids_host=[[0, 1, 1]],
    )
    setup.streams.held = {101, 102}
    flushed = Flushed()

    def retrieve() -> None:
        with retrieve_dma_contexts() as contexts:
            run = contexts.get(TransferEngine.NVME_DMA, lambda: nvme)
            assert run.maybe_execute_bulky_transfer(transfer)
            assert [index for index, _ in _kernels(setup.log)] == [0, 1]
            contexts.flush(DMAFlushResult.OK, flushed)

    thread = threading.Thread(target=retrieve, daemon=True)
    thread.start()
    assert setup.streams.waiting.wait(WAIT_S)
    thread.join(0.2)
    assert thread.is_alive(), "the run was left queued"
    setup.streams.release.set()
    assert flushed.wait() is DMAFlushResult.OK


def test_an_undrained_slot_keeps_the_block_ids_its_kernels_read(setup):
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    setup.streams.lost = True
    setup.streams.failing.add(102)
    flushed = Flushed()
    block_ids = [torch.arange(6)]
    with retrieve_dma_contexts() as contexts:
        transfer_kv_per_object_group(
            context,
            block_ids_gpu=block_ids,
            memory_objs=objects,
            object_group_id=0,
            batch_size=4,
            skip_first_n_tokens=0,
            direction=D2H,
            transfer_key="test",
            block_ids_host=[list(range(6))],
        )
        contexts.flush(DMAFlushResult.OK, flushed)
    assert flushed.wait() is DMAFlushResult.FAILED
    get_dma_context(context, TransferEngine.NVME_DMA).close()
    gc.collect()
    queued = [ref() for ref in setup.gathered_ids]
    assert queued and all(ids is not None for ids in queued)


def test_a_waited_run_on_an_undrained_slot_does_not_read_restaged_block_ids(setup):
    """The caller gets the error and the next request restages the cache
    context's block id buffer, while a kernel may still read the run's ids."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    setup.streams.lost = True
    setup.streams.failing.add(102)
    block_ids = torch.arange(6)
    with pytest.raises(UnconfirmedDMAError):
        transfer_kv_per_object_group(
            context,
            block_ids_gpu=[block_ids],
            memory_objs=objects,
            object_group_id=0,
            batch_size=4,
            skip_first_n_tokens=0,
            direction=D2H,
            transfer_key="test",
            block_ids_host=[list(range(6))],
        )
    block_ids.fill_(-1)
    gc.collect()
    launched = [ref() for ref in setup.gathered_ids]
    assert launched
    for ids in launched:
        assert ids is not None and ids.tolist() == list(range(6))


def test_a_failed_handler_still_waits_for_what_it_queued(setup):
    """The request failed elsewhere, but its locks are released only once
    the queued run is out of the slots."""
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    _stored(setup, context, objects)
    setup.streams.held = {101, 102, 103, 104}
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.FAILED, flushed)
    assert setup.streams.waiting.wait(WAIT_S)
    assert flushed.outcomes == []
    setup.streams.release.set()
    assert flushed.wait() is DMAFlushResult.FAILED


def test_close_finishes_what_is_queued_before_it_releases_the_slots(setup):
    _start_slab()
    context = setup.cache_context()
    objects = _objects(6)
    stored = _stored(setup, context, objects)
    flushed = Flushed()
    with retrieve_dma_contexts() as contexts:
        _transfer(context, objects, H2D)
        contexts.flush(DMAFlushResult.OK, flushed)
    get_dma_context(context, TransferEngine.NVME_DMA).close()
    assert flushed.outcomes == [DMAFlushResult.OK]
    assert torch.equal(setup.kv[:6], stored)
    released = [c[0] for c in setup.backend.calls if c[0].startswith("deregister")]
    assert released.count("deregister_buffer") == 4


def test_a_transfer_that_loses_to_close_fails_and_does_not_wait(setup, monkeypatch):
    """Close ran between the transfer finding the pipeline and queuing on it."""
    _start_slab()
    context = setup.cache_context()
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)

    def close_first() -> None:
        # Called once the run is ready to queue.
        nvme.close()

    monkeypatch.setattr(nvme_dma, "current_dma_contexts", close_first)
    done: list[BaseException] = []

    def store() -> None:
        try:
            _transfer(context, _objects(6), D2H)
        except RuntimeError as error:
            done.append(error)

    thread = threading.Thread(target=store, daemon=True)
    thread.start()
    thread.join(WAIT_S)
    assert not thread.is_alive(), "the store waits for a closed pipeline"
    assert "closed" in str(done[0])


def test_without_slot_streams_requests_do_not_overlap(setup):
    """The flush reports at once."""
    _start_slab(0)
    context = setup.cache_context()
    nvme = get_dma_context(context, TransferEngine.NVME_DMA)
    assert not nvme.requests_may_overlap()
    outcomes: list[DMAFlushResult] = []
    with retrieve_dma_contexts() as contexts:
        contexts.get(TransferEngine.NVME_DMA, lambda: nvme)
        contexts.flush(DMAFlushResult.OK, outcomes.append)
    assert outcomes == [DMAFlushResult.OK]
