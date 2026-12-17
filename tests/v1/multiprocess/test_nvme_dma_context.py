# SPDX-License-Identifier: Apache-2.0
"""The NVMe DMA context: its own registered staging slots, and runs of
aligned GDS transfers overlapped on slot streams (from #5701).

Everything runs on the CPU: the GDS backend, the slab file and the streams
are fakes, and a step's kernels copy between a KV tensor and its slot."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
import ctypes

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
from lmcache.v1.multiprocess.object_group_transfer.api import StepTransfer
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    UnconfirmedDMAError,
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


class FakeStream:
    """A stream that logs what it waits on."""

    def __init__(self, handle: int, log: "Log") -> None:
        self.handle = handle
        self._log = log

    def wait_stream(self, other: "FakeStream") -> None:
        self._log.events.append(("wait", self.handle, other.handle))


class Log:
    def __init__(self) -> None:
        self.events: list[tuple[Any, ...]] = []


class LoggedStreams(Streams):
    """Fake streams whose drains show up in the log, between the kernels."""

    def __init__(self, log: Log) -> None:
        super().__init__()
        self._log = log

    def synchronize(self, device: object, stream: Any) -> None:
        super().synchronize(device, stream)
        self._log.events.append(("sync", stream.handle))


class FakeDevice:
    """Stands in for torch_dev: switching streams moves the fake current one."""

    def __init__(self, streams: Streams) -> None:
        self._streams = streams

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
        return attach_dma_contexts(context, {OWNER: tags})


@pytest.fixture
def setup(monkeypatch: pytest.MonkeyPatch) -> Iterator[Setup]:
    log = Log()
    streams = LoggedStreams(log)
    streams.current = None
    use_fake_streams(monkeypatch, streams)
    monkeypatch.setattr(nvme_dma, "torch_dev", FakeDevice(streams))
    backend = FakeBackend()
    result = Setup(backend, streams, log)

    def ordered(*args: Any, **kwargs: Any) -> None:
        result.ordered.append(kwargs["chunk_range"])

    monkeypatch.setattr(dispatch, "run_staged_loop", ordered)
    monkeypatch.setattr(nvme_dma, "run_staged_loop", _make_steps(result))
    monkeypatch.setattr(gds_context, "create_backend", lambda name: backend)
    yield result
    gds_context.close_l1_gds_context(OWNER)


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
    events = [event for event in setup.log.events if event[0] != "wait"]
    scatters = [at for at, event in enumerate(events) if event[0] == "kernel"]
    assert len(scatters) == 6
    for at in scatters:
        assert events[at + 1] == ("sync", events[at][2])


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
