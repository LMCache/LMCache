# SPDX-License-Identifier: Apache-2.0
"""NicDmaContext: a retrieve's borrowed objects are read from their peers
into the context's own slots, and scattered only after the reads landed."""

# Standard
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import Any, Callable, Iterator
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.multiprocess.affinity_pool import AffinityThreadPool
from lmcache.v1.multiprocess.object_group_transfer import nic_dma
from lmcache.v1.multiprocess.object_group_transfer.api import StepTransfer
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    retrieve_dma_contexts,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import TransferEngine
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import (
    NicDmaContext,
    NicDmaEngine,
)
from tests.v1.multiprocess.nic_dma_test_utils import (
    CHUNK_BYTES,
    D2H,
    FakeCacheContext,
    FakeKernelEvent,
    FakeTransport,
    chunk_step,
    kernels,
    payload_of,
    spanning_step,
    wait_until,
)

_WORKER = "nic-test-0"
_NIC_STREAM = "nic-stream"
# Long enough for the watcher to act on a state it must not act on.
_SETTLE_S = 0.05


def _disjoint(*span_lists: list[tuple[int, int]]) -> bool:
    spans = sorted(span for spans in span_lists for span in spans)
    return all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))


@pytest.fixture
def nic(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """A NIC context with four slots, at most two per wave, on a fake peer.

    retrieve(*steps) runs them and the flush on the affinity worker and
    returns the list its on_done appends (succeeded, thread name) to.
    events are the kernel events, recorded on the NIC stream; log also
    holds every event record, stream wait and stream switch.
    """
    log: list[Any] = []
    events: list[FakeKernelEvent] = []
    transport = FakeTransport(log)

    def record_completion_event(device: object, stream: object) -> FakeKernelEvent:
        event = FakeKernelEvent(stream, log)
        log.append(("record", event, stream))
        if stream == _NIC_STREAM:
            events.append(event)
        return event

    @contextmanager
    def on_stream(stream: object) -> Iterator[None]:
        log.append(("on", stream))
        yield

    monkeypatch.setattr(nic_dma, "get_transfer_channel_context", lambda: transport)
    monkeypatch.setattr(nic_dma, "record_completion_event", record_completion_event)
    monkeypatch.setattr(nic_dma.torch_dev, "stream", on_stream)
    monkeypatch.setattr(nic_dma.torch_dev, "device", lambda device: nullcontext())
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    engine = NicDmaEngine()
    cache_context = FakeCacheContext(max_batch_size=2)
    context = NicDmaContext(engine, cache_context)  # type: ignore[arg-type]
    pool = AffinityThreadPool(1, thread_name_prefix="nic-test")

    def on_worker(task: Callable[[], Any]) -> Any:
        return pool.submit(task, affinity_key=1).result(timeout=5)

    def retrieve(
        *steps: StepTransfer,
        transfers_ran: bool = True,
        before_flush: Callable[[], None] = lambda: None,
    ) -> list[tuple[bool, str]]:
        done: list[tuple[bool, str]] = []

        def task() -> None:
            with retrieve_dma_contexts() as contexts:
                for step in steps:
                    contexts.get(TransferEngine.NIC_DMA, lambda: context).run_step(step)
                before_flush()
                contexts.flush(
                    transfers_ran,
                    lambda ok: done.append((ok, threading.current_thread().name)),
                )

        on_worker(task)
        return done

    yield SimpleNamespace(
        log=log,
        events=events,
        transport=transport,
        cache_context=cache_context,
        context=context,
        on_worker=on_worker,
        retrieve=retrieve,
    )
    for read in transport.reads:
        if not read.is_finished():
            read.finish(False)
    for event in events:
        event.complete = True
    context.close()
    pool.shutdown()


def test_objects_are_read_once_per_source_and_scattered_after_they_landed(nic) -> None:
    """One read per peer into the registered slots; the kernels are queued
    on the affinity worker once every read finished, then the flush
    reports."""
    a, b = nic.transport.borrowed("peer-a"), nic.transport.borrowed("peer-b")
    done = nic.retrieve(chunk_step([a, b], nic.log))
    reads = nic.transport.wait_for_reads(2)
    (region,) = nic.transport.regions
    assert [entry[1:] for entry in nic.log if entry[0] == "read"] == [
        (region, ["peer-a"]),
        (region, ["peer-b"]),
    ]
    assert [[obj for obj, _ in read.targets] for read in reads] == [[a], [b]]
    assert _disjoint(reads[0].spans, reads[1].spans)

    reads[0].finish(True)
    time.sleep(_SETTLE_S)
    assert kernels(nic.log) == [] and done == []

    reads[1].finish(True)
    wait_until(lambda: bool(done))
    assert done == [(True, _WORKER)]
    assert kernels(nic.log) == [
        ("kernels", _WORKER, [payload_of(a), payload_of(b)], [[0, 1]])
    ]


def test_a_wave_takes_at_most_half_the_slots_reused_after_its_kernels(
    nic,
) -> None:
    """Two waves read at once. The third waits for the first wave's kernels
    to finish, not only to be queued."""
    objs = [nic.transport.borrowed() for _ in range(6)]
    steps = [chunk_step(objs[i : i + 2], nic.log) for i in (0, 2, 4)]
    done = nic.retrieve(*steps)
    reads = nic.transport.wait_for_reads(2)
    assert _disjoint(reads[0].spans, reads[1].spans)

    reads[0].finish(True)
    wait_until(lambda: len(kernels(nic.log)) == 1)
    time.sleep(_SETTLE_S)
    assert len(nic.transport.reads) == 2

    nic.events[0].complete = True
    reads = nic.transport.wait_for_reads(3)
    assert not reads[1].is_finished()
    assert _disjoint(reads[1].spans, reads[2].spans)
    assert done == []

    reads[1].finish(True)
    reads[2].finish(True)
    wait_until(lambda: bool(done))
    assert done == [(True, _WORKER)]
    assert sorted(entry[2] for entry in kernels(nic.log)) == sorted(
        [payload_of(o) for o in objs[i : i + 2]] for i in (0, 2, 4)
    )


def test_a_skipped_chunk_takes_no_slot(nic) -> None:
    """The kernels skip a batch's leading chunks, so only its objects are
    read; each lands where the kernel looks for its chunk."""
    objs = [nic.transport.borrowed() for _ in range(2)]
    done = nic.retrieve(chunk_step(objs, nic.log, skipped=1))
    (read,) = nic.transport.wait_for_reads(1)
    read.finish(True)
    wait_until(lambda: bool(done))
    assert kernels(nic.log)[0][2] == [payload_of(obj) for obj in objs]


def test_block_ids_are_those_of_the_step_when_it_was_kept(nic) -> None:
    """A later transfer of the same retrieve restages the block id buffer."""
    ids = torch.tensor([5, 6])
    objs = [nic.transport.borrowed() for _ in range(2)]
    done = nic.retrieve(
        chunk_step(objs, nic.log, block_ids=[ids]), before_flush=lambda: ids.fill_(99)
    )
    nic.transport.wait_for_reads(1)[0].finish(True)
    wait_until(lambda: bool(done))
    assert kernels(nic.log)[0][3] == [[5, 6]]


def test_a_failed_read_fails_the_retrieve_and_stops_reading(nic) -> None:
    """Later waves are not read, and a wave that lands after the failure is
    not scattered."""
    objs = [nic.transport.borrowed() for _ in range(6)]
    done = nic.retrieve(*(chunk_step(objs[i : i + 2], nic.log) for i in (0, 2, 4)))
    reads = nic.transport.wait_for_reads(2)
    reads[0].finish(False)
    wait_until(lambda: bool(done))
    assert done == [(False, _WORKER)]

    reads[1].finish(True)
    time.sleep(_SETTLE_S)
    assert kernels(nic.log) == []
    assert len(nic.transport.reads) == 2


def test_a_lease_that_ends_mid_read_fails_the_retrieve_and_keeps_its_slots(
    nic,
) -> None:
    """The retrieve does not wait for a read past its lease, and no later
    read uses that read's slots until it is confirmed stopped."""
    stuck_objs = [nic.transport.borrowed() for _ in range(2)]
    done = nic.retrieve(chunk_step(stuck_objs, nic.log))
    (stuck,) = nic.transport.wait_for_reads(1)
    nic.transport.end_lease(stuck_objs[0])
    wait_until(lambda: bool(done))
    assert done == [(False, _WORKER)] and not stuck.is_finished()

    objs = [nic.transport.borrowed() for _ in range(4)]
    later = nic.retrieve(*(chunk_step(objs[i : i + 2], nic.log) for i in (0, 2)))
    reads = nic.transport.wait_for_reads(2)
    assert _disjoint(stuck.spans, reads[1].spans)
    time.sleep(_SETTLE_S)
    assert len(nic.transport.reads) == 2

    stuck.finish(False)
    reads = nic.transport.wait_for_reads(3)
    reads[1].finish(True)
    reads[2].finish(True)
    wait_until(lambda: bool(later))
    assert later == [(True, _WORKER)]
    assert len(kernels(nic.log)) == 2


def test_a_retrieve_fails_at_once_when_no_slots_can_become_free(nic) -> None:
    """Every slot holds a read that outlived its lease and may never stop:
    the next retrieve is not left waiting for them."""
    for started in (1, 2):
        objs = [nic.transport.borrowed() for _ in range(2)]
        done = nic.retrieve(chunk_step(objs, nic.log))
        nic.transport.wait_for_reads(started)
        nic.transport.end_lease(objs[0])
        wait_until(done.__len__)

    objs = [nic.transport.borrowed() for _ in range(2)]
    done = nic.retrieve(chunk_step(objs, nic.log))
    wait_until(done.__len__)
    assert done == [(False, _WORKER)]
    assert len(nic.transport.reads) == 2


def test_a_retrieve_that_failed_before_its_flush_leaves_nothing_behind(nic) -> None:
    """Its kept steps are dropped, and a retrieve in flight goes on: the
    next retrieve reads only its own."""
    in_flight = nic.transport.borrowed()
    first = nic.retrieve(chunk_step([in_flight], nic.log))
    (first_read,) = nic.transport.wait_for_reads(1)
    dropped = [nic.transport.borrowed() for _ in range(2)]
    failed = nic.retrieve(chunk_step(dropped, nic.log), transfers_ran=False)
    assert failed == [(False, _WORKER)]

    objs = [nic.transport.borrowed() for _ in range(2)]
    done = nic.retrieve(chunk_step(objs, nic.log))
    read = nic.transport.wait_for_reads(2)[1]
    assert [obj for obj, _ in read.targets] == objs
    first_read.finish(True)
    read.finish(True)
    wait_until(lambda: bool(done) and bool(first))
    assert first == done == [(True, _WORKER)]
    assert [entry[2] for entry in kernels(nic.log)] == [
        [payload_of(in_flight)],
        [payload_of(obj) for obj in objs],
    ]


def test_a_store_or_a_step_outside_a_retrieve_is_rejected_and_not_kept(nic) -> None:
    obj = nic.transport.borrowed()

    def store() -> None:
        with retrieve_dma_contexts(), pytest.raises(NotImplementedError):
            nic.context.run_step(chunk_step([obj], nic.log, direction=D2H))

    def outside() -> None:
        with pytest.raises(RuntimeError, match="retrieve_dma_contexts"):
            nic.context.run_step(chunk_step([obj], nic.log))

    nic.on_worker(store)
    nic.on_worker(outside)
    assert nic.retrieve() == [(True, _WORKER)]
    assert nic.transport.reads == []


def test_an_object_that_differs_from_its_region_is_rejected(nic) -> None:
    obj = nic.transport.borrowed(size=CHUNK_BYTES // 2)

    def keep() -> None:
        with retrieve_dma_contexts(), pytest.raises(ValueError):
            nic.context.run_step(chunk_step([obj], nic.log))

    nic.on_worker(keep)


def test_an_object_longer_than_a_slot_also_takes_the_slots_after_it(nic) -> None:
    """An unfull chunk with lead blocks is one flat region; no other object
    of the retrieve is read into the slots it covers."""
    long_obj = nic.transport.borrowed(size=CHUNK_BYTES + CHUNK_BYTES // 2)
    obj = nic.transport.borrowed()
    done = nic.retrieve(chunk_step([obj], nic.log), spanning_step(long_obj, nic.log))
    wait_until(lambda: len(nic.transport.reads) >= 1)
    finished = 0
    while not done:
        reads = list(nic.transport.reads)
        assert _disjoint(*(read.spans for read in reads if not read.is_finished()))
        for read in reads[finished:]:
            read.finish(True)
        finished = len(reads)
        for event in nic.events:
            event.complete = True
        time.sleep(0.001)
    assert done == [(True, _WORKER)]
    assert sorted(entry[2] for entry in kernels(nic.log)) == sorted(
        [[payload_of(obj)], [payload_of(long_obj)]]
    )


def test_the_slots_are_registered_when_the_context_is_built(nic) -> None:
    """Built when the engine connects: the first borrowed retrieve does not
    pay for the allocation, and later retrieves reuse the same region."""
    (staging,) = nic.cache_context.allocated
    ((ptr, size),) = nic.transport.regions.values()
    assert (ptr, size) == (staging.buffer.data_ptr(), 4 * CHUNK_BYTES)
    for _ in range(2):
        objs = [nic.transport.borrowed() for _ in range(2)]
        done = nic.retrieve(chunk_step(objs, nic.log))
        wait_until(lambda: any(not r.is_finished() for r in nic.transport.reads))
        nic.transport.reads[-1].finish(True)
        wait_until(done.__len__)
        nic.events[-1].complete = True
    assert len(nic.cache_context.allocated) == 1
    assert len(nic.transport.regions) == 1


def test_a_context_whose_staging_cannot_be_registered_is_not_built(
    nic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The engine's registration fails loudly instead of serving without
    staging; nothing stays registered."""
    refused = FakeTransport([])

    def refuse(ptr: int, size: int, device_id: int | None = None) -> int:
        raise ValueError("region refused")

    monkeypatch.setattr(refused, "register_memory_region", refuse)
    monkeypatch.setattr(nic_dma, "get_transfer_channel_context", lambda: refused)
    with pytest.raises(ValueError, match="region refused"):
        NicDmaContext(NicDmaEngine(), FakeCacheContext())  # type: ignore[arg-type]
    assert refused.regions == {}


def test_close_waits_for_the_reads_in_flight_then_frees_the_slots(nic) -> None:
    """A read that lands during close is not scattered; its flush reports
    False; the context takes no more steps."""
    objs = [nic.transport.borrowed() for _ in range(2)]
    done = nic.retrieve(chunk_step(objs, nic.log))
    (read,) = nic.transport.wait_for_reads(1)
    (region,) = nic.transport.regions
    closing = threading.Thread(target=nic.context.close)
    closing.start()
    closing.join(_SETTLE_S)
    assert closing.is_alive() and nic.transport.deregistered == []

    read.finish(True)
    closing.join(5)
    assert not closing.is_alive()
    assert nic.transport.deregistered == [region]
    wait_until(lambda: bool(done))
    assert done == [(False, _WORKER)] and kernels(nic.log) == []

    def keep() -> None:
        with retrieve_dma_contexts(), pytest.raises(RuntimeError):
            nic.context.run_step(chunk_step([nic.transport.borrowed()], nic.log))

    nic.on_worker(keep)


def test_close_keeps_the_slots_of_a_read_that_never_stops(nic) -> None:
    """Past the leases close stops waiting, and the region stays registered:
    late bytes may still land in it."""
    objs = [nic.transport.borrowed() for _ in range(2)]
    nic.retrieve(chunk_step(objs, nic.log))
    nic.transport.wait_for_reads(1)
    for obj in objs:
        nic.transport.end_lease(obj)
    closing = threading.Thread(target=nic.context.close)
    closing.start()
    closing.join(5)
    assert not closing.is_alive()
    assert nic.transport.deregistered == [] and len(nic.transport.regions) == 1


def test_retrieves_flushed_back_to_back_read_at_once_and_report_apart(nic) -> None:
    """Each retrieve starts reading while slots are free, and reports after
    its own kernels, whichever lands first."""
    objs = [nic.transport.borrowed() for _ in range(4)]
    dones = [nic.retrieve(chunk_step([obj], nic.log)) for obj in objs]
    reads = nic.transport.wait_for_reads(4)
    assert [[obj for obj, _ in read.targets] for read in reads] == [[o] for o in objs]
    assert _disjoint(*(read.spans for read in reads))

    reads[3].finish(True)
    wait_until(lambda: bool(dones[3]))
    assert dones[:3] == [[], [], []]
    assert [entry[2] for entry in kernels(nic.log)] == [[payload_of(objs[3])]]
    for read in reads[:3]:
        read.finish(True)
    wait_until(lambda: all(dones))
    assert all(done == [(True, _WORKER)] for done in dones)


def _fill_slots(nic) -> tuple[list[list[tuple[bool, str]]], list[Any]]:
    """Two retrieves of two slots each: every slot is busy."""
    dones = [
        nic.retrieve(chunk_step([nic.transport.borrowed() for _ in range(2)], nic.log))
        for _ in range(2)
    ]
    return dones, nic.transport.wait_for_reads(2)


def test_retrieves_queued_while_the_slots_are_busy_share_one_read_per_peer(
    nic,
) -> None:
    """Freed slots take the queued steps of several retrieves in one wave:
    one read per peer. Each retrieve reports after its own kernels."""
    _, busy = _fill_slots(nic)
    c, d = nic.transport.borrowed("peer-a"), nic.transport.borrowed("peer-a")
    done_c = nic.retrieve(chunk_step([c], nic.log))
    done_d = nic.retrieve(chunk_step([d], nic.log))
    time.sleep(_SETTLE_S)
    assert len(nic.transport.reads) == 2

    busy[0].finish(True)
    wait_until(lambda: len(nic.events) == 1)
    nic.events[0].complete = True
    (packed,) = nic.transport.wait_for_reads(3)[2:]
    assert [obj for obj, _ in packed.targets] == [c, d]
    packed.finish(True)
    wait_until(lambda: bool(done_c) and bool(done_d))
    assert done_c == done_d == [(True, _WORKER)]
    assert [entry[2] for entry in kernels(nic.log)[1:]] == [
        [payload_of(c)],
        [payload_of(d)],
    ]


def test_a_failed_read_fails_only_the_retrieves_it_read_for(nic) -> None:
    """A wave of two retrieves from two peers: one peer fails, the other
    retrieve is still scattered and succeeds."""
    _, busy = _fill_slots(nic)
    a, b = nic.transport.borrowed("peer-a"), nic.transport.borrowed("peer-b")
    done_a = nic.retrieve(chunk_step([a], nic.log))
    done_b = nic.retrieve(chunk_step([b], nic.log))
    busy[0].finish(True)
    wait_until(lambda: len(nic.events) == 1)
    nic.events[0].complete = True
    read_a, read_b = nic.transport.wait_for_reads(4)[2:]
    read_b.finish(False)
    read_a.finish(True)
    wait_until(lambda: bool(done_a) and bool(done_b))
    assert done_b == [(False, _WORKER)]
    assert done_a == [(True, _WORKER)]
    assert [entry[2] for entry in kernels(nic.log)[1:]] == [[payload_of(a)]]


def test_kernels_go_on_the_nic_stream_after_the_work_queued_before_flush(
    nic,
) -> None:
    """At flush an event is recorded on the cache context's stream; the NIC
    stream waits for it before the retrieve's kernels, then records the
    kernels' event. The NIC stream is what the retrieve completes on."""
    assert nic.context.kernel_stream == _NIC_STREAM
    obj = nic.transport.borrowed()
    done = nic.retrieve(chunk_step([obj], nic.log))
    nic.transport.wait_for_reads(1)[0].finish(True)
    wait_until(lambda: bool(done))
    (start,) = [e[1] for e in nic.log if e[0] == "record" and e[2] != _NIC_STREAM]
    assert start.stream == nic.cache_context.stream
    order = [e[0] for e in nic.log if e[0] in ("record", "wait", "on", "kernels")]
    assert order == ["record", "on", "wait", "kernels", "record"]
    assert ("wait", start, _NIC_STREAM) in nic.log
    assert ("on", _NIC_STREAM) in nic.log


def test_close_fails_the_queued_retrieves_and_waits_for_the_reads_in_flight(
    nic,
) -> None:
    dones, busy = _fill_slots(nic)
    queued = nic.retrieve(chunk_step([nic.transport.borrowed()], nic.log))
    closing = threading.Thread(target=nic.context.close)
    closing.start()
    wait_until(lambda: bool(queued))
    assert queued == [(False, _WORKER)]
    closing.join(_SETTLE_S)
    assert closing.is_alive()
    for read in busy:
        read.finish(True)
    closing.join(5)
    assert not closing.is_alive()
    assert len(nic.transport.reads) == 2 and kernels(nic.log) == []
    wait_until(lambda: all(dones))
    assert all(done == [(False, _WORKER)] for done in dones)


def _nic_stream_waits_for_cache_stream_work(nic, before: int) -> bool:
    """Whether, after log entry before, the NIC stream waits for an event
    recorded on the cache context's stream."""
    return any(
        e[0] == "wait" and e[2] == _NIC_STREAM and e[1].stream == "cache-stream"
        for e in nic.log[before:]
    )


@pytest.mark.parametrize("outcome", ["failed read", "aborted", "nothing kept"])
def test_a_retrieve_without_kernels_still_completes_after_its_cache_stream_work(
    nic, outcome
) -> None:
    """The retrieve completes on the NIC stream, so that stream must follow
    the retrieve's on-stream work even when none of its kernels run."""
    before = len(nic.log)
    if outcome == "failed read":
        done = nic.retrieve(chunk_step([nic.transport.borrowed()], nic.log))
        nic.transport.wait_for_reads(1)[0].finish(False)
        wait_until(lambda: bool(done))
    elif outcome == "aborted":
        step = chunk_step([nic.transport.borrowed()], nic.log)
        done = nic.retrieve(step, transfers_ran=False)
    else:
        done = []

        def flush_nothing() -> None:
            with retrieve_dma_contexts() as contexts:
                contexts.get(TransferEngine.NIC_DMA, lambda: nic.context)
                contexts.flush(True, lambda ok: done.append((ok, "")))

        nic.on_worker(flush_nothing)
    assert done[0][0] is (outcome == "nothing kept")
    assert _nic_stream_waits_for_cache_stream_work(nic, before)
    assert kernels(nic.log) == []
