# SPDX-License-Identifier: Apache-2.0
"""NicDmaContext: a retrieve's borrowed objects are read from their peers
into the context's own slots, and scattered only after the reads landed."""

# Standard
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable, Iterator
import gc
import threading
import time
import weakref

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.multiprocess.affinity_pool import AffinityThreadPool
from lmcache.v1.multiprocess.object_group_transfer import nic_dma
from lmcache.v1.multiprocess.object_group_transfer.api import StepTransfer
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAFlushResult,
    retrieve_dma_contexts,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import TransferEngine
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import (
    NicDmaContext,
    NicDmaEngine,
)
from tests.v1.multiprocess.object_group_transfer.nic_dma_test_utils import (
    CHUNK_BYTES,
    D2H,
    FakeCacheContext,
    FakeKernelEvent,
    FakeRead,
    FakeTransport,
    chunk_step,
    kernels,
    payload_of,
    spanning_step,
    wait_until,
)

OK, FAILED = DMAFlushResult.OK, DMAFlushResult.FAILED
_WORKER = "nic-test-0"
# The engine's watcher thread, where a wave's kernels are queued.
_WATCHER = "lmcache-nic-dma"
# Long enough for the watcher to act on a state it must not act on.
_SETTLE_S = 0.05


def _disjoint(*span_lists: list[tuple[int, int]]) -> bool:
    spans = sorted(span for spans in span_lists for span in spans)
    return all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))


@pytest.fixture
def nic(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """A NIC context with four slots (two per half) on a fake peer.

    retrieve(*steps) runs them and the flush on the affinity worker and
    returns the list its on_done appends (result, thread name) to.
    """
    log: list[Any] = []
    events: list[FakeKernelEvent] = []
    transport = FakeTransport(log)

    def record_completion_event(device: object, stream: object) -> FakeKernelEvent:
        events.append(FakeKernelEvent())
        return events[-1]

    monkeypatch.setattr(nic_dma, "get_transfer_channel_context", lambda: transport)
    monkeypatch.setattr(nic_dma, "record_completion_event", record_completion_event)
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    # The fake cache context is on the CPU, which a CUDA build refuses.
    monkeypatch.setattr(nic_dma.torch_dev, "device", lambda device: nullcontext())
    monkeypatch.setattr(nic_dma.torch_dev, "stream", lambda stream: nullcontext())
    engine = NicDmaEngine()
    cache_context = FakeCacheContext(max_batch_size=2)
    context = NicDmaContext(engine, cache_context)  # type: ignore[arg-type]
    pool = AffinityThreadPool(1, thread_name_prefix="nic-test")

    def on_worker(task: Callable[[], Any]) -> Any:
        return pool.submit(task, affinity_key=1).result(timeout=5)

    def retrieve(
        *steps: StepTransfer,
        handler_outcome: DMAFlushResult = OK,
        before_flush: Callable[[], None] = lambda: None,
    ) -> list[tuple[DMAFlushResult, str]]:
        done: list[tuple[DMAFlushResult, str]] = []

        def task() -> None:
            with retrieve_dma_contexts() as contexts:
                for step in steps:
                    contexts.get(TransferEngine.NIC_DMA, lambda: context).run_step(step)
                before_flush()
                contexts.flush(
                    handler_outcome,
                    lambda result: done.append(
                        (result, threading.current_thread().name)
                    ),
                )

        on_worker(task)
        return done

    yield SimpleNamespace(
        log=log,
        events=events,
        transport=transport,
        cache_context=cache_context,
        context=context,
        engine=engine,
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
    on the watcher thread once every read finished, then the flush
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
    assert done == [(OK, _WATCHER)]
    assert kernels(nic.log) == [
        ("kernels", _WATCHER, [payload_of(a), payload_of(b)], [[0, 1]])
    ]


@pytest.mark.parametrize("unknown", [False, True])
def test_pending_peer_does_not_block_another_peers_progress(
    nic: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, unknown: bool
) -> None:
    """A second peer can complete multiple stages while the first stalls or fails."""
    a, b = nic.transport.borrowed("peer-a"), nic.transport.borrowed("peer-b")
    ready = threading.Event()
    released = threading.Event()
    finished = FakeRead.is_finished

    def poll(read: FakeRead) -> bool:
        if finished(read):
            return True
        if read.targets[0][0] is a:
            if unknown:
                raise RuntimeError("lost transfer ID")
            return False
        if not ready.is_set():
            return False
        read.finish(True)
        released.set()
        return True

    with monkeypatch.context() as patch:
        patch.setattr(FakeRead, "is_finished", poll)
        done = nic.retrieve(chunk_step([a, b], nic.log))
        first, _ = nic.transport.wait_for_reads(2)
        if unknown:
            wait_until(lambda: bool(done))
            assert done == [(FAILED, _WATCHER)]
        ready.set()
        assert released.wait(2)
        assert not kernels(nic.log)
        if not unknown:
            first.finish(True)
            wait_until(lambda: bool(done))
            assert done == [(OK, _WATCHER)]
        else:
            nic.context.close()
            assert nic.transport.regions


def test_a_wave_fills_half_the_slots_and_a_half_is_reused_after_its_kernels(
    nic,
) -> None:
    """Two waves read at once, one per half. The third waits for the first
    wave's kernels to finish, not only to be queued."""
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
    assert done == [(OK, _WATCHER)]
    assert sorted(entry[2] for entry in kernels(nic.log)) == sorted(
        [payload_of(o) for o in objs[i : i + 2]] for i in (0, 2, 4)
    )


def test_a_step_scatters_its_own_chunks_with_the_block_ids_it_was_kept_with(
    nic,
) -> None:
    """The batch's skipped leading chunk takes no slot, and a later transfer
    of the same retrieve restages the block id buffer."""
    ids = torch.tensor([5, 6])
    objs = [nic.transport.borrowed() for _ in range(2)]
    done = nic.retrieve(
        chunk_step(objs, nic.log, block_ids=[ids], skipped=1),
        before_flush=lambda: ids.fill_(99),
    )
    nic.transport.wait_for_reads(1)[0].finish(True)
    wait_until(lambda: bool(done))
    assert kernels(nic.log)[0][2:] == ([payload_of(obj) for obj in objs], [[5, 6]])


def test_a_failed_read_fails_the_retrieve_and_stops_reading(nic) -> None:
    """Later waves are not read, and a wave that lands after the failure is
    not scattered."""
    objs = [nic.transport.borrowed() for _ in range(6)]
    done = nic.retrieve(*(chunk_step(objs[i : i + 2], nic.log) for i in (0, 2, 4)))
    reads = nic.transport.wait_for_reads(2)
    reads[0].finish(False)
    wait_until(lambda: bool(done))
    assert done == [(FAILED, _WATCHER)]

    reads[1].finish(True)
    time.sleep(_SETTLE_S)
    assert kernels(nic.log) == []
    assert len(nic.transport.reads) == 2


def test_an_error_on_the_watcher_fails_the_retrieve_and_not_the_next_one(
    nic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The watcher thread serves every context: an error while queuing one
    wave's kernels reports FAILED and leaves the thread running. The half is
    reused once the stream passed whatever the wave queued."""
    record = nic_dma.record_completion_event
    failures = [ZeroDivisionError("record failed")]

    def record_once_failing(device: object, stream: object) -> Any:
        if failures:
            raise failures.pop()
        return record(device, stream)

    monkeypatch.setattr(nic_dma, "record_completion_event", record_once_failing)
    done = nic.retrieve(chunk_step([nic.transport.borrowed()], nic.log))
    (broken,) = nic.transport.wait_for_reads(1)
    broken.finish(True)
    wait_until(lambda: bool(done))
    assert done == [(FAILED, _WATCHER)]

    # The event recorded behind the failed wave completes: its half is free.
    wait_until(lambda: bool(nic.events))
    nic.events[-1].complete = True
    objs = [nic.transport.borrowed() for _ in range(4)]
    later = nic.retrieve(chunk_step(objs[:2], nic.log), chunk_step(objs[2:], nic.log))
    reads = nic.transport.wait_for_reads(3)[1:]
    assert not _disjoint(broken.spans, reads[0].spans, reads[1].spans)
    for read in reads:
        read.finish(True)
    wait_until(lambda: bool(later))
    assert later == [(OK, _WATCHER)]


def test_a_wave_whose_end_cannot_be_told_retires_its_half_for_good(
    nic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kernels may still read the half, so it is never reused, the staging
    stays registered at close, and running out of halves is logged once."""
    monkeypatch.setattr(
        nic_dma, "record_completion_event", lambda device, stream: 1 / 0
    )
    for count in (1, 2):
        done = nic.retrieve(chunk_step([nic.transport.borrowed()], nic.log))
        nic.transport.wait_for_reads(count)[-1].finish(True)
        while not done:
            time.sleep(0.001)
        assert done == [(FAILED, _WATCHER)]

    warnings: list[str] = []
    monkeypatch.setattr(
        nic_dma.logger, "warning", lambda message, *args: warnings.append(message)
    )
    for _ in range(2):
        failed = nic.retrieve(chunk_step([nic.transport.borrowed()], nic.log))
        assert failed == [(FAILED, _WORKER)]
    assert len(nic.transport.reads) == 2
    assert len(warnings) == 1 and "No NIC staging half can be reused" in warnings[0]

    nic.context.close()
    assert nic.transport.regions


def test_an_error_starting_the_next_wave_after_a_retired_one_fails_it(
    nic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A half freed once a failed wave ended starts the waiting retrieve's
    wave; if that raises, the waiting retrieve reports FAILED."""
    record = nic_dma.record_completion_event
    failures = [ZeroDivisionError("record failed")]

    def record_once_failing(device: object, stream: object) -> Any:
        if failures:
            raise failures.pop()
        return record(device, stream)

    monkeypatch.setattr(nic_dma, "record_completion_event", record_once_failing)
    nic.retrieve(chunk_step([nic.transport.borrowed()], nic.log))
    nic.transport.wait_for_reads(1)[0].finish(True)
    wait_until(lambda: bool(nic.events))
    nic.retrieve(chunk_step([nic.transport.borrowed()], nic.log))
    nic.transport.wait_for_reads(2)
    broken = chunk_step([nic.transport.borrowed()], nic.log)
    calls: list[int] = []

    def regions_once(staging: Any) -> Any:
        # run_step checks the regions; the wave's start then fails.
        calls.append(1)
        if len(calls) > 1:
            raise ZeroDivisionError("no regions")
        return broken.staging_regions(staging)

    waiting = nic.retrieve(replace(broken, staging_regions=regions_once))
    assert waiting == []
    nic.events[0].complete = True
    wait_until(lambda: bool(waiting))
    assert waiting == [(FAILED, _WATCHER)]


def test_close_keeps_the_staging_of_a_retired_wave_alive(
    nic, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Kernels may still read it, so dropping the context does not free it."""
    monkeypatch.setattr(
        nic_dma, "record_completion_event", lambda device, stream: 1 / 0
    )
    # A captured traceback would keep the wave, and so the staging, alive.
    monkeypatch.setattr(nic_dma.logger, "exception", lambda *args: None)
    cache_context = FakeCacheContext(max_batch_size=2)
    # Held only here, so dropping it leaves the staging to the context.
    box = {"context": NicDmaContext(nic.engine, cache_context)}  # type: ignore[arg-type]

    def task() -> None:
        with retrieve_dma_contexts() as contexts:
            contexts.get(TransferEngine.NIC_DMA, lambda: box["context"]).run_step(
                chunk_step([nic.transport.borrowed()], nic.log)
            )
            contexts.flush(OK, lambda result: None)

    nic.on_worker(task)
    nic.transport.wait_for_reads(1)[0].finish(True)
    time.sleep(_SETTLE_S)
    staging = weakref.ref(cache_context.allocated.pop())
    box["context"].close()
    box.clear()
    # The watcher's last jobs stay in its locals until it runs another.
    ran = threading.Event()
    nic.engine.watch(lambda: True, ran.set)
    assert ran.wait(5)
    gc.collect()
    assert staging() is not None


def test_settle_returns_once_the_kept_steps_are_scattered(nic) -> None:
    """The caller then overwrites a block those steps fill; what it keeps
    afterwards is read by the flush."""
    first, second = nic.transport.borrowed(), nic.transport.borrowed()
    settled = threading.Event()
    done: list[DMAFlushResult] = []

    def task() -> None:
        with retrieve_dma_contexts() as contexts:
            context = contexts.get(TransferEngine.NIC_DMA, lambda: nic.context)
            context.run_step(chunk_step([first], nic.log))
            contexts.settle()
            settled.set()
            context.run_step(chunk_step([second], nic.log))
            contexts.flush(OK, done.append)

    worker = threading.Thread(target=task, daemon=True)
    worker.start()
    (read,) = nic.transport.wait_for_reads(1)
    time.sleep(_SETTLE_S)
    assert not settled.is_set()

    read.finish(True)
    assert settled.wait(5)
    assert [entry[2] for entry in kernels(nic.log)] == [[payload_of(first)]]
    nic.transport.wait_for_reads(2)[1].finish(True)
    wait_until(lambda: bool(done))
    assert done == [OK]
    worker.join(5)
    assert [entry[2] for entry in kernels(nic.log)] == [
        [payload_of(first)],
        [payload_of(second)],
    ]


def test_settle_raises_when_a_kept_step_cannot_be_read(nic) -> None:
    """The retrieve must not go on as if the blocks were filled."""
    errors: list[BaseException] = []

    def task() -> None:
        with retrieve_dma_contexts() as contexts:
            context = contexts.get(TransferEngine.NIC_DMA, lambda: nic.context)
            context.run_step(chunk_step([nic.transport.borrowed()], nic.log))
            try:
                contexts.settle()
            except RuntimeError as error:
                errors.append(error)

    worker = threading.Thread(target=task, daemon=True)
    worker.start()
    nic.transport.wait_for_reads(1)[0].finish(False)
    worker.join(5)
    assert len(errors) == 1 and kernels(nic.log) == []


def test_a_flush_that_cannot_go_on_fails_and_scatters_nothing_later(nic) -> None:
    """The retrieve is completed as failed, so a wave already being read
    must not fill blocks the engine recomputes."""
    broken = chunk_step([nic.transport.borrowed() for _ in range(2)], nic.log)
    regions = broken.staging_regions
    calls: list[int] = []

    def fail_after_the_check(staging: Any) -> Any:
        calls.append(1)
        if len(calls) > 1:
            raise ZeroDivisionError("no regions")
        return regions(staging)

    done = nic.retrieve(
        chunk_step([nic.transport.borrowed() for _ in range(2)], nic.log),
        replace(broken, staging_regions=fail_after_the_check),
    )
    assert done == [(FAILED, _WORKER)]
    (read,) = nic.transport.wait_for_reads(1)
    read.finish(True)
    time.sleep(_SETTLE_S)
    assert kernels(nic.log) == []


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
    assert done == [(FAILED, _WATCHER)] and not stuck.is_finished()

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
    assert later == [(OK, _WATCHER)]
    assert len(kernels(nic.log)) == 2


def test_a_retrieve_fails_at_once_when_no_slots_can_become_free(nic) -> None:
    """Both halves hold a read that outlived its lease and may never stop:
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
    assert done == [(FAILED, _WORKER)]
    assert len(nic.transport.reads) == 2


def test_a_retrieve_that_failed_before_its_flush_leaves_nothing_behind(nic) -> None:
    """It ends once its kept steps did, and stays failed; the next retrieve
    reads only its own."""
    kept = [nic.transport.borrowed() for _ in range(2)]
    failed = nic.retrieve(chunk_step(kept, nic.log), handler_outcome=FAILED)
    nic.transport.wait_for_reads(1)[0].finish(True)
    wait_until(lambda: bool(failed))
    assert failed == [(FAILED, _WATCHER)]

    objs = [nic.transport.borrowed() for _ in range(2)]
    done = nic.retrieve(chunk_step(objs, nic.log))
    read = nic.transport.wait_for_reads(2)[1]
    assert [obj for obj, _ in read.targets] == objs
    read.finish(True)
    wait_until(lambda: bool(done))
    assert done == [(OK, _WATCHER)]


def test_a_step_the_context_cannot_take_is_rejected_and_not_kept(nic) -> None:
    """A store, a step outside a retrieve, and an object that differs from
    its region."""
    obj = nic.transport.borrowed()
    short = nic.transport.borrowed(size=CHUNK_BYTES // 2)

    def store() -> None:
        with retrieve_dma_contexts(), pytest.raises(NotImplementedError):
            nic.context.run_step(chunk_step([obj], nic.log, direction=D2H))

    def outside() -> None:
        with pytest.raises(RuntimeError, match="retrieve_dma_contexts"):
            nic.context.run_step(chunk_step([obj], nic.log))

    def mismatched() -> None:
        with retrieve_dma_contexts(), pytest.raises(ValueError):
            nic.context.run_step(chunk_step([short], nic.log))

    for task in (store, outside, mismatched):
        nic.on_worker(task)
    assert nic.retrieve() == [(OK, _WORKER)]
    assert nic.transport.reads == []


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
    assert done == [(OK, _WATCHER)]
    assert sorted(entry[2] for entry in kernels(nic.log)) == sorted(
        [[payload_of(obj)], [payload_of(long_obj)]]
    )


def test_a_context_whose_staging_cannot_be_registered_is_not_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine's registration fails loudly instead of serving without
    staging; nothing stays registered."""
    refused = FakeTransport([])

    def refuse(ptr: int, size: int, device_id: int | None = None) -> int:
        raise ValueError("region refused")

    monkeypatch.setattr(refused, "register_memory_region", refuse)
    monkeypatch.setattr(nic_dma, "get_transfer_channel_context", lambda: refused)
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    with pytest.raises(ValueError, match="region refused"):
        NicDmaContext(NicDmaEngine(), FakeCacheContext())  # type: ignore[arg-type]
    assert refused.regions == {}


def test_close_waits_for_the_reads_in_flight_then_frees_the_slots(nic) -> None:
    """A read that lands during close is not scattered, and a wave still
    waiting for a half is not read; the flush reports FAILED; the context
    takes no more steps."""
    objs = [nic.transport.borrowed() for _ in range(6)]
    done = nic.retrieve(*(chunk_step(objs[i : i + 2], nic.log) for i in (0, 2, 4)))
    reads = nic.transport.wait_for_reads(2)
    (region,) = nic.transport.regions
    closing = threading.Thread(target=nic.context.close)
    closing.start()
    closing.join(_SETTLE_S)
    assert closing.is_alive() and nic.transport.deregistered == []

    for read in reads:
        read.finish(True)
    closing.join(5)
    assert not closing.is_alive()
    assert nic.transport.deregistered == [region]
    wait_until(lambda: bool(done))
    assert done == [(FAILED, _WATCHER)] and kernels(nic.log) == []
    assert len(nic.transport.reads) == 2

    def keep() -> None:
        with retrieve_dma_contexts(), pytest.raises(RuntimeError):
            nic.context.run_step(chunk_step([nic.transport.borrowed()], nic.log))

    nic.on_worker(keep)


def test_close_on_the_watcher_thread_is_refused(nic) -> None:
    """close waits for the watcher, so it cannot run there."""
    done = nic.retrieve(chunk_step([nic.transport.borrowed()], nic.log))
    nic.transport.wait_for_reads(1)[0].finish(True)
    wait_until(lambda: bool(done))
    errors: list[BaseException] = []

    def close_here() -> None:
        try:
            nic.context.close()
        except RuntimeError as error:
            errors.append(error)

    nic.engine.watch(lambda: True, close_here)
    wait_until(lambda: bool(errors))
    assert "watcher thread" in str(errors[0])


def test_close_keeps_the_slots_of_a_read_that_never_stops(nic) -> None:
    """Past the leases close stops waiting, and the region stays registered:
    late bytes may still land in it. Once the read stops, it is released."""
    objs = [nic.transport.borrowed() for _ in range(2)]
    nic.retrieve(chunk_step(objs, nic.log))
    (read,) = nic.transport.wait_for_reads(1)
    for obj in objs:
        nic.transport.end_lease(obj)
    closing = threading.Thread(target=nic.context.close)
    closing.start()
    closing.join(5)
    assert not closing.is_alive()
    assert nic.transport.deregistered == [] and len(nic.transport.regions) == 1

    read.finish(False)
    wait_until(lambda: bool(nic.transport.deregistered))
    assert nic.transport.regions == {}
