# SPDX-License-Identifier: Apache-2.0
"""The NIC DMA write, with the server's own DRAM L1 as its target: a store
writes only after its gather kernels finished and returns only after the
write; a retrieve is read like a peer's object."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Iterator
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.internal_api import L1MemoryInfo
from lmcache.v1.distributed.transfer_channel import local_region
from lmcache.v1.multiprocess.affinity_pool import AffinityThreadPool
from lmcache.v1.multiprocess.object_group_transfer import nic_dma
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAFlushResult,
    UnconfirmedDMAError,
    retrieve_dma_contexts,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    build_dma_contexts,
    choose_l1_engine,
    get_dma_context,
    reset_l1_engine_choices,
    run_step,
    select_engine,
)
from tests.v1.multiprocess.object_group_transfer.nic_dma_test_utils import (
    CHUNK_BYTES,
    LOCAL_L1,
    LOCAL_L1_MEMORY,
    LOCAL_L1_TAGS,
    SHADOW_L1,
    UNFULL_CHUNK_L1,
    FakeCacheContext,
    FakeKernelEvent,
    FakeLocalChannel,
    chunk_step,
    gather_step,
    kernels,
    wait_until,
)

# Long enough for a store to act on a state it must not act on.
_SETTLE_S = 0.05
_LOCAL_NIC = TransferEngine.NIC_DMA


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """A cache context whose DRAM L1 uses NIC DMA, with a fake channel.

    store(obj, fill) runs a store step on the affinity worker and returns
    its future. synchronized holds what a store's wait for the stream does.
    """
    log: list[Any] = []
    events: list[FakeKernelEvent] = []
    channel = FakeLocalChannel(log)
    synchronized = [lambda: log.append("synchronized")]

    def record_completion_event(device: object, stream: object) -> FakeKernelEvent:
        events.append(FakeKernelEvent())
        return events[-1]

    for module in (nic_dma, local_region):
        monkeypatch.setattr(module, "get_transfer_channel_context", lambda: channel)
    monkeypatch.setattr(nic_dma, "record_completion_event", record_completion_event)
    monkeypatch.setattr(nic_dma, "synchronize_stream", lambda d, s: synchronized[0]())
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    # The fake cache context is on the CPU, which a CUDA build refuses.
    monkeypatch.setattr(nic_dma.torch_dev, "device", lambda device: nullcontext())
    monkeypatch.setattr(nic_dma.torch_dev, "stream", lambda stream: nullcontext())
    cache_context: Any = FakeCacheContext(max_batch_size=2)
    choose_l1_engine("nic_dma", LOCAL_L1, LOCAL_L1_MEMORY[LOCAL_L1])
    build_dma_contexts(cache_context, LOCAL_L1_TAGS)
    pool = AffinityThreadPool(1, thread_name_prefix="local-nic-test")

    def on_worker(task: Any) -> Any:
        return pool.submit(task, affinity_key=1)

    def store(obj: Any, fill: int) -> Any:
        step = gather_step(obj, fill, log)
        return on_worker(lambda: run_step(_LOCAL_NIC, cache_context, step))

    def retrieve(chunks: list[int], done: list[DMAFlushResult]) -> None:
        """Retrieve the L1 chunks, two per step; done gets the result."""
        with retrieve_dma_contexts() as contexts:
            for first in range(0, len(chunks), 2):
                objs = [channel.local_obj(chunk) for chunk in chunks[first : first + 2]]
                run_step(_LOCAL_NIC, cache_context, chunk_step(objs, log))
            contexts.flush(DMAFlushResult.OK, done.append)

    yield SimpleNamespace(
        log=log,
        channel=channel,
        events=events,
        retrieve=retrieve,
        synchronized=synchronized,
        cache_context=cache_context,
        on_worker=on_worker,
        store=store,
    )
    channel.status_raises = False
    for task_id in range(len(channel.tasks)):
        channel.finish(task_id, False)
    for event in events:
        event.complete = True
    pool.shutdown()
    cache_context.close()
    reset_l1_engine_choices()


def test_a_store_writes_after_its_gather_and_returns_after_the_write(local) -> None:
    """The write goes from the staging to the object's L1 address once the
    stream passed the gather kernels, and the step returns once it finished."""
    obj = local.channel.local_obj(chunk=5)
    done = local.store(obj, 7)
    (task,) = local.channel.wait_for_tasks(1)
    kind, region, ((_, l1_offset, size),) = local.channel.tasks[task]
    assert (kind, region) == ("write", next(iter(local.channel.regions)))
    assert (l1_offset, size) == (5 * CHUNK_BYTES, CHUNK_BYTES)
    time.sleep(_SETTLE_S)
    assert not done.done()

    local.channel.finish(task, True)
    done.result(timeout=5)
    assert obj.raw_data.tolist() == [7] * CHUNK_BYTES
    assert local.log == ["gathered", "synchronized", "write", "landed"]


@pytest.mark.parametrize("cancelled", [False, True])
def test_a_write_that_failed_or_was_cancelled_at_its_deadline_fails_the_store(
    local, monkeypatch: pytest.MonkeyPatch, cancelled: bool
) -> None:
    """The transport stopped it, so the store is failed, not unconfirmed."""
    if cancelled:
        monkeypatch.setattr(local_region, "LOCAL_TRANSFER_TIMEOUT_S", 0.01)
        local.channel.cancellable = True
    obj = local.channel.local_obj(chunk=0)
    done = local.store(obj, 1)
    (write,) = local.channel.wait_for_tasks(1)
    if not cancelled:
        local.channel.finish(write, False)
    with pytest.raises(RuntimeError) as failure:
        done.result(timeout=5)
    assert not isinstance(failure.value, UnconfirmedDMAError)
    assert not obj.raw_data.any()


@pytest.mark.parametrize("status_raises", [False, True])
def test_a_write_not_known_to_have_stopped_is_unconfirmed_and_keeps_its_half(
    local, monkeypatch: pytest.MonkeyPatch, status_raises: bool
) -> None:
    """Also when the transport cannot say: the write may still run. The next
    store takes the other half. With both halves held this way a store fails
    at once and a retrieve is reported failed instead of waiting."""
    monkeypatch.setattr(local_region, "LOCAL_TRANSFER_TIMEOUT_S", 0.01)
    monkeypatch.setattr(nic_dma, "_STORE_WAIT_S", 0.02)
    local.channel.status_raises = status_raises
    for chunk in (0, 1):
        with pytest.raises(UnconfirmedDMAError):
            local.store(local.channel.local_obj(chunk), 1).result(timeout=5)
    first, second = local.channel.wait_for_tasks(2)
    offsets = [local.channel.tasks[task][2][0][0] for task in (first, second)]
    assert abs(offsets[0] - offsets[1]) >= 2 * CHUNK_BYTES

    monkeypatch.setattr(nic_dma, "_STORE_WAIT_S", 60)
    with pytest.raises(RuntimeError):
        local.store(local.channel.local_obj(2), 1).result(timeout=5)
    done: list[DMAFlushResult] = []

    def retrieve() -> None:
        step = chunk_step([local.channel.local_obj(3)], local.log)
        with retrieve_dma_contexts() as contexts:
            run_step(_LOCAL_NIC, local.cache_context, step)
            contexts.flush(DMAFlushResult.OK, done.append)

    local.on_worker(retrieve).result(timeout=5)
    wait_until(lambda: bool(done))
    assert done == [DMAFlushResult.FAILED]
    assert len(local.channel.tasks) == 2


def test_a_store_waits_for_a_half_while_a_retrieve_holds_both(local) -> None:
    done: list[DMAFlushResult] = []
    local.on_worker(lambda: local.retrieve([0, 1, 2, 3], done)).result(timeout=5)
    first, second = local.channel.wait_for_tasks(2)
    stored = local.store(local.channel.local_obj(8), 5)
    time.sleep(_SETTLE_S)
    assert len(local.channel.tasks) == 2 and not stored.done()

    local.channel.finish(first, True)
    wait_until(lambda: bool(local.events))
    local.events[0].complete = True
    local.channel.finish(local.channel.wait_for_tasks(3)[2], True)
    stored.result(timeout=5)
    assert local.channel.tasks[2][0] == "write"
    local.channel.finish(second, True)


def test_a_waiting_retrieve_wave_starts_when_a_store_frees_its_half(local) -> None:
    stored = local.store(local.channel.local_obj(8), 5)
    (write,) = local.channel.wait_for_tasks(1)
    done: list[DMAFlushResult] = []
    # Off the worker, which the store holds.
    local.retrieve([0, 1, 2, 3], done)
    local.channel.wait_for_tasks(2)
    time.sleep(_SETTLE_S)
    assert len(local.channel.tasks) == 2

    local.channel.finish(write, True)
    stored.result(timeout=5)
    assert local.channel.tasks[local.channel.wait_for_tasks(3)[2]][0] == "read"


def test_a_store_succeeds_when_the_retrieve_wave_its_half_starts_fails(
    local,
) -> None:
    """The store is written; only the retrieve that waited for its half fails."""
    stored = local.store(local.channel.local_obj(8), 5)
    (write,) = local.channel.wait_for_tasks(1)
    done: list[DMAFlushResult] = []
    local.retrieve([0, 1, 2, 3], done)
    local.channel.wait_for_tasks(2)
    local.channel.submit_raises = True

    local.channel.finish(write, True)
    stored.result(timeout=5)
    local.channel.finish(1, True)
    wait_until(lambda: bool(done))
    assert done == [DMAFlushResult.FAILED]
    local.channel.submit_raises = False


@pytest.mark.parametrize("write_stops", [True, False])
def test_close_waits_for_a_store_but_not_for_a_write_that_never_stops(
    local, monkeypatch: pytest.MonkeyPatch, write_stops: bool
) -> None:
    """Close releases the staging once the write stopped. One the transport
    never reports stopped holds close only for a bounded time, and its
    staging stays registered."""
    if not write_stops:
        monkeypatch.setattr(local_region, "LOCAL_TRANSFER_TIMEOUT_S", 0.01)
        monkeypatch.setattr(nic_dma, "_STORE_WAIT_S", 0.1)
    stored = local.store(local.channel.local_obj(0), 1)
    (write,) = local.channel.wait_for_tasks(1)
    closing = ThreadPoolExecutor(1)
    closed = closing.submit(local.cache_context.close)
    if write_stops:
        time.sleep(_SETTLE_S)
        assert not closed.done() and local.channel.regions
        local.channel.finish(write, True)
        stored.result(timeout=5)
    else:
        with pytest.raises(UnconfirmedDMAError):
            stored.result(timeout=5)
    closed.result(timeout=5)
    closing.shutdown()
    assert bool(local.channel.regions) is not write_stops


def test_a_store_whose_gather_fails_submits_no_write(local) -> None:
    local.synchronized[0] = lambda: 1 / 0
    with pytest.raises(ZeroDivisionError):
        local.store(local.channel.local_obj(2), 9).result(timeout=5)
    assert local.channel.tasks == []


def test_a_retrieve_reads_from_the_l1_and_scatters_after_the_read(local) -> None:
    objs = [local.channel.local_obj(chunk) for chunk in (4, 9)]
    for fill, obj in enumerate(objs, start=1):
        obj.raw_data.fill_(fill)
    done: list[DMAFlushResult] = []

    def task() -> None:
        with retrieve_dma_contexts() as contexts:
            run_step(_LOCAL_NIC, local.cache_context, chunk_step(objs, local.log))
            contexts.flush(DMAFlushResult.OK, done.append)

    local.on_worker(task).result(timeout=5)
    (read,) = local.channel.wait_for_tasks(1)
    kind, _, spans = local.channel.tasks[read]
    assert kind == "read"
    assert [span[1] for span in spans] == [4 * CHUNK_BYTES, 9 * CHUNK_BYTES]
    time.sleep(_SETTLE_S)
    assert kernels(local.log) == [] and done == []

    local.channel.finish(read, True)
    wait_until(lambda: bool(done))
    assert done == [DMAFlushResult.OK]
    ((_, _, staged, _),) = kernels(local.log)
    assert staged == [bytes([1]) * CHUNK_BYTES, bytes([2]) * CHUNK_BYTES]


def test_only_the_chosen_l1_uses_nic_dma_until_the_choice_is_reset(
    local,
) -> None:
    """The unfull-chunk L1 has the same memory tags but was not registered:
    it keeps host/GPU copies and its objects are neither gathered nor
    written. After a reset, as at server close, so does the DRAM L1."""
    chosen = local.channel.local_obj(0)
    other = local.channel.local_obj(1, owner=UNFULL_CHUNK_L1)
    assert select_engine(local.cache_context, chosen) is _LOCAL_NIC
    assert select_engine(local.cache_context, other) is TransferEngine.GPU_DMA
    assert not other.can_write_many
    with pytest.raises(NotImplementedError):
        local.store(other, 3).result(timeout=5)
    with pytest.raises(NotImplementedError):
        other.read_many(0, [(other, 0)])
    assert local.log == [] and local.channel.tasks == []

    reset_l1_engine_choices()
    default: Any = FakeCacheContext()
    build_dma_contexts(default, LOCAL_L1_TAGS)
    assert select_engine(default, chosen) is TransferEngine.GPU_DMA
    with pytest.raises(LookupError):
        get_dma_context(default, _LOCAL_NIC)
    assert default.allocated == []


def test_choosing_nic_dma_gives_a_local_dram_l1_a_channel_without_a_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without P2P no channel exists: one is created for the L1. An L1 that
    is not local DRAM with a buffer, a channel without a local client, and
    an engine an L1 cannot choose are refused."""
    created: list[tuple[Any, ...]] = []
    channel = FakeLocalChannel([])

    def get_channel() -> FakeLocalChannel:
        if not created:
            raise RuntimeError("not initialized")
        return channel

    monkeypatch.setattr(local_region, "get_transfer_channel_context", get_channel)
    monkeypatch.setattr(
        local_region,
        "initialize_transfer_channel_context",
        lambda kind, desc, **urls: created.append((kind, desc, urls)),
    )
    l1 = LOCAL_L1_MEMORY[LOCAL_L1]
    try:
        choose_l1_engine("nic_dma", LOCAL_L1, l1)
        urls = {"listen_url": "", "advertise_url": ""}
        assert created == [("nixl", l1.memory_desc, urls)]

        shadow = MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW)
        with pytest.raises(ValueError):
            choose_l1_engine("nic_dma", SHADOW_L1, L1MemoryInfo(shadow, None, 1))
        with pytest.raises(ValueError):
            choose_l1_engine("nvme_dma", LOCAL_L1, l1)

        def no_local_client() -> None:
            raise NotImplementedError

        monkeypatch.setattr(
            channel, "get_local_transfer_channel_client", no_local_client
        )
        with pytest.raises(NotImplementedError):
            choose_l1_engine("nic_dma", LOCAL_L1, l1)
    finally:
        reset_l1_engine_choices()
