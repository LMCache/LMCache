# SPDX-License-Identifier: Apache-2.0
"""LocalNicDmaContext: the server's own DRAM L1 objects move through the
transfer channel's local client. A store writes only after its gather
kernels finished and returns only after the write; a retrieve is read like
a peer's object."""

# Standard
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any, Callable, Iterator
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.internal_api import L1MemoryDesc, L1MemoryInfo
from lmcache.v1.multiprocess.affinity_pool import AffinityThreadPool
from lmcache.v1.multiprocess.object_group_transfer import nic_dma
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
    build_dma_contexts,
    get_dma_context,
    reset_l1_engine_choices,
    run_step,
    select_engine,
    use_nic_dma_for_dram_l1,
)
from lmcache.v1.multiprocess.object_group_transfer.gpu_dma import GpuDmaContext
from lmcache.v1.multiprocess.object_group_transfer.nic_dma import (
    LocalNicDmaContext,
    NicDmaEngine,
)
from tests.v1.multiprocess.object_group_transfer.nic_dma_test_utils import (
    CHUNK_BYTES,
    D2H,
    H2D,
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

OK = DMAFlushResult.OK
_WATCHER = "lmcache-nic-dma"
# Long enough for a store to act on a state it must not act on.
_SETTLE_S = 0.05
_LOCAL_NIC = TransferEngine.LOCAL_NIC_DMA
_LOCAL_DRAM = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)


@pytest.fixture
def local(monkeypatch: pytest.MonkeyPatch) -> Iterator[SimpleNamespace]:
    """A cache context whose DRAM L1 uses local NIC DMA: four staging slots
    (two per half) and a fake channel.

    on_worker(task) submits task to the affinity worker and returns its
    future. gathered is set to let a store's wait for the stream return; it
    starts set. log holds the gathers, the stream waits, the submits and the
    kernels in order.
    """
    log: list[Any] = []
    events: list[FakeKernelEvent] = []
    channel = FakeLocalChannel(log)
    gathered = threading.Event()
    gathered.set()

    def record_completion_event(device: object, stream: object) -> FakeKernelEvent:
        events.append(FakeKernelEvent())
        return events[-1]

    def synchronize_stream(device: object, stream: object) -> None:
        assert gathered.wait(timeout=5)
        log.append("synchronized")

    monkeypatch.setattr(nic_dma, "get_transfer_channel_context", lambda: channel)
    monkeypatch.setattr(nic_dma, "record_completion_event", record_completion_event)
    monkeypatch.setattr(nic_dma, "synchronize_stream", synchronize_stream)
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * CHUNK_BYTES)
    # The fake cache context is on the CPU, which a CUDA build refuses.
    monkeypatch.setattr(nic_dma.torch_dev, "device", lambda device: nullcontext())
    monkeypatch.setattr(nic_dma.torch_dev, "stream", lambda stream: nullcontext())
    cache_context: Any = FakeCacheContext(max_batch_size=2)
    use_nic_dma_for_dram_l1(LOCAL_L1_MEMORY)
    build_dma_contexts(cache_context, LOCAL_L1_TAGS)
    pool = AffinityThreadPool(1, thread_name_prefix="local-nic-test")

    def on_worker(task: Callable[[], Any]) -> "Future[Any]":
        return pool.submit(task, affinity_key=1)

    def store(*steps: StepTransfer) -> "Future[Any]":
        """Run store steps as a transfer outside a retrieve does."""

        def task() -> None:
            for step in steps:
                run_step(_LOCAL_NIC, cache_context, step)

        return on_worker(task)

    yield SimpleNamespace(
        log=log,
        events=events,
        channel=channel,
        gathered=gathered,
        cache_context=cache_context,
        context=get_dma_context(cache_context, _LOCAL_NIC),
        on_worker=on_worker,
        store=store,
    )
    gathered.set()
    for task_id in channel.unfinished_tasks():
        channel.finish(task_id, False)
    for event in events:
        event.complete = True
    pool.shutdown()
    cache_context.close()
    reset_l1_engine_choices()


def test_a_store_writes_after_its_gather_and_returns_after_the_write(local) -> None:
    """The write is submitted once the stream passed the gather kernels, from
    the staging slot to the object's L1 address, and the step returns once
    the write finished."""
    obj = local.channel.local_obj(chunk=5)
    local.gathered.clear()
    done = local.store(gather_step([obj], [7], local.log))
    wait_until(lambda: local.log == [("gathered", [7])])
    time.sleep(_SETTLE_S)
    assert local.channel.tasks == []

    local.gathered.set()
    (task,) = local.channel.wait_for_tasks(1)
    (region,) = local.channel.regions
    kind, task_region, ((staging_offset, l1_offset, size),) = local.channel.tasks[task]
    assert (kind, task_region) == ("write", region)
    assert (l1_offset, size) == (5 * CHUNK_BYTES, CHUNK_BYTES)
    assert staging_offset % CHUNK_BYTES == 0
    time.sleep(_SETTLE_S)
    assert not done.done()

    local.channel.finish(task, True)
    done.result(timeout=5)
    assert local.channel.l1_bytes(obj) == bytes([7]) * CHUNK_BYTES
    assert [e if isinstance(e, str) else e[0] for e in local.log] == [
        "gathered",
        "synchronized",
        "write",
        "landed",
    ]


def test_a_failed_write_raises_and_its_half_is_used_again(local) -> None:
    obj = local.channel.local_obj(chunk=0)
    done = local.store(gather_step([obj], [1], local.log))
    (task,) = local.channel.wait_for_tasks(1)
    local.channel.finish(task, False)
    with pytest.raises(RuntimeError):
        done.result(timeout=5)
    assert local.channel.l1_bytes(obj) == bytes(CHUNK_BYTES)

    done = local.store(gather_step([obj], [2], local.log))
    tasks = local.channel.wait_for_tasks(2)
    assert local.channel.tasks[1][2][0][0] == local.channel.tasks[0][2][0][0]
    local.channel.finish(tasks[1], True)
    done.result(timeout=5)
    assert local.channel.l1_bytes(obj) == bytes([2]) * CHUNK_BYTES


def test_a_write_that_does_not_stop_is_unconfirmed_and_keeps_its_half(
    local, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store reports that the write may still run; the next store takes
    the other half, since the write can still read the first."""
    monkeypatch.setattr(nic_dma, "LOCAL_TRANSFER_TIMEOUT_S", 0.01)
    monkeypatch.setattr(nic_dma, "_UNCONFIRMED_AFTER_S", 0.01)
    first, second = local.channel.local_obj(0), local.channel.local_obj(1)
    done = local.store(gather_step([first], [1], local.log))
    local.channel.wait_for_tasks(1)
    with pytest.raises(UnconfirmedDMAError):
        done.result(timeout=5)

    done = local.store(gather_step([second], [2], local.log))
    tasks = local.channel.wait_for_tasks(2)
    spans = [local.channel.tasks[task][2][0] for task in tasks]
    assert abs(spans[0][0] - spans[1][0]) >= 2 * CHUNK_BYTES
    local.channel.finish(tasks[1], True)
    done.result(timeout=5)


def test_a_run_is_stored_with_one_write_per_filled_half(
    local, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three chunks with two slots per half: the first write carries two
    chunks, and the third chunk is gathered only after it finished."""
    objs = [local.channel.local_obj(chunk) for chunk in (3, 1, 2)]

    def run_staged_loop(*args: Any, run_step: Any, **kwargs: Any) -> None:
        for index, obj in enumerate(objs):
            run_step(gather_step([obj], [index + 1], local.log))

    monkeypatch.setattr(nic_dma, "run_staged_loop", run_staged_loop)
    transfer = BulkyTransfer(objs, 0, (0, 3), 0, D2H, 1, "t", [], [])
    done = local.on_worker(lambda: local.context.maybe_execute_bulky_transfer(transfer))
    (first,) = local.channel.wait_for_tasks(1)
    assert [span[1] for span in local.channel.tasks[first][2]] == [
        3 * CHUNK_BYTES,
        CHUNK_BYTES,
    ]
    time.sleep(_SETTLE_S)
    assert ("gathered", [3]) not in local.log

    local.channel.finish(first, True)
    _, second = local.channel.wait_for_tasks(2)
    assert [span[1] for span in local.channel.tasks[second][2]] == [2 * CHUNK_BYTES]
    local.channel.finish(second, True)
    assert done.result(timeout=5) is True
    assert [local.channel.l1_bytes(obj)[0] for obj in objs] == [1, 2, 3]


def test_a_store_whose_gather_fails_writes_nothing_later(local) -> None:
    """A step that failed drops what the store gathered before it: the next
    store's write carries only its own chunk."""
    stale, fresh = local.channel.local_obj(0), local.channel.local_obj(1)
    broken = gather_step([local.channel.local_obj(2)], [9], local.log)
    broken.launch_kernels = lambda staging, ids: 1 / 0  # type: ignore[assignment]

    def task() -> None:
        local.context.run_step(gather_step([stale], [1], local.log))
        local.context.run_step(broken)

    with pytest.raises(ZeroDivisionError):
        local.on_worker(task).result(timeout=5)
    # The half is reused once the stream passed the kernels queued into it.
    wait_until(lambda: len(local.events) == 1)
    local.events[0].complete = True

    done = local.store(gather_step([fresh], [2], local.log))
    (task_id,) = local.channel.wait_for_tasks(1)
    assert [span[1] for span in local.channel.tasks[task_id][2]] == [CHUNK_BYTES]
    local.channel.finish(task_id, True)
    done.result(timeout=5)
    assert local.channel.l1_bytes(stale) == bytes(CHUNK_BYTES)


def test_a_bulky_retrieve_is_left_to_its_steps(local) -> None:
    transfer = BulkyTransfer([], 0, (0, 0), 0, H2D, 1, "t", [], [])
    assert local.context.maybe_execute_bulky_transfer(transfer) is False
    assert local.channel.tasks == []


def test_a_retrieve_reads_from_the_l1_and_scatters_after_the_read(local) -> None:
    """One read for the wave, from the objects' L1 addresses; the kernels
    are queued on the watcher thread once it finished."""
    objs = [local.channel.local_obj(chunk) for chunk in (4, 9)]
    for fill, obj in enumerate(objs, start=1):
        obj.raw_data.fill_(fill)
    done: list[tuple[DMAFlushResult, str]] = []

    def on_done(result: DMAFlushResult) -> None:
        done.append((result, threading.current_thread().name))

    def task() -> None:
        with retrieve_dma_contexts() as contexts:
            run_step(_LOCAL_NIC, local.cache_context, chunk_step(objs, local.log))
            contexts.flush(OK, on_done)

    local.on_worker(task).result(timeout=5)
    (read,) = local.channel.wait_for_tasks(1)
    kind, _, spans = local.channel.tasks[read]
    assert kind == "read"
    assert [span[1:] for span in spans] == [
        (4 * CHUNK_BYTES, CHUNK_BYTES),
        (9 * CHUNK_BYTES, CHUNK_BYTES),
    ]
    time.sleep(_SETTLE_S)
    assert kernels(local.log) == [] and done == []

    local.channel.finish(read, True)
    wait_until(lambda: bool(done))
    assert done == [(OK, _WATCHER)]
    assert kernels(local.log) == [
        (
            "kernels",
            _WATCHER,
            [bytes([1]) * CHUNK_BYTES, bytes([2]) * CHUNK_BYTES],
            [[0, 1]],
        )
    ]


def test_a_retrieve_step_outside_a_retrieve_waits_for_its_kernels(local) -> None:
    """A transfer outside retrieve_dma_contexts returns with its kernels
    queued, as it does with host/GPU copies."""
    obj = local.channel.local_obj(chunk=2)
    obj.raw_data.fill_(3)
    done = local.on_worker(
        lambda: run_step(_LOCAL_NIC, local.cache_context, chunk_step([obj], local.log))
    )
    (read,) = local.channel.wait_for_tasks(1)
    time.sleep(_SETTLE_S)
    assert not done.done()

    local.channel.finish(read, True)
    done.result(timeout=5)
    assert kernels(local.log)[0][2] == [bytes([3]) * CHUNK_BYTES]


def test_only_the_chosen_l1_uses_local_nic_dma(local) -> None:
    """The unfull-chunk L1 has the same memory tags and keeps host/GPU
    copies, as does an object no L1 owns."""
    chosen = local.channel.local_obj(0)
    other = local.channel.local_obj(1, owner=UNFULL_CHUNK_L1)
    assert select_engine(local.cache_context, chosen) is _LOCAL_NIC
    assert select_engine(local.cache_context, other) is TransferEngine.GPU_DMA
    assert isinstance(local.context, LocalNicDmaContext)


def test_without_a_choice_a_dram_l1_keeps_host_gpu_copies() -> None:
    """The default: no local NIC context is built and no staging registered."""
    channel = FakeLocalChannel([])
    cache_context: Any = FakeCacheContext()
    build_dma_contexts(cache_context, LOCAL_L1_TAGS)
    obj = channel.local_obj(0)
    assert select_engine(cache_context, obj) is TransferEngine.GPU_DMA
    assert isinstance(
        get_dma_context(cache_context, TransferEngine.GPU_DMA), GpuDmaContext
    )
    with pytest.raises(LookupError):
        get_dma_context(cache_context, _LOCAL_NIC)
    assert cache_context.allocated == []


def test_a_reset_choice_no_longer_routes_new_cache_contexts(local) -> None:
    """What a server does at close: the next server starts from the default."""
    reset_l1_engine_choices()
    cache_context: Any = FakeCacheContext()
    build_dma_contexts(cache_context, LOCAL_L1_TAGS)
    obj = local.channel.local_obj(0)
    assert select_engine(cache_context, obj) is TransferEngine.GPU_DMA
    with pytest.raises(LookupError):
        get_dma_context(cache_context, _LOCAL_NIC)


def test_a_context_that_gets_no_local_client_deregisters_its_staging(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    channel = FakeLocalChannel([])

    def no_client() -> None:
        raise NotImplementedError

    monkeypatch.setattr(channel, "get_local_transfer_channel_client", no_client)
    monkeypatch.setattr(nic_dma, "get_transfer_channel_context", lambda: channel)
    cache_context: Any = FakeCacheContext()
    with pytest.raises(NotImplementedError):
        LocalNicDmaContext(NicDmaEngine(), cache_context)
    assert channel.regions == {} and len(channel.deregistered) == 1


def _l1(tags: MemoryTags, registerable: bool) -> L1MemoryInfo:
    desc = L1MemoryDesc(ptr=4096, size=8192, align_bytes=64) if registerable else None
    return L1MemoryInfo(memory_tags=tags, memory_desc=desc, read_ttl_seconds=1)


def test_the_first_local_dram_l1_is_registered_with_a_new_channel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without P2P no channel exists: one is created for the L1, with no
    server. A shadow L1 and the later unfull-chunk L1 are passed over."""
    created: list[tuple[Any, ...]] = []

    def no_channel() -> None:
        raise RuntimeError("not initialized")

    def initialize(kind: str, desc: Any, listen_url: str, advertise_url: str) -> None:
        created.append((kind, desc, listen_url, advertise_url))

    monkeypatch.setattr(nic_dma, "get_transfer_channel_context", no_channel)
    monkeypatch.setattr(nic_dma, "initialize_transfer_channel_context", initialize)
    l1_memory = {
        SHADOW_L1: _l1(MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW), False),
        LOCAL_L1: _l1(_LOCAL_DRAM, True),
        UNFULL_CHUNK_L1: _l1(_LOCAL_DRAM, True),
    }
    assert nic_dma.open_local_l1_channel(l1_memory, "nixl") == LOCAL_L1
    assert created == [("nixl", l1_memory[LOCAL_L1].memory_desc, "", "")]


def test_an_existing_channel_is_used_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """P2P registered the same L1 with its channel."""
    monkeypatch.setattr(nic_dma, "get_transfer_channel_context", lambda: object())
    monkeypatch.setattr(
        nic_dma, "initialize_transfer_channel_context", lambda *args, **kwargs: 1 / 0
    )
    l1_memory = {LOCAL_L1: _l1(_LOCAL_DRAM, True)}
    assert nic_dma.open_local_l1_channel(l1_memory, "nixl") == LOCAL_L1


def test_a_server_without_a_registerable_dram_l1_is_refused() -> None:
    with pytest.raises(ValueError):
        use_nic_dma_for_dram_l1({LOCAL_L1: _l1(_LOCAL_DRAM, False)})
