# SPDX-License-Identifier: Apache-2.0
"""Per-chunk engine selection: memory tags to engine, the split into runs,
and the copy path of each run. Copy paths are stubbed, so no CUDA build is
needed."""

# Standard
from typing import Callable
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.api import RowSpan
from lmcache.v1.common.assembled_chunk import AssembledChunk
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    MemoryObj,
    MemoryObjMetadata,
)
from lmcache.v1.multiprocess.object_group_transfer import (
    assembled_dma,
    dispatch,
    gpu_dma,
    transfer_kv_per_object_group,
)
from lmcache.v1.multiprocess.object_group_transfer.api import StepTransfer
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAContext,
    DMAFlushResult,
    retrieve_dma_contexts,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    get_dma_context,
    maybe_execute_bulky_transfer,
    run_step,
    select_engine,
    split_into_runs,
    stage,
)
from lmcache.v1.multiprocess.object_group_transfer.gpu_dma import GpuDmaEngine
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import NvmeDmaEngine
from tests.v1.multiprocess.dma_test_utils import attach_dma_contexts
import lmcache.lmcache_native as lmcache_native

GPU = TransferEngine.GPU_DMA
NVME = TransferEngine.NVME_DMA
NIC = TransferEngine.NIC_DMA
ASM = TransferEngine.ASSEMBLED_DMA


_TAGS_BY_L1 = {
    1: MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL),
    2: MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL),
    3: MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW),
    4: MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL),
    5: MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW),
    6: MemoryTags(MemorySegment.STORAGE, MemoryResidency.LOCAL),
}


def _cache_context() -> MagicMock:
    """A cache context whose storage manager has L1 managers 1 to 6."""
    return attach_dma_contexts(MagicMock(), _TAGS_BY_L1.__getitem__)


def _owned_by(l1_manager_id: int | None) -> MemoryObj:
    """An object of any class, owned by that L1 manager."""
    obj = MagicMock(spec=MemoryObj)
    obj.get_l1_manager.return_value = l1_manager_id
    return obj


def _host() -> MemoryObj:
    return _owned_by(1)


def _storage() -> MemoryObj:
    return _owned_by(2)


def _peer() -> MemoryObj:
    return _owned_by(3)


def _assembled() -> AssembledChunk:
    return MagicMock(spec=AssembledChunk)


def _objects(pattern: str) -> list[MemoryObj | AssembledChunk | None]:
    """``h`` host object, ``s`` storage-backed object, ``p`` object a peer
    owns, ``a`` assembled chunk, ``-`` missing."""
    make: dict[str, Callable[[], MemoryObj | AssembledChunk | None]] = {
        "h": _host,
        "s": _storage,
        "p": _peer,
        "a": _assembled,
        "-": lambda: None,
    }
    return [make[c]() for c in pattern]


@pytest.mark.parametrize(
    "l1_manager_id, expected",
    [
        (1, GPU),
        (2, NVME),
        (3, NIC),
        # Device-DAX, and a borrow from shared CXL memory.
        (4, GPU),
        (5, GPU),
        # Not from an L1: host memory, as before.
        (None, GPU),
    ],
)
def test_engine_follows_the_memory_tags_of_the_objects_l1(l1_manager_id, expected):
    assert select_engine(_cache_context(), _owned_by(l1_manager_id)) is expected


def test_an_l1_with_unmapped_tags_selects_no_engine():
    with pytest.raises(KeyError):
        select_engine(_cache_context(), _owned_by(6))


def test_a_cxl_borrow_is_moved_by_gpu_dma_and_keeps_its_lease(monkeypatch):
    """The object's class does not decide; the transfer ends no lease."""
    released: list[int] = []
    obj = BorrowedMemoryObj(MemoryObjMetadata(torch.Size([64]), torch.uint8, 0, 64, 1))
    obj.bind(
        (lambda: not released, lambda: released.append(1)),
        read_many=MagicMock(),
        address=0,
        source="peer",
    )
    obj.set_l1_manager(5)
    plans: list[tuple[int, int]] = []
    monkeypatch.setattr(gpu_dma, "batch_memcpy_available", lambda: False)
    monkeypatch.setattr(gpu_dma, "native_plan_available", lambda: True)
    monkeypatch.setattr(
        gpu_dma,
        "run_object_group_transfer_plan",
        lambda *a, **k: plans.append(k["chunk_range"]),
    )
    transfer_kv_per_object_group(
        _cache_context(),
        block_ids_gpu=[MagicMock()],
        memory_objs=[obj],
        object_group_id=0,
        batch_size=4,
        skip_first_n_tokens=0,
        direction=lmcache_native.TransferDirection.H2D,
        transfer_key="test",
    )
    assert plans == [(0, 1)]
    assert released == [] and obj.is_valid()


def test_an_assembled_chunk_selects_its_own_engine():
    assert select_engine(_cache_context(), _assembled()) is ASM


def test_assembled_chunks_are_only_staged_host_to_device() -> None:
    """Assembled chunks are a read-side source: staging one D2H is refused."""
    with pytest.raises(ValueError):
        stage(
            ASM,
            [_assembled()],
            [MagicMock()],
            lmcache_native.TransferDirection.D2H,
        )


def test_staging_an_object_a_peer_owns_is_not_implemented():
    with pytest.raises(NotImplementedError):
        stage(
            NIC,
            [_peer()],
            [MagicMock()],
            lmcache_native.TransferDirection.H2D,
        )


def _step(
    memory_objs: list, block_ids: list[torch.Tensor], calls: list
) -> StepTransfer:
    """A step that records what it is asked, with one region per object."""

    def staging_regions(staging: object) -> list:
        calls.append(("targets", staging))
        return [f"region-{index}" for index in range(len(memory_objs))]

    def launch_kernels(staging: object, ids: list[torch.Tensor]) -> None:
        calls.append(("launch", staging, ids))

    return StepTransfer(
        memory_objs,
        block_ids,
        staging_regions,
        launch_kernels,
        lmcache_native.TransferDirection.H2D,
    )


@pytest.mark.parametrize(
    "l1_manager_id, staged",
    [
        (1, True),  # DRAM
        (4, True),  # Device-DAX
        (None, True),  # no L1: host memory
        (5, False),  # a borrow from shared CXL memory: no local bytes
        (2, False),  # GDS
        (3, False),  # owned by a peer
    ],
)
def test_assembled_sources_must_be_local_host_memory_by_their_l1_tags(
    monkeypatch: pytest.MonkeyPatch, l1_manager_id: int | None, staged: bool
) -> None:
    """An assembled chunk reads only sources whose L1 tags say local host
    memory (GPU DMA moves them and they are not borrowed), whatever their
    class; any other source is refused before the step stages or launches
    anything."""
    stages: list[tuple] = []
    monkeypatch.setattr(
        assembled_dma.AssembledDmaEngine,
        "stage",
        lambda self, *args: stages.append(args),
    )
    chunk = MagicMock(spec=AssembledChunk)
    chunk.parts = ((_owned_by(l1_manager_id), (RowSpan(0, 0, 8),)),)
    calls: list = []
    step = _step([chunk], [MagicMock()], calls)

    if staged:
        run_step(ASM, _cache_context(), step)
        assert len(stages) == 1
    else:
        with pytest.raises(ValueError):
            run_step(ASM, _cache_context(), step)
        assert stages == [] and not [c for c in calls if c[0] == "launch"]


@pytest.fixture
def cache_context(monkeypatch) -> MagicMock:
    """A mocked cache context with a context for every engine."""
    return _cache_context()


class _OffStreamEngine:
    """Records what its context flushes; a test finishes a submission by hand."""

    def __init__(self) -> None:
        self.submitted: list[tuple] = []

    def context(self, cache_context: MagicMock) -> DMAContext:
        """A context that keeps its steps and submits them at its flush."""
        submitted = self.submitted

        class _Context(DMAContext):
            def __init__(self) -> None:
                super().__init__(MagicMock(), cache_context)
                self._steps: list[StepTransfer] = []

            def run_step(self, step: StepTransfer) -> None:
                self._steps.append(step)

            def flush(self, on_done) -> None:
                submitted.append((cache_context, self._steps, on_done))

            def maybe_execute_bulky_transfer(self, transfer) -> bool:
                return False

            def close(self) -> None:
                pass

        return _Context()


@pytest.fixture
def nic_engine(cache_context) -> _OffStreamEngine:
    """An off-stream engine whose context replaces the NIC placeholder."""
    engine = _OffStreamEngine()
    context = engine.context(cache_context)
    attached = cache_context.dma_context
    cache_context.dma_context = lambda kind: context if kind is NIC else attached(kind)
    return engine


@pytest.mark.parametrize(
    "engine, engine_type, make",
    [(GPU, GpuDmaEngine, _host), (NVME, NvmeDmaEngine, _storage)],
)
def test_an_on_stream_step_is_staged_then_launched_and_queued_at_once(
    monkeypatch, engine, engine_type, make, cache_context
):
    """Staged into the context's buffer, launched with the step's block ids,
    and reported queued right away."""
    calls: list = []
    monkeypatch.setattr(
        engine_type,
        "stage",
        lambda self, *args: calls.append(("stage", engine, *args)),
    )
    context, objs, ids = cache_context, [make()], [torch.arange(2)]
    done: list[DMAFlushResult] = []
    with retrieve_dma_contexts() as dma_contexts:
        run_step(engine, context, _step(objs, ids, calls))
        dma_contexts.flush(DMAFlushResult.OK, done.append)
    assert calls == [
        ("targets", context),
        ("stage", engine, objs, ["region-0"], lmcache_native.TransferDirection.H2D),
        ("launch", context, ids),
    ]
    assert done == [DMAFlushResult.OK]


@pytest.mark.parametrize("result", list(DMAFlushResult))
def test_an_off_stream_step_is_queued_when_its_engine_says_so(
    nic_engine, result, cache_context
):
    """The transfer neither stages nor launches it; the engine gets it after
    the transfers ran and reports when it is queued."""
    calls: list = []
    context, objs = cache_context, [_peer()]
    done: list[DMAFlushResult] = []
    with retrieve_dma_contexts() as dma_contexts:
        run_step(NIC, context, _step(objs, [torch.arange(2)], calls))
        assert nic_engine.submitted == []
        dma_contexts.flush(DMAFlushResult.OK, done.append)
    ((submitted_context, steps, on_done),) = nic_engine.submitted
    assert submitted_context is context
    assert [step.memory_objs for step in steps] == [objs]
    assert calls == [] and done == []
    on_done(result)
    assert done == [result]


def test_a_step_of_objects_a_peer_owns_is_not_implemented(cache_context):
    """Inside a retrieve and outside one."""
    step = _step([_peer()], [torch.arange(2)], [])
    with pytest.raises(NotImplementedError):
        run_step(NIC, cache_context, step)
    with retrieve_dma_contexts(), pytest.raises(NotImplementedError):
        run_step(NIC, cache_context, step)


def test_an_off_stream_step_outside_a_retrieve_is_an_error(nic_engine, cache_context):
    """Nothing would flush its context later; not a missing feature."""
    with pytest.raises(RuntimeError, match="retrieve_dma_contexts") as error:
        run_step(NIC, cache_context, _step([_peer()], [torch.arange(2)], []))
    assert error.type is RuntimeError


def test_a_failed_retrieve_still_flushes_its_contexts(nic_engine, cache_context):
    """A context may have work in flight: the request is done when it says
    so, and stays failed whatever it reports."""
    done: list[DMAFlushResult] = []
    with retrieve_dma_contexts() as dma_contexts:
        run_step(NIC, cache_context, _step([_peer()], [torch.arange(2)], []))
        dma_contexts.flush(DMAFlushResult.FAILED, done.append)
    ((_, _, on_done),) = nic_engine.submitted
    assert done == []
    on_done(DMAFlushResult.OK)
    assert done == [DMAFlushResult.FAILED]


def test_a_request_ends_with_the_worst_outcome(nic_engine, cache_context):
    done: list[DMAFlushResult] = []
    with retrieve_dma_contexts() as dma_contexts:
        run_step(NIC, cache_context, _step([_peer()], [torch.arange(2)], []))
        dma_contexts.flush(DMAFlushResult.FAILED, done.append)
    nic_engine.submitted[0][2](DMAFlushResult.UNCONFIRMED)
    assert done == [DMAFlushResult.UNCONFIRMED]


def test_requests_overlap_only_if_every_context_of_the_request_allows_it(
    monkeypatch, nic_engine, cache_context
):
    """A context keeps one client's requests one after another by default."""
    context = get_dma_context(cache_context, NIC)
    with retrieve_dma_contexts() as dma_contexts:
        run_step(NIC, cache_context, _step([_peer()], [torch.arange(2)], []))
        assert not dma_contexts.requests_may_overlap()
        monkeypatch.setattr(type(context), "requests_may_overlap", lambda self: True)
        assert dma_contexts.requests_may_overlap()


def test_a_bulky_transfer_notes_its_context_for_the_flush(
    monkeypatch, nic_engine, cache_context
):
    """A context that takes a whole run and moves it later is flushed too."""
    context = get_dma_context(cache_context, NIC)
    monkeypatch.setattr(
        type(context), "maybe_execute_bulky_transfer", lambda self, transfer: True
    )
    done: list[DMAFlushResult] = []
    with retrieve_dma_contexts() as dma_contexts:
        assert maybe_execute_bulky_transfer(NIC, cache_context, MagicMock())
        dma_contexts.flush(DMAFlushResult.OK, done.append)
    ((_, steps, on_done),) = nic_engine.submitted
    assert steps == [] and done == []
    on_done(DMAFlushResult.OK)
    assert done == [DMAFlushResult.OK]


def test_a_retrieve_is_queued_once_after_every_context_reported(
    monkeypatch, nic_engine, cache_context
):
    """An on-stream step and an off-stream one: the retrieve is queued when
    the off-stream context says so, with what it reported."""
    monkeypatch.setattr(GpuDmaEngine, "stage", lambda self, *args: None)
    context = cache_context
    done: list[DMAFlushResult] = []
    with retrieve_dma_contexts() as dma_contexts:
        run_step(GPU, context, _step([_host()], [torch.arange(2)], []))
        run_step(NIC, context, _step([_peer()], [torch.arange(2)], []))
        run_step(NIC, context, _step([_peer()], [torch.arange(2)], []))
        dma_contexts.flush(DMAFlushResult.OK, done.append)
    ((_, steps, on_done),) = nic_engine.submitted
    assert len(steps) == 2 and done == []
    on_done(DMAFlushResult.FAILED)
    assert done == [DMAFlushResult.FAILED]


def test_a_context_reporting_twice_does_not_stand_in_for_another(cache_context):
    """The retrieve is queued only once every context reported."""
    kept: list = []

    class _Context(DMAContext):
        def __init__(self, flush) -> None:
            super().__init__(MagicMock(), cache_context)
            self._flush = flush

        def run_step(self, step: StepTransfer) -> None:
            pass

        def flush(self, on_done) -> None:
            self._flush(on_done)

        def maybe_execute_bulky_transfer(self, transfer) -> bool:
            return False

        def close(self) -> None:
            pass

    def twice(on_done) -> None:
        on_done(True)
        on_done(True)

    contexts = {NIC: _Context(twice), GPU: _Context(kept.append)}
    cache_context.dma_context = contexts.__getitem__
    done: list[bool] = []
    with retrieve_dma_contexts() as dma_contexts:
        run_step(NIC, cache_context, _step([_peer()], [torch.arange(2)], []))
        run_step(GPU, cache_context, _step([_host()], [torch.arange(2)], []))
        dma_contexts.flush(True, done.append)
    assert done == []
    kept[0](True)
    assert done == [True]


@pytest.mark.parametrize(
    "pattern, expected",
    [
        ("", []),
        ("hhhh", [(GPU, 0, 4)]),
        ("ssss", [(NVME, 0, 4)]),
        ("hhsshh", [(GPU, 0, 2), (NVME, 2, 4), (GPU, 4, 6)]),
        ("shhs", [(NVME, 0, 1), (GPU, 1, 3), (NVME, 3, 4)]),
        ("hppsp", [(GPU, 0, 1), (NIC, 1, 3), (NVME, 3, 4), (NIC, 4, 5)]),
        # A missing chunk joins the run of the next object ...
        ("--ss", [(NVME, 0, 4)]),
        ("hh-ss", [(GPU, 0, 2), (NVME, 2, 5)]),
        # ... or the previous one when nothing follows it.
        ("ss--", [(NVME, 0, 4)]),
        ("---", [(GPU, 0, 3)]),
        ("hhaah", [(GPU, 0, 2), (ASM, 2, 4), (GPU, 4, 5)]),
    ],
)
def test_chunks_split_into_consecutive_same_engine_runs(pattern, expected):
    assert split_into_runs(_cache_context(), _objects(pattern)) == expected


def _transfer(monkeypatch, pattern: str) -> list[tuple[str, tuple[int, int]]]:
    """Run the dispatcher with the copy paths stubbed and no direct copy;
    return each run's path and chunk range, in call order."""
    calls: list[tuple[str, tuple[int, int]]] = []
    monkeypatch.setattr(gpu_dma, "batch_memcpy_available", lambda: False)
    monkeypatch.setattr(gpu_dma, "native_plan_available", lambda: True)
    monkeypatch.setattr(
        gpu_dma,
        "run_object_group_transfer_plan",
        lambda *a, **k: calls.append(("plan", k["chunk_range"])),
    )
    monkeypatch.setattr(
        dispatch,
        "run_staged_loop",
        lambda *a, **k: calls.append((k["run_step"].args[0].value, k["chunk_range"])),
    )
    transfer_kv_per_object_group(
        _cache_context(),
        block_ids_gpu=[MagicMock()],
        memory_objs=_objects(pattern),
        object_group_id=0,
        batch_size=4,
        skip_first_n_tokens=0,
        direction=lmcache_native.TransferDirection.H2D,
        transfer_key="test",
        block_ids_host=[[1, 2]],
    )
    return calls


def test_single_engine_group_is_one_transfer_over_every_chunk(monkeypatch):
    assert _transfer(monkeypatch, "hhhhh") == [("plan", (0, 5))]


def test_empty_group_runs_no_copy_path(monkeypatch):
    assert _transfer(monkeypatch, "") == []


def test_each_run_goes_to_its_engine_in_chunk_order(monkeypatch):
    """Only host memory may use the native plan; the other engines stage one
    batch at a time."""
    assert _transfer(monkeypatch, "hhpppsh") == [
        ("plan", (0, 2)),
        ("nic_dma", (2, 5)),
        ("nvme_dma", (5, 6)),
        ("plan", (6, 7)),
    ]


def test_assembled_chunks_skip_the_direct_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With the direct path available, plain host runs take it and the
    assembled chunks between them are staged by their own engine."""
    calls: list[tuple[str, tuple[int, int]]] = []
    # The mock chunks have no sources for the engine's native plan.
    monkeypatch.setattr(assembled_dma, "native_plan_available", lambda: False)
    monkeypatch.setattr(gpu_dma, "batch_memcpy_available", lambda: True)
    monkeypatch.setattr(gpu_dma, "direct_transfer_supported", lambda *a: True)
    monkeypatch.setattr(
        gpu_dma,
        "run_direct_transfer",
        lambda *a, **k: calls.append(("direct", k["chunk_range"])),
    )
    monkeypatch.setattr(
        dispatch,
        "run_staged_loop",
        lambda *a, **k: calls.append((k["run_step"].args[0].value, k["chunk_range"])),
    )
    transfer_kv_per_object_group(
        _cache_context(),
        block_ids_gpu=[MagicMock()],
        memory_objs=_objects("hhaah"),
        object_group_id=0,
        batch_size=4,
        skip_first_n_tokens=0,
        direction=lmcache_native.TransferDirection.H2D,
        transfer_key="test",
        block_ids_host=[[1, 2]],
    )
    assert calls == [
        ("direct", (0, 2)),
        ("assembled_dma", (2, 4)),
        ("direct", (4, 5)),
    ]


def test_host_memory_stages_per_batch_without_the_native_plan(monkeypatch):
    calls: list[tuple[str, tuple[int, int]]] = []
    monkeypatch.setattr(gpu_dma, "batch_memcpy_available", lambda: False)
    monkeypatch.setattr(gpu_dma, "native_plan_available", lambda: False)
    monkeypatch.setattr(
        dispatch,
        "run_staged_loop",
        lambda *a, **k: calls.append((k["run_step"].args[0].value, k["chunk_range"])),
    )
    transfer_kv_per_object_group(
        _cache_context(),
        block_ids_gpu=[MagicMock()],
        memory_objs=_objects("hh"),
        object_group_id=0,
        batch_size=4,
        skip_first_n_tokens=0,
        direction=lmcache_native.TransferDirection.H2D,
        transfer_key="test",
    )
    assert calls == [("gpu_dma", (0, 2))]
