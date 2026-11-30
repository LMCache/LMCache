# SPDX-License-Identifier: Apache-2.0
"""Per-chunk engine selection: object type to engine, the split into runs,
and the copy path of each run. Copy paths are stubbed, so no CUDA build is
needed."""

# Standard
from unittest.mock import MagicMock

# Third Party
import pytest

# First Party
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    GDSMemoryObject,
    MemoryObj,
)
from lmcache.v1.multiprocess.object_group_transfer import (
    dispatch,
    transfer_kv_per_object_group,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    select_engine,
    split_into_runs,
    stage,
)
import lmcache.lmcache_native as lmcache_native

GPU = TransferEngine.GPU_DMA
NVME = TransferEngine.NVME_DMA
NIC = TransferEngine.NIC_DMA


def _host() -> MemoryObj:
    return MagicMock(spec=MemoryObj)


def _storage() -> MemoryObj:
    return MagicMock(spec=GDSMemoryObject)


def _peer() -> MemoryObj:
    return MagicMock(spec=BorrowedMemoryObj)


def _objects(pattern: str) -> list[MemoryObj | None]:
    """``h`` host object, ``s`` storage-backed object, ``p`` object a peer
    owns, ``-`` missing."""
    make = {"h": _host, "s": _storage, "p": _peer, "-": lambda: None}
    return [make[c]() for c in pattern]


def test_engine_follows_the_object_type():
    assert select_engine(_host()) is GPU
    assert select_engine(_storage()) is NVME
    assert select_engine(_peer()) is NIC


def test_staging_an_object_a_peer_owns_is_not_implemented():
    with pytest.raises(NotImplementedError):
        stage(
            NIC,
            [_peer()],
            [MagicMock()],
            lmcache_native.TransferDirection.H2D,
        )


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
    ],
)
def test_chunks_split_into_consecutive_same_engine_runs(pattern, expected):
    assert split_into_runs(_objects(pattern)) == expected


def _transfer(monkeypatch, pattern: str) -> list[tuple[str, tuple[int, int]]]:
    """Run the dispatcher with the copy paths stubbed and no direct copy;
    return each run's path and chunk range, in call order."""
    calls: list[tuple[str, tuple[int, int]]] = []
    monkeypatch.setattr(dispatch, "batch_memcpy_available", lambda: False)
    monkeypatch.setattr(dispatch, "native_plan_available", lambda: True)
    monkeypatch.setattr(
        dispatch,
        "run_object_group_transfer_plan",
        lambda *a, **k: calls.append(("plan", k["chunk_range"])),
    )
    monkeypatch.setattr(
        dispatch,
        "run_staged_loop",
        lambda *a, **k: calls.append((k["engine"].value, k["chunk_range"])),
    )
    transfer_kv_per_object_group(
        MagicMock(),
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


def test_host_memory_stages_per_batch_without_the_native_plan(monkeypatch):
    calls: list[tuple[str, tuple[int, int]]] = []
    monkeypatch.setattr(dispatch, "batch_memcpy_available", lambda: False)
    monkeypatch.setattr(dispatch, "native_plan_available", lambda: False)
    monkeypatch.setattr(
        dispatch,
        "run_staged_loop",
        lambda *a, **k: calls.append((k["engine"].value, k["chunk_range"])),
    )
    transfer_kv_per_object_group(
        MagicMock(),
        block_ids_gpu=[MagicMock()],
        memory_objs=_objects("hh"),
        object_group_id=0,
        batch_size=4,
        skip_first_n_tokens=0,
        direction=lmcache_native.TransferDirection.H2D,
        transfer_key="test",
    )
    assert calls == [("gpu_dma", (0, 2))]


@pytest.mark.parametrize("short_io", [False, True])
@pytest.mark.parametrize(
    "direction",
    [lmcache_native.TransferDirection.H2D, lmcache_native.TransferDirection.D2H],
)
def test_gds_slots_complete_in_order(monkeypatch, direction, short_io):
    """Full-chunk reads and writes wait, finish, and reuse the oldest slot."""
    # Standard
    from contextlib import contextmanager

    # First Party
    from lmcache.v1.multiprocess.object_group_transfer import nvme_dma
    from lmcache.v1.platform.devices.cuda.cache_context import GPUCacheContext

    run = nvme_dma.NvmeDmaEngine().stage_overlapped
    cc = MagicMock(spec=GPUCacheContext)
    cc.max_batch_size = 4
    cc.lmcache_tokens_per_chunk = 16
    cc.get_slot_stream.side_effect = lambda slot: slot
    cc.get_temp_object_group_buffer.side_effect = lambda slot, group: slot
    events = []
    slab = MagicMock(io_concurrency=4)
    monkeypatch.setattr(nvme_dma, "get_l1_gds_context", lambda owner: slab)
    read = direction == lmcache_native.TransferDirection.H2D

    @contextmanager
    def use_stream(stream, ready=None):
        if ready is not None:
            events.append(("wait", stream))
        yield

    cc.use_slot_stream.side_effect = use_stream

    def check(device, stream):
        events.append(("check", stream))
        if short_io and slab.synchronize_and_check.call_count == 1:
            raise RuntimeError("short I/O")

    slab.synchronize_and_check.side_effect = check

    def io(obj, slot, operation):
        assert operation == (
            nvme_dma.SlabDirection.READ if read else nvme_dma.SlabDirection.WRITE
        )
        events.append(("io", slot))

    slab.transfer_async.side_effect = io
    monkeypatch.setattr(
        nvme_dma.platform_stream,
        "synchronize_stream",
        lambda device, slot: events.append(("ready", slot)),
    )
    objects = [_storage() for _ in range(5)]
    for obj in objects:
        obj.get_l1_manager.return_value = 1

    def transfer(order_free=True):
        return run(
            cc,
            objects,
            0,
            (0, 5),
            0,
            direction,
            launch_kernels=lambda index, skip, slot: events.append(("kernel", slot)),
            scatter_is_order_free=lambda: order_free,
        )

    if read:
        assert not transfer(False)
        assert events == []
    if short_io:
        with pytest.raises(RuntimeError, match="short I/O"):
            transfer()
        if read:
            assert all(kind != "kernel" for kind, slot in events)
        assert {slot for kind, slot in events if kind == "check"} == {0, 1, 2, 3}
    else:
        assert transfer()
        first_check = next(i for i, event in enumerate(events) if event[0] == "check")
        assert [slot for kind, slot in events[:first_check] if kind == "io"] == [
            0,
            1,
            2,
            3,
        ]
        assert [slot for kind, slot in events if kind == "check"] == [0, 1, 2, 3, 0]
        for slot in range(4):
            per_slot = [kind for kind, item in events if item == slot]
            expected = (
                ["wait", "io", "check", "kernel", "ready"]
                if read
                else ["wait", "kernel", "io", "check"]
            )
            assert per_slot == expected * per_slot.count("io")


def test_disabled_owner_declines_before_second_object_and_scatter_check(monkeypatch):
    # First Party
    from lmcache.v1.multiprocess.object_group_transfer import nvme_dma
    from lmcache.v1.platform.devices.cuda.cache_context import GPUCacheContext

    run = nvme_dma.NvmeDmaEngine().stage_overlapped
    cc = MagicMock(spec=GPUCacheContext)
    cc.lmcache_tokens_per_chunk = 16
    first, second = _storage(), _storage()
    first.get_l1_manager.return_value = 1
    second.get_l1_manager.side_effect = AssertionError("scanned past disabled owner")
    slab = MagicMock(io_concurrency=0)
    monkeypatch.setattr(nvme_dma, "get_l1_gds_context", lambda owner: slab)
    assert not run(
        cc,
        [first, second],
        0,
        (0, 2),
        0,
        lmcache_native.TransferDirection.H2D,
        launch_kernels=pytest.fail,
        scatter_is_order_free=pytest.fail,
    )
    slab.transfer_async.assert_not_called()


def test_disabled_slot_context_declines_before_owner_lookup():
    # First Party
    from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import NvmeDmaEngine
    from lmcache.v1.platform.devices.cuda.cache_context import GPUCacheContext

    cc = MagicMock(spec=GPUCacheContext, slot_streams_enabled=False)
    cc.lmcache_tokens_per_chunk = 16
    obj = _storage()
    obj.get_l1_manager.side_effect = AssertionError(
        "looked up owner with slots disabled"
    )
    assert not NvmeDmaEngine().stage_overlapped(
        cc,
        [obj],
        0,
        (0, 1),
        0,
        lmcache_native.TransferDirection.H2D,
        launch_kernels=pytest.fail,
        scatter_is_order_free=pytest.fail,
    )
