# SPDX-License-Identifier: Apache-2.0
"""The gds L2 adapter's two entries of one slab: the store entry writes host
objects into the slab file, the borrow entry lends them as views that the
NVMe DMA engine reads. Runs on the CPU with a fake GDS backend that keeps its
slab in a real file."""

# Standard
from collections.abc import Iterator
from pathlib import Path
import select

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L2AdapterListener
from lmcache.v1.distributed.l2_adapters.config import get_l2_adapter_config_class
from lmcache.v1.distributed.l2_adapters.gds_l2_adapter import (
    GdsL2Adapter,
    GdsL2AdapterConfig,
)
from lmcache.v1.distributed.memory_manager import ShadowL1MemoryManager
from lmcache.v1.gpu_connector import gds_context
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    MemoryFormat,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import NvmeDmaEngine
from lmcache.v1.platform import consume_fd
from tests.v1.gpu_connector.gds_fakes import (
    FakeBackend,
    FileSlabBackend,
    Streams,
    use_fake_streams,
)
import lmcache.lmcache_native as lmcache_native

PAGE = 4096
SIZE = 5000  # not a whole page: the slab space is padded to two
WAIT_S = 10
_EMPTY_LAYOUT: dict[int, MemoryLayoutDesc] = {}


class _Listener(L2AdapterListener):
    def __init__(self) -> None:
        self.stored: list[ObjectKey] = []
        self.accessed: list[ObjectKey] = []
        self.deleted: list[ObjectKey] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]) -> None:
        self.stored.extend(keys)

    def on_l2_keys_accessed(self, keys: list[ObjectKey]) -> None:
        self.accessed.extend(keys)

    def on_l2_keys_deleted(self, keys: list[ObjectKey]) -> None:
        self.deleted.extend(keys)


def _key(index: int) -> ObjectKey:
    return ObjectKey(chunk_hash=f"hash{index}".encode(), model_name="m", kv_rank=0)


def _host_object(fill: int, size: int = SIZE) -> TensorMemoryObj:
    data = torch.full((size,), fill, dtype=torch.uint8)
    meta = MemoryObjMetadata(
        shape=torch.Size([size]),
        dtype=torch.uint8,
        address=0,
        phy_size=size,
        fmt=MemoryFormat.KV_2LTD,
        ref_count=1,
    )
    return TensorMemoryObj(data, meta, parent_allocator=None)


def _placeholders(count: int, size: int = SIZE) -> list[BorrowedMemoryObj]:
    layout = MemoryLayoutDesc(shapes=[torch.Size([size])], dtypes=[torch.uint8])
    _, objects = ShadowL1MemoryManager().allocate(layout, count)
    return objects  # type: ignore[return-value]


def _wait(fd: int) -> None:
    ready, _, _ = select.select([fd], [], [], WAIT_S)
    assert ready, "the adapter never signalled the task"
    consume_fd(fd)


def _store(adapter: GdsL2Adapter, keys: list[ObjectKey], objects: list) -> int:
    """Store and return the bytes the adapter reports as written."""
    task_id = adapter.submit_store_task(keys, objects)
    _wait(adapter.get_store_event_fd())
    result = adapter.pop_completed_store_tasks()[task_id]
    assert result.is_successful()
    return result.bytes_transferred()


def _lookup(adapter: GdsL2Adapter, keys: list[ObjectKey]) -> list[int]:
    task_id = adapter.submit_lookup_and_lock_task(keys, _EMPTY_LAYOUT)
    _wait(adapter.get_lookup_and_lock_event_fd())
    result = adapter.query_lookup_and_lock_result(task_id)
    assert result is not None
    return result.get_indices_list()


def _load(adapter: GdsL2Adapter, keys: list[ObjectKey], objects: list) -> list[int]:
    task_id = adapter.submit_load_task(keys, objects)
    _wait(adapter.get_load_event_fd())
    result = adapter.query_load_result(task_id)
    assert result is not None
    return result.get_indices_list()


def _borrow(adapter: GdsL2Adapter, key: ObjectKey, size: int = SIZE):
    """Look a key up and bind a placeholder to it, as a prefetch does."""
    assert _lookup(adapter, [key]) == [0]
    (view,) = _placeholders(1, size)
    assert _load(adapter, [key], [view]) == [0]
    adapter.submit_unlock([key])
    return view


def _read(view: BorrowedMemoryObj) -> torch.Tensor:
    """Read a view into a registered region with the NVMe DMA engine."""
    region = torch.zeros(view.get_size(), dtype=torch.uint8)
    gds_context.register_gds_gpu_buffer(region)
    try:
        NvmeDmaEngine().stage([view], [region], lmcache_native.TransferDirection.H2D)
    finally:
        gds_context.deregister_gds_gpu_buffer(region)
    return region


Slab = tuple[GdsL2Adapter, GdsL2Adapter]


def _open(directory: Path, pages: int = 64) -> Slab:
    """Open a slab's store entry and its borrow entry, in config order."""
    store = GdsL2Adapter(
        GdsL2AdapterConfig(
            file_location=str(directory),
            size_gb=pages * PAGE / (1 << 30),
            use_direct_io=False,
        )
    )
    borrow = GdsL2Adapter(
        GdsL2AdapterConfig(file_location=str(directory), load_mode="borrow")
    )
    return store, borrow


def _close(slab: Slab) -> None:
    for entry in slab:
        entry.close()


@pytest.fixture(autouse=True)
def _fake_gds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gds_context, "create_backend", lambda name: FileSlabBackend())
    use_fake_streams(monkeypatch, Streams())


@pytest.fixture
def slab(tmp_path: Path) -> Iterator[Slab]:
    result = _open(tmp_path)
    yield result
    _close(result)


def test_a_stored_object_is_read_back_through_views(slab):
    """The bytes the store entry wrote from host memory are the bytes the
    engine reads at the slab address of the borrow entry's views."""
    store, borrow = slab
    keys = [_key(0), _key(1)]
    assert _store(store, keys, [_host_object(7), _host_object(9)]) == 2 * SIZE
    views = [_borrow(borrow, key) for key in [*keys, _key(0)]]
    assert all(view.is_valid() for view in views)
    assert torch.equal(_read(views[0]), torch.full((SIZE,), 7, dtype=torch.uint8))
    assert torch.equal(_read(views[1]), torch.full((SIZE,), 9, dtype=torch.uint8))
    # The shadow L1 lets a resident view adopt the lease of a second one.
    assert views[0].same_bytes(views[2])
    views[0].release()
    assert views[2].is_valid()
    for view in views[1:]:
        view.release()


def test_only_the_borrow_entry_hits_and_a_load_needs_its_reservation(slab):
    """The store entry never hits, so no load copies slab bytes into its L1."""
    store, borrow = slab
    _store(store, [_key(0)], [_host_object(1)])
    assert _lookup(store, [_key(0)]) == []
    (unreserved,) = _placeholders(1)
    assert _load(borrow, [_key(0)], [unreserved]) == []
    assert not unreserved.is_bound
    assert _lookup(borrow, [_key(5), _key(0)]) == [1]
    (other_size,) = _placeholders(1, SIZE + 1)
    assert _load(borrow, [_key(0)], [other_size]) == []
    assert not other_size.is_bound
    borrow.submit_unlock([_key(0)])


def test_the_store_entry_reports_events_and_usage(slab):
    """Eviction runs on the store entry, so it also hears of a borrow."""
    store, borrow = slab
    listener = _Listener()
    store.register_listener(listener)
    _store(store, [_key(0)], [_host_object(1)])
    assert listener.stored == [_key(0)]
    assert store.get_usage().total_bytes_used == SIZE
    _borrow(borrow, _key(0)).release()
    assert listener.accessed == [_key(0)]
    # A key that is stored already is not written again.
    assert _store(store, [_key(0)], [_host_object(2)]) == 0
    assert store.report_status()["stored_object_count"] == 1


def test_delete_keeps_the_bytes_of_a_live_view(tmp_path):
    """A deleted key misses at once, but its slab space is reused only after
    the last view of it is released."""
    store, borrow = slab = _open(tmp_path, pages=2)
    listener = _Listener()
    store.register_listener(listener)
    _store(store, [_key(0)], [_host_object(3)])
    view = _borrow(borrow, _key(0))
    store.delete([_key(0)])
    assert listener.deleted == [_key(0)]
    assert store.get_usage().total_bytes_used == 0
    assert _lookup(borrow, [_key(0)]) == []
    # The slab holds one object, and the view still pins its space: the
    # store is skipped as for any full slab.
    assert _store(store, [_key(1)], [_host_object(4)]) == 0
    assert view.is_valid()
    assert torch.equal(_read(view), torch.full((SIZE,), 3, dtype=torch.uint8))
    view.release()
    assert _store(store, [_key(1)], [_host_object(4)]) == SIZE
    _close(slab)


def test_an_unlocked_reservation_no_longer_pins_a_deleted_key(tmp_path):
    store, borrow = slab = _open(tmp_path, pages=2)
    _store(store, [_key(0)], [_host_object(3)])
    assert _lookup(borrow, [_key(0)]) == [0]
    store.delete([_key(0)])
    (placeholder,) = _placeholders(1)
    assert _load(borrow, [_key(0)], [placeholder]) == []
    assert _store(store, [_key(1)], [_host_object(4)]) == 0
    borrow.submit_unlock([_key(0)])
    assert _store(store, [_key(1)], [_host_object(4)]) == SIZE
    _close(slab)


def test_close_refuses_while_a_view_is_live(tmp_path):
    store, borrow = _open(tmp_path)
    _store(store, [_key(0)], [_host_object(1)])
    view = _borrow(borrow, _key(0))
    # The slab outlives its store entry while the borrow entry is open.
    store.close()
    with pytest.raises(RuntimeError, match="live views"):
        borrow.close()
    assert torch.equal(_read(view), torch.full((SIZE,), 1, dtype=torch.uint8))
    view.release()
    borrow.close()
    assert not view.is_valid()
    with pytest.raises(ValueError, match="No GDS slab"):
        gds_context.resolve_slab_object(view)


def test_a_borrow_entry_needs_its_slabs_store_entry(slab, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="store entry"):
        GdsL2Adapter(GdsL2AdapterConfig(file_location=str(other), load_mode="borrow"))
    with pytest.raises(ValueError, match="one GDS"):
        _open(other)


def test_the_slab_must_be_a_file(monkeypatch, tmp_path):
    monkeypatch.setattr(gds_context, "create_backend", lambda name: FakeBackend())
    with pytest.raises(ValueError, match="file slab"):
        _open(tmp_path)
    # The refused slab is closed again.
    assert not gds_context.live_gds_contexts()


def test_config_parses_and_each_entry_wants_its_l1(slab):
    assert get_l2_adapter_config_class("gds") is GdsL2AdapterConfig
    config = GdsL2AdapterConfig.from_dict(
        {"file_location": "/slab", "size_gb": 2, "io_concurrency": 4}
    )
    assert config.size_in_bytes == 2 << 30
    assert config.gds_config.io_concurrency == 4
    assert config.gds_config.use_direct_io
    assert MemorySegment.DRAM in [
        tags.segment for tags in config.get_wanted_l1_memory_tags()
    ]
    borrow = GdsL2AdapterConfig.from_dict(
        {"file_location": "/slab", "load_mode": "borrow"}
    )
    assert borrow.get_wanted_l1_memory_tags() == (
        MemoryTags(MemorySegment.GDS, MemoryResidency.SHADOW),
    )
    assert slab[0].get_memory_tags() == MemoryTags(
        MemorySegment.GDS, MemoryResidency.LOCAL
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"size_gb": 1},
        {"file_location": "/slab"},
        {"file_location": "/slab", "size_gb": 0},
        {"file_location": "/slab", "size_gb": 1, "io_concurrency": 5},
        {"file_location": "/slab", "size_gb": 1, "load_mode": "copy"},
        # The slab's settings belong to its store entry.
        {"file_location": "/slab", "size_gb": 1, "load_mode": "borrow"},
    ],
)
def test_config_rejects_bad_fields(fields):
    with pytest.raises(ValueError):
        GdsL2AdapterConfig.from_dict(fields)
