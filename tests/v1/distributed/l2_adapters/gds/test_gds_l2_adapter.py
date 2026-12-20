# SPDX-License-Identifier: Apache-2.0
"""The gds L2 adapter: host writes into a slab file, loads as borrowed views
that the NVMe DMA engine reads. Runs on the CPU with a fake GDS backend that
keeps its slab in a real file."""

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


def _make_adapter(directory: Path, pages: int = 64, **fields) -> GdsL2Adapter:
    config = GdsL2AdapterConfig(
        file_location=str(directory),
        size_gb=pages * PAGE / (1 << 30),
        use_direct_io=False,
        **fields,
    )
    return GdsL2Adapter(config)


@pytest.fixture(autouse=True)
def _fake_gds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gds_context, "create_backend", lambda name: FileSlabBackend())
    use_fake_streams(monkeypatch, Streams())


@pytest.fixture
def adapter(tmp_path: Path) -> Iterator[GdsL2Adapter]:
    result = _make_adapter(tmp_path)
    yield result
    result.close()


def test_a_stored_object_is_read_back_through_a_view(adapter):
    """The bytes written from host memory are the bytes the engine reads at
    the view's slab address."""
    keys = [_key(0), _key(1)]
    assert _store(adapter, keys, [_host_object(7), _host_object(9)]) == 2 * SIZE
    views = [_borrow(adapter, key) for key in keys]
    assert all(view.is_valid() for view in views)
    assert torch.equal(_read(views[0]), torch.full((SIZE,), 7, dtype=torch.uint8))
    assert torch.equal(_read(views[1]), torch.full((SIZE,), 9, dtype=torch.uint8))
    for view in views:
        view.release()


def test_a_view_resolves_to_the_adapters_slab(adapter):
    _store(adapter, [_key(0)], [_host_object(1)])
    view = _borrow(adapter, _key(0))
    slab, slab_obj = gds_context.resolve_slab_object(view)
    assert slab.slab_path == adapter.report_status()["slab_path"]
    assert slab_obj.get_size() == SIZE
    assert slab.supports_aligned_transfer(slab_obj)
    view.release()


def test_lookup_hits_only_stored_keys(adapter):
    _store(adapter, [_key(0)], [_host_object(1)])
    assert _lookup(adapter, [_key(5), _key(0)]) == [1]
    adapter.submit_unlock([_key(0)])


def test_a_load_without_a_reservation_or_of_another_size_is_a_miss(adapter):
    _store(adapter, [_key(0)], [_host_object(1)])
    (unreserved,) = _placeholders(1)
    assert _load(adapter, [_key(0)], [unreserved]) == []
    assert not unreserved.is_bound
    assert _lookup(adapter, [_key(0)]) == [0]
    (other_size,) = _placeholders(1, SIZE + 1)
    assert _load(adapter, [_key(0)], [other_size]) == []
    assert not other_size.is_bound
    adapter.submit_unlock([_key(0)])


def test_two_views_of_a_key_are_the_same_bytes(adapter):
    """The shadow L1 lets a resident view adopt the lease of a second one."""
    _store(adapter, [_key(0)], [_host_object(1)])
    first = _borrow(adapter, _key(0))
    second = _borrow(adapter, _key(0))
    assert first.same_bytes(second)
    first.release()
    assert second.is_valid()
    second.release()


def test_store_reports_events_and_usage(adapter):
    listener = _Listener()
    adapter.register_listener(listener)
    _store(adapter, [_key(0)], [_host_object(1)])
    assert listener.stored == [_key(0)]
    assert adapter.get_usage().total_bytes_used == SIZE
    view = _borrow(adapter, _key(0))
    assert listener.accessed == [_key(0)]
    view.release()
    # A key that is stored already is not written again.
    assert _store(adapter, [_key(0)], [_host_object(2)]) == 0
    assert adapter.report_status()["stored_object_count"] == 1


def test_delete_keeps_the_bytes_of_a_live_view(tmp_path):
    """A deleted key misses at once, but its slab space is reused only after
    the last view of it is released."""
    adapter = _make_adapter(tmp_path, pages=2)
    listener = _Listener()
    adapter.register_listener(listener)
    _store(adapter, [_key(0)], [_host_object(3)])
    view = _borrow(adapter, _key(0))
    adapter.delete([_key(0)])
    assert listener.deleted == [_key(0)]
    assert adapter.get_usage().total_bytes_used == 0
    assert _lookup(adapter, [_key(0)]) == []
    # The slab holds one object, and the view still pins its space.
    assert _store(adapter, [_key(1)], [_host_object(4)]) == 0
    assert view.is_valid()
    assert torch.equal(_read(view), torch.full((SIZE,), 3, dtype=torch.uint8))
    view.release()
    assert _store(adapter, [_key(1)], [_host_object(4)]) == SIZE
    adapter.close()


def test_an_unlocked_reservation_no_longer_pins_a_deleted_key(tmp_path):
    adapter = _make_adapter(tmp_path, pages=2)
    _store(adapter, [_key(0)], [_host_object(3)])
    assert _lookup(adapter, [_key(0)]) == [0]
    adapter.delete([_key(0)])
    (placeholder,) = _placeholders(1)
    assert _load(adapter, [_key(0)], [placeholder]) == []
    assert _store(adapter, [_key(1)], [_host_object(4)]) == 0
    adapter.submit_unlock([_key(0)])
    assert _store(adapter, [_key(1)], [_host_object(4)]) == SIZE
    adapter.close()


def test_a_full_slab_skips_the_store(tmp_path):
    adapter = _make_adapter(tmp_path, pages=2)
    assert _store(adapter, [_key(0)], [_host_object(1)]) == SIZE
    assert _store(adapter, [_key(1)], [_host_object(2)]) == 0
    assert _lookup(adapter, [_key(1)]) == []
    adapter.close()


def test_close_refuses_while_a_view_is_live(tmp_path):
    adapter = _make_adapter(tmp_path)
    _store(adapter, [_key(0)], [_host_object(1)])
    view = _borrow(adapter, _key(0))
    with pytest.raises(RuntimeError, match="live views"):
        adapter.close()
    view.release()
    adapter.close()
    assert not view.is_valid()
    with pytest.raises(ValueError, match="No GDS slab"):
        gds_context.resolve_slab_object(view)


def test_only_one_slab_per_process(adapter, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="one GDS"):
        _make_adapter(other)


def test_the_slab_must_be_a_file(monkeypatch, tmp_path):
    monkeypatch.setattr(gds_context, "create_backend", lambda name: FakeBackend())
    with pytest.raises(ValueError, match="file slab"):
        _make_adapter(tmp_path)
    # The refused slab is closed again.
    assert not gds_context.live_gds_contexts()


def test_config_parses_and_wants_the_gds_shadow_l1(adapter):
    assert get_l2_adapter_config_class("gds") is GdsL2AdapterConfig
    config = GdsL2AdapterConfig.from_dict(
        {"file_location": "/slab", "size_gb": 2, "io_concurrency": 4}
    )
    assert config.size_in_bytes == 2 << 30
    assert config.gds_config.io_concurrency == 4
    assert config.gds_config.use_direct_io
    assert config.get_wanted_l1_memory_tags() == (
        MemoryTags(MemorySegment.GDS, MemoryResidency.SHADOW),
    )
    assert adapter.get_memory_tags() == MemoryTags(
        MemorySegment.GDS, MemoryResidency.LOCAL
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"size_gb": 1},
        {"file_location": "/slab"},
        {"file_location": "/slab", "size_gb": 0},
        {"file_location": "/slab", "size_gb": 1, "io_concurrency": 5},
        {"file_location": "/slab", "size_gb": 1, "num_workers": 0},
    ],
)
def test_config_rejects_bad_fields(fields):
    with pytest.raises(ValueError):
        GdsL2AdapterConfig.from_dict(fields)
