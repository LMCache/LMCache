# SPDX-License-Identifier: Apache-2.0
"""
Tests for the DAX MP L2 adapter.
"""

# Standard
from pathlib import Path
from types import SimpleNamespace
from typing import Callable, cast
import ctypes
import mmap
import os
import select
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import (
    L1BackendType,
    MemoryLayoutDesc,
    ObjectKey,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.internal_api import L1ManagerInterface, L2AdapterListener
from lmcache.v1.distributed.l2_adapters.base import AdapterUsage, L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdaptersConfig,
    get_registered_l2_adapter_types,
)
from lmcache.v1.distributed.l2_adapters.dax.core import DaxCore, DaxPutFromPtrResult
from lmcache.v1.distributed.l2_adapters.dax_l2_adapter import (
    DaxDeviceConfig,
    DaxL2Adapter,
    DaxL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.reconfiguration import (
    L2ReconfigurableAdapter,
    L2ReconfigureError,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.memory_management import (
    MemoryFormat,
    MemoryObj,
)
from lmcache.v1.mp_observability.event_bus import EventBus
from lmcache.v1.platform import consume_fd
from lmcache.v1.server_common.memory.allocators.ad_hoc_memory_allocator import (
    AdHocMemoryAllocator,
)

# Test helpers
from tests.v1.distributed.utils import (
    delete_l1_keys,
    record_l1_managers,
    single_row_spec,
    wait_for_prefetch_result,
)

_EMPTY_LAYOUT = MemoryLayoutDesc(shapes=[], dtypes=[])


@pytest.fixture(autouse=True)
def _record_l1_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    record_l1_managers(monkeypatch)


_DEFAULT_SHAPE = torch.Size([2, 4, 8])


class _RecordingListener(L2AdapterListener):
    def __init__(self):
        self.stored: list[list[ObjectKey]] = []
        self.accessed: list[list[ObjectKey]] = []
        self.deleted: list[list[ObjectKey]] = []

    def on_l2_keys_stored(self, keys: list[ObjectKey], sizes: list[int]):
        self.stored.append(list(keys))

    def on_l2_keys_accessed(self, keys: list[ObjectKey]):
        self.accessed.append(list(keys))

    def on_l2_keys_deleted(self, keys: list[ObjectKey]):
        self.deleted.append(list(keys))


def create_object_key(
    chunk_id: int,
    model_name: str = "test_model",
    cache_salt: str = "",
) -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name=model_name,
        kv_rank=0,
        cache_salt=cache_salt,
    )


def create_memory_obj(
    *,
    shape: torch.Size = _DEFAULT_SHAPE,
    dtype: torch.dtype = torch.bfloat16,
    fill_value: float = 0,
    fmt: MemoryFormat = MemoryFormat.KV_2LTD,
) -> MemoryObj:
    allocator = AdHocMemoryAllocator(device="cpu")
    obj = allocator.allocate([shape], [dtype], fmt=fmt)
    assert obj is not None
    assert obj.tensor is not None
    obj.tensor.fill_(fill_value)
    return obj


def wait_for_event_fd(event_fd: int, timeout: float = 5.0) -> bool:
    poll = select.poll()
    poll.register(event_fd, select.POLLIN)
    events = poll.poll(timeout * 1000)
    if not events:
        return False
    consume_fd(event_fd)
    return True


def wait_for_condition(predicate, timeout: float = 5.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return False


def make_adapter(
    tmp_path,
    *,
    slot_bytes: int = 4096,
    max_slots: int = 2,
    num_store_workers: int = 1,
    num_lookup_workers: int = 1,
    num_load_workers: int = 1,
) -> tuple[DaxL2Adapter, DaxL2AdapterConfig]:
    device_path = tmp_path / "dax.bin"
    arena_bytes = slot_bytes * max_slots
    with open(device_path, "wb") as fout:
        fout.truncate(arena_bytes)

    config = DaxL2AdapterConfig(
        devices=[
            DaxDeviceConfig(
                device_path=str(device_path),
                max_dax_size_gb=arena_bytes / (1024**3),
            )
        ],
        slot_bytes=slot_bytes,
        num_store_workers=num_store_workers,
        num_lookup_workers=num_lookup_workers,
        num_load_workers=num_load_workers,
    )
    return DaxL2Adapter(config), config


def make_hotplug_adapter(tmp_path, *, slot_bytes: int = 2048) -> DaxL2Adapter:
    devices = []
    for i in range(2):
        device_path = tmp_path / f"dax_hotplug_{i}.bin"
        with open(device_path, "wb") as fout:
            fout.truncate(slot_bytes * 2)
        devices.append(
            DaxDeviceConfig(
                device_path=str(device_path),
                max_dax_size_gb=(slot_bytes * 2) / (1024**3),
            )
        )

    return DaxL2Adapter(
        DaxL2AdapterConfig(
            devices=devices,
            hotplug_enabled=True,
            slot_bytes=slot_bytes,
            num_store_workers=1,
            num_lookup_workers=1,
            num_load_workers=1,
        )
    )


def store_and_wait(adapter: DaxL2Adapter, key: ObjectKey, obj: MemoryObj) -> None:
    task_id = adapter.submit_store_task([key], [obj])
    assert wait_for_event_fd(adapter.get_store_event_fd())
    completed = adapter.pop_completed_store_tasks()
    assert completed[task_id].is_successful()


def bitmap_to_bools(bitmap: Bitmap, size: int) -> list[bool]:
    return [bitmap.test(i) for i in range(size)]


def lookup_and_wait(adapter: DaxL2Adapter, keys: list[ObjectKey]) -> list[bool]:
    task_id = adapter.submit_lookup_and_lock_task(keys, {0: _EMPTY_LAYOUT})
    assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd())
    bitmap = adapter.query_lookup_and_lock_result(task_id)
    assert bitmap is not None
    return bitmap_to_bools(bitmap, len(keys))


def load_and_wait(
    adapter: DaxL2Adapter,
    keys: list[ObjectKey],
    objs: list[MemoryObj],
) -> list[bool]:
    task_id = adapter.submit_load_task(keys, objs)
    assert wait_for_event_fd(adapter.get_load_event_fd())
    bitmap = adapter.query_load_result(task_id)
    assert bitmap is not None
    return bitmap_to_bools(bitmap, len(keys))


def block_first_unmap(monkeypatch: pytest.MonkeyPatch) -> list[memoryview]:
    """Keep an exported view so the first core's real close raises BufferError."""
    views: list[memoryview] = []
    close = DaxCore.close

    def close_with_export(core: DaxCore[ObjectKey]) -> None:
        if not views:
            assert core.arena_view is not None
            views.append(core.arena_view[:1])
        close(core)

    monkeypatch.setattr(DaxCore, "close", close_with_export)
    return views


def test_dax_adapter_registers_and_has_distinct_eventfds(tmp_path):
    adapter, _ = make_adapter(tmp_path)
    try:
        assert "dax" in get_registered_l2_adapter_types()
        store_fd = adapter.get_store_event_fd()
        lookup_fd = adapter.get_lookup_and_lock_event_fd()
        load_fd = adapter.get_load_event_fd()
        assert len({store_fd, lookup_fd, load_fd}) == 3
    finally:
        adapter.close()


def test_failed_remove_keeps_ownership_without_usable_capacity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed unmap stays unavailable and owned until a removal retry succeeds."""
    adapter = make_hotplug_adapter(tmp_path)
    source = adapter.hotplug_status()["devices"][0]["device_path"]
    views = block_first_unmap(monkeypatch)
    obj = create_memory_obj(fill_value=7)
    try:
        with pytest.raises(BufferError):
            adapter.hotplug_remove_device(source, "evict")
        assert adapter.hotplug_status()["devices"][0]["state"] == "removing"
        assert adapter.get_usage().total_capacity_bytes == 4096
        assert adapter.owns_range(source, 0, 4096)
        with pytest.raises(L2ReconfigureError) as draining:
            adapter.hotplug_remove_device(source, "drain")
        assert draining.value.status_code == 409
        with pytest.raises(L2ReconfigureError, match="overlaps"):
            adapter.hotplug_add_device(source, 2048)
        store_and_wait(adapter, create_object_key(900), obj)
        assert adapter.hotplug_status()["devices"][1]["live_slot_count"] == 1

        views[0].release()
        assert adapter.hotplug_remove_device(source, "evict")["state"] == "removed"
        assert not adapter.owns_range(source, 0, 4096)
    finally:
        for view in views:
            view.release()
        obj.ref_count_down()
        adapter.close()


def test_failed_close_still_closes_other_devices_and_notifiers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Partial shutdown releases independent resources and retries its failed core."""
    adapter = make_hotplug_adapter(tmp_path)
    source = adapter.hotplug_status()["devices"][0]["device_path"]
    views = block_first_unmap(monkeypatch)
    try:
        with pytest.raises(BufferError):
            adapter.close()
        assert [d["state"] for d in adapter.hotplug_status()["devices"]] == [
            "removing",
            "closed",
        ]
        assert adapter.owns_range(source, 0, 4096)
        assert adapter.get_usage().total_capacity_bytes == 0
        assert adapter.get_store_event_fd() == -1
        assert adapter.get_lookup_and_lock_event_fd() == -1
        assert adapter.get_load_event_fd() == -1
        with pytest.raises(RuntimeError, match="closing"):
            adapter.submit_store_task([], [])

        views[0].release()
        adapter.close()
        assert not adapter.owns_range(source, 0, 4096)
        assert all(d["state"] == "closed" for d in adapter.hotplug_status()["devices"])
    finally:
        for view in views:
            view.release()
        adapter.close()


def test_dax_hotplug_remove_migrate_preserves_loadability(tmp_path):
    adapter = make_hotplug_adapter(tmp_path)
    listener = _RecordingListener()
    adapter.register_listener(listener)
    obj = create_memory_obj(fill_value=9)
    target = create_memory_obj(fill_value=0)
    try:
        key = create_object_key(80)
        store_and_wait(adapter, key, obj)
        source_path = adapter.hotplug_status()["devices"][0]["device_path"]

        result = adapter.reconfigure(
            "remove",
            {
                "device_path": source_path,
                "mode": "migrate",
            },
            device_owners=lambda _path, _offset, _size: [],
        )

        assert result["state"] == "removed"
        assert result["moved_keys"] == 1
        assert result["deleted_keys"] == 0
        assert result["source_slots_freed"] == 1
        assert listener.deleted == []
        assert lookup_and_wait(adapter, [key]) == [True]
        assert load_and_wait(adapter, [key], [target]) == [True]
        assert target.tensor is not None
        assert torch.all(target.tensor == 9)
        adapter.submit_unlock([key])
    finally:
        obj.ref_count_down()
        target.ref_count_down()
        adapter.close()


def test_dax_adapter_implements_generic_reconfigure_status(tmp_path):
    adapter = make_hotplug_adapter(tmp_path)
    try:
        assert isinstance(adapter, L2ReconfigurableAdapter)
        status = adapter.reconfigure(
            "status", {}, device_owners=lambda _path, _offset, _size: []
        )
        assert status == {
            "backend": "dax",
            "supported_operations": ["status", "add", "remove", "resize"],
            "status": adapter.hotplug_status(),
        }
    finally:
        adapter.close()


def test_dax_hotplug_drain_stops_new_writes_to_source_device(tmp_path):
    adapter = make_hotplug_adapter(tmp_path)
    obj0 = create_memory_obj(fill_value=1)
    obj1 = create_memory_obj(fill_value=2)
    try:
        store_and_wait(adapter, create_object_key(81), obj0)
        devices_before = adapter.hotplug_status()["devices"]
        source_path = devices_before[0]["device_path"]
        source_live_slots = devices_before[0]["live_slot_count"]

        result = adapter.hotplug_remove_device(source_path, "drain")

        assert result["status"] == "ok"
        assert result["state"] == "draining"
        store_and_wait(adapter, create_object_key(82), obj1)
        devices = adapter.hotplug_status()["devices"]
        assert devices[0]["live_slot_count"] == source_live_slots
        assert devices[1]["live_slot_count"] == 1
    finally:
        obj0.ref_count_down()
        obj1.ref_count_down()
        adapter.close()


def test_dax_hotplug_remove_blocked_restores_active_state(tmp_path):
    adapter = make_hotplug_adapter(tmp_path)
    obj = create_memory_obj(fill_value=5)
    try:
        key = create_object_key(84)
        store_and_wait(adapter, key, obj)
        source_path = adapter.hotplug_status()["devices"][0]["device_path"]
        assert lookup_and_wait(adapter, [key]) == [True]

        with pytest.raises(L2ReconfigureError) as exc_info:
            adapter.hotplug_remove_device(source_path, "migrate")

        assert exc_info.value.status_code == 409
        assert adapter.hotplug_status()["devices"][0]["state"] == "active"
        adapter.submit_unlock([key])
    finally:
        obj.ref_count_down()
        adapter.close()


def test_dax_hotplug_remove_migrate_rejects_duplicate_destination_key(tmp_path):
    adapter = make_hotplug_adapter(tmp_path)
    source_obj = create_memory_obj(fill_value=1)
    duplicate_obj = create_memory_obj(fill_value=9)
    target = create_memory_obj(fill_value=0)
    try:
        key = create_object_key(83)
        store_and_wait(adapter, key, source_obj)
        source_path = adapter.hotplug_status()["devices"][0]["device_path"]
        destination = adapter._devices[1]
        assert destination.core.put_many([key], [duplicate_obj]) == [True]

        with pytest.raises(L2ReconfigureError) as exc_info:
            adapter.hotplug_remove_device(source_path, "migrate")

        assert exc_info.value.status_code == 409
        assert adapter.hotplug_status()["devices"][0]["state"] == "active"
        assert lookup_and_wait(adapter, [key]) == [True]
        assert load_and_wait(adapter, [key], [target]) == [True]
        assert target.tensor is not None
        assert torch.all(target.tensor == 1)
        adapter.submit_unlock([key])
    finally:
        source_obj.ref_count_down()
        duplicate_obj.ref_count_down()
        target.ref_count_down()
        adapter.close()


def _make_single_device_hotplug_adapter(
    tmp_path: Path,
    *,
    slot_bytes: int = 2048,
    slots: int = 3,
) -> tuple[DaxL2Adapter, Path]:
    source_path = tmp_path / "dax_source.bin"
    source_path.write_bytes(bytes(slot_bytes * slots))
    adapter = DaxL2Adapter(
        DaxL2AdapterConfig(
            devices=[
                DaxDeviceConfig(
                    device_path=str(source_path),
                    max_dax_size_gb=(slot_bytes * slots) / (1024**3),
                )
            ],
            slot_bytes=slot_bytes,
            hotplug_enabled=True,
            num_store_workers=1,
            num_lookup_workers=1,
            num_load_workers=1,
        )
    )
    return adapter, source_path


def test_dax_hotplug_remove_migrate_insufficient_capacity_preserves_state_and_retry(
    tmp_path: Path,
) -> None:
    slot_bytes = 2048
    adapter, source_path = _make_single_device_hotplug_adapter(
        tmp_path, slot_bytes=slot_bytes, slots=3
    )
    objs = [create_memory_obj(fill_value=v) for v in (1, 2, 3)]
    targets = [create_memory_obj(fill_value=0) for _ in range(3)]
    keys = [create_object_key(180 + i) for i in range(3)]
    try:
        for key, obj in zip(keys, objs, strict=True):
            store_and_wait(adapter, key, obj)

        small_dest = tmp_path / "dax_dest_small.bin"
        small_dest.write_bytes(bytes(slot_bytes * 2))
        adapter.hotplug_add_device(str(small_dest), slot_bytes * 2)

        with pytest.raises(L2ReconfigureError) as exc_info:
            adapter.hotplug_remove_device(str(source_path), "migrate")

        assert exc_info.value.status_code == 507
        devices = adapter.hotplug_status()["devices"]
        assert devices[0]["state"] == "active"
        assert devices[0]["live_slot_count"] == 3
        assert devices[1]["live_slot_count"] == 0
        assert adapter.get_usage().total_bytes_used == slot_bytes * 3

        # After adding enough capacity, retrying migration must succeed rather
        # than failing with HTTP 409 due to leaked destination copies.
        extra_dest = tmp_path / "dax_dest_extra.bin"
        extra_dest.write_bytes(bytes(slot_bytes * 4))
        adapter.hotplug_add_device(str(extra_dest), slot_bytes * 4)

        result = adapter.hotplug_remove_device(str(source_path), "migrate")
        assert result["status"] == "ok"
        assert result["moved_keys"] == 3
        assert result["state"] == "removed"
        assert adapter.get_usage().total_bytes_used == slot_bytes * 3

        assert lookup_and_wait(adapter, keys) == [True, True, True]
        assert load_and_wait(adapter, keys, targets) == [True, True, True]
        for expected, target in zip((1, 2, 3), targets, strict=True):
            assert target.tensor is not None
            assert torch.all(target.tensor == expected)
        adapter.submit_unlock(keys)
    finally:
        for obj in objs + targets:
            obj.ref_count_down()
        adapter.close()


def test_dax_hotplug_remove_migrate_rolls_back_on_mid_migration_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slot_bytes = 2048
    adapter, source_path = _make_single_device_hotplug_adapter(
        tmp_path, slot_bytes=slot_bytes, slots=2
    )
    objs = [create_memory_obj(fill_value=v) for v in (4, 5)]
    targets = [create_memory_obj(fill_value=0) for _ in range(2)]
    keys = [create_object_key(190 + i) for i in range(2)]
    try:
        for key, obj in zip(keys, objs, strict=True):
            store_and_wait(adapter, key, obj)

        dest_path = tmp_path / "dax_dest.bin"
        dest_path.write_bytes(bytes(slot_bytes * 2))
        adapter.hotplug_add_device(str(dest_path), slot_bytes * 2)

        destination = adapter._devices[1]
        original_put = destination.core.put_reserved_from_ptr
        calls = 0

        def fail_second_copy(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                return DaxPutFromPtrResult.NO_SPACE
            return original_put(*args, **kwargs)

        monkeypatch.setattr(destination.core, "put_reserved_from_ptr", fail_second_copy)

        with pytest.raises(L2ReconfigureError) as exc_info:
            adapter.hotplug_remove_device(str(source_path), "migrate")

        assert exc_info.value.status_code == 507
        assert calls == 2
        devices = adapter.hotplug_status()["devices"]
        assert devices[0]["state"] == "active"
        assert devices[0]["live_slot_count"] == 2
        assert devices[1]["live_slot_count"] == 0
        assert adapter.get_usage().total_bytes_used == slot_bytes * 2

        monkeypatch.setattr(destination.core, "put_reserved_from_ptr", original_put)
        result = adapter.hotplug_remove_device(str(source_path), "migrate")
        assert result["moved_keys"] == 2
        assert lookup_and_wait(adapter, keys) == [True, True]
        assert load_and_wait(adapter, keys, targets) == [True, True]
        for expected, target in zip((4, 5), targets, strict=True):
            assert target.tensor is not None
            assert torch.all(target.tensor == expected)
        adapter.submit_unlock(keys)
    finally:
        for obj in objs + targets:
            obj.ref_count_down()
        adapter.close()


def test_dax_hotplug_resize_migrate_insufficient_capacity_rolls_back_and_retry(
    tmp_path: Path,
) -> None:
    slot_bytes = 2048
    adapter, source_path = _make_single_device_hotplug_adapter(
        tmp_path, slot_bytes=slot_bytes, slots=3
    )
    objs = [create_memory_obj(fill_value=v) for v in (6, 7, 8)]
    targets = [create_memory_obj(fill_value=0) for _ in range(3)]
    keys = [create_object_key(200 + i) for i in range(3)]
    try:
        for key, obj in zip(keys, objs, strict=True):
            store_and_wait(adapter, key, obj)

        small_dest = tmp_path / "dax_resize_dest_small.bin"
        small_dest.write_bytes(bytes(slot_bytes))
        adapter.hotplug_add_device(str(small_dest), slot_bytes)

        with pytest.raises(L2ReconfigureError) as exc_info:
            adapter.hotplug_resize_device(str(source_path), slot_bytes, "migrate")

        assert exc_info.value.status_code == 507
        devices = adapter.hotplug_status()["devices"]
        assert devices[0]["state"] == "active"
        assert devices[0]["live_slot_count"] == 3
        assert devices[1]["live_slot_count"] == 0
        assert adapter.get_usage().total_bytes_used == slot_bytes * 3

        extra_dest = tmp_path / "dax_resize_dest_extra.bin"
        extra_dest.write_bytes(bytes(slot_bytes * 2))
        adapter.hotplug_add_device(str(extra_dest), slot_bytes * 2)

        result = adapter.hotplug_resize_device(str(source_path), slot_bytes, "migrate")
        assert result["status"] == "ok"
        assert result["new_size_bytes"] == slot_bytes
        assert adapter.get_usage().total_bytes_used == slot_bytes * 3

        assert lookup_and_wait(adapter, keys) == [True, True, True]
        assert load_and_wait(adapter, keys, targets) == [True, True, True]
        for expected, target in zip((6, 7, 8), targets, strict=True):
            assert target.tensor is not None
            assert torch.all(target.tensor == expected)
        adapter.submit_unlock(keys)
    finally:
        for obj in objs + targets:
            obj.ref_count_down()
        adapter.close()


def test_dax_hotplug_remove_migrate_rolls_back_undeleted_keys_on_delete_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    slot_bytes = 2048
    adapter, source_path = _make_single_device_hotplug_adapter(
        tmp_path, slot_bytes=slot_bytes, slots=2
    )
    objs = [create_memory_obj(fill_value=v) for v in (10, 11)]
    targets = [create_memory_obj(fill_value=0) for _ in range(2)]
    keys = [create_object_key(210 + i) for i in range(2)]
    try:
        for key, obj in zip(keys, objs, strict=True):
            store_and_wait(adapter, key, obj)

        dest_path = tmp_path / "dax_delete_fail_dest.bin"
        dest_path.write_bytes(bytes(slot_bytes * 2))
        adapter.hotplug_add_device(str(dest_path), slot_bytes * 2)

        source = adapter._devices[0]
        original_delete = source.core.delete_many

        def delete_only_first(batch_keys, *, force=False):
            first = original_delete([batch_keys[0]], force=force)[0]
            return [first] + [False] * (len(batch_keys) - 1)

        monkeypatch.setattr(source.core, "delete_many", delete_only_first)

        with pytest.raises(L2ReconfigureError) as exc_info:
            adapter.hotplug_remove_device(str(source_path), "migrate")

        assert exc_info.value.status_code == 409
        devices = adapter.hotplug_status()["devices"]
        assert devices[0]["state"] == "active"
        # k0 was deleted from source -> lives only on destination;
        # k1 failed source deletion -> rolled back off destination and kept on source.
        assert devices[0]["live_slot_count"] == 1
        assert devices[1]["live_slot_count"] == 1
        assert adapter.get_usage().total_bytes_used == slot_bytes * 2

        assert lookup_and_wait(adapter, keys) == [True, True]
        assert load_and_wait(adapter, keys, targets) == [True, True]
        for expected, target in zip((10, 11), targets, strict=True):
            assert target.tensor is not None
            assert torch.all(target.tensor == expected)
        adapter.submit_unlock(keys)
    finally:
        for obj in objs + targets:
            obj.ref_count_down()
        adapter.close()


def test_dax_hotplug_remove_evict_notifies_logical_delete(tmp_path):
    adapter = make_hotplug_adapter(tmp_path)
    listener = _RecordingListener()
    adapter.register_listener(listener)
    obj = create_memory_obj(fill_value=1)
    try:
        key = create_object_key(85)
        store_and_wait(adapter, key, obj)
        source_path = adapter.hotplug_status()["devices"][0]["device_path"]

        result = adapter.hotplug_remove_device(source_path, "evict")

        assert result["deleted_keys"] == 1
        assert result["source_slots_freed"] == 1
        assert listener.deleted == [[key]]
    finally:
        obj.ref_count_down()
        adapter.close()


def test_dax_hotplug_add_duplicate_device(tmp_path: Path) -> None:
    adapter = make_hotplug_adapter(tmp_path)
    device = tmp_path / "extra.bin"
    device.write_bytes(bytes(4096))
    alias = tmp_path / "extra-alias.bin"
    os.link(device, alias)
    registered = str(device)
    requested = str(alias)
    try:
        added = adapter.hotplug_add_device(registered, 4096)
        repeated = adapter.hotplug_add_device(requested, 4096)
        assert repeated["device"]["device_id"] == added["device"]["device_id"]
        assert repeated["device"]["device_path"] == registered
        assert len(adapter.hotplug_status()["devices"]) == 3

        with pytest.raises(L2ReconfigureError) as exc_info:
            adapter.hotplug_add_device(requested, 2048)
        assert exc_info.value.status_code == 409
        assert len(adapter.hotplug_status()["devices"]) == 3
    finally:
        adapter.close()


def test_dax_config_parses_offset_gb(tmp_path: Path) -> None:
    config = DaxL2AdapterConfig.from_dict(
        {
            "slot_bytes": 4096,
            "devices": [
                {"device_path": "/dev/dax0.0", "max_dax_size_gb": 1},
                {"device_path": "/dev/dax0.0", "max_dax_size_gb": 1, "offset_gb": 1},
            ],
        }
    )
    ranges = config.get_device_ranges()
    assert [(r.device_path, r.offset_bytes, r.size_bytes) for r in ranges] == [
        ("/dev/dax0.0", 0, 1 << 30),
        ("/dev/dax0.0", 1 << 30, 1 << 30),
    ]

    legacy = DaxL2AdapterConfig.from_dict(
        {
            "slot_bytes": 4096,
            "device_path": "/dev/dax0.0",
            "max_dax_size_gb": 1,
            "offset_gb": 2,
        }
    )
    assert legacy.get_device_ranges()[0].offset_bytes == 2 << 30

    for bad in (-1, True):
        with pytest.raises(ValueError, match="offset_gb"):
            DaxL2AdapterConfig.from_dict(
                {
                    "slot_bytes": 4096,
                    "device_path": "/dev/dax0.0",
                    "max_dax_size_gb": 1,
                    "offset_gb": bad,
                }
            )


def test_dax_one_device_backs_disjoint_ranges(tmp_path: Path) -> None:
    """Two servers, or two entries, may map disjoint ranges of one device."""
    range_bytes = mmap.ALLOCATIONGRANULARITY
    range_gib = range_bytes / (1024**3)
    device = tmp_path / "shared.bin"
    device.write_bytes(bytes(4 * range_bytes))
    adapter = DaxL2Adapter(
        DaxL2AdapterConfig(
            devices=[
                DaxDeviceConfig(str(device), range_gib),
                DaxDeviceConfig(str(device), range_gib, offset_gb=2 * range_gib),
            ],
            slot_bytes=range_bytes,
            hotplug_enabled=True,
        )
    )
    try:
        statuses = adapter.hotplug_status()["devices"]
        assert [s["offset_bytes"] for s in statuses] == [0, 2 * range_bytes]

        # Overlapping range on the same device is rejected at hotplug time.
        with pytest.raises(L2ReconfigureError) as exc_info:
            adapter.hotplug_add_device(
                str(device), 2 * range_bytes, offset_bytes=range_bytes
            )
        assert exc_info.value.status_code == 409

        # The remaining gap is addable; re-adding the same range is idempotent.
        added = adapter.hotplug_add_device(
            str(device), range_bytes, offset_bytes=range_bytes
        )
        repeated = adapter.hotplug_add_device(
            str(device), range_bytes, offset_bytes=range_bytes
        )
        assert repeated["device"]["device_id"] == added["device"]["device_id"]
        assert len(adapter.hotplug_status()["devices"]) == 3

        # Growing a range into its neighbour is rejected; shrinking is fine.
        with pytest.raises(L2ReconfigureError) as grow:
            adapter.hotplug_resize_device(str(device), 2 * range_bytes, "migrate")
        assert grow.value.status_code == 409
        assert (
            adapter.hotplug_status()["devices"][0]["max_dax_size_bytes"] == range_bytes
        )

        # Remove and resize address the entry by (path, offset).
        drained = adapter.hotplug_remove_device(
            str(device), "drain", offset_bytes=2 * range_bytes
        )
        assert drained["state"] == "draining"
        with pytest.raises(L2ReconfigureError) as missing:
            adapter.hotplug_remove_device(
                str(device), "drain", offset_bytes=3 * range_bytes
            )
        assert missing.value.status_code == 404
    finally:
        adapter.close()

    with pytest.raises(ValueError, match="already mapped"):
        DaxL2Adapter(
            DaxL2AdapterConfig(
                devices=[
                    DaxDeviceConfig(str(device), 2 * range_gib),
                    DaxDeviceConfig(str(device), range_gib, offset_gb=range_gib),
                ],
                slot_bytes=range_bytes,
            )
        )


def test_dax_duplicate_config_rejected(tmp_path: Path) -> None:
    device = tmp_path / "device.bin"
    device.write_bytes(bytes(4096))
    alias = tmp_path / "alias.bin"
    os.link(device, alias)
    with pytest.raises(ValueError, match="already mapped"):
        DaxL2Adapter(
            DaxL2AdapterConfig(
                devices=[
                    DaxDeviceConfig(str(p), 4096 / (1024**3)) for p in (device, alias)
                ],
                slot_bytes=4096,
            )
        )


@pytest.mark.parametrize(
    "path_type, expected_error",
    [
        ("missing", "failed to identify DAX device"),
        ("too_small", "failed to map DAX device"),
    ],
)
def test_dax_hotplug_add_sanitizes_mapping_errors(tmp_path, path_type, expected_error):
    adapter = DaxL2Adapter(
        DaxL2AdapterConfig(
            devices=[],
            hotplug_enabled=True,
            slot_bytes=2048,
            num_store_workers=1,
            num_lookup_workers=1,
            num_load_workers=1,
        )
    )
    candidate = tmp_path / "invalid_dax"
    if path_type == "too_small":
        candidate.write_bytes(bytes(1024))
    device_path = str(candidate)
    try:
        assert not adapter.owns_range(device_path, 0, 2048)
        with pytest.raises(L2ReconfigureError) as exc_info:
            adapter.hotplug_add_device(device_path, 2048)

        assert exc_info.value.status_code == 400
        assert exc_info.value.payload == {"error": expected_error}
        assert device_path not in str(exc_info.value.payload)
    finally:
        adapter.close()


def test_dax_lookup_batches_unmapped_keys_by_device(tmp_path, monkeypatch):
    adapter = make_hotplug_adapter(tmp_path)
    objs = [create_memory_obj(fill_value=i) for i in range(4)]
    keys = [create_object_key(500 + i) for i in range(4)]
    calls: list[tuple[int, int, bool]] = []

    try:
        task_id = adapter.submit_store_task(keys, objs)
        assert wait_for_event_fd(adapter.get_store_event_fd())
        completed = adapter.pop_completed_store_tasks()
        assert completed[task_id].is_successful()

        with adapter._device_lock:
            adapter._key_to_device.clear()
            for entry in adapter._devices:
                original = entry.core.exists_many

                def wrapped_exists_many(
                    lookup_keys,
                    lock=False,
                    *,
                    device_id=entry.device_id,
                    original=original,
                ):
                    calls.append((device_id, len(lookup_keys), lock))
                    return original(lookup_keys, lock=lock)

                monkeypatch.setattr(entry.core, "exists_many", wrapped_exists_many)

        assert lookup_and_wait(adapter, keys) == [True, True, True, True]

        assert [count for _, count, _ in calls] == [4, 2]
        assert all(lock for _, _, lock in calls)
    finally:
        adapter.submit_unlock(keys)
        adapter.close()


class _FakeReconfigurableAdapter:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object]]] = []

    def reconfigure_status(self) -> dict:
        return {
            "backend": "fake",
            "supported_operations": ["flip"],
            "status": {"ready": True},
        }

    def reconfigure(
        self,
        operation: str,
        payload: dict[str, object],
        *,
        device_owners: Callable[[str, int, int], list[str]],
    ) -> dict:
        self.calls.append((operation, payload))
        return {"status": "ok", "operation": operation, "payload": payload}

    def get_usage(self) -> AdapterUsage:
        """Declare no capacity; reconfiguring still reports the compartment."""
        return AdapterUsage(total_bytes_used=0, total_capacity_bytes=0)


class _SerdeLikeWrapper:
    def __init__(self, inner_adapter: _FakeReconfigurableAdapter) -> None:
        self.inner_adapter = inner_adapter


class _FakeAdapterDescriptor:
    def __init__(self, type_name: str, shared: bool = False) -> None:
        self.type_name = type_name
        # The real L2AdapterDescriptor always carries its config; capacity
        # reporting reads ``shared`` off it.
        self.config = SimpleNamespace(shared=shared)


class _RecordingBus:
    """Captures capacity-change events instead of publishing them."""

    def __init__(self) -> None:
        self.events: list[object] = []

    def publish(self, event: object) -> None:
        self.events.append(event)


def _wire_capacity_publishing(sm: StorageManager) -> None:
    """Give a bare StorageManager the state its capacity publish needs.

    Reconfiguring an adapter also announces the new topology, which reads
    the L1 manager, the adapter descriptors, and the event bus.

    Args:
        sm: The partially-constructed storage manager to wire up.
    """
    sm._lifecycle_lock = threading.Lock()
    sm._capacity_publish_lock = threading.Lock()
    sm._event_bus = cast(EventBus, _RecordingBus())
    # Declares no L1, keeping these tests about the L2 path.
    sm._l1_managers = [
        cast(
            L1ManagerInterface,
            SimpleNamespace(
                get_capacity_bytes=lambda: 0, backend_type=L1BackendType.DRAM
            ),
        )
    ]
    if not hasattr(sm, "_adapter_descriptors"):
        sm._adapter_descriptors = {
            adapter_id: cast(L2AdapterDescriptor, _FakeAdapterDescriptor("fake"))
            for adapter_id in sm._l2_adapters
        }


def test_storage_manager_routes_generic_l2_reconfigure_to_adapter():
    sm = StorageManager.__new__(StorageManager)
    adapter = _FakeReconfigurableAdapter()
    sm._adapters_lock = threading.Lock()
    sm._closing_adapters = set()
    sm._l2_adapters = {0: cast(L2AdapterInterface, adapter)}
    # Reconfiguring changes capacity, so the call also announces the new
    # topology; that needs enough state to build a capacity snapshot.
    _wire_capacity_publishing(sm)

    result = sm.reconfigure_l2_adapter(0, "flip", {"enabled": True})

    assert result == {
        "status": "ok",
        "operation": "flip",
        "payload": {"enabled": True},
        "adapter_index": 0,
    }
    assert adapter.calls == [("flip", {"enabled": True})]


def test_storage_manager_finds_serde_wrapped_reconfigurable_adapter():
    sm = StorageManager.__new__(StorageManager)
    sm._adapters_lock = threading.Lock()
    sm._closing_adapters = set()
    sm._l2_adapters = {
        0: cast(L2AdapterInterface, _SerdeLikeWrapper(_FakeReconfigurableAdapter()))
    }
    sm._adapter_descriptors = {0: _FakeAdapterDescriptor("configured_fake")}

    status = sm.get_l2_adapter_reconfigure_status()

    assert status["enabled"] is True
    assert status["num_adapters"] == 1
    assert status["adapters"][0]["backend"] == "configured_fake"
    assert status["adapters"][0]["adapter_index"] == 0
    assert status["adapters"][0]["l2_adapter_index"] == 0


def test_dax_adapter_store_lookup_load_and_one_shot_results(tmp_path):
    adapter, _ = make_adapter(tmp_path, slot_bytes=2048, max_slots=4)
    listener = _RecordingListener()
    adapter.register_listener(listener)

    obj0 = create_memory_obj(fill_value=3)
    obj2 = create_memory_obj(fill_value=7)
    miss_target = create_memory_obj(fill_value=0)
    load_target0 = create_memory_obj(fill_value=0)
    load_target2 = create_memory_obj(fill_value=0)
    try:
        key0 = create_object_key(10)
        key1 = create_object_key(11)
        key2 = create_object_key(12)

        store_task = adapter.submit_store_task([key0, key2], [obj0, obj2])
        assert wait_for_event_fd(adapter.get_store_event_fd())
        completed = adapter.pop_completed_store_tasks()
        assert completed[store_task].is_successful()
        assert adapter.pop_completed_store_tasks() == {}
        assert listener.stored == [[key0, key2]]

        lookup_task = adapter.submit_lookup_and_lock_task(
            [key0, key1, key2], {0: _EMPTY_LAYOUT}
        )
        assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd())
        lookup_bitmap = adapter.query_lookup_and_lock_result(lookup_task)
        assert lookup_bitmap is not None
        assert bitmap_to_bools(lookup_bitmap, 3) == [True, False, True]
        assert adapter.query_lookup_and_lock_result(lookup_task) is None

        load_task = adapter.submit_load_task(
            [key0, key1, key2],
            [load_target0, miss_target, load_target2],
        )
        assert wait_for_event_fd(adapter.get_load_event_fd())
        load_bitmap = adapter.query_load_result(load_task)
        assert load_bitmap is not None
        assert bitmap_to_bools(load_bitmap, 3) == [True, False, True]
        assert adapter.query_load_result(load_task) is None

        assert load_target0.tensor is not None
        assert load_target2.tensor is not None
        assert miss_target.tensor is not None
        assert torch.all(load_target0.tensor == 3)
        assert torch.all(load_target2.tensor == 7)
        assert torch.all(miss_target.tensor == 0)
        assert listener.accessed == [[key0, key2]]
    finally:
        obj0.ref_count_down()
        obj2.ref_count_down()
        miss_target.ref_count_down()
        load_target0.ref_count_down()
        load_target2.ref_count_down()
        adapter.close()


def test_dax_adapter_unlock_refcount_and_delete_skips_locked_keys(tmp_path):
    adapter, _ = make_adapter(tmp_path, slot_bytes=2048, max_slots=2)
    listener = _RecordingListener()
    adapter.register_listener(listener)

    obj = create_memory_obj(fill_value=5)
    try:
        key = create_object_key(20)
        store_and_wait(adapter, key, obj)

        first_lookup = adapter.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd())
        assert adapter.query_lookup_and_lock_result(first_lookup) is not None

        second_lookup = adapter.submit_lookup_and_lock_task([key], {0: _EMPTY_LAYOUT})
        assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd())
        assert adapter.query_lookup_and_lock_result(second_lookup) is not None

        adapter.delete([key])
        assert listener.deleted == []
        assert adapter.report_status()["locked_key_count"] == 1

        adapter.submit_unlock([key])
        adapter.delete([key])
        assert listener.deleted == []

        adapter.submit_unlock([key])
        adapter.delete([key])
        assert listener.deleted == [[key]]
    finally:
        obj.ref_count_down()
        adapter.close()


def test_dax_adapter_usage_and_status_track_pending_free_slots(tmp_path):
    adapter, _ = make_adapter(tmp_path, slot_bytes=2048, max_slots=2)
    obj = create_memory_obj(fill_value=9)
    try:
        assert adapter.supports_global_eviction is True
        key = create_object_key(30)
        store_and_wait(adapter, key, obj)

        reservations, hits = adapter._core.reserve_reads([key], prefix_only=False)
        assert hits == [True]

        adapter.delete([key])
        usage = adapter.get_usage()
        assert usage.usage_fraction == pytest.approx(0.5)
        assert usage.total_bytes_used == 2048

        status = adapter.report_status()
        assert status["live_slot_count"] == 1
        assert status["borrowed_slot_count"] == 1
        assert status["locked_key_count"] == 0
        assert status["inflight_store_tasks"] == 0
        assert status["inflight_lookup_tasks"] == 0
        assert status["inflight_load_tasks"] == 0
        _, usage_after_eviction = adapter._core.usage()
        assert usage_after_eviction == pytest.approx(0.0)
        assert status["supports_restart_recovery"] is False

        adapter._core.finalize_reads(reservations, set())
        assert adapter.get_usage().usage_fraction == pytest.approx(0.0)
        assert adapter._core.usage()[1] == pytest.approx(0.0)
    finally:
        obj.ref_count_down()
        adapter.close()


def test_dax_adapter_full_arena_does_not_evict_internally(tmp_path):
    adapter, _ = make_adapter(tmp_path, slot_bytes=2048, max_slots=2)
    listener = _RecordingListener()
    adapter.register_listener(listener)

    obj0 = create_memory_obj(fill_value=1)
    obj1 = create_memory_obj(fill_value=2)
    obj2 = create_memory_obj(fill_value=3)
    try:
        key0 = create_object_key(31)
        key1 = create_object_key(32)
        key2 = create_object_key(33)

        store_and_wait(adapter, key0, obj0)
        store_and_wait(adapter, key1, obj1)

        task_id = adapter.submit_store_task([key2], [obj2])
        assert wait_for_event_fd(adapter.get_store_event_fd())
        completed = adapter.pop_completed_store_tasks()
        assert not completed[task_id].is_successful()
        assert listener.stored == [[key0], [key1]]
        assert adapter.get_usage().usage_fraction == pytest.approx(1.0)

        lookup_task = adapter.submit_lookup_and_lock_task(
            [key0, key1, key2], {0: _EMPTY_LAYOUT}
        )
        assert wait_for_event_fd(adapter.get_lookup_and_lock_event_fd())
        bitmap = adapter.query_lookup_and_lock_result(lookup_task)
        assert bitmap is not None
        assert bitmap_to_bools(bitmap, 3) == [True, True, False]
        adapter.submit_unlock([key0, key1])
    finally:
        obj0.ref_count_down()
        obj1.ref_count_down()
        obj2.ref_count_down()
        adapter.close()


def test_dax_adapter_usage_tracks_cache_salt_by_slot(tmp_path):
    adapter, _ = make_adapter(tmp_path, slot_bytes=2048, max_slots=4)

    obj0 = create_memory_obj(fill_value=1)
    obj1 = create_memory_obj(fill_value=2)
    obj2 = create_memory_obj(fill_value=3)
    try:
        alice0 = create_object_key(34, cache_salt="alice")
        bob = create_object_key(35, cache_salt="bob")
        alice1 = create_object_key(36, cache_salt="alice")

        store_and_wait(adapter, alice0, obj0)
        store_and_wait(adapter, bob, obj1)
        store_and_wait(adapter, alice1, obj2)

        usage = adapter.get_usage()
        assert usage.total_bytes_used == 2048 * 3
        assert dict(usage.bytes_by_cache_salt) == {
            "alice": 2048 * 2,
            "bob": 2048,
        }

        adapter.delete([alice0])
        usage = adapter.get_usage()
        assert usage.total_bytes_used == 2048 * 2
        assert dict(usage.bytes_by_cache_salt) == {
            "alice": 2048,
            "bob": 2048,
        }

        adapter.delete([alice1])
        usage = adapter.get_usage()
        assert usage.total_bytes_used == 2048
        assert dict(usage.bytes_by_cache_salt) == {"bob": 2048}
    finally:
        obj0.ref_count_down()
        obj1.ref_count_down()
        obj2.ref_count_down()
        adapter.close()


def test_dax_adapter_close_waits_for_inflight_tasks(tmp_path, monkeypatch):
    adapter, _ = make_adapter(tmp_path, slot_bytes=2048, max_slots=2)
    obj = create_memory_obj(fill_value=2)
    target = create_memory_obj(fill_value=0)
    try:
        key = create_object_key(40)
        store_and_wait(adapter, key, obj)

        load_started = threading.Event()
        allow_load = threading.Event()
        close_returned = threading.Event()
        original_load = adapter._core.load_many_into

        def _blocking_load_many_into(keys, objs):
            load_started.set()
            assert allow_load.wait(timeout=2)
            return original_load(keys, objs)

        monkeypatch.setattr(adapter._core, "load_many_into", _blocking_load_many_into)

        adapter.submit_load_task([key], [target])
        assert load_started.wait(timeout=2)

        closer = threading.Thread(
            target=lambda: (adapter.close(), close_returned.set())
        )
        closer.start()
        time.sleep(0.05)
        assert not close_returned.is_set()

        allow_load.set()
        closer.join(timeout=2)
        assert not closer.is_alive()
        assert close_returned.is_set()
    finally:
        obj.ref_count_down()
        target.ref_count_down()
        adapter.close()


def test_dax_adapter_restart_is_volatile_only(tmp_path):
    adapter, config = make_adapter(tmp_path, slot_bytes=2048, max_slots=2)
    obj = create_memory_obj(fill_value=4)
    try:
        key = create_object_key(50)
        store_and_wait(adapter, key, obj)
        adapter.close()

        reopened = DaxL2Adapter(config)
        try:
            lookup_task = reopened.submit_lookup_and_lock_task(
                [key], {0: _EMPTY_LAYOUT}
            )
            assert wait_for_event_fd(reopened.get_lookup_and_lock_event_fd())
            bitmap = reopened.query_lookup_and_lock_result(lookup_task)
            assert bitmap is not None
            assert bitmap_to_bools(bitmap, 1) == [False]
        finally:
            reopened.close()
    finally:
        obj.ref_count_down()
        adapter.close()


def test_storage_manager_dax_adapter_roundtrip(tmp_path):
    shape = torch.Size([2, 4, 8])
    dtype = torch.bfloat16
    slot_bytes = shape.numel() * dtype.itemsize

    device_path = tmp_path / "sm_dax.bin"
    with open(device_path, "wb") as fout:
        fout.truncate(slot_bytes * 4)

    storage_config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=1 << 20,
                use_lazy=False,
                init_size_in_bytes=1 << 20,
                align_bytes=0x1000,
            ),
            write_ttl_seconds=60,
            read_ttl_seconds=60,
        ),
        eviction_config=EvictionConfig(eviction_policy="noop"),
        l2_adapter_config=L2AdaptersConfig(
            [
                DaxL2AdapterConfig(
                    devices=[
                        DaxDeviceConfig(
                            device_path=str(device_path),
                            max_dax_size_gb=(slot_bytes * 4) / (1024**3),
                        )
                    ],
                    slot_bytes=slot_bytes,
                )
            ]
        ),
        store_policy="skip_l1",
        prefetch_policy="skip_l1",
    )

    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[dtype])
    key = create_object_key(60)
    sm = StorageManager(storage_config)

    try:
        adapter = sm._l2_adapters[0]
        assert isinstance(adapter, DaxL2Adapter)

        reserved, owners = sm.reserve_write([key], layout)
        assert key in reserved
        assert reserved[key].tensor is not None
        reserved[key].tensor.fill_(11)
        sm.finish_write(list(reserved), owners)

        assert wait_for_condition(
            lambda: (
                sm.report_status()["l1_manager"]["total_object_count"] == 0
                and adapter.get_usage().usage_fraction > 0
            ),
            timeout=5.0,
        )

        handle = sm.submit_prefetch_task(single_row_spec([key], layout))
        result = wait_for_prefetch_result(sm, handle, timeout=5.0)
        assert result is not None
        final_hits = result.hit_cells[0].count_leading_ones()
        assert final_hits == 1
        # The key came back from the DAX adapter, not from L1.
        assert result.l2_hit_cells[0].count_leading_ones() == 1

        _, results = sm.unsafe_read([key])
        assert len(results) == 1
        assert results[0].tensor is not None
        assert torch.all(results[0].tensor == 11)

        assert adapter.report_status()["locked_key_count"] == 0
        # Still read-locked: the delete keeps it.
        assert delete_l1_keys(sm, [key]) == (0, 1)

        sm.finish_read([key])
        # After the last release the key is no longer in L1.
        assert delete_l1_keys(sm, [key]) == (0, 0)
    finally:
        sm.close()


def test_storage_manager_dax_adapter_uses_global_l2_eviction(tmp_path):
    shape = torch.Size([2, 4, 8])
    dtype = torch.bfloat16
    slot_bytes = shape.numel() * dtype.itemsize

    device_path = tmp_path / "sm_dax_eviction.bin"
    with open(device_path, "wb") as fout:
        fout.truncate(slot_bytes * 2)

    dax_config = DaxL2AdapterConfig(
        devices=[
            DaxDeviceConfig(
                device_path=str(device_path),
                max_dax_size_gb=(slot_bytes * 2) / (1024**3),
            )
        ],
        slot_bytes=slot_bytes,
    )
    dax_config.eviction_config = EvictionConfig(
        eviction_policy="LRU",
        trigger_watermark=0.5,
        eviction_ratio=0.5,
    )

    storage_config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=1 << 20,
                use_lazy=False,
                init_size_in_bytes=1 << 20,
                align_bytes=0x1000,
            ),
            write_ttl_seconds=60,
            read_ttl_seconds=60,
        ),
        eviction_config=EvictionConfig(eviction_policy="noop"),
        l2_adapter_config=L2AdaptersConfig([dax_config]),
        store_policy="skip_l1",
    )

    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[dtype])
    sm = StorageManager(storage_config)

    try:
        sm._l2_eviction_controller.stop()
        adapter = sm._l2_adapters[0]
        assert isinstance(adapter, DaxL2Adapter)
        assert adapter.supports_global_eviction is True
        assert len(sm._l2_eviction_controller._adapter_states) == 1

        key0 = create_object_key(70)
        key1 = create_object_key(71)
        key2 = create_object_key(72)

        def _write_key(key: ObjectKey, fill_value: int, usage_fraction: float) -> None:
            reserved, owners = sm.reserve_write([key], layout)
            assert key in reserved
            assert reserved[key].tensor is not None
            reserved[key].tensor.fill_(fill_value)
            sm.finish_write(list(reserved), owners)
            assert wait_for_condition(
                lambda: (
                    adapter.get_usage().usage_fraction == pytest.approx(usage_fraction)
                ),
                timeout=5.0,
            )

        _write_key(key0, 1, 0.5)
        _write_key(key1, 2, 1.0)
        assert adapter.get_usage().usage_fraction == pytest.approx(1.0)

        eviction_state = sm._l2_eviction_controller._adapter_states[0]
        sm._l2_eviction_controller._check_and_evict(eviction_state)
        assert adapter.get_usage().usage_fraction == pytest.approx(0.5)

        hits = adapter._core.exists_many([key0, key1], lock=True)
        assert hits == [False, True]
        adapter.submit_unlock([key1])

        _write_key(key2, 3, 1.0)
        assert adapter.get_usage().usage_fraction == pytest.approx(1.0)
    finally:
        sm.close()


def test_dax_core_put_rejects_force_canceled_inflight_write(tmp_path: Path) -> None:
    """A concurrent put over a force-canceled in-flight write must return False
    instead of reporting a false no-op success while the canceled write drains."""
    path = tmp_path / "dax-cancel.bin"
    path.write_bytes(bytes(4096))
    core = DaxCore[str](device_path=str(path), max_dax_size_bytes=4096, slot_bytes=64)
    entered = threading.Event()
    release = threading.Event()
    obj1 = create_memory_obj(shape=torch.Size([8]), dtype=torch.uint8, fill_value=1)
    obj2 = create_memory_obj(shape=torch.Size([8]), dtype=torch.uint8, fill_value=2)

    def slow_writer(_offset: int, memory_obj, size: int) -> None:
        entered.set()
        assert release.wait(5)
        ctypes.memmove(
            ctypes.c_void_p(core.base_ptr + _offset),
            ctypes.c_void_p(memory_obj.data_ptr),
            size,
        )

    first_result: list[bool] = []
    try:
        thread = threading.Thread(
            target=lambda: first_result.append(
                core.put_one("k1", obj1, writer=slow_writer)
            )
        )
        thread.start()
        assert entered.wait(5)

        assert core.delete_many(["k1"], force=True) == [True]
        assert core.put_many(["k1"], [obj2]) == [False]
        assert not core.put_one("k1", obj2)

        release.set()
        thread.join(timeout=5)
        assert first_result == [False]
        assert core.exists_many(["k1"]) == [False]

        # Once the canceled write finishes and reclaims its slot, a retry succeeds.
        assert core.put_one("k1", obj2)
        assert core.exists_many(["k1"]) == [True]
        dst = create_memory_obj(shape=torch.Size([8]), dtype=torch.uint8, fill_value=0)
        try:
            assert core.load_many_into(["k1"], [dst]) == [True]
            assert dst.tensor is not None and obj2.tensor is not None
            assert torch.equal(dst.tensor, obj2.tensor)
        finally:
            dst.ref_count_down()
    finally:
        release.set()
        obj1.ref_count_down()
        obj2.ref_count_down()
        core.close()


def test_dax_core_put_reserved_from_ptr_reports_copy_failed_on_canceled_inflight(
    tmp_path: Path,
) -> None:
    """put_reserved_from_ptr must not report INFLIGHT when the in-flight entry
    was force-canceled; after the slot is reclaimed a retry succeeds."""
    path = tmp_path / "dax-cancel-ptr.bin"
    path.write_bytes(bytes(4096))
    core = DaxCore[str](device_path=str(path), max_dax_size_bytes=4096, slot_bytes=64)
    entered = threading.Event()
    release = threading.Event()
    obj1 = create_memory_obj(shape=torch.Size([8]), dtype=torch.uint8, fill_value=3)
    src = torch.full((64,), 7, dtype=torch.uint8)

    def slow_writer(_offset: int, memory_obj, size: int) -> None:
        entered.set()
        assert release.wait(5)
        ctypes.memmove(
            ctypes.c_void_p(core.base_ptr + _offset),
            ctypes.c_void_p(memory_obj.data_ptr),
            size,
        )

    try:
        thread = threading.Thread(
            target=lambda: core.put_one("k1", obj1, writer=slow_writer)
        )
        thread.start()
        assert entered.wait(5)

        assert core.delete_many(["k1"], force=True) == [True]
        assert (
            core.put_reserved_from_ptr(
                "k1",
                src.data_ptr(),
                64,
                torch.Size([64]),
                torch.uint8,
                MemoryFormat.KV_2LTD,
                None,
            )
            is DaxPutFromPtrResult.COPY_FAILED
        )

        release.set()
        thread.join(timeout=5)
        assert (
            core.put_reserved_from_ptr(
                "k1",
                src.data_ptr(),
                64,
                torch.Size([64]),
                torch.uint8,
                MemoryFormat.KV_2LTD,
                None,
            )
            is DaxPutFromPtrResult.INSERTED
        )
        assert core.exists_many(["k1"]) == [True]
    finally:
        release.set()
        obj1.ref_count_down()
        core.close()
