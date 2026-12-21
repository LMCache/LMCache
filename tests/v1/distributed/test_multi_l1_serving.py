# SPDX-License-Identifier: Apache-2.0
"""Serving ownership, backend configuration and automatic L2 affinity contracts."""

# Standard
from collections.abc import Callable
from pathlib import Path
import json
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryLayoutDesc,
    MemorySegment,
    ObjectKey,
)
from lmcache.v1.distributed.config import (
    DevDaxL1ManagerConfig,
    DRAML1ManagerConfig,
    GDSL1ManagerConfig,
    ShadowL1ManagerConfig,
    parse_args,
)
from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.gpu_connector import gds_context
from lmcache.v1.memory_management import BorrowedMemoryObj
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import NvmeDmaEngine
from tests.v1.distributed.utils import (
    ROUND_ROBIN_WRITE_POLICY,
    single_row_spec,
    wait_for_prefetch_result,
)
from tests.v1.gpu_connector.gds_fakes import (
    FileSlabBackend,
    Streams,
    use_fake_streams,
)
import lmcache.lmcache_native as lmcache_native
import lmcache.v1.distributed.storage_manager as storage_module

LAYOUT = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])


def _args(specs: list[dict[str, object]]) -> list[str]:
    """Build CLI arguments with eviction disabled for controlled placement."""
    return [
        "--eviction-policy",
        "noop",
        *[item for spec in specs for item in ("--l1-manager", json.dumps(spec))],
    ]


def test_devdax_manager_accepts_offset_gb(tmp_path: Path) -> None:
    """``offset_gb`` maps a DEVDAX manager past the start of a shared device."""
    base = {"type": "DEVDAX", "tag": "dax", "size_gb": 1, "path": str(tmp_path / "d")}
    config = parse_args(_args([{**base, "offset_gb": 2}]))
    (manager,) = config.l1_manager_configs
    assert isinstance(manager, DevDaxL1ManagerConfig)
    assert manager.memory_config.devdax_offset_in_bytes == 2 << 30

    (default,) = parse_args(_args([base])).l1_manager_configs
    assert default.memory_config.devdax_offset_in_bytes == 0

    with pytest.raises(ValueError, match="offset_gb"):
        parse_args(_args([{**base, "offset_gb": -1}]))
    with pytest.raises(ValueError, match="offset_gb"):
        parse_args(_args([{**base, "offset_gb": True}]))
    with pytest.raises(ValueError, match="multiple of"):
        parse_args(_args([{**base, "offset_gb": 1e-9}]))


def test_backend_config_subclasses_and_removed_affinity_tag(tmp_path: Path) -> None:
    specs = [
        {"type": "DRAM", "tag": "_default", "size_gb": 1},
        {"type": "DEVDAX", "tag": "dax", "size_gb": 1, "path": str(tmp_path / "dax")},
        {"type": "GDS", "tag": "gds", "size_gb": 1, "path": str(tmp_path / "gds")},
    ]
    config = parse_args(
        _args(specs) + ["--l2-adapter", '{"type":"fs","base_path":"/unused"}']
    )
    assert [type(c) for c in config.l1_manager_configs] == [
        DRAML1ManagerConfig,
        DevDaxL1ManagerConfig,
        GDSL1ManagerConfig,
    ]
    with pytest.raises(ValueError, match="affinity_tag was removed"):
        parse_args(
            _args(specs)
            + [
                "--l2-adapter",
                '{"type":"fs","base_path":"/unused","affinity_tag":"dax"}',
            ]
        )


def test_dram_devdax_serving_round_trip(tmp_path: Path) -> None:
    backing = tmp_path / "dax"
    backing.write_bytes(b"\0" * 8192)
    config = parse_args(
        _args(
            [
                {
                    "type": "DRAM",
                    "tag": "_default",
                    "size_gb": 8192 / (1 << 30),
                    "use_lazy": False,
                },
                {
                    "type": "DEVDAX",
                    "tag": "dax",
                    "size_gb": 8192 / (1 << 30),
                    "path": str(backing),
                },
            ]
        )
    )
    # Alternate placement between the DRAM and the Device-DAX L1.
    config.write_policy = ROUND_ROBIN_WRITE_POLICY
    storage = StorageManager(config)
    keys = [ObjectKey(ObjectKey.IntHash2Bytes(i), "multi-serving", 0) for i in range(3)]
    try:
        owners: dict[ObjectKey, L1ManagerId] = {}
        for index, key in enumerate(keys):
            objects, key_owners = storage.reserve_write([key], LAYOUT)
            tensor = objects[key].tensor
            assert tensor is not None
            tensor.fill_(index + 1)
            del tensor
            owners.update(key_owners)
            storage.finish_write(list(objects), key_owners)
        assert owners[keys[0]] == owners[keys[2]] != owners[keys[1]]
        handle = storage.submit_prefetch_task(
            single_row_spec(keys, LAYOUT, num_kv_readers=2)
        )
        result = wait_for_prefetch_result(storage, handle, timeout=5)
        assert result is not None and result.hit_cells[0].popcount() == 3
        for _ in range(2):
            with storage.read_prefetched_results(
                keys, result.l1_owners
            ) as read_objects:
                assert read_objects is not None
                for index, obj in enumerate(read_objects):
                    assert obj.tensor is not None and bool(
                        torch.all(obj.tensor == index + 1)
                    )
            storage.finish_read(keys, l1_owners=result.l1_owners)
        assert storage.get_l1_usage() == (12288, 16384)
        assert storage.memcheck()
        statuses = storage.report_status()["l1_managers"]
        assert set(statuses) == {"_default", "dax"}
        assert all(s["read_locked_count"] == 0 for s in statuses.values())
        storage.clear()
        assert storage.get_l1_usage()[0] == 0
    finally:
        storage.close()


def _gds_storage(tmp_path: Path, *policy_args: str) -> StorageManager:
    """DRAM L1 + GDS shadow L1 + the two gds L2 entries of one slab."""
    slab_gb = 16 * 4096 / (1 << 30)
    config = parse_args(
        [
            *_args(
                [
                    {"type": "DRAM", "tag": "_default", "size_gb": slab_gb},
                    {"type": "SHADOW", "tag": "gds-views", "segment": "gds"},
                ]
            ),
            "--l2-adapter",
            json.dumps(
                {
                    "type": "gds",
                    "file_location": str(tmp_path),
                    "size_gb": slab_gb,
                    "use_direct_io": False,
                }
            ),
            "--l2-adapter",
            json.dumps(
                {"type": "gds", "file_location": str(tmp_path), "load_mode": "borrow"}
            ),
            *policy_args,
        ]
    )
    return StorageManager(config)


def _store_filled(storage: StorageManager, keys: list[ObjectKey]) -> None:
    """Store key i with every byte set to i + 1."""
    for index, key in enumerate(keys):
        objects, key_owners = storage.reserve_write([key], LAYOUT)
        tensor = objects[key].tensor
        assert tensor is not None
        tensor.fill_(index + 1)
        del tensor
        storage.finish_write(list(objects), key_owners)


def _wait(condition: Callable[[], bool], message: str) -> None:
    """Poll condition until it holds, failing after 10 s."""
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline, message
        time.sleep(0.02)


def _read_view(view: BorrowedMemoryObj) -> torch.Tensor:
    """Read a slab view's bytes as the NVMe DMA engine does."""
    region = torch.zeros(view.get_size(), dtype=torch.uint8)
    gds_context.register_gds_gpu_buffer(region)
    NvmeDmaEngine().stage([view], [region], lmcache_native.TransferDirection.H2D)
    gds_context.deregister_gds_gpu_buffer(region)
    return region


def test_a_dram_l1_offloads_to_a_gds_slab_and_serves_it_as_views(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stores land in DRAM and move to the slab; a later request gets views
    in the shadow L1, which the NVMe DMA engine reads from the slab."""
    monkeypatch.setattr(gds_context, "create_backend", lambda name: FileSlabBackend())
    use_fake_streams(monkeypatch, Streams())
    # DRAM is only a buffer, so every later request is served from L2.
    storage = _gds_storage(
        tmp_path, "--l2-store-policy", "skip_l1", "--l2-prefetch-policy", "skip_l1"
    )
    keys = [ObjectKey(ObjectKey.IntHash2Bytes(i), "gds-serving", 0) for i in range(3)]
    try:
        _store_filled(storage, keys)
        _wait(
            lambda: not storage.report_status()["l1_managers"]["_default"][
                "total_object_count"
            ],
            "the stores never left DRAM",
        )

        handle = storage.submit_prefetch_task(single_row_spec(keys, LAYOUT))
        result = wait_for_prefetch_result(storage, handle, timeout=5)
        assert result is not None and result.hit_cells[0].popcount() == 3
        statuses = storage.report_status()["l1_managers"]
        assert statuses["gds-views"]["read_locked_count"] == 3
        assert statuses["_default"]["total_object_count"] == 0
        with storage.read_prefetched_results(keys, result.l1_owners) as views:
            assert views is not None
            for index, view in enumerate(views):
                assert isinstance(view, BorrowedMemoryObj)
                assert bool(torch.all(_read_view(view) == index + 1))
        storage.finish_read(keys, l1_owners=result.l1_owners)
        assert (
            storage.report_status()["l1_managers"]["gds-views"]["read_locked_count"]
            == 0
        )
    finally:
        storage.close()


def test_one_request_reads_some_chunks_from_dram_and_the_rest_from_the_slab(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Chunks still in DRAM are served from DRAM and chunks only in the slab
    as views, in one prefetch, each with its own L1 owner."""
    monkeypatch.setattr(gds_context, "create_backend", lambda name: FileSlabBackend())
    use_fake_streams(monkeypatch, Streams())
    storage = _gds_storage(tmp_path)
    keys = [ObjectKey(ObjectKey.IntHash2Bytes(i), "gds-mixed", 0) for i in range(4)]
    dram = next(
        m
        for m in storage.l1_managers()
        if m.get_memory_tags().segment == MemorySegment.DRAM
    )
    try:
        _store_filled(storage, keys)
        _wait(
            lambda: storage.report_status()["l2_adapters"][0]["stored_object_count"]
            == len(keys),
            "the stores never reached the slab",
        )
        slab_only = [keys[1], keys[3]]
        storage.delete_keys(
            slab_only,
            l1_memory_tags=frozenset({dram.get_memory_tags()}),
            l2_memory_tags=None,
        )

        handle = storage.submit_prefetch_task(single_row_spec(keys, LAYOUT))
        result = wait_for_prefetch_result(storage, handle, timeout=5)
        assert result is not None and result.hit_cells[0].popcount() == len(keys)
        assert {k: result.l1_owners[k] == dram.l1_manager_id for k in keys} == {
            k: k not in slab_only for k in keys
        }
        with storage.read_prefetched_results(keys, result.l1_owners) as objects:
            assert objects is not None
            for index, (key, obj) in enumerate(zip(keys, objects, strict=True)):
                if key in slab_only:
                    assert isinstance(obj, BorrowedMemoryObj)
                    data = _read_view(obj)
                else:
                    assert obj.tensor is not None
                    data = obj.tensor
                assert bool(torch.all(data == index + 1))
        storage.finish_read(keys, l1_owners=result.l1_owners)
        statuses = storage.report_status()["l1_managers"]
        assert statuses["gds-views"]["read_locked_count"] == 0
        assert statuses["_default"]["read_locked_count"] == 0
    finally:
        storage.close()


def test_affinity_binds_first_dram_l1_after_devdax(tmp_path: Path) -> None:
    """The adapter stores from and loads into the DRAM L1, not the DEVDAX one."""
    backing = tmp_path / "dax"
    backing.write_bytes(b"\0" * 8192)
    archive = tmp_path / "archive"
    archive.mkdir()
    config = parse_args(
        _args(
            [
                {
                    "type": "DEVDAX",
                    "tag": "dax",
                    "size_gb": 8192 / (1 << 30),
                    "path": str(backing),
                },
                {
                    "type": "DRAM",
                    "tag": "archive",
                    "size_gb": 8192 / (1 << 30),
                    "use_lazy": False,
                },
            ]
        )
        + ["--l2-adapter", json.dumps({"type": "fs", "base_path": str(archive)})]
        # The usage check expects loaded keys to leave L1 after the read.
        + ["--l2-prefetch-policy", "skip_l1"]
    )
    # Alternate placement: keys 0 and 2 land in Device-DAX, key 1 in the DRAM
    # L1 the adapter is bound to, so exactly one object is archived.
    config.write_policy = ROUND_ROBIN_WRITE_POLICY
    storage = StorageManager(config)
    keys = [ObjectKey(ObjectKey.IntHash2Bytes(i), "affinity", 0) for i in range(3)]
    try:
        for key in keys:
            objects, owners = storage.reserve_write([key], LAYOUT)
            tensor = objects[key].tensor
            assert tensor is not None
            tensor.fill_(9)
            storage.finish_write(list(objects), owners)
        # Drop the last Device-DAX view so the arena can be unmapped on close.
        del tensor, objects
        assert {
            tag: s["memory_used_bytes"]
            for tag, s in storage.report_status()["l1_managers"].items()
        } == {"dax": 8192, "archive": 4096}
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = storage.report_status()
            if (
                status["store_controllers"]["archive"]["pending_keys_count"] == 0
                and status["store_controllers"]["archive"]["in_flight_task_count"] == 0
                and status["l1_managers"]["archive"]["read_locked_count"] == 0
                and list(archive.glob("*.data"))
            ):
                break
            time.sleep(0.01)
        assert len(list(archive.glob("*.data"))) == 1
        storage.clear()
        handle = storage.submit_prefetch_task(single_row_spec([keys[1]], LAYOUT))
        result = wait_for_prefetch_result(storage, handle, timeout=5)
        assert result is not None and result.l2_hit_count == 1
        status = storage.report_status()["l1_managers"]
        assert status["dax"]["memory_used_bytes"] == 0
        assert status["archive"]["read_locked_count"] == 1
        with storage.read_prefetched_results(
            [keys[1]], result.l1_owners
        ) as read_objects:
            assert read_objects is not None and read_objects[0].tensor is not None
            assert bool(torch.all(read_objects[0].tensor == 9))
        storage.finish_read([keys[1]], l1_owners=result.l1_owners)
        assert storage.get_l1_usage()[0] == 0
        storage.delete_l2_adapter(0)
        assert storage.report_status()["num_l2_adapters"] == 0
        adapter_id = storage.add_l2_adapter(config.l2_adapter_config.adapters[0])
        controllers = storage.report_status()["store_controllers"]
        assert controllers["dax"]["num_active_adapters"] == 0
        assert controllers["archive"]["num_active_adapters"] == 1
        storage.delete_l2_adapter(adapter_id)
    finally:
        storage.close()


def test_devdax_only_l1_hosts_l2_adapter(tmp_path: Path) -> None:
    """Without a DRAM L1 the adapter falls back to the DEVDAX L1."""
    backing = tmp_path / "dax"
    backing.write_bytes(b"\0" * 8192)
    config = parse_args(
        _args(
            [
                {
                    "type": "DEVDAX",
                    "tag": "dax",
                    "size_gb": 8192 / (1 << 30),
                    "path": str(backing),
                }
            ]
        )
        + ["--l2-adapter", json.dumps({"type": "fs", "base_path": str(tmp_path)})]
    )
    storage = StorageManager(config)
    try:
        controllers = storage.report_status()["store_controllers"]
        assert controllers["dax"]["num_active_adapters"] == 1
    finally:
        storage.close()


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"type": []}, "type DRAM"),
        ({"tag": " "}, "non-empty"),
        ({"size_gb": True}, "positive number"),
        ({"size_gb": float("inf")}, "positive number"),
        ({"align_bytes": 3}, "power of two"),
        ({"read_ttl_seconds": 0}, "positive integer"),
        ({"use_lazy": "false"}, "boolean"),
        ({"extra_field": 1}, "Unknown L1 fields"),
        ({"eviction": {"trigger_watermark": 2}}, "between zero and one"),
    ],
)
def test_invalid_l1_json(changes: dict[str, object], error: str) -> None:
    spec = {"type": "DRAM", "tag": "_default", "size_gb": 1, **changes}
    with pytest.raises(ValueError, match=error):
        parse_args(_args([spec]))


def test_duplicate_tags_gds_limit_and_shared_memory_names() -> None:
    dram = {"type": "DRAM", "tag": "_default", "size_gb": 1}
    with pytest.raises(ValueError, match="unique"):
        parse_args(_args([dram, dram]))
    gds = {"type": "GDS", "tag": "gds", "size_gb": 1, "path": "/unused"}
    with pytest.raises(ValueError, match="one GDS"):
        parse_args(_args([gds, {**gds, "tag": "second", "path": "/another"}]))
    shm = {**dram, "use_lazy": False, "shm_name": "duplicate"}
    with pytest.raises(ValueError, match="distinct shm_name"):
        parse_args(_args([shm, {**shm, "tag": "second"}]))
    with pytest.raises(ValueError, match="at least 4096"):
        parse_args(_args([{**gds, "align_bytes": 1024}]))


def test_shadow_l1_is_configured_after_an_owner() -> None:
    """A SHADOW L1 takes a tag, a segment and lock TTLs only, and never comes
    first: the first L1 receives the engine's writes."""
    dram: dict[str, object] = {"type": "DRAM", "tag": "_default", "size_gb": 1}
    shadow: dict[str, object] = {"type": "SHADOW", "tag": "shadow", "segment": "dram"}
    config = parse_args(_args([dram, {**shadow, "read_ttl_seconds": 7}]))
    _, parsed = config.l1_manager_configs
    assert isinstance(parsed, ShadowL1ManagerConfig)
    assert parsed.segment is MemorySegment.DRAM
    assert parsed.read_ttl_seconds == 7
    assert parsed.eviction is not None
    with pytest.raises(ValueError, match="cannot be first"):
        parse_args(_args([shadow, dram]))
    with pytest.raises(ValueError, match="Unknown shadow"):
        parse_args(_args([dram, {**shadow, "size_gb": 1}]))
    with pytest.raises(ValueError, match="moon"):
        parse_args(_args([dram, {**shadow, "segment": "moon"}]))
    with pytest.raises(ValueError, match="_default"):
        parse_args(_args([dram, {**shadow, "tag": "_default"}]))


def test_adapter_startup_failure_closes_all_created_l1s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backing = tmp_path / "dax"
    backing.write_bytes(b"\0" * 8192)
    config = parse_args(
        _args(
            [
                {
                    "type": "DRAM",
                    "tag": "_default",
                    "size_gb": 8192 / (1 << 30),
                    "use_lazy": False,
                },
                {
                    "type": "DEVDAX",
                    "tag": "dax",
                    "size_gb": 8192 / (1 << 30),
                    "path": str(backing),
                },
            ]
        )
        + ["--l2-adapter", json.dumps({"type": "fs", "base_path": str(tmp_path)})]
    )
    closed = []
    close = BaseL1Manager.close

    def record_close(manager: BaseL1Manager) -> None:
        closed.append(manager.config.tag)
        close(manager)

    def fail_adapter(*args: object, **kwargs: object) -> None:
        raise ValueError("adapter failed to open")

    monkeypatch.setattr(BaseL1Manager, "close", record_close)
    monkeypatch.setattr(storage_module, "create_l2_adapter", fail_adapter)
    with pytest.raises(ValueError, match="adapter failed to open"):
        StorageManager(config)
    assert closed == ["dax", "_default"]
