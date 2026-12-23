# SPDX-License-Identifier: Apache-2.0
"""Owner-tagged STORE callbacks use the production MessagePack dispatcher."""

# Standard
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import MagicMock

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.cli.commands.trace._driver import StorageReplayDriver
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
from lmcache.v1.mp_observability.trace.codecs import decode_args
from lmcache.v1.mp_observability.trace.reader import TraceReader
from lmcache.v1.mp_observability.trace.recorder import StorageTraceRecorder
from lmcache.v1.multiprocess import native_completion
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from tests.v1.distributed.utils import ROUND_ROBIN_WRITE_POLICY
import lmcache.v1.mp_observability.event_bus as event_bus_module


@pytest.mark.parametrize("owner_count", [1, 2])
@pytest.mark.parametrize("failure", ["none", "copy"])
@pytest.mark.parametrize("unfull", [False, True])
def test_store_owner_callback_round_trip(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    owner_count: int,
    failure: Literal["none", "copy"],
    unfull: bool,
) -> None:
    """Real reservations finish after dispatch and failed STOREs replay safely.

    Only pinned-memory and device calls are replaced; this is a CPU contract
    test, not a CUDA ordering test. Existing native tests cover device ordering.
    """
    monkeypatch.setattr(
        "lmcache.v1.memory_management._allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(
        "lmcache.v1.memory_management._free_cpu_memory", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        "lmcache.v1.server_common.memory.allocators.mixed_memory_allocator.torch_dev",
        SimpleNamespace(is_available=lambda: False),
    )
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=8192 // owner_count,
            use_lazy=False,
            align_bytes=64,
            shm_name="",
        )
    )
    configs = [replace(config, tag=f"l1-{index}") for index in range(owner_count)]
    storage_config = StorageManagerConfig(
        l1_manager_config=configs[0],
        eviction_config=EvictionConfig(eviction_policy="noop"),
        l2_adapter_config=L2AdaptersConfig(adapters=[]),
        l1_manager_configs=configs,
        write_policy=ROUND_ROBIN_WRITE_POLICY,
    )
    storage = StorageManager(storage_config)
    managers = tuple(cast(BaseL1Manager, m) for m in storage.l1_managers())
    queued: list[tuple[str, bytes]] = []
    order: list[str] = []

    def record(stream_ptr: int, kind: str, payload: bytes) -> None:
        assert stream_ptr == 123
        order.append("callback")
        queued.append((kind, payload))

    def drain() -> list[tuple[str, bytes]]:
        result = list(queued)
        queued.clear()
        return result

    monkeypatch.setattr(
        native_completion,
        "_device_ops",
        SimpleNamespace(
            record_completion_on_stream=record, drain_recorded_completions=drain
        ),
    )
    # close() performs a synchronous drain through the registered decoder.
    monkeypatch.setattr(
        native_completion.DeviceHostFuncDispatcher, "start", lambda self: None
    )
    monkeypatch.setattr(transfer, "torch_dev", MagicMock())
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda cc, ids: ids)
    layout = MemoryLayoutDesc(shapes=[torch.Size([4096])], dtypes=[torch.uint8])
    monkeypatch.setattr(transfer, "get_layout_desc", lambda *args, **kwargs: layout)
    monkeypatch.setattr(transfer, "get_unfull_chunk_layout_desc", lambda *args: layout)
    monkeypatch.setattr(
        transfer, "get_unfull_chunk_staging_buffer", lambda *args: torch.empty(4096)
    )
    monkeypatch.setattr(
        transfer,
        "trim_unfull_chunk_block_ids",
        lambda cc, ids, tokens: ([0, 0], [0, 0]),
    )
    copied: list[MemoryObj] = []

    def copy(*args: Any, **kwargs: Any) -> None:
        if not args[1]:
            return
        order.append("copy")
        copied.extend(args[1])
        if failure == "copy" and len(copied) == 2:
            raise RuntimeError("device copy failed")

    def copy_unfull(cc, ids, skips, leads, obj, group, buffer, direction) -> int:
        copy(None, [obj])
        return obj.get_size()

    monkeypatch.setattr(transfer, "transfer_unfull_chunk", copy_unfull)
    keys = [ObjectKey(b"chunk", "model", 0, gid) for gid in range(2)]
    full_chunk_keys = [[]] * 2 if unfull else [[key] for key in keys]
    ctx = SimpleNamespace(
        default_chunk_size=2,
        null_block_id=0,
        stores_unfull_chunks=True,
        storage_manager=storage,
        event_bus=MagicMock(),
        resolve_obj_keys=lambda *_args: full_chunk_keys,
        resolve_unfull_chunk_obj_keys=lambda *_args: keys,
    )
    module = transfer.LMCacheDrivenTransferModule(cast(Any, ctx))
    backend = MagicMock()
    backend.record_event.side_effect = lambda *args: order.append("record")
    cache_context = MagicMock()
    cache_context.cupy_stream.ptr = 123
    cache_context.calculate_num_blocks.return_value = 1
    cache_context.hold_imported_event.return_value = 7
    cache_context.transfer_object_group.side_effect = copy
    cache_context.kv_layer_groups_manager = SimpleNamespace(
        num_object_groups=2,
        num_kernel_groups=2,
        object_groups=[ObjectGroupInfo(kernel_group_indices=[i]) for i in range(2)],
    )
    entry = transfer.ContextEntry(
        cache_context=cache_context,
        model_name="model",
        world_size=1,
        token_hasher=TokenHasher(2),
        event_backend=backend,
    )
    monkeypatch.setattr(module, "get_and_touch_context_entry", lambda _: entry)
    trace_path = str(tmp_path / "store.lct")
    bus = EventBus(EventBusConfig(enabled=True))
    if failure == "copy":
        monkeypatch.setattr(event_bus_module, "_global_bus", bus)
        recorder = StorageTraceRecorder(trace_path)
        recorder.attach_storage_config(storage_config)
        bus.register_subscriber(recorder)
        bus.start()
    try:
        _, succeeded = module.store(
            cast(
                Any,
                SimpleNamespace(
                    request_id="req",
                    worker_id=1,
                    has_unfull_chunk=lambda chunk_size: unfull,
                    end=1 if unfull else 2,
                    request_configs=None,
                ),
            ),
            1,
            [[1], [2]],
            b"producer",
        )
        assert succeeded is (failure == "none")
        assert len(copied) == 2
        end_event = ctx.event_bus.publish_on_stream.call_args.args[1]
        assert end_event.event_type == EventType.MP_STORE_END
        assert end_event.metadata["stored_count"] == (2 if succeeded else 0)
        if not succeeded:
            assert end_event.metadata["total_bytes"] == 0
            assert end_event.metadata["num_tokens"] == 0
        for manager in managers:
            assert all(
                err == L1Error.KEY_NOT_EXIST
                for err, _ in manager.reserve_read(keys).values()
            )
        # The imported producer event is released by a callback queued right
        # behind the stream wait, before any copy.
        release_kind, release_encoded = queued[0]
        assert release_kind == "release_imported_event"
        assert msgspec.msgpack.decode(release_encoded, type=tuple[int, int]) == (1, 7)
        # A failed store aborts every reservation once its copies drain,
        # routed by the owner each reservation had before any copy ran.
        assert order == ["callback", "copy", "copy", "record", "callback"]
        kind, encoded = queued[1]
        assert kind == ("finish_write" if succeeded else "abort_write")
        payload = msgspec.msgpack.decode(encoded, type=dict[ObjectKey, int])
        assert payload == {
            k: managers[0 if owner_count == 1 else i].l1_manager_id
            for i, k in enumerate(keys)
        }
        if not succeeded:
            assert all(obj.is_valid() for obj in copied)
        module.close()
        cache_context.release_imported_event.assert_called_once_with(7)
        for index, manager in enumerate(managers):
            # close() drained the queue: an aborted store left no staging behind.
            assert manager.report_status()["staging_object_count"] == 0
            found = manager.reserve_read(keys)
            expected = (
                [] if failure != "none" else keys if owner_count == 1 else [keys[index]]
            )
            assert [
                key for key, (err, _) in found.items() if err == L1Error.SUCCESS
            ] == expected
            if expected:
                manager.finish_read(expected)
        if not succeeded:
            retry, owners = storage.reserve_write(keys, layout)
            assert list(retry) == keys
            storage.finish_write(keys, owners)
    finally:
        module.close()
        bus.stop()
        storage.close()

    if failure == "copy":
        with TraceReader(trace_path) as reader:
            records = list(reader.records())
        prefix = "lmcache.v1.distributed.storage_manager.StorageManager"
        writes = [
            (record.qualname, args)
            for record in records
            if (args := decode_args(record.args))["keys"]
        ]
        assert [qualname for qualname, _ in writes] == [
            f"{prefix}.reserve_write",
            f"{prefix}.reserve_write",
            f"{prefix}.abort_write",
            f"{prefix}.reserve_write",
            f"{prefix}.finish_write",
        ]
        abort_args = writes[2][1]
        assert set(abort_args["keys"]) == set(keys)
        assert "l1_owners" not in abort_args
        with StorageReplayDriver(storage_config, trace_path) as driver:
            result = driver.run()
            assert result.records_failed == result.records_skipped == 0
            assert result.records_replayed == len(records)
            resident_keys: list[ObjectKey] = []
            for manager in driver.storage_manager.l1_managers():
                hits = [
                    key
                    for key, (status, _) in manager.reserve_read(keys).items()
                    if status == L1Error.SUCCESS
                ]
                resident_keys.extend(hits)
                manager.finish_read(hits)
            assert set(resident_keys) == set(keys)


@pytest.mark.parametrize("owner_count", [1, 2])
def test_read_release_callback_round_trip(
    monkeypatch: pytest.MonkeyPatch, owner_count: int
) -> None:
    """A queued ``finish_read`` callback releases every read lock it names.

    Each key's read lock is released in the L1 the prefetch owners name, also
    when the keys of one release are split across two L1s.
    """
    monkeypatch.setattr(
        "lmcache.v1.memory_management._allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(
        "lmcache.v1.memory_management._free_cpu_memory", lambda *args, **kwargs: None
    )
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=8192, use_lazy=False, align_bytes=64, shm_name=""
        )
    )
    configs = [replace(config, tag=f"l1-{index}") for index in range(owner_count)]
    storage = StorageManager(
        StorageManagerConfig(
            l1_manager_config=configs[0],
            eviction_config=EvictionConfig(eviction_policy="noop"),
            l2_adapter_config=L2AdaptersConfig(adapters=[]),
            l1_manager_configs=configs,
            write_policy=ROUND_ROBIN_WRITE_POLICY,
        )
    )
    managers = tuple(cast(BaseL1Manager, m) for m in storage.l1_managers())
    queued: list[tuple[str, bytes]] = []

    def drain() -> list[tuple[str, bytes]]:
        result = list(queued)
        queued.clear()
        return result

    monkeypatch.setattr(
        native_completion,
        "_device_ops",
        SimpleNamespace(
            record_completion_on_stream=lambda _ptr, kind, payload: queued.append(
                (kind, payload)
            ),
            drain_recorded_completions=drain,
        ),
    )
    # close() performs a synchronous drain through the registered decoder.
    monkeypatch.setattr(
        native_completion.DeviceHostFuncDispatcher, "start", lambda self: None
    )
    module = transfer.LMCacheDrivenTransferModule(
        cast(Any, SimpleNamespace(storage_manager=storage, event_bus=MagicMock()))
    )
    layout = MemoryLayoutDesc(shapes=[torch.Size([4096])], dtypes=[torch.uint8])
    keys = [ObjectKey(b"chunk", "model", 0, gid) for gid in range(2)]
    try:
        _, owners = storage.reserve_write(keys, layout)
        # The round-robin policy places the keys on the L1s in turn.
        assert owners == {
            key: managers[index % owner_count].l1_manager_id
            for index, key in enumerate(keys)
        }
        storage.finish_write(keys, l1_owners=owners)
        for manager in managers:
            held = [key for key in keys if owners[key] == manager.l1_manager_id]
            assert all(
                err == L1Error.SUCCESS
                for err, _ in manager.reserve_read(held, read_locks=2).values()
            )
        stream = SimpleNamespace(ptr=123)
        for _ in range(2):
            native_completion.submit_callback_to_stream(stream, "finish_read", owners)
        module.close()
        assert queued == []
        for manager in managers:
            assert manager.report_status()["read_locked_count"] == 0
    finally:
        module.close()
        storage.close()
