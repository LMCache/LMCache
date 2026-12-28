# SPDX-License-Identifier: Apache-2.0
"""Prefill write pins across the MP store paths and transfer strategies."""

# Standard
from types import SimpleNamespace
from typing import Any, Literal, cast
from unittest.mock import MagicMock
import threading

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.common.transfer_context import EngineDrivenContextMetadata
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
from lmcache.integration.vllm.utils import (
    PIN_PREFILL_WRITES_CONFIG_KEY,
    apply_pin_prefill_writes_config,
    parse_pin_prefill_writes_extra_config,
)
from lmcache.v1.multiprocess import native_completion
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.modules import server_transfer
from lmcache.v1.multiprocess.modules.server_transfer import (
    InlineTransferStrategy,
    ShmTransferStrategy,
)
from tests.v1.distributed.utils import l1_managers_of, record_l1_managers
import lmcache.v1.memory_management as memory_management

LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([4])], dtypes=[torch.float32])
_PIN_CONFIG_KEY = PIN_PREFILL_WRITES_CONFIG_KEY


@pytest.fixture(autouse=True)
def _record_l1_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    record_l1_managers(monkeypatch)


def _obj_key(index: int) -> ObjectKey:
    return ObjectKey(ObjectKey.IntHash2Bytes(index), "sync-model", 0, 0)


def _server_key(
    request_id: str = "req-pin",
    request_configs: dict[str, Any] | None = None,
) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        "m",
        1,
        0,
        [1, 2, 3, 4],
        start=0,
        end=4,
        request_id=request_id,
        request_configs=request_configs,
    )


def _pin_configs(marker: bool | None) -> dict[str, Any] | None:
    """Build store request configs for missing, false or true pin markers."""
    if marker is None:
        return None
    return {_PIN_CONFIG_KEY: marker}


def _cpu_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    monkeypatch.setattr(
        "lmcache.v1.server_common.memory.allocators.mixed_memory_allocator.torch_dev",
        SimpleNamespace(is_available=lambda: False),
    )


# ---------------------------------------------------------------------------
# lmcache_driven store path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "marker", [None, False, True], ids=["missing", "false", "true"]
)
@pytest.mark.parametrize("unfull", [False, True], ids=["full", "with-unfull"])
@pytest.mark.parametrize("failure", ["none", "copy"])
def test_lmcache_driven_store_pin_callback(
    monkeypatch: pytest.MonkeyPatch,
    marker: bool | None,
    unfull: bool,
    failure: Literal["none", "copy"],
) -> None:
    """A finished lmcache-driven store pins its keys only when the request
    carries the pin marker and the store succeeded; a copy failure still
    aborts the whole store."""
    _cpu_map(monkeypatch)
    config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=8192, use_lazy=False, align_bytes=64, shm_name=""
        )
    )
    storage = StorageManager(
        StorageManagerConfig(
            l1_manager_config=config,
            eviction_config=EvictionConfig(eviction_policy="noop"),
            l2_adapter_config=L2AdaptersConfig(adapters=[]),
        )
    )
    (manager,) = (cast(BaseL1Manager, m) for m in l1_managers_of(storage))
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
    monkeypatch.setattr(
        native_completion.DeviceHostFuncDispatcher, "start", lambda self: None
    )
    monkeypatch.setattr(transfer, "torch_dev", MagicMock())
    monkeypatch.setattr(transfer, "downsample_and_stage_block_ids", lambda cc, ids: ids)
    monkeypatch.setattr(transfer, "get_layout_desc", lambda *a, **k: LAYOUT)
    monkeypatch.setattr(transfer, "get_unfull_chunk_layout_desc", lambda *args: LAYOUT)
    monkeypatch.setattr(
        transfer, "get_unfull_chunk_staging_buffer", lambda *args: torch.empty(4)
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
        copied.extend(args[1])
        if failure == "copy" and len(copied) == 2:
            raise RuntimeError("device copy failed")

    monkeypatch.setattr(
        transfer,
        "transfer_unfull_chunk",
        lambda cc, ids, skips, leads, obj, group, buffer, direction: (
            copy(None, [obj]) or obj.get_size()
        ),
    )
    keys = [ObjectKey(b"chunk", "model", 0, gid) for gid in range(2)]
    unfull_keys = [ObjectKey(b"unfull", "model", 0, gid) for gid in range(2)]
    stored_keys = keys + (unfull_keys if unfull else [])
    ctx = SimpleNamespace(
        default_chunk_size=2,
        null_block_id=0,
        stores_unfull_chunks=unfull,
        storage_manager=storage,
        event_bus=MagicMock(),
        resolve_obj_keys=lambda *_args: [[k] for k in keys],
        resolve_unfull_chunk_obj_keys=lambda *_args: list(unfull_keys),
    )
    request_configs = _pin_configs(marker)
    expected_pin = marker is True
    module = transfer.LMCacheDrivenTransferModule(cast(Any, ctx))
    backend = MagicMock()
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

    try:
        _, succeeded = module.store(
            cast(
                Any,
                SimpleNamespace(
                    request_id="req-pin",
                    worker_id=1,
                    has_unfull_chunk=lambda chunk_size: unfull,
                    end=2,
                    request_configs=request_configs,
                ),
            ),
            1,
            [[1, 3], [2, 4]] if unfull else [[1], [2]],
            b"producer",
        )
        assert succeeded is (failure == "none")
        assert len(copied) == (2 if failure == "copy" or not unfull else 4)
        malformed = [
            kind
            for kind, _ in queued
            if kind
            not in (
                "release_imported_event",
                "finish_write",
                "finish_write_and_reserve_read",
                "abort_write",
            )
        ]
        assert malformed == []
        last_kind, last_payload = queued[-1]
        module.close()
        if succeeded:
            if expected_pin:
                assert last_kind == "finish_write_and_reserve_read"
                decoded = msgspec.msgpack.decode(
                    last_payload, type=transfer._FinishWriteAndReserveReadPayload
                )
                owners = {k: manager.l1_manager_id for k in stored_keys}
                assert decoded.l1_owners == owners
                assert decoded.request_id == "req-pin"
                assert decoded.read_locks == 1
                assert decoded.writer_tag is None
                # Each admitted key is pinned, and not as prefetch locked bytes.
                assert manager.report_status()["read_locked_count"] == len(stored_keys)
                assert manager.get_prefetch_locked_bytes() == 0
                storage._handover_prefill_pins(manager.l1_manager_id, stored_keys)
                assert manager.report_status()["read_locked_count"] == 0
            else:
                assert last_kind == "finish_write"
                assert isinstance(last_payload, bytes)
                decoded_owners = msgspec.msgpack.decode(
                    last_payload, type=dict[ObjectKey, int]
                )
                assert decoded_owners == {k: manager.l1_manager_id for k in stored_keys}
                assert manager.report_status()["read_locked_count"] == 0
                assert all(
                    err == L1Error.SUCCESS
                    for err, _ in manager.reserve_read(stored_keys).values()
                )
                manager.finish_read(stored_keys)
        else:
            assert last_kind == "abort_write"
            assert manager.report_status()["staging_object_count"] == 0
            assert manager.report_status()["read_locked_count"] == 0
            assert all(
                err == L1Error.KEY_NOT_EXIST
                for err, _ in manager.reserve_read(stored_keys).values()
            )
    finally:
        module.close()
        storage.close()


# ---------------------------------------------------------------------------
# server_transfer inline / SHM strategies
# ---------------------------------------------------------------------------


class _FakeObj:
    def __init__(self, tensor: torch.Tensor | None) -> None:
        self.tensor = tensor
        self.shm_offset = 0
        self.shm_byte_length = 16


class _FakeStorage:
    """Records which completion API a strategy uses for each write."""

    def __init__(
        self,
        reserved: dict[ObjectKey, _FakeObj],
        owner: int = 9,
    ) -> None:
        self._reserved = reserved
        self._owner = owner
        self.reserve_calls: list[list[ObjectKey]] = []
        self.finish_calls: list[tuple[list[ObjectKey], dict[ObjectKey, int]]] = []
        self.pin_calls: list[
            tuple[list[ObjectKey], dict[ObjectKey, int], Any, int, str]
        ] = []
        self.abort_calls: list[tuple[list[ObjectKey], dict[ObjectKey, int]]] = []

    def reserve_write(
        self, keys: list[ObjectKey], layout: MemoryLayoutDesc
    ) -> tuple[dict[ObjectKey, _FakeObj], dict[ObjectKey, int]]:
        self.reserve_calls.append(list(keys))
        kept = {k: self._reserved[k] for k in keys if k in self._reserved}
        return kept, {k: self._owner for k in kept}

    def finish_write(
        self,
        keys: list[ObjectKey],
        l1_owners: dict[ObjectKey, int] | None = None,
        **kwargs: Any,
    ) -> None:
        self.finish_calls.append((list(keys), dict(l1_owners or {})))

    def finish_write_and_reserve_read(
        self,
        keys: list[ObjectKey],
        l1_owners: dict[ObjectKey, int],
        *,
        writer_tag: str = "storage_manager",
        read_locks: int = 1,
        request_id: str | None = None,
    ) -> None:
        self.pin_calls.append(
            (list(keys), dict(l1_owners), request_id, read_locks, writer_tag)
        )

    def abort_write(
        self, keys: list[ObjectKey], l1_owners: dict[ObjectKey, int]
    ) -> None:
        self.abort_calls.append((list(keys), dict(l1_owners)))


def _encoded_chunks(count: int) -> bytes:
    return server_transfer.encode_tensors(
        [torch.zeros(4, dtype=torch.float32) for _ in range(count)]
    )


def _context() -> EngineDrivenContextMetadata:
    return EngineDrivenContextMetadata(layout_desc=LAYOUT, block_size=4, use_mla=False)


@pytest.mark.parametrize(
    "marker", [None, False, True], ids=["missing", "false", "true"]
)
@pytest.mark.parametrize("partial", [False, True])
def test_inline_commit_pins_only_fully_written_store(
    marker: bool | None, partial: bool
) -> None:
    """Inline commit pins every key only when the request carries the marker
    and all reserved keys were written."""
    k0, k1 = _obj_key(1), _obj_key(2)
    objs = {
        k0: _FakeObj(torch.empty(4, dtype=torch.float32)),
        k1: _FakeObj(None if partial else torch.empty(4, dtype=torch.float32)),
    }
    storage = _FakeStorage(objs)
    strategy = InlineTransferStrategy(storage)
    key = _server_key("req-inline", _pin_configs(marker))
    pin = marker is True
    ok = strategy.commit_store(
        key=key,
        instance_id=1,
        cpu_data=_encoded_chunks(2),
        context=_context(),
        resolve_obj_keys=lambda _key, _hasher: [k0, k1],
        token_hasher=MagicMock(),
    )
    owners = {k0: 9, k1: 9}
    if partial:
        assert ok is False
        assert storage.pin_calls == []
        assert storage.finish_calls == [([k0], {k0: 9})]
        assert storage.abort_calls == [([k1], {k1: 9})]
    elif pin:
        assert ok is True
        assert storage.pin_calls == [
            ([k0, k1], owners, "req-inline", 1, "storage_manager")
        ]
        assert storage.finish_calls == []
        assert storage.abort_calls == []
    else:
        assert ok is True
        assert storage.pin_calls == []
        assert storage.finish_calls == [([k0, k1], owners)]
        assert storage.abort_calls == []


def _shm_strategy(
    storage: _FakeStorage,
) -> tuple[ShmTransferStrategy, dict[Any, dict[ObjectKey, int]]]:
    pending_writes: dict[Any, dict[ObjectKey, int]] = {}
    strategy = ShmTransferStrategy(
        storage_manager=storage,  # type: ignore[arg-type]
        pending_writes=pending_writes,
        pending_reads={},
        pending_lock=threading.Lock(),
        transfer_key_factory=lambda key, iid: (iid, key.request_id),
        fallback_strategy=InlineTransferStrategy(storage),  # type: ignore[arg-type]
    )
    return strategy, pending_writes


def test_shm_commit_pins_pending_store_and_ignores_unused_slots() -> None:
    """The SHM commit pins the pending keys; slots the worker did not get
    finished with ordinary finish_write during prepare."""
    k0, k1 = _obj_key(1), _obj_key(2)
    objs = {
        k0: _FakeObj(torch.empty(4, dtype=torch.float32)),
        k1: _FakeObj(None),
    }
    storage = _FakeStorage(objs)
    strategy, pending_writes = _shm_strategy(storage)
    key = _server_key("req-shm", _pin_configs(True))
    strategy.prepare_store(
        key=key,
        instance_id=1,
        context=_context(),
        resolve_obj_keys=lambda _key, _hasher: [k0, k1],
        token_hasher=MagicMock(),
    )
    assert storage.finish_calls == [([k1], {k1: 9})]
    assert pending_writes[(1, "req-shm")] == {k0: 9}

    assert (
        strategy.commit_store(
            key=key,
            instance_id=1,
            cpu_data=b"",
            context=_context(),
            resolve_obj_keys=lambda _key, _hasher: [k0, k1],
            token_hasher=MagicMock(),
        )
        is True
    )
    assert storage.pin_calls == [([k0], {k0: 9}, "req-shm", 1, "storage_manager")]
    assert pending_writes == {}


def test_shm_prepare_skips_chunks_never_reserved_or_pinned() -> None:
    """A skipped chunk gets no reservation and is never pinned at commit."""
    k0, k1 = _obj_key(1), _obj_key(2)
    storage = _FakeStorage({k0: _FakeObj(torch.empty(4, dtype=torch.float32))})
    strategy, pending_writes = _shm_strategy(storage)
    key = _server_key("req-skip", _pin_configs(True))
    strategy.prepare_store(
        key=key,
        instance_id=1,
        context=_context(),
        resolve_obj_keys=lambda _key, _hasher: [k0, k1],
        token_hasher=MagicMock(),
        skipped_chunks=[[1]],
    )
    assert storage.reserve_calls == [[k0]]
    assert pending_writes[(1, "req-skip")] == {k0: 9}
    strategy.commit_store(
        key=key,
        instance_id=1,
        cpu_data=b"",
        context=_context(),
        resolve_obj_keys=lambda _key, _hasher: [k0, k1],
        token_hasher=MagicMock(),
    )
    assert storage.pin_calls == [([k0], {k0: 9}, "req-skip", 1, "storage_manager")]
    assert storage.finish_calls == []


@pytest.mark.parametrize("marker", [None, True], ids=["missing", "true"])
def test_shm_commit_delegates_inline_payload_to_fallback(
    marker: bool | None,
) -> None:
    """A non-empty inline payload keeps using the fallback strategy's rules,
    including the request marker that the inline commit reads."""
    k0 = _obj_key(1)
    storage = _FakeStorage({k0: _FakeObj(torch.empty(4, dtype=torch.float32))})
    strategy, pending_writes = _shm_strategy(storage)
    key = _server_key("req-fallback", _pin_configs(marker))
    assert (
        strategy.commit_store(
            key=key,
            instance_id=1,
            cpu_data=_encoded_chunks(1),
            context=_context(),
            resolve_obj_keys=lambda _key, _hasher: [k0],
            token_hasher=MagicMock(),
        )
        is True
    )
    if marker is True:
        assert storage.pin_calls == [
            ([k0], {k0: 9}, "req-fallback", 1, "storage_manager")
        ]
        assert storage.finish_calls == []
    else:
        assert storage.pin_calls == []
        assert storage.finish_calls == [([k0], {k0: 9})]
    assert pending_writes == {}


def test_shm_commit_without_pending_store_is_false_and_no_finish() -> None:
    storage = _FakeStorage({})
    strategy, _ = _shm_strategy(storage)
    key = _server_key("req-none", _pin_configs(True))
    assert (
        strategy.commit_store(
            key=key,
            instance_id=1,
            cpu_data=b"",
            context=_context(),
            resolve_obj_keys=lambda _key, _hasher: [],
            token_hasher=MagicMock(),
        )
        is False
    )
    assert storage.pin_calls == []
    assert storage.finish_calls == []


def test_connector_pin_marker_injection_preserves_existing_configs() -> None:
    """The helper copies request configs, adds the marker, and overrides a
    conflicting caller value for the same key."""
    existing = {"lmcache.skip_load": True, _PIN_CONFIG_KEY: False}
    configs = apply_pin_prefill_writes_config(existing, request_id="req-1")

    assert configs == {"lmcache.skip_load": True, _PIN_CONFIG_KEY: True}
    assert configs is not existing
    assert existing[_PIN_CONFIG_KEY] is False
    assert apply_pin_prefill_writes_config(None) == {_PIN_CONFIG_KEY: True}
    assert apply_pin_prefill_writes_config({_PIN_CONFIG_KEY: True}) == {
        _PIN_CONFIG_KEY: True
    }


def test_connector_pin_extra_config_requires_bool() -> None:
    """The extra configuration value is a strict boolean like the other MP flags."""
    assert parse_pin_prefill_writes_extra_config(True) is True
    assert parse_pin_prefill_writes_extra_config(False) is False
    with pytest.raises(ValueError, match="must be a boolean"):
        parse_pin_prefill_writes_extra_config(1)
    with pytest.raises(ValueError, match="must be a boolean"):
        parse_pin_prefill_writes_extra_config("true")
