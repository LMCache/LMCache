# SPDX-License-Identifier: Apache-2.0
"""Registration generation fences delayed work across same-ID re-registration."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock
from uuid import uuid4
import threading
import time

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import EngineType, IPCCacheServerKey
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.memory_management import MemoryFormat, MemoryObjMetadata
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.memory_management import TensorMemoryObj
from lmcache.v1.multiprocess import native_completion
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescRegistry,
    MPCacheServerContext,
)
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.object_group_transfer import transfer_kv_per_object_group
from lmcache.v1.multiprocess.plugin_modules import qstore as qstore_mod
from lmcache.v1.multiprocess.plugin_modules.qstore import QStoreModule
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.devices.cpu.cache_context import CPUCacheContext
from lmcache.v1.platform.devices.cpu.shm import migrate_to_shm_and_wrap
from lmcache.v1.platform.posix_shm import shm_unlink
from lmcache.v1.transport.tensor_wire import encode_tensors
from tests.v1.multiprocess.test_engine_driven_transfer import (
    _default_key,
    _default_register_payload,
    _make_storage_manager_config,
)


class _StubCacheContext(BaseCacheContext):
    device_type = "cpu"
    stream = SimpleNamespace(ptr=123)
    cupy_stream = SimpleNamespace(ptr=123)
    max_batch_size = 1

    def __init__(self) -> None:
        self.closed = False
        groups = SimpleNamespace(
            num_object_groups=1,
            object_groups=[],
            get_attn_desc=lambda: SimpleNamespace(num_chunks_in_sw=[-1]),
        )
        super().__init__(
            kv_caches=[],
            device=torch.device("cpu"),
            num_layers=1,
            kv_layer_groups_manager=cast(Any, groups),
            block_ids_buffer=torch.empty(0, dtype=torch.int64),
            lmcache_tokens_per_chunk=256,
        )

    def close(self) -> None:
        self.closed = True

    def get_kernel_group_kv_pointers(self, _idx: int) -> torch.Tensor:
        return torch.empty(0)

    def get_temp_kernel_group_buffer(self, _batch: int, _group: int) -> torch.Tensor:
        return torch.empty(0)

    def get_temp_object_group_buffer(self, _batch: int, _group: int) -> torch.Tensor:
        return torch.empty(0)

    def get_temp_staging_buffer(self, _num_bytes: int) -> torch.Tensor:
        return torch.empty(0, dtype=torch.uint8)

    def get_kernel_group_shape_dtype(
        self, num_tokens: int, _group: int
    ) -> tuple[torch.Size, torch.dtype]:
        return torch.Size([num_tokens]), torch.float32

    def cache_size_per_token(self) -> int:
        return 4


def _patch_completion_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> list[tuple[str, bytes]]:
    pending: list[tuple[str, bytes]] = []
    monkeypatch.setattr(
        native_completion.DeviceHostFuncDispatcher, "start", lambda _self: None
    )
    monkeypatch.setattr(
        native_completion._device_ops,
        "record_completion_on_stream",
        lambda _ptr, kind, payload: pending.append((kind, payload)),
    )

    def _drain() -> list[tuple[str, bytes]]:
        items = list(pending)
        pending.clear()
        return items

    monkeypatch.setattr(
        native_completion._device_ops, "drain_recorded_completions", _drain
    )
    return pending


def _make_kv_module(
    monkeypatch: pytest.MonkeyPatch, contexts: list[_StubCacheContext]
) -> transfer.LMCacheDrivenTransferModule:
    server = MagicMock()
    server.default_chunk_size = 256
    server.hash_algorithm_name = "blake3"
    server.validate_chunk_size.side_effect = lambda _size: None
    server.layout_desc_registry.get_token_hasher.return_value = TokenHasher(256)
    module = transfer.LMCacheDrivenTransferModule(server)
    ctx_iter = iter(contexts)
    monkeypatch.setattr(module, "_create_cache_context", lambda *a, **k: next(ctx_iter))
    monkeypatch.setattr(transfer, "build_dma_contexts", lambda *a, **k: None)
    monkeypatch.setattr(transfer, "get_layout_desc", lambda *a, **k: object())
    monkeypatch.setattr(
        transfer, "get_unfull_chunk_layout_desc", lambda *a, **k: object()
    )
    monkeypatch.setattr(transfer, "get_event_ipc_backend", lambda _device: MagicMock())
    monkeypatch.setattr(transfer.torch_dev, "empty_cache", lambda: None)
    monkeypatch.setattr(transfer.torch_dev, "ipc_collect", lambda: None, raising=False)
    return module


def test_stale_imported_event_release_does_not_affect_reregistered_instance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Site 1: a buffered release from generation A must not drop B's token."""
    pending = _patch_completion_queue(monkeypatch)
    ctx_a, ctx_b = _StubCacheContext(), _StubCacheContext()
    module = _make_kv_module(monkeypatch, [ctx_a, ctx_b])

    def _register(instance_id: int = 7) -> None:
        module.register_kv_cache(
            instance_id, [], "model", 1, EngineType.VLLM, {}, [], event_profile=None
        )

    _register()
    entry_a = module.get_and_touch_context_entry(7)
    assert entry_a is not None
    event_a = object()
    token_a = ctx_a.hold_imported_event(event_a)
    native_completion.submit_callback_to_stream(
        ctx_a.stream, "release_imported_event", (7, entry_a.generation, token_a)
    )
    buffered_a = pending.pop()

    module.unregister_kv_cache(7)
    _register()
    entry_b = module.get_and_touch_context_entry(7)
    assert entry_b is not None
    assert entry_b.generation > entry_a.generation

    event_b = object()
    token_b = ctx_b.hold_imported_event(event_b)
    assert token_a == token_b == 0
    entry_b.last_seen = 1.0

    # Control: different instance ID leaves B untouched.
    pending.append(
        (
            "release_imported_event",
            msgspec.msgpack.encode((8, entry_b.generation, token_b)),
        )
    )
    module._device_host_func_dispatcher._drain_once()
    assert ctx_b._held_imports == {0: event_b}

    # Stale callback from generation A must neither release B's token nor touch B.
    pending.append(buffered_a)
    module._device_host_func_dispatcher._drain_once()
    assert ctx_b._held_imports == {0: event_b}
    assert entry_b.last_seen == 1.0

    # Positive control: generation B's own callback releases B's token.
    native_completion.submit_callback_to_stream(
        ctx_b.stream, "release_imported_event", (7, entry_b.generation, token_b)
    )
    module._device_host_func_dispatcher._drain_once()
    assert token_b not in ctx_b._held_imports
    assert entry_b.last_seen > 1.0


def test_qstore_wait_for_sdk_gpu_copy_fences_release_by_kv_generation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Site 1b: QStore's release_imported_event callback carries the KV generation."""
    pending = _patch_completion_queue(monkeypatch)
    ctx_a, ctx_b = _StubCacheContext(), _StubCacheContext()
    kv_module = _make_kv_module(monkeypatch, [ctx_a, ctx_b])
    qstore = QStoreModule(MagicMock(), kv_module)
    ring_backend = MagicMock()
    ring_backend.import_event.side_effect = lambda handle, _device: ("imported", handle)
    ring = transfer.ContextEntry(
        cache_context=cast(Any, _StubCacheContext()),
        model_name="model##query",
        world_size=1,
        token_hasher=TokenHasher(256),
        event_backend=ring_backend,
    )

    kv_module.register_kv_cache(
        7, [], "model", 1, EngineType.VLLM, {}, [], event_profile=None
    )
    qstore._wait_for_sdk_gpu_copy(ring, 7, b"peer-a")
    buffered_a = pending.pop()

    kv_module.unregister_kv_cache(7)
    kv_module.register_kv_cache(
        7, [], "model", 1, EngineType.VLLM, {}, [], event_profile=None
    )
    event_b = object()
    token_b = ctx_b.hold_imported_event(event_b)

    # Draining A's QStore callback must not drop B's held event.
    pending.append(buffered_a)
    kv_module._device_host_func_dispatcher._drain_once()
    assert ctx_b._held_imports.get(token_b) is event_b

    # Positive control: QStore callback queued against B releases B's newly held event.
    qstore._wait_for_sdk_gpu_copy(ring, 7, b"peer-b")
    assert len(ctx_b._held_imports) == 2
    kv_module._device_host_func_dispatcher._drain_once()
    assert ctx_b._held_imports == {token_b: event_b}


@contextmanager
def _real_engine_driven_server(
    label: str,
) -> Iterator[tuple[EngineDrivenTransferModule, LookupModule, MPCacheServerContext]]:
    config = _make_storage_manager_config(
        shm_name=f"test_reg_gen_{label}_{uuid4().hex}",
        pool_size=128 * 1024,
    )
    context = MPCacheServerContext(storage_manager_config=config, chunk_size=8)
    module = EngineDrivenTransferModule(context)
    lookup = LookupModule(context)
    try:
        yield module, lookup, context
    finally:
        for instance_id in list(module._engine_driven_contexts):
            module.unregister_kv_cache(instance_id)
        lookup.close()
        module.close()
        context.close()


def test_late_shm_prepare_store_is_aborted_and_cannot_be_committed_by_replacement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Site 2 (store): a late PREPARE crossing unregister aborts cleanly."""
    entered = threading.Event()
    resume = threading.Event()
    outcome: list[object] = []
    key = _default_key()

    with _real_engine_driven_server("store") as (module, lookup, context):
        storage = context.storage_manager
        manager = storage._l1_managers[0]
        original_reserve = storage.reserve_write
        reserved_objects: dict[Any, Any] = {}

        def _held_reserve(*args: Any, **kwargs: Any) -> Any:
            reserved, owners = original_reserve(*args, **kwargs)
            reserved_objects.update(reserved)
            entered.set()
            assert resume.wait(timeout=10)
            return reserved, owners

        monkeypatch.setattr(storage, "reserve_write", _held_reserve)
        module.register_kv_cache_engine_driven_context(
            _default_register_payload(instance_id=3, chunk_size=8)
        )

        def _prepare() -> None:
            try:
                outcome.append(module.prepare_store(key, 3))
            except BaseException as exc:
                outcome.append(exc)

        worker = threading.Thread(target=_prepare, name="held-prepare-store")
        worker.start()
        assert entered.wait(timeout=10)

        module.unregister_kv_cache(3)
        assert 3 not in module._engine_driven_contexts
        assert len(module._pending_shm_writes) == 0
        assert len(module._pending_transfers) == 0

        resume.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert len(outcome) == 1 and isinstance(outcome[0], ValueError), outcome
        assert len(module._pending_shm_writes) == 0
        assert len(module._pending_transfers) == 0

        # The aborted reservation must not remain staged or become readable.
        object_keys = list(reserved_objects)
        assert len(object_keys) == 1
        assert manager.report_status()["staging_object_count"] == 0
        assert manager.reserve_read(object_keys)[object_keys[0]][0] == (
            L1Error.KEY_NOT_EXIST
        )

        # Same-ID re-registration cannot commit generation A's prepare.
        monkeypatch.setattr(storage, "reserve_write", original_reserve)
        module.register_kv_cache_engine_driven_context(
            _default_register_payload(instance_id=3, chunk_size=8)
        )
        assert module.commit_store(key, 3, b"") is False
        lookup.lookup(key, 1)
        assert lookup.wait_prefetch_status(key.request_id, 5.0) == 0

        # Positive control: generation B's own prepare+commit works normally.
        prepare_b = module.prepare_store(key, 3)
        assert prepare_b.context["slots"]
        assert module.commit_store(key, 3, b"") is True
        key_b = replace(_default_key(), request_id="req-gen-b-lookup")
        lookup.lookup(key_b, 1)
        assert lookup.wait_prefetch_status(key_b.request_id, 5.0) == 8
        assert module.prepare_retrieve(key_b, 3).success is True
        assert module.commit_retrieve(key_b, 3) is True


def test_late_shm_prepare_retrieve_is_rejected_and_releases_read_locks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Site 2 (retrieve): a late PREPARE_RETRIEVE crossing unregister releases locks."""
    entered = threading.Event()
    resume = threading.Event()
    outcome: list[object] = []
    store_key = replace(_default_key(), request_id="req-store")
    retrieve_key = replace(_default_key(), request_id="req-retrieve")

    with _real_engine_driven_server("retrieve") as (module, lookup, context):
        module.register_kv_cache_engine_driven_context(
            _default_register_payload(instance_id=3, chunk_size=8)
        )
        assert module.prepare_store(store_key, 3).context["slots"]
        assert module.commit_store(store_key, 3, b"") is True

        lookup.lookup(retrieve_key, 1)
        assert lookup.wait_prefetch_status(retrieve_key.request_id, 5.0) == 8

        storage = context.storage_manager
        original_unsafe_read = storage.unsafe_read

        def _held_unsafe_read(*args: Any, **kwargs: Any) -> Any:
            result = original_unsafe_read(*args, **kwargs)
            entered.set()
            assert resume.wait(timeout=10)
            return result

        monkeypatch.setattr(storage, "unsafe_read", _held_unsafe_read)

        def _prepare() -> None:
            try:
                outcome.append(module.prepare_retrieve(retrieve_key, 3))
            except BaseException as exc:
                outcome.append(exc)

        worker = threading.Thread(target=_prepare, name="held-prepare-retrieve")
        worker.start()
        assert entered.wait(timeout=10)

        module.unregister_kv_cache(3)
        resume.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert len(outcome) == 1 and isinstance(outcome[0], ValueError), outcome
        assert len(module._pending_shm_reads) == 0
        assert len(module._pending_transfers) == 0


@pytest.mark.parametrize("page1_fails", [False, True])
def test_paged_inline_retrieve_unregister_during_later_page_does_not_double_release(
    monkeypatch: pytest.MonkeyPatch,
    page1_fails: bool,
) -> None:
    """Unregistering during page > 0 must not release trailing chunks a second time."""
    config = _make_storage_manager_config(pool_size=128 * 1024)
    context = MPCacheServerContext(storage_manager_config=config, chunk_size=8)
    module = EngineDrivenTransferModule(context)
    lookup = LookupModule(context)
    try:
        module.register_kv_cache_engine_driven_context(
            _default_register_payload(instance_id=3, chunk_size=8)
        )
        store_key = replace(_default_key(24), request_id="req-store-3p")
        module.prepare_store(store_key, 3)
        chunk_bytes = encode_tensors([torch.ones(2, 2, 8, 16) for _ in range(3)])
        assert module.commit_store(store_key, 3, chunk_bytes) is True

        key_a = replace(store_key, request_id="req-a")
        key_b = replace(store_key, request_id="req-b")
        lookup.lookup(key_a, 1)
        assert lookup.wait_prefetch_status("req-a", 5.0) == 24
        lookup.lookup(key_b, 1)
        assert lookup.wait_prefetch_status("req-b", 5.0) == 24

        entry = module._engine_driven_contexts[3]
        obj_keys = module._resolve_single_group_obj_keys(
            key_a, entry.token_hasher, entry.engine_id
        )
        assert len(obj_keys) == 3
        chunk2 = obj_keys[2]

        storage = context.storage_manager
        release_counts: list[Any] = []
        original_finish = storage.finish_read

        def _track_finish(keys: Any, *args: Any, **kwargs: Any) -> Any:
            release_counts.extend(keys)
            return original_finish(keys, *args, **kwargs)

        monkeypatch.setattr(storage, "finish_read", _track_finish)

        # Page 0 succeeds and records unread pages starting at chunk 1.
        resp0 = module.prepare_retrieve(key_a, 3, chunk_start=0, chunk_count=1)
        assert resp0.success is True and resp0.data

        # During page 1, unregister happens after strategy reads page 1, popping the
        # unread entry (chunks 1 and 2) in _release_entry.
        strategy = module._strategies[3]
        original_strategy_retrieve = strategy.prepare_retrieve

        def _unregister_after_read(*args: Any, **kwargs: Any) -> Any:
            resp = original_strategy_retrieve(*args, **kwargs)
            module.unregister_kv_cache(3)
            if page1_fails:
                return replace(resp, success=False, data=b"")
            return resp

        monkeypatch.setattr(strategy, "prepare_retrieve", _unregister_after_read)

        resp1 = module.prepare_retrieve(key_a, 3, chunk_start=1, chunk_count=1)
        assert resp1.success is (not page1_fails)

        # Chunks 1 and 2 must each have been released only once, never twice.
        assert release_counts.count(obj_keys[1]) == 1
        assert release_counts.count(chunk2) == 1
        assert len(module._unread_retrieve_pages) == 0

        # The second reader's locks on chunks 1 and 2 must still be intact.
        module.register_kv_cache_engine_driven_context(
            _default_register_payload(instance_id=4, chunk_size=8)
        )
        resp_b = module.prepare_retrieve(key_b, 4)
        assert resp_b.success is True and resp_b.data
        assert release_counts.count(chunk2) == 2
    finally:
        for instance_id in list(module._engine_driven_contexts):
            module.unregister_kv_cache(instance_id)
        lookup.close()
        module.close()
        context.close()


def test_paged_inline_retrieve_unregister_during_first_page_releases_unread_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unregistering during page 0 must still release trailing unread chunks once."""
    config = _make_storage_manager_config(pool_size=128 * 1024)
    context = MPCacheServerContext(storage_manager_config=config, chunk_size=8)
    module = EngineDrivenTransferModule(context)
    lookup = LookupModule(context)
    try:
        module.register_kv_cache_engine_driven_context(
            _default_register_payload(instance_id=3, chunk_size=8)
        )
        store_key = replace(_default_key(24), request_id="req-store-p0")
        module.prepare_store(store_key, 3)
        chunk_bytes = encode_tensors([torch.ones(2, 2, 8, 16) for _ in range(3)])
        assert module.commit_store(store_key, 3, chunk_bytes) is True

        key_a = replace(store_key, request_id="req-a0")
        lookup.lookup(key_a, 1)
        assert lookup.wait_prefetch_status("req-a0", 5.0) == 24

        entry = module._engine_driven_contexts[3]
        obj_keys = module._resolve_single_group_obj_keys(
            key_a, entry.token_hasher, entry.engine_id
        )
        assert len(obj_keys) == 3

        storage = context.storage_manager
        release_counts: list[Any] = []
        original_finish = storage.finish_read

        def _track_finish(keys: Any, *args: Any, **kwargs: Any) -> Any:
            release_counts.extend(keys)
            return original_finish(keys, *args, **kwargs)

        monkeypatch.setattr(storage, "finish_read", _track_finish)

        strategy = module._strategies[3]
        original_strategy_retrieve = strategy.prepare_retrieve

        def _unregister_during_page0(*args: Any, **kwargs: Any) -> Any:
            resp = original_strategy_retrieve(*args, **kwargs)
            module.unregister_kv_cache(3)
            return resp

        monkeypatch.setattr(strategy, "prepare_retrieve", _unregister_during_page0)

        resp0 = module.prepare_retrieve(key_a, 3, chunk_start=0, chunk_count=1)
        assert resp0.success is True and resp0.data
        assert release_counts.count(obj_keys[1]) == 1
        assert release_counts.count(obj_keys[2]) == 1
        assert len(module._unread_retrieve_pages) == 0
    finally:
        for instance_id in list(module._engine_driven_contexts):
            module.unregister_kv_cache(instance_id)
        lookup.close()
        module.close()
        context.close()


class _QStoreHarness:
    """Minimal CPU/SHM QStore harness for sites 3 and 4."""

    INSTANCE = 7
    CHUNK = 4
    BLOCKS = 4
    HIDDEN = 4
    MODEL = "m"
    Q_MODEL = "m##query"
    GROUPS = [EngineGroupInfo(0, (0,), CHUNK, -1)]
    HINTS = {"kv_layout": "HND"}

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        @contextmanager
        def _null_ctx(*_args: Any, **_kwargs: Any) -> Iterator[None]:
            yield

        class _CompletedEvent:
            def record(self) -> None:
                pass

            def query(self) -> bool:
                return True

        monkeypatch.setattr(
            qstore_mod,
            "torch_dev",
            SimpleNamespace(
                device=_null_ctx,
                stream=_null_ctx,
                Event=_CompletedEvent,
                empty_cache=lambda: None,
                ipc_collect=lambda: None,
            ),
        )
        monkeypatch.setattr(qstore_mod, "build_dma_contexts", lambda *_a, **_k: None)
        monkeypatch.setattr(
            qstore_mod, "submit_callback_to_stream", lambda *_a, **_k: None
        )
        self.wrappers: list[Any] = []
        self.sdk_objects: list[TensorMemoryObj] = []

        storage = SimpleNamespace(
            describe_l1_memory=lambda: {},
            get_l1_memory_tags=lambda *_a, **_k: None,
            reserve_write=self._reserve_write,
        )
        self.ctx = SimpleNamespace(
            default_chunk_size=self.CHUNK,
            separate_object_groups=False,
            full_sw_kv=False,
            hash_algorithm_name="blake3",
            layout_desc_registry=LayoutDescRegistry(),
            storage_manager=storage,
            event_bus=SimpleNamespace(
                publish=lambda *_a, **_k: None,
                publish_on_stream=lambda *_a, **_k: None,
            ),
            validate_chunk_size=self._validate_chunk_size,
            resolve_obj_keys=self._resolve_obj_keys,
            get_read_owners=lambda _request_id: {},
        )
        _, kv_wrapper = self._make_ring(90)
        self.kv_context = CPUCacheContext(
            [kv_wrapper],
            self.CHUNK,
            layout_hints=self.HINTS,
            engine_group_infos=self.GROUPS,
            engine_type=EngineType.VLLM,
            separate_object_groups=False,
            object_group_transfer=transfer_kv_per_object_group,
        )
        kv_entry = transfer.ContextEntry(
            self.kv_context,
            self.MODEL,
            1,
            TokenHasher(self.CHUNK),
            time.monotonic(),
        )
        kv_module = SimpleNamespace(
            context_entries_snapshot=lambda: {99: kv_entry},
            get_and_touch_context_entry=lambda _instance_id: None,
        )
        self.module = QStoreModule(cast(Any, self.ctx), cast(Any, kv_module))

    def _validate_chunk_size(self, value: int) -> None:
        if value != self.CHUNK:
            raise ValueError(value)

    def _resolve_obj_keys(
        self,
        key: IPCCacheServerKey,
        _groups: list[int],
        _token_hasher: TokenHasher | None = None,
        *_extra: Any,
    ) -> list[list[str]]:
        return [["q-object" if key.model_name == self.Q_MODEL else "kv-object"]]

    def _reserve_write(
        self, keys: list[str], _layout: Any
    ) -> tuple[dict[str, TensorMemoryObj], dict[str, int]]:
        if not keys or keys[0] != "kv-object":
            return {}, {}
        raw = torch.zeros(self.CHUNK * self.HIDDEN, dtype=torch.float32)
        meta = MemoryObjMetadata(
            shape=torch.Size([self.CHUNK * self.HIDDEN]),
            dtype=torch.float32,
            address=0,
            phy_size=raw.numel() * raw.element_size(),
            ref_count=1,
            fmt=MemoryFormat.KV_2LTD,
        )
        obj = TensorMemoryObj(raw, meta, parent_allocator=None)
        self.sdk_objects.append(obj)
        return {k: obj for k in keys}, {k: 0 for k in keys}

    def _make_ring(self, marker: int) -> tuple[torch.Tensor, Any]:
        tensor = torch.full(
            (self.BLOCKS, self.CHUNK, self.HIDDEN), marker, dtype=torch.float32
        )
        wrapper = migrate_to_shm_and_wrap(tensor)
        self.wrappers.append(wrapper)
        return tensor, wrapper

    def request_key(self, model: str, request_id: str) -> IPCCacheServerKey:
        return IPCCacheServerKey(
            model_name=model,
            world_size=1,
            worker_id=0,
            token_bytes=pack_token_ids([1, 2, 3, 4]),
            start=0,
            end=self.CHUNK,
            request_id=request_id,
        )

    def register(self, marker: int) -> tuple[torch.Tensor, transfer.ContextEntry]:
        tensor, wrapper = self._make_ring(marker)
        self.module.register_q_cache(
            self.INSTANCE,
            [wrapper],
            self.Q_MODEL,
            1,
            EngineType.VLLM,
            self.HINTS,
            self.GROUPS,
            self.CHUNK,
        )
        entry = self.module.get_and_touch_context_entry(self.INSTANCE)
        assert entry is not None
        return tensor, entry

    def close(self) -> None:
        self.module.close()
        self.kv_context.close()
        for wrapper in self.wrappers:
            try:
                shm_unlink(wrapper.shm_name)
            except OSError:
                pass


def test_qstore_stale_store_completion_does_not_mutate_replacement_ring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Site 3: generation A's STORE_Q completion must not touch generation B's ring."""
    harness = _QStoreHarness(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    outcome: list[object] = []
    try:
        _, entry_a = harness.register(11)

        def _blocked_transfer(*_args: Any, **_kwargs: Any) -> None:
            entered.set()
            assert release.wait(timeout=10)

        entry_a.cache_context.transfer_object_group = _blocked_transfer  # type: ignore[method-assign]
        harness.module.report_q_ring_state(harness.INSTANCE, 0, [1], 1)

        def _run_store() -> None:
            try:
                outcome.append(
                    harness.module.store_q(
                        harness.request_key(harness.Q_MODEL, "store-a"),
                        harness.INSTANCE,
                        [[1]],
                        b"stub_ipc_handle",
                    )
                )
            except BaseException as exc:
                outcome.append(exc)

        worker = threading.Thread(target=_run_store, name="held-store-q")
        worker.start()
        assert entered.wait(timeout=10)

        harness.module.unregister_q_cache(harness.INSTANCE)
        _, entry_b = harness.register(77)
        assert entry_b.generation > entry_a.generation
        harness.module.report_q_ring_state(harness.INSTANCE, 0, [1], 2)

        release.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert len(outcome) == 1 and not isinstance(outcome[0], BaseException), outcome

        state_b = harness.module._q_rings[harness.INSTANCE]
        assert state_b.pending_stores == []
        assert state_b.used_blocks == {1}
        ring_info = harness.module.get_q_ring(harness.Q_MODEL, 1)[0]
        assert ring_info.used_blocks == [1]

        # Positive control: generation B's own store tracks completion and reconciles.
        entry_b.cache_context.transfer_object_group = lambda *_a, **_k: None  # type: ignore[method-assign]
        _, ok_b = harness.module.store_q(
            harness.request_key(harness.Q_MODEL, "store-b"),
            harness.INSTANCE,
            [[1]],
            b"stub_ipc_handle",
        )
        assert ok_b is True
        ring_info_after = harness.module.get_q_ring(harness.Q_MODEL, 1)[0]
        assert ring_info_after.used_blocks == []
    finally:
        release.set()
        harness.close()


@pytest.mark.parametrize("a_used_blocks", [[1], []], ids=["a-used", "a-free"])
def test_qstore_sdk_transfer_rejects_ring_replaced_mid_resolution(
    monkeypatch: pytest.MonkeyPatch, a_used_blocks: list[int]
) -> None:
    """Site 4: SDK resolution must not mix A's ring with B's state or use closed A."""
    harness = _QStoreHarness(monkeypatch)
    entered = threading.Event()
    release = threading.Event()
    outcome: list[object] = []
    try:
        tensor_a, _ = harness.register(23)
        tensor_a[1].fill_(23)
        harness.module.report_q_ring_state(harness.INSTANCE, 0, a_used_blocks, 1)

        original_layout = harness.module._layout_entry

        def _blocked_layout(
            model_name: str, world_size: int
        ) -> transfer.ContextEntry | None:
            entered.set()
            assert release.wait(timeout=10)
            return original_layout(model_name, world_size)

        monkeypatch.setattr(harness.module, "_layout_entry", _blocked_layout)

        def _run_sdk_store() -> None:
            try:
                outcome.append(
                    harness.module.sdk_store(
                        harness.request_key(harness.MODEL, "sdk-mix"),
                        harness.INSTANCE,
                        [0],
                        [1],
                        b"stub_ipc_handle",
                    )
                )
            except BaseException as exc:
                outcome.append(exc)

        worker = threading.Thread(target=_run_sdk_store, name="held-sdk-store")
        worker.start()
        assert entered.wait(timeout=10)

        harness.module.unregister_q_cache(harness.INSTANCE)
        tensor_b, _ = harness.register(88)
        tensor_b[1].fill_(88)
        harness.module.report_q_ring_state(harness.INSTANCE, 0, [], 2)

        release.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert outcome == [(b"", False)]
        assert harness.sdk_objects == []

        # Positive control: SDK store against live generation B copies B's bytes.
        monkeypatch.setattr(harness.module, "_layout_entry", original_layout)
        _, ok_b = harness.module.sdk_store(
            harness.request_key(harness.MODEL, "sdk-live-b"),
            harness.INSTANCE,
            [0],
            [1],
            b"stub_ipc_handle",
        )
        assert ok_b is True
        assert len(harness.sdk_objects) == 1
        assert sorted(set(harness.sdk_objects[0].raw_tensor.tolist())) == [88.0]
    finally:
        release.set()
        harness.close()
