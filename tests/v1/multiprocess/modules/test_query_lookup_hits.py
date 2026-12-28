# SPDX-License-Identifier: Apache-2.0
"""Tests for LookupModule inline PrefetchStatus replies and lock ownership."""

# Standard
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock
import importlib.util
import subprocess
import sys
import tempfile
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.mp_lookup_state import LookupState
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import (
    IPCCacheServerKey,
    PrefetchStatus,
    RegisterEngineDrivenContextPayload,
)
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    GroupedObjectKeys,
    L1ManagerId,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchHandle,
    PrefetchResult,
    PrefetchTaskSpec,
    ipc_key_to_object_keys,
)
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.kv_load_policy import KVLoadContext, KVLoadPolicy
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.request_handler import iter_request_handlers
from lmcache.v1.multiprocess.session import SessionManager
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.request_client import RequestClient
from lmcache.v1.transport.rpc import get_rpc_spec
import lmcache.v1.multiprocess.modules.server_transfer as server_transfer_mod

# ============================================================================
# Grouped key layout
# ============================================================================


def _lookup_key(world_size: int) -> IPCCacheServerKey:
    """A lookup-side IPC key (worker_id None -> expand over all workers)."""
    return IPCCacheServerKey(
        model_name="m",
        world_size=world_size,
        worker_id=None,
        token_bytes=pack_token_ids((0,)),
        start=0,
        end=0,
        request_id="r",
    )


def _captured_lookup_key_groups(
    world_size: int, num_groups: int, chunk_hashes: list[bytes]
) -> list[GroupedObjectKeys]:
    """Drive the public ``lookup()`` and return the key rows it submits.

    The engine context is mocked so ``lookup()`` runs end-to-end; the rows
    are recovered from the ``submit_prefetch_task`` call rather than by
    reaching into a private helper.
    """
    ctx = MagicMock()
    # No previous lookup to settle: ``lookup`` claims any unreleased
    # result before ``begin_lookup`` resets it.
    _sess = ctx.session_manager.get_or_create.return_value
    _sess.take_prefetch_release.return_value = None
    ctx.default_chunk_size = 16
    ctx.event_bus.has_subscribers.return_value = False
    registration = ctx.layout_desc_registry.get_registration.return_value
    # lookup() requires a registered per-group layout map (it error-returns
    # without one); one entry per object group, keyed by object_group_id.
    registration.shard_replication_desc = DEFAULT_SHARD_REPLICATION_DESC
    registration.group_layout_descs = {gid: MagicMock() for gid in range(num_groups)}
    registration.attn_desc = AttnWindowDesc(num_chunks_in_sw=[-1] * num_groups)
    token_hasher = MagicMock(chunk_size=16)
    token_hasher.compute_packed_chunk_hashes.return_value = chunk_hashes
    registration.token_hasher = token_hasher

    module = LookupModule(ctx)
    module.lookup(_lookup_key(world_size=world_size), tp_size=1)

    ctx.storage_manager.submit_prefetch_task.assert_called_once()
    spec = ctx.storage_manager.submit_prefetch_task.call_args.args[0]
    assert spec.fetching_policy == "prefix"
    return spec.key_groups


def test_lookup_submits_one_row_per_group_and_rank_group_major():
    """lookup() submits one chunk-ordered key row per (object group, kv_rank),
    group-major / rank-minor, each row carrying its own group id."""
    rows = _captured_lookup_key_groups(
        world_size=2, num_groups=2, chunk_hashes=[b"c0", b"c1"]
    )

    # 2 groups * 2 ranks rows, each of 2 chunks.
    assert len(rows) == 4
    assert [row.object_group_id for row in rows] == [0, 0, 1, 1]
    for row in rows:
        assert [k.chunk_hash for k in row.keys] == [b"c0", b"c1"]
        assert {k.object_group_id for k in row.keys} == {row.object_group_id}
        assert len({k.kv_rank for k in row.keys}) == 1
    # The two rank rows of one group address distinct kv_ranks.
    assert rows[0].keys[0].kv_rank != rows[1].keys[0].kv_rank
    # Every group's rows use the same rank order.
    assert [r.keys[0].kv_rank for r in rows[:2]] == [
        r.keys[0].kv_rank for r in rows[2:]
    ]


def test_lookup_single_group_matches_single_group_expansion():
    """With one object group the submitted keys are exactly the single-group
    expansion, one row per kv_rank (the object-group-separation-disabled /
    non-hybrid case)."""
    chunk_hashes = [b"c0", b"c1"]
    rows = _captured_lookup_key_groups(
        world_size=2, num_groups=1, chunk_hashes=chunk_hashes
    )

    expected = ipc_key_to_object_keys(
        _lookup_key(world_size=2), chunk_hashes, [0], DEFAULT_SHARD_REPLICATION_DESC
    )[0]
    assert len(rows) == 2
    submitted = [k for row in rows for k in row.keys]
    assert sorted(submitted, key=repr) == sorted(expected, key=repr)


def test_lookup_hashing_stops_at_key_end() -> None:
    """LOOKUP must not hash chunks beyond the IPC key's requested range."""
    ctx = MagicMock()
    # No previous lookup to settle: ``lookup`` claims any unreleased
    # result before ``begin_lookup`` resets it.
    _sess = ctx.session_manager.get_or_create.return_value
    _sess.take_prefetch_release.return_value = None
    ctx.default_chunk_size = 16
    ctx.event_bus.has_subscribers.return_value = False
    registration = ctx.layout_desc_registry.get_registration.return_value
    token_hasher = MagicMock(chunk_size=16)
    token_hasher.compute_packed_chunk_hashes.return_value = []
    registration.token_hasher = token_hasher
    key = IPCCacheServerKey(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(range(32)),
        start=0,
        end=16,
        request_id="r",
    )

    LookupModule(ctx).lookup(key, tp_size=1)

    token_hasher.compute_packed_chunk_hashes.assert_called_once_with(
        pack_token_ids(range(32)), start=0, end=16
    )


# ============================================================================
# Inline PrefetchStatus return (opt-in return_status) & strict lock accounting
# ============================================================================


_DEFAULT_FULL_OWNER = L1ManagerId(7)
_DEFAULT_UNFULL_OWNER = L1ManagerId(13)


class _RejectAllPolicy(KVLoadPolicy):
    def __init__(self) -> None:
        super().__init__({})

    def should_load(self, context: KVLoadContext) -> bool:
        return False


class _StrictLockStorageManager:
    """In-memory storage fake enforcing strictly non-negative read-lock refcounts."""

    def __init__(
        self,
        *,
        full_hit_chunks: int,
        l1_ready: bool = True,
        full_owner: L1ManagerId = _DEFAULT_FULL_OWNER,
        resident_unfull_keys: set[ObjectKey] | None = None,
        unfull_owner: L1ManagerId = _DEFAULT_UNFULL_OWNER,
        require_explicit_owner: bool = True,
        memory_obj_factory: Callable[[ObjectKey], Any] | None = None,
    ) -> None:
        self.full_hit_chunks = full_hit_chunks
        self.l1_ready = l1_ready
        self.full_owner = full_owner
        self.resident_unfull_keys = set(resident_unfull_keys or ())
        self.unfull_owner = unfull_owner
        self.require_explicit_owner = require_explicit_owner
        self.memory_obj_factory = memory_obj_factory
        self._lock = threading.Lock()
        self._next_id = 1
        self._completed: dict[int, PrefetchResult] = {}
        self._pending: dict[
            int,
            tuple[
                PrefetchResult,
                dict[ObjectKey, int],
                Callable[..., None] | None,
            ],
        ] = {}
        self.locked_keys: dict[ObjectKey, int] = {}
        self.key_owners: dict[ObjectKey, L1ManagerId] = {}
        self.finish_read_calls: list[
            tuple[list[ObjectKey], dict[ObjectKey, L1ManagerId] | None]
        ] = []
        self.query_hook: Callable[[PrefetchHandle], None] | None = None
        self.unfull_submit_hook: Callable[[], None] | None = None

    def l2_adapters(self) -> list[Any]:
        return []

    def touch_cached_keys(self, _keys: list[ObjectKey]) -> None:
        pass

    def _default_memory_obj(self) -> Any:
        zeros_fn = getattr(torch, "zeros", None)
        tensor = (
            zeros_fn((1, 4, 8), dtype=torch.float16)
            if callable(zeros_fn)
            else SimpleNamespace(cpu=lambda: b"kv")
        )
        return SimpleNamespace(tensor=tensor, shm_offset=0, shm_byte_length=64)

    def unsafe_read(
        self,
        keys: list[ObjectKey],
        l1_owners: dict[ObjectKey, L1ManagerId] | None = None,
    ) -> tuple[list[ObjectKey], list[Any]]:
        with self._lock:
            found: list[ObjectKey] = []
            objs: list[Any] = []
            for key in keys:
                if key not in self.locked_keys:
                    continue
                expected = self.key_owners[key]
                if l1_owners is not None and key in l1_owners:
                    actual = l1_owners[key]
                    if actual != expected:
                        raise AssertionError(
                            f"Owner mismatch for {key!r}: {actual} != {expected}"
                        )
                found.append(key)
                obj = (
                    self.memory_obj_factory(key)
                    if self.memory_obj_factory is not None
                    else self._default_memory_obj()
                )
                objs.append(obj)
            return found, objs

    def _decrement(
        self,
        key: ObjectKey,
        l1_owners: dict[ObjectKey, L1ManagerId] | None,
        require_explicit_owner: bool | None = None,
        count: int = 1,
    ) -> None:
        if key not in self.locked_keys:
            raise AssertionError(f"Double-free or unlocked key release: {key!r}")
        expected_owner = self.key_owners[key]
        must_have_owner = (
            self.require_explicit_owner
            if require_explicit_owner is None
            else require_explicit_owner
        )
        if must_have_owner and (not l1_owners or key not in l1_owners):
            raise AssertionError(f"Missing explicit L1 owner for {key!r}")
        if l1_owners and key in l1_owners and l1_owners[key] != expected_owner:
            raise AssertionError(
                f"Owner mismatch for {key!r}: {l1_owners[key]} != {expected_owner}"
            )
        cnt = self.locked_keys[key] - count
        if cnt < 0:
            raise AssertionError(f"Negative refcount for {key!r}: {cnt}")
        if cnt == 0:
            del self.locked_keys[key]
            del self.key_owners[key]
        else:
            self.locked_keys[key] = cnt

    def finish_read(
        self,
        keys: list[ObjectKey],
        read_locks: int = 1,
        l1_owners: dict[ObjectKey, L1ManagerId] | None = None,
    ) -> None:
        with self._lock:
            self.finish_read_calls.append(
                (list(keys), None if l1_owners is None else dict(l1_owners))
            )
            for key in keys:
                self._decrement(key, l1_owners, count=read_locks)

    def abandon_prefetch_task(self, handle: PrefetchHandle) -> None:
        with self._lock:
            self._pending.pop(handle.prefetch_request_id, None)
            res = self._completed.pop(handle.prefetch_request_id, None)
            if res is not None:
                for key in res.l1_owners:
                    self._decrement(key, res.l1_owners, require_explicit_owner=True)

    def complete_pending(self, handle: PrefetchHandle) -> None:
        with self._lock:
            entry = self._pending.pop(handle.prefetch_request_id, None)
            if entry is None:
                return
            result, readers, cb = entry
            for key, owner in result.l1_owners.items():
                self.locked_keys[key] = self.locked_keys.get(key, 0) + readers[key]
                self.key_owners[key] = owner
            self._completed[handle.prefetch_request_id] = result
        if cb is not None:
            cb(result.hit_cells, result.l1_owners)

    def submit_prefetch_task(
        self, spec: PrefetchTaskSpec, external_request_id: str
    ) -> PrefetchHandle:
        is_unfull_probe = spec.allowed_l2_memory_tags == frozenset()
        if is_unfull_probe and self.unfull_submit_hook is not None:
            self.unfull_submit_hook()
        with self._lock:
            pid = self._next_id
            self._next_id += 1
        num_chunks = len(spec.key_groups[0].keys)
        if is_unfull_probe:
            all_present = all(
                key in self.resident_unfull_keys
                for row in spec.key_groups
                for key in row.keys
            )
            hits = 1 if all_present else 0
            owner_id = self.unfull_owner
            ready_now = True
        else:
            hits = min(self.full_hit_chunks, num_chunks)
            owner_id = self.full_owner
            ready_now = self.l1_ready

        rows = [Bitmap(num_chunks, hits) for _ in spec.key_groups]
        owners = {row.keys[i]: owner_id for row in spec.key_groups for i in range(hits)}
        readers = {
            row.keys[i]: row.num_kv_readers
            for row in spec.key_groups
            for i in range(hits)
        }
        handle = PrefetchHandle(
            prefetch_request_id=pid,
            external_request_id=external_request_id,
            total_requested_keys=num_chunks * len(spec.key_groups),
            submit_time=0.0,
        )
        result = PrefetchResult(
            hit_cells=rows,
            l1_hit_cells=[r.copy() for r in rows]
            if ready_now
            else [Bitmap(num_chunks) for _ in rows],
            l2_hit_cells=[Bitmap(num_chunks) for _ in rows]
            if ready_now
            else [r.copy() for r in rows],
            l1_owners=owners,
        )
        if ready_now:
            with self._lock:
                for key, owner in owners.items():
                    self.locked_keys[key] = self.locked_keys.get(key, 0) + readers[key]
                    self.key_owners[key] = owner
                self._completed[pid] = result
            if spec.on_prefetch_finished is not None:
                spec.on_prefetch_finished(rows, owners)
        else:
            with self._lock:
                self._pending[pid] = (result, readers, spec.on_prefetch_finished)
        return handle

    def query_prefetch_status(self, handle: PrefetchHandle) -> PrefetchResult | None:
        hook = self.query_hook
        if hook is not None:
            hook(handle)
        if handle.prefetch_request_id == -1:
            return PrefetchResult([], [], [])
        with self._lock:
            return self._completed.pop(handle.prefetch_request_id, None)


def _real_lookup_env(
    *,
    chunk_size: int = 64,
    num_chunks: int = 4,
    hybrid_recurrent: bool = False,
    load_policy: KVLoadPolicy | None = None,
    stores_unfull_chunks: bool = False,
    session_ttl: float = 600.0,
    storage_manager: Any = None,
) -> tuple[LookupModule, MagicMock, IPCCacheServerKey]:
    """Build a LookupModule with a real SessionManager and LayoutDescRegistry."""
    token_hasher = TokenHasher(chunk_size=chunk_size)
    ctx = MagicMock()
    if storage_manager is not None:
        ctx.storage_manager = storage_manager
    ctx.default_chunk_size = chunk_size
    ctx.default_token_hasher = token_hasher
    ctx.stores_unfull_chunks = stores_unfull_chunks
    ctx.event_bus.has_subscribers.return_value = False
    ctx.layout_desc_registry = LayoutDescRegistry()
    if hybrid_recurrent:
        attn_desc = AttnWindowDesc(
            num_chunks_in_sw=[-1, 1],
            group_kinds=("attention", "recurrent"),
        )
        group_layouts = {0: MemoryLayoutDesc([], []), 1: MemoryLayoutDesc([], [])}
    else:
        attn_desc = AttnWindowDesc(num_chunks_in_sw=[-1])
        group_layouts = {0: MemoryLayoutDesc([], [])}
    ctx.layout_desc_registry.register(
        "m",
        1,
        MemoryLayoutDesc([], []),
        chunk_size,
        "blake3",
        attn_desc=attn_desc,
        group_layout_descs=group_layouts,
        group_unfull_chunk_layout_descs=dict(group_layouts),
    )
    session_manager = SessionManager(
        token_hasher, ttl=session_ttl, cleanup_interval=None
    )
    ctx.session_manager = session_manager
    ctx.get_read_owners.side_effect = lambda req_id: (
        s.get_prefetch_owners()
        if (s := session_manager.get(req_id)) is not None
        else None
    )
    module = (
        LookupModule(ctx)
        if load_policy is None
        else LookupModule(ctx, load_policy=load_policy)
    )
    num_tokens = num_chunks * chunk_size
    key = IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(num_tokens)),
        start=0,
        end=num_tokens,
        request_id="req-inline",
    )
    return module, ctx, key


def _chunk_object_keys(key: IPCCacheServerKey, chunk_size: int) -> list[ObjectKey]:
    hasher = TokenHasher(chunk_size=chunk_size)
    hashes = hasher.compute_packed_chunk_hashes(key.token_bytes, start=0, end=key.end)
    return ipc_key_to_object_keys(key, hashes, [0], DEFAULT_SHARD_REPLICATION_DESC)[0]


def test_lookup_handler_matches_rpc_contract() -> None:
    module, _ctx, _key = _real_lookup_env()
    operations = {h.operation for h in iter_request_handlers(module)}
    assert {
        "lookup",
        "query_prefetch_status",
        "wait_prefetch_status",
        "free_lookup_locks",
        "end_session",
    } <= operations
    spec = get_rpc_spec("lookup", RequestClient)
    assert spec.payload_types == (IPCCacheServerKey, int, str | None, bool)
    assert spec.response_type == (PrefetchStatus | None)


def test_lookup_service_proto_declares_inline_status_fields() -> None:
    proto_path = (
        Path(__file__).resolve().parents[4]
        / "lmcache/v1/transport/grpc/protos/cache_server/client/lookup_service.proto"
    )
    text = proto_path.read_text(encoding="utf-8")
    assert "bool return_status = 4;" in text
    assert "optional QueryPrefetchStatusResponse status = 1;" in text


def test_lookup_return_status_true_returns_ready_l1_hit_and_full_hit_inline() -> None:
    module, ctx, key = _real_lookup_env(
        chunk_size=64, num_chunks=4, hybrid_recurrent=True
    )
    handle = PrefetchHandle(
        prefetch_request_id=1,
        external_request_id=key.request_id,
        total_requested_keys=8,
        submit_time=0.0,
    )
    hit_rows = [Bitmap(4, 2), Bitmap(4, 2)]
    found_rows = [Bitmap(4, 3), Bitmap(4, 2)]

    def submit_l1_ready(
        spec: PrefetchTaskSpec, external_request_id: str
    ) -> PrefetchHandle:
        owners = {
            row.keys[i]: L1ManagerId(7) for row in spec.key_groups for i in range(2)
        }
        assert spec.on_prefetch_finished is not None
        spec.on_prefetch_finished(hit_rows, owners)
        ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
            hit_cells=hit_rows,
            l1_hit_cells=[row.copy() for row in hit_rows],
            l2_hit_cells=[Bitmap(4), Bitmap(4)],
            found_cells=found_rows,
            l1_owners=owners,
        )
        return handle

    ctx.storage_manager.submit_prefetch_task.side_effect = submit_l1_ready

    status = module.lookup(key, tp_size=1, return_status=True)

    assert status == PrefetchStatus(restorable_hit_tokens=128, full_hit_tokens=192)
    assert module.report_status()["active_prefetch_jobs"] == 0
    ctx.storage_manager.query_prefetch_status.assert_called_once_with(handle)
    end_events = [
        call.args[0]
        for call in ctx.event_bus.publish.call_args_list
        if call.args[0].event_type is EventType.MP_LOOKUP_PREFETCH_END
    ]
    assert len(end_events) == 1
    assert end_events[0].metadata["hit_tokens"] == 128


def test_lookup_return_status_false_leaves_ready_l1_job_for_polling() -> None:
    module, ctx, key = _real_lookup_env(chunk_size=64, num_chunks=4)
    handle = PrefetchHandle(
        prefetch_request_id=2,
        external_request_id=key.request_id,
        total_requested_keys=4,
        submit_time=0.0,
    )

    def submit_l1_ready(
        spec: PrefetchTaskSpec, external_request_id: str
    ) -> PrefetchHandle:
        assert spec.on_prefetch_finished is not None
        spec.on_prefetch_finished([Bitmap(4, 3)], {})
        return handle

    ctx.storage_manager.submit_prefetch_task.side_effect = submit_l1_ready
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[Bitmap(4, 3)],
        l1_hit_cells=[Bitmap(4, 3)],
        l2_hit_cells=[Bitmap(4)],
    )

    assert module.lookup(key, tp_size=1) is None
    ctx.storage_manager.query_prefetch_status.assert_not_called()
    assert module.report_status()["active_prefetch_jobs"] == 1

    polled = module.query_prefetch_status(key.request_id)
    assert polled == PrefetchStatus(restorable_hit_tokens=192, full_hit_tokens=None)
    assert module.report_status()["active_prefetch_jobs"] == 0


def test_lookup_return_status_true_returns_none_while_l2_pending() -> None:
    module, ctx, key = _real_lookup_env(chunk_size=64, num_chunks=4)
    handle = PrefetchHandle(
        prefetch_request_id=3,
        external_request_id=key.request_id,
        total_requested_keys=4,
        submit_time=0.0,
    )
    captured_callbacks: list[Callable[..., None]] = []

    def submit_l2_pending(
        spec: PrefetchTaskSpec, external_request_id: str
    ) -> PrefetchHandle:
        assert spec.on_prefetch_finished is not None
        captured_callbacks.append(spec.on_prefetch_finished)
        return handle

    ctx.storage_manager.submit_prefetch_task.side_effect = submit_l2_pending
    ctx.storage_manager.query_prefetch_status.return_value = None

    assert module.lookup(key, tp_size=1, return_status=True) is None
    ctx.storage_manager.query_prefetch_status.assert_not_called()
    assert module.report_status()["active_prefetch_jobs"] == 1

    assert module.query_prefetch_status(key.request_id) == PrefetchStatus()
    assert module.report_status()["active_prefetch_jobs"] == 1

    captured_callbacks[0]([Bitmap(4, 4)], {})
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[Bitmap(4, 4)],
        l1_hit_cells=[Bitmap(4)],
        l2_hit_cells=[Bitmap(4, 4)],
    )
    assert module.query_prefetch_status(key.request_id) == PrefetchStatus(
        restorable_hit_tokens=256
    )
    assert module.report_status()["active_prefetch_jobs"] == 0


def test_lookup_reregisters_job_when_finished_set_before_result_visible() -> None:
    module, ctx, key = _real_lookup_env(chunk_size=64, num_chunks=4)
    handle = PrefetchHandle(
        prefetch_request_id=4,
        external_request_id=key.request_id,
        total_requested_keys=4,
        submit_time=0.0,
    )

    def submit_finished_before_result_published(
        spec: PrefetchTaskSpec, external_request_id: str
    ) -> PrefetchHandle:
        assert spec.on_prefetch_finished is not None
        spec.on_prefetch_finished([Bitmap(4, 2)], {})
        return handle

    ctx.storage_manager.submit_prefetch_task.side_effect = (
        submit_finished_before_result_published
    )
    ctx.storage_manager.query_prefetch_status.side_effect = [
        None,
        PrefetchResult(
            hit_cells=[Bitmap(4, 2)],
            l1_hit_cells=[Bitmap(4, 2)],
            l2_hit_cells=[Bitmap(4)],
        ),
    ]

    assert module.lookup(key, tp_size=1, return_status=True) is None
    assert module.report_status()["active_prefetch_jobs"] == 1
    assert module.query_prefetch_status(key.request_id) == PrefetchStatus(
        restorable_hit_tokens=128
    )
    assert module.report_status()["active_prefetch_jobs"] == 0


@pytest.mark.parametrize("return_status", [False, True])
@pytest.mark.parametrize(
    ("branch", "expected_tokens", "expected_reason"),
    [
        ("no_gpu_context", 0, "no_gpu_context"),
        ("empty_chunk_hashes", 0, "empty_chunk_hashes"),
        ("no_group_layout_descs", 0, "no_group_layout_descs"),
        ("load_policy_recompute", 0, "load_policy_recompute"),
        ("engine_covered", 128, ""),
    ],
)
def test_lookup_early_exits_respect_return_status(
    return_status: bool,
    branch: str,
    expected_tokens: int,
    expected_reason: str,
) -> None:
    policy = _RejectAllPolicy() if branch == "load_policy_recompute" else None
    module, ctx, key = _real_lookup_env(chunk_size=64, num_chunks=2, load_policy=policy)
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[],
        l1_hit_cells=[],
        l2_hit_cells=[],
    )
    if branch == "no_gpu_context":
        ctx.layout_desc_registry.unregister("m", 1)
    elif branch == "empty_chunk_hashes":
        key = IPCCacheServerKey.from_token_ids(
            model_name="m",
            world_size=1,
            worker_id=None,
            token_ids=(1, 2),
            start=0,
            end=0,
            request_id="req-empty",
        )
    elif branch == "no_group_layout_descs":
        entry = ctx.layout_desc_registry.get_registration("m", 1)
        assert entry is not None
        entry.group_layout_descs.clear()
    elif branch == "engine_covered":
        key = IPCCacheServerKey.from_token_ids(
            model_name="m",
            world_size=1,
            worker_id=None,
            token_ids=tuple(range(128)),
            start=128,
            end=128,
            request_id="req-covered",
        )

    reply = module.lookup(key, tp_size=1, return_status=return_status)
    if return_status:
        assert reply == PrefetchStatus(restorable_hit_tokens=expected_tokens)
        assert module.report_status()["active_prefetch_jobs"] == 0
    else:
        assert reply is None
        assert module.report_status()["active_prefetch_jobs"] == 1
        assert [
            c
            for c in ctx.event_bus.publish.call_args_list
            if c.args[0].event_type is EventType.MP_LOOKUP_PREFETCH_END
        ] == []
        polled = module.query_prefetch_status(key.request_id)
        assert polled == PrefetchStatus(restorable_hit_tokens=expected_tokens)
        assert module.report_status()["active_prefetch_jobs"] == 0

    end_events = [
        call.args[0]
        for call in ctx.event_bus.publish.call_args_list
        if call.args[0].event_type is EventType.MP_LOOKUP_PREFETCH_END
    ]
    assert len(end_events) == 1
    assert end_events[0].metadata["early_exit_reason"] == expected_reason


# ============================================================================
# Neon BLOCKER 1-3 & IMPORTANT 1: Upstream Client-Owned Release Semantics
# ============================================================================


def test_neon_blocker_1_relookup_inline_then_non_inline_with_extra_ranges() -> None:
    """Lookup 1 (inline [0, 512)) -> abandoned extra_ranges=((0, 512),) ->
    Lookup 2 (non-inline L2-pending [256, 768)) -> free_lookup_locks releases
    c0 once and c1 twice and c2 once with zero double-free."""
    storage = _StrictLockStorageManager(
        full_hit_chunks=2,
        full_owner=L1ManagerId(7),
        require_explicit_owner=False,
    )
    module, _ctx, base_key = _real_lookup_env(
        chunk_size=256, num_chunks=3, storage_manager=storage
    )
    c0, c1, c2 = _chunk_object_keys(base_key, chunk_size=256)

    # Lookup 1: inline L1 hit on [0, 512) -> locks {c0: 1, c1: 1}.
    key1 = replace(base_key, start=0, end=512)
    assert module.lookup(key1, tp_size=1, return_status=True) == PrefetchStatus(512)
    assert storage.locked_keys == {c0: 1, c1: 1}

    # Client abandons Lookup 1 (extra_ranges=((0, 512),)) and submits Lookup 2
    # on [256, 768) which misses L1 and completes asynchronously via L2.
    storage.l1_ready = False
    key2 = replace(base_key, start=256, end=768)
    assert module.lookup(key2, tp_size=1, return_status=True) is None
    # Lookup 1's consumed locks remain client-owned; no premature auto-release.
    assert storage.locked_keys == {c0: 1, c1: 1}

    job2 = module._prefetch_jobs[key2.request_id]
    storage.complete_pending(job2.handle)
    assert module.query_prefetch_status(key2.request_id) == PrefetchStatus(768)
    assert storage.locked_keys == {c0: 1, c1: 2, c2: 1}

    module.free_lookup_locks(key2, tp_size=1, extra_ranges=((0, 512),))
    assert storage.locked_keys == {}

    module.end_session(base_key.request_id)
    assert storage.locked_keys == {}


def test_neon_blocker_2_relookup_overlapping_inline_preserves_active_lock() -> None:
    """Lookup 1 (inline [0, 512)) -> abandoned extra_ranges=((0, 512),) ->
    Lookup 2 (inline [256, 768)) -> freeing Lookup 1's extra_ranges keeps
    Lookup 2's lock on c1 intact (refcount=1) until retrieve releases c1, c2."""
    storage = _StrictLockStorageManager(
        full_hit_chunks=2,
        full_owner=L1ManagerId(7),
        require_explicit_owner=False,
    )
    lookup_mod, transfer_mod, _ctx, base_key = _build_engine_transfer_pair(
        storage=storage, chunk_size=256, num_chunks=3
    )
    try:
        c0, c1, c2 = _chunk_object_keys(base_key, chunk_size=256)

        key1 = replace(base_key, start=0, end=512)
        assert lookup_mod.lookup(key1, tp_size=1, return_status=True) == PrefetchStatus(
            512
        )
        assert storage.locked_keys == {c0: 1, c1: 1}

        key2 = replace(base_key, start=256, end=768)
        assert lookup_mod.lookup(key2, tp_size=1, return_status=True) == PrefetchStatus(
            768
        )
        assert storage.locked_keys == {c0: 1, c1: 2, c2: 1}

        # Client frees abandoned Lookup 1 before retrieving Lookup 2.
        empty_key = replace(base_key, start=0, end=0)
        lookup_mod.free_lookup_locks(empty_key, tp_size=1, extra_ranges=((0, 512),))
        assert storage.locked_keys == {c1: 1, c2: 1}

        # Lookup 2 retrieve now reads and releases c1, c2 cleanly.
        worker_key2 = replace(key2, worker_id=0)
        resp = transfer_mod.prepare_retrieve(worker_key2, instance_id=1)
        assert resp.success
        assert storage.locked_keys == {}

        lookup_mod.end_session(base_key.request_id)
        assert storage.locked_keys == {}
    finally:
        transfer_mod.close()


def test_neon_blocker_3_relookup_non_inline_then_inline_with_extra_ranges() -> None:
    """Lookup 1 (non-inline [0, 512)) -> abandoned extra_ranges=((0, 512),) ->
    Lookup 2 (inline [512, 768)) -> free_lookup_locks releases c0, c1, c2 with
    zero leaked locks."""
    storage = _StrictLockStorageManager(
        full_hit_chunks=2,
        l1_ready=False,
        full_owner=L1ManagerId(7),
        require_explicit_owner=False,
    )
    module, _ctx, base_key = _real_lookup_env(
        chunk_size=256, num_chunks=3, storage_manager=storage
    )
    c0, c1, c2 = _chunk_object_keys(base_key, chunk_size=256)

    key1 = replace(base_key, start=0, end=512)
    assert module.lookup(key1, tp_size=1, return_status=True) is None
    job1 = module._prefetch_jobs[key1.request_id]
    storage.complete_pending(job1.handle)
    assert module.query_prefetch_status(key1.request_id) == PrefetchStatus(512)
    assert storage.locked_keys == {c0: 1, c1: 1}

    storage.l1_ready = True
    storage.full_hit_chunks = 1
    key2 = replace(base_key, start=512, end=768)
    assert module.lookup(key2, tp_size=1, return_status=True) == PrefetchStatus(768)
    assert storage.locked_keys == {c0: 1, c1: 1, c2: 1}

    module.free_lookup_locks(key2, tp_size=1, extra_ranges=((0, 512),))
    assert storage.locked_keys == {}

    module.end_session(base_key.request_id)
    assert storage.locked_keys == {}


def _build_engine_transfer_pair(
    *,
    storage: _StrictLockStorageManager,
    chunk_size: int = 64,
    num_chunks: int = 4,
) -> tuple[
    LookupModule,
    EngineDrivenTransferModule,
    MagicMock,
    IPCCacheServerKey,
]:
    token_hasher = TokenHasher(chunk_size=chunk_size)
    ctx = MagicMock()
    ctx.storage_manager = storage
    ctx.default_chunk_size = chunk_size
    ctx.default_token_hasher = token_hasher
    ctx.stores_unfull_chunks = False
    ctx.hash_algorithm_name = "blake3"
    ctx.null_block_id = 0
    ctx.shm_pool_info = {"shm_name": "", "pool_size": 0}
    ctx.event_bus.has_subscribers.return_value = False
    ctx.layout_desc_registry = LayoutDescRegistry()
    session_manager = SessionManager(token_hasher, ttl=600.0, cleanup_interval=None)
    ctx.session_manager = session_manager
    ctx.get_read_owners.side_effect = lambda req_id: (
        s.get_prefetch_owners()
        if (s := session_manager.get(req_id)) is not None
        else None
    )

    def resolve_obj_keys(
        key: IPCCacheServerKey,
        group_ids: list[int],
        hasher: TokenHasher,
        engine_id: str | None = None,
    ) -> list[list[ObjectKey]]:
        reg = ctx.layout_desc_registry.require_registration(
            key.model_name, key.world_size, engine_id
        )
        hashes = hasher.compute_packed_chunk_hashes(
            key.token_bytes, start=key.start, end=key.end
        )
        return ipc_key_to_object_keys(
            key, hashes, group_ids, reg.shard_replication_desc
        )

    ctx.resolve_obj_keys.side_effect = resolve_obj_keys

    lookup_mod = LookupModule(ctx)
    transfer_mod = EngineDrivenTransferModule(ctx)
    transfer_mod.register_kv_cache_engine_driven_context(
        RegisterEngineDrivenContextPayload(
            instance_id=1,
            model_name="m",
            world_size=1,
            block_size=16,
            num_layers=1,
            hidden_dim_size=8,
            dtype_str="float16",
            use_mla=True,
            chunk_size=chunk_size,
            num_physical_slots=chunk_size // 16,
        )
    )
    if not callable(getattr(torch, "zeros", None)):

        def _encode_stub(_t: Any) -> bytes:
            return b"kv"

        server_transfer_mod.encode_tensors = _encode_stub

    num_tokens = num_chunks * chunk_size
    base_key = IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(num_tokens)),
        start=0,
        end=num_tokens,
        request_id="req-neon",
    )
    return lookup_mod, transfer_mod, ctx, base_key


@pytest.mark.parametrize("teardown", ["end_session", "ttl_expiry"])
def test_neon_important_1_consumed_inline_lookup_end_session_releases_nothing(
    teardown: str,
) -> None:
    """Matches ``test_ended_request_with_a_consumed_lookup_releases_nothing``
    for inline consumption: once returned to the client, ``end_session`` or
    session TTL expiry releases nothing, so a concurrent ``retrieve`` cannot
    TOCTOU double-free."""
    storage = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(9))
    ttl = -1.0 if teardown == "ttl_expiry" else 600.0
    module, ctx, key = _real_lookup_env(
        chunk_size=64, num_chunks=4, session_ttl=ttl, storage_manager=storage
    )

    assert module.lookup(key, tp_size=1, return_status=True) == PrefetchStatus(128)
    assert len(storage.locked_keys) == 2

    if teardown == "end_session":
        module.end_session(key.request_id)
    else:
        assert ctx.session_manager.cleanup_expired() == 1

    assert storage.finish_read_calls == []
    assert len(storage.locked_keys) == 2

    # Concurrent retrieve finishing after end_session releases locks once.
    storage.finish_read(list(storage.locked_keys), l1_owners=dict(storage.key_owners))
    assert storage.locked_keys == {}


def test_neon_important_1_concurrent_end_session_during_prepare_retrieve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent ``end_session`` firing mid-``prepare_retrieve`` calls
    ``finish_read`` 0 times, while ``prepare_retrieve`` releases locks once."""
    storage = _StrictLockStorageManager(
        full_hit_chunks=2,
        full_owner=L1ManagerId(9),
        require_explicit_owner=False,
    )
    lookup_mod, transfer_mod, ctx, lookup_key = _build_engine_transfer_pair(
        storage=storage, chunk_size=64, num_chunks=4
    )
    try:
        assert lookup_mod.lookup(
            lookup_key, tp_size=1, return_status=True
        ) == PrefetchStatus(128)
        assert len(storage.locked_keys) == 2

        entered = threading.Event()
        resume = threading.Event()

        def paused_encode(_tensors: list[Any]) -> bytes:
            entered.set()
            assert resume.wait(timeout=5.0)
            return b"encoded-kv"

        monkeypatch.setattr(server_transfer_mod, "encode_tensors", paused_encode)
        worker_key = replace(lookup_key, worker_id=0, end=128)
        out: list[Any] = []
        err: list[BaseException] = []

        def run_retrieve() -> None:
            try:
                out.append(transfer_mod.prepare_retrieve(worker_key, instance_id=1))
            except BaseException as exc:
                err.append(exc)

        thread = threading.Thread(target=run_retrieve)
        thread.start()
        assert entered.wait(timeout=5.0)

        lookup_mod.end_session(lookup_key.request_id)
        assert ctx.session_manager.get(lookup_key.request_id) is None
        assert storage.finish_read_calls == []
        assert len(storage.locked_keys) == 2

        resume.set()
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert not err and len(out) == 1 and out[0].success
        assert storage.locked_keys == {}
    finally:
        transfer_mod.close()


# ============================================================================
# Codex R1 BLOCKER #1A & #1B: Client + Server Fault Matrix (Lost/Close/Timeout)
# ============================================================================


class _DirectModuleClient:
    """In-process RequestClient driving a real ``LookupModule`` with fault hooks."""

    def __init__(
        self,
        module: LookupModule,
        *,
        drop_lookup_reply: bool = False,
        defer_lookup_reply: bool = False,
    ) -> None:
        self.module = module
        self.drop_lookup_reply = drop_lookup_reply
        self.defer_lookup_reply = defer_lookup_reply
        self.status_calls = 0
        self.free_calls = 0
        self._deferred: list[
            tuple[MessagingFuture[PrefetchStatus | None], PrefetchStatus | None]
        ] = []

    def deliver_deferred_lookups(self) -> None:
        pending, self._deferred = self._deferred, []
        for fut, status in pending:
            fut.set_result(status)

    def fail_deferred_lookups(self, exc: BaseException) -> None:
        pending, self._deferred = self._deferred, []
        for fut, _status in pending:
            fut.set_exception(exc)

    def lookup(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        engine_id: str | None = None,
        return_status: bool = False,
    ) -> MessagingFuture[PrefetchStatus | None]:
        status = self.module.lookup(key, tp_size, engine_id, return_status)
        fut: MessagingFuture[PrefetchStatus | None] = MessagingFuture()
        if self.defer_lookup_reply:
            self._deferred.append((fut, status))
            return fut
        if self.drop_lookup_reply:
            fut.set_exception(ConnectionError("simulated lost Lookup reply"))
            return fut
        fut.set_result(status)
        return fut

    def query_prefetch_status(self, request_id: str) -> MessagingFuture[PrefetchStatus]:
        self.status_calls += 1
        fut: MessagingFuture[PrefetchStatus] = MessagingFuture()
        fut.set_result(self.module.query_prefetch_status(request_id))
        return fut

    def free_lookup_locks(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        extra_ranges: tuple[tuple[int, int], ...] = (),
    ) -> MessagingFuture[None]:
        self.free_calls += 1
        self.module.free_lookup_locks(key, tp_size, extra_ranges)
        fut: MessagingFuture[None] = MessagingFuture()
        fut.set_result(None)
        return fut


def test_e2e_lost_inline_lookup_reply_recovers_hit_via_status_replay_once() -> None:
    storage = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(3))
    module, _ctx, key = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage
    )
    client = _DirectModuleClient(module, drop_lookup_reply=True)
    state = LookupState(
        key,
        {"s0": client},  # type: ignore[dict-item]
        tp_size=1,
        tokens_per_chunk=64,
        timeout=5.0,
        blocking_lookup=False,
        return_status=True,
    )

    state.submit()
    assert client.status_calls == 1
    assert state.get_result() == 128
    assert len(storage.locked_keys) == 2

    # Replay is strictly one-shot; subsequent polls return 0.
    assert module.query_prefetch_status(key.request_id) == PrefetchStatus(0)
    assert module.wait_prefetch_status(key.request_id, timeout=0.01) == 0

    module.free_lookup_locks(replace(key, end=128), tp_size=1)
    assert storage.locked_keys == {}
    module.end_session(key.request_id)
    assert storage.locked_keys == {}


def test_wait_prefetch_status_replays_lost_inline_lookup_once() -> None:
    storage = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(3))
    module, _ctx, key = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage
    )
    assert module.lookup(key, tp_size=1, return_status=True) == PrefetchStatus(128)
    assert module.wait_prefetch_status(key.request_id, timeout=0.1) == 128
    assert module.wait_prefetch_status(key.request_id, timeout=0.1) == 0
    module.free_lookup_locks(replace(key, end=128), tp_size=1)
    module.end_session(key.request_id)
    assert storage.locked_keys == {}


def test_e2e_early_close_and_drain_frees_discarded_inline_hit_before_end() -> None:
    storage = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(6))
    module, _ctx, key = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage
    )
    client = _DirectModuleClient(module, defer_lookup_reply=True)
    state = LookupState(
        key,
        {"s0": client},  # type: ignore[dict-item]
        tp_size=1,
        tokens_per_chunk=64,
        timeout=2.0,
        blocking_lookup=False,
        return_status=True,
    )

    state.submit()
    assert len(storage.locked_keys) == 2

    state.close()
    drained: list[str | None] = []
    thread = threading.Thread(target=lambda: drained.append(state.drain()))
    thread.start()
    time.sleep(0.02)
    client.deliver_deferred_lookups()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert drained == [None]
    assert state.get_result() == 0
    assert client.status_calls == 0
    assert client.free_calls == 1
    assert storage.locked_keys == {}

    module.end_session(key.request_id)
    assert storage.locked_keys == {}


def test_e2e_timeout_then_late_inline_reply_frees_discarded_hit_once() -> None:
    storage = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(4))
    module, _ctx, key = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage
    )
    client = _DirectModuleClient(module, defer_lookup_reply=True)
    state = LookupState(
        key,
        {"s0": client},  # type: ignore[dict-item]
        tp_size=1,
        tokens_per_chunk=64,
        timeout=0.0,
        blocking_lookup=False,
        return_status=True,
    )

    state.submit()
    assert len(storage.locked_keys) == 2
    assert state.on_scheduler_check() == ["s0"]
    assert state.get_result() == 0
    assert client.free_calls == 0

    # Late inline reply arrives before session teardown and is freed once.
    client.deliver_deferred_lookups()
    assert client.free_calls == 1
    assert storage.locked_keys == {}

    module.end_session(key.request_id)
    assert storage.locked_keys == {}


@pytest.mark.parametrize("abort_mode", ["close", "timeout"])
def test_e2e_two_server_partial_inline_abort_frees_both_servers_once(
    abort_mode: str,
) -> None:
    storage0 = _StrictLockStorageManager(full_hit_chunks=4, full_owner=L1ManagerId(10))
    storage1 = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(11))
    mod0, _ctx0, key = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage0
    )
    mod1, _ctx1, _ = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage1
    )
    cli0 = _DirectModuleClient(mod0)
    cli1 = _DirectModuleClient(mod1, defer_lookup_reply=True)
    state = LookupState(
        key,
        {"s0": cli0, "s1": cli1},  # type: ignore[dict-item]
        tp_size=1,
        tokens_per_chunk=64,
        timeout=0.0 if abort_mode == "timeout" else 2.0,
        blocking_lookup=False,
        return_status=True,
    )

    state.submit()
    assert len(storage0.locked_keys) == 4
    assert len(storage1.locked_keys) == 2

    if abort_mode == "close":
        state.close()
    else:
        assert state.on_scheduler_check() == ["s1"]

    assert state.get_result() == 0
    assert cli0.free_calls == 1
    assert storage0.locked_keys == {}

    cli1.deliver_deferred_lookups()
    assert cli1.free_calls == 1
    assert storage1.locked_keys == {}

    mod0.end_session(key.request_id)
    mod1.end_session(key.request_id)
    assert storage0.locked_keys == {} and storage1.locked_keys == {}


# ============================================================================
# Codex R1 BLOCKER #2: Concurrent Re-Lookup & Concurrent end_session Races
# ============================================================================


def test_concurrent_same_request_id_inline_consume_never_deletes_newer_job() -> None:
    """Request A paused inside inline consumption must return None, release
    its own stale locks, and leave Request B's newer job and session intact."""
    storage = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(21))
    module, _ctx, key_a = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage
    )
    key_b = IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(1000, 1256)),
        start=0,
        end=256,
        request_id=key_a.request_id,
    )

    entered_a = threading.Event()
    resume_a = threading.Event()
    first_call = [True]

    def pause_first_query(_handle: PrefetchHandle) -> None:
        if first_call[0]:
            first_call[0] = False
            entered_a.set()
            assert resume_a.wait(timeout=5.0)

    storage.query_hook = pause_first_query
    out_a: list[PrefetchStatus | None] = []
    err_a: list[BaseException] = []

    def run_a() -> None:
        try:
            out_a.append(module.lookup(key_a, tp_size=1, return_status=True))
        except BaseException as exc:
            err_a.append(exc)

    thread_a = threading.Thread(target=run_a)
    thread_a.start()
    assert entered_a.wait(timeout=5.0)

    storage.l1_ready = False
    storage.full_hit_chunks = 3
    assert module.lookup(key_b, tp_size=1, return_status=True) is None
    assert module.report_status()["active_prefetch_jobs"] == 1
    job_b = module._prefetch_jobs[key_b.request_id]

    resume_a.set()
    thread_a.join(timeout=5.0)
    assert not thread_a.is_alive()
    assert not err_a
    assert out_a == [PrefetchStatus(0)]
    assert module.report_status()["active_prefetch_jobs"] == 1
    assert module._prefetch_jobs.get(key_b.request_id) is job_b
    assert storage.locked_keys == {}

    storage.complete_pending(job_b.handle)
    assert len(storage.locked_keys) == 3
    assert module.query_prefetch_status(key_b.request_id) == PrefetchStatus(192)
    assert module.report_status()["active_prefetch_jobs"] == 0

    module.free_lookup_locks(replace(key_b, end=192), tp_size=1)
    module.end_session(key_b.request_id)
    assert storage.locked_keys == {}


@pytest.mark.parametrize("pause_at", ["storage_query", "unfull_probe"])
def test_concurrent_end_session_during_inline_consume_creates_no_zombie(
    pause_at: str,
) -> None:
    """If ``end_session`` runs while inline lookup A is paused in storage
    query or unfull-chunk probe, A releases its own locks, returns None, and
    never recreates a zombie session."""
    chunk_size = 64
    key = IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(149)),
        start=0,
        end=149,
        request_id="req-no-zombie",
        request_configs={"lmcache.hint.unfull_chunk_grid": 16},
    )
    resident_144 = _unfull_resident_keys(key, chunk_size=chunk_size, boundary=144)
    storage = _StrictLockStorageManager(
        full_hit_chunks=2,
        full_owner=L1ManagerId(22),
        resident_unfull_keys=resident_144,
        unfull_owner=L1ManagerId(23),
    )
    module, ctx, _ = _real_lookup_env(
        chunk_size=chunk_size,
        num_chunks=2,
        stores_unfull_chunks=(pause_at == "unfull_probe"),
        storage_manager=storage,
    )
    entered = threading.Event()
    resume = threading.Event()
    paused_once = [False]

    def pause() -> None:
        if not paused_once[0]:
            paused_once[0] = True
            entered.set()
            assert resume.wait(timeout=5.0)

    if pause_at == "storage_query":
        storage.query_hook = lambda _h: pause()
    else:
        storage.unfull_submit_hook = pause

    out: list[PrefetchStatus | None] = []
    errors: list[BaseException] = []

    def run_lookup() -> None:
        try:
            out.append(module.lookup(key, tp_size=1, return_status=True))
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_lookup)
    thread.start()
    assert entered.wait(timeout=5.0)

    module.free_lookup_locks(key, tp_size=1)
    module.end_session(key.request_id)
    assert ctx.session_manager.get(key.request_id) is None

    resume.set()
    thread.join(timeout=5.0)
    assert not thread.is_alive()
    assert not errors
    assert out == [PrefetchStatus(0)]
    assert ctx.session_manager.get(key.request_id) is None
    assert storage.locked_keys == {}
    assert module.report_status()["active_prefetch_jobs"] == 0


# ============================================================================
# Codex R1 IMPORTANT #3: Unfull Chunk (chunk=64, prompt=149, hit=144, grid=16)
# ============================================================================


def _unfull_resident_keys(
    key: IPCCacheServerKey, *, chunk_size: int, boundary: int
) -> set[ObjectKey]:
    token_hasher = TokenHasher(chunk_size=chunk_size)
    stride = chunk_size * 4
    mv = memoryview(key.token_bytes)
    prefix = None
    full_chunks = boundary // chunk_size
    for offset in range(0, full_chunks * stride, stride):
        prefix = token_hasher.hash_packed_chunk(mv[offset : offset + stride], prefix)
    tail_hash = TokenHasher.hash_to_bytes(
        token_hasher.hash_packed_chunk(mv[full_chunks * stride : boundary * 4], prefix)
    )
    return set(
        ipc_key_to_object_keys(
            key, [tail_hash], [0], DEFAULT_SHARD_REPLICATION_DESC, chunk_size
        )[0]
    )


@pytest.mark.parametrize(
    "mode", ["direct_free_149", "lost_reply_e2e", "early_close_drain_e2e"]
)
def test_unfull_chunk_grid_hit_144_releases_exact_locked_boundary(
    mode: str,
) -> None:
    """With ``chunk_size=64``, ``prompt=149``, ``grid=16``, and L1 holding
    ``144``, direct ``free_lookup_locks(0, 149)``, lost-reply STATUS replay,
    and early ``close() + drain()`` all release the exact locked ``144`` tail."""
    chunk_size = 64
    key = IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(149)),
        start=0,
        end=149,
        request_id=f"req-unfull-{mode}",
        request_configs={"lmcache.hint.unfull_chunk_grid": 16},
    )
    resident_144 = _unfull_resident_keys(key, chunk_size=chunk_size, boundary=144)
    storage = _StrictLockStorageManager(
        full_hit_chunks=2,
        full_owner=L1ManagerId(7),
        resident_unfull_keys=resident_144,
        unfull_owner=L1ManagerId(13),
    )
    module, _ctx, _ = _real_lookup_env(
        chunk_size=chunk_size,
        num_chunks=2,
        stores_unfull_chunks=True,
        storage_manager=storage,
    )

    if mode == "direct_free_149":
        assert module.lookup(key, tp_size=1, return_status=True) == PrefetchStatus(144)
        assert len(storage.locked_keys) == 3
        assert resident_144 <= set(storage.locked_keys)
        module.free_lookup_locks(key, tp_size=1)
    elif mode == "lost_reply_e2e":
        client = _DirectModuleClient(module, drop_lookup_reply=True)
        state = LookupState(
            key,
            {"s0": client},  # type: ignore[dict-item]
            tp_size=1,
            tokens_per_chunk=chunk_size,
            timeout=5.0,
            blocking_lookup=False,
            return_status=True,
        )
        state.submit()
        assert state.get_result() == 144
        assert len(storage.locked_keys) == 3
        module.free_lookup_locks(replace(key, end=144), tp_size=1)
    else:
        client = _DirectModuleClient(module, defer_lookup_reply=True)
        state = LookupState(
            key,
            {"s0": client},  # type: ignore[dict-item]
            tp_size=1,
            tokens_per_chunk=chunk_size,
            timeout=2.0,
            blocking_lookup=False,
            return_status=True,
        )
        state.submit()
        assert len(storage.locked_keys) == 3
        state.close()
        client.deliver_deferred_lookups()
        assert state.drain() is None
        assert state.get_result() == 0

    assert storage.locked_keys == {}
    module.end_session(key.request_id)
    assert storage.locked_keys == {}


def test_unfull_chunk_miss_free_149_skips_unlocked_unfull_tail() -> None:
    """When ``recorded_unfull == 0`` (only 2 full chunks hit on a 149-token
    prompt), ``free_lookup_locks(0, 149)`` skips probing/releasing any unfull
    chunk and releases only the 2 full chunks."""
    key = IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(149)),
        start=0,
        end=149,
        request_id="req-unfull-miss",
        request_configs={"lmcache.hint.unfull_chunk_grid": 16},
    )
    storage = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(7))
    module, _ctx, _ = _real_lookup_env(
        chunk_size=64,
        num_chunks=2,
        stores_unfull_chunks=True,
        storage_manager=storage,
    )

    assert module.lookup(key, tp_size=1, return_status=True) == PrefetchStatus(128)
    assert len(storage.locked_keys) == 2
    module.free_lookup_locks(key, tp_size=1)
    assert storage.locked_keys == {}


# ============================================================================
# 4-way proto_codec wire compatibility test (old/new client x old/new server)
# ============================================================================


_LEGACY_LOOKUP_PROTO = """\
syntax = "proto3";
package lmcache.mp;
import "common.proto";

message LookupRequest {
  IpcCacheServerKey key = 1;
  int64 tp_size = 2;
  optional string engine_id = 3;
}

message LookupResponse {}

message QueryPrefetchStatusRequest {
  string request_id = 1;
}

message QueryPrefetchStatusResponse {
  optional int64 restorable_hit_tokens = 1;
  optional int64 full_hit_tokens = 2;
}
"""


def _compile_proto_classes(proto_dir: Path, lookup_proto_path: Path) -> dict[str, Any]:
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    if importlib.util.find_spec("grpc_tools.protoc") is None:
        pytest.skip("grpc_tools.protoc is not installed")

    with tempfile.TemporaryDirectory() as tmp_dir:
        desc_path = Path(tmp_dir) / "lookup.pb"
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "grpc_tools.protoc",
                f"-I{proto_dir}",
                f"-I{lookup_proto_path.parent}",
                f"--descriptor_set_out={desc_path}",
                "--include_imports",
                str(lookup_proto_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, (
            f"protoc failed with exit code {result.returncode}: {result.stderr}"
        )
        raw_desc = desc_path.read_bytes()
        fds = descriptor_pb2.FileDescriptorSet.FromString(raw_desc)

    pool = descriptor_pool.DescriptorPool()
    for fd_proto in fds.file:
        pool.Add(fd_proto)
    get_cls = getattr(message_factory, "GetMessageClass", None)
    if get_cls is None:
        factory = message_factory.MessageFactory(pool)
        get_cls = factory.GetPrototype
    return {
        name: get_cls(pool.FindMessageTypeByName(f"lmcache.mp.{name}"))
        for name in (
            "LookupRequest",
            "LookupResponse",
            "QueryPrefetchStatusRequest",
            "QueryPrefetchStatusResponse",
        )
    }


def test_proto_codec_four_way_wire_compat_and_sizes() -> None:
    if importlib.util.find_spec("grpc_tools.protoc") is None:
        pytest.skip("grpc_tools.protoc is not installed")
    _run_proto_codec_four_way_wire_compat()


def _run_proto_codec_four_way_wire_compat() -> None:
    from lmcache.v1.transport.grpc.proto_codec import (
        compile_request_codec_for_types,
        compile_request_decoder,
        compile_response_decoder_for_type,
        compile_response_encoder_for_type,
    )

    repo_root = Path(__file__).resolve().parents[4]
    proto_root = repo_root / "lmcache/v1/transport/grpc/protos"
    on_disk_lookup_proto = proto_root / "cache_server/client/lookup_service.proto"

    new_msgs = _compile_proto_classes(proto_root, on_disk_lookup_proto)
    with tempfile.TemporaryDirectory() as tmp_dir:
        legacy_proto = Path(tmp_dir) / "lookup_service.proto"
        legacy_proto.write_text(_LEGACY_LOOKUP_PROTO, encoding="utf-8")
        old_msgs = _compile_proto_classes(proto_root, legacy_proto)

    with pytest.raises(TypeError):
        compile_request_codec_for_types(
            old_msgs["LookupRequest"],
            (IPCCacheServerKey, int, str | None, bool),
        )
    with pytest.raises(TypeError):
        compile_response_decoder_for_type(
            old_msgs["LookupResponse"], PrefetchStatus | None
        )

    new_req_enc, _ = compile_request_codec_for_types(
        new_msgs["LookupRequest"], (IPCCacheServerKey, int, str | None, bool)
    )
    new_resp_enc = compile_response_encoder_for_type(
        new_msgs["LookupResponse"], PrefetchStatus | None
    )
    sample_key = IPCCacheServerKey.from_token_ids(
        "m", 1, None, tuple(range(256)), 0, 256, "req-wire"
    )
    bytes_false = new_req_enc((sample_key, 1, None, False), {}).SerializeToString()
    bytes_true = new_req_enc((sample_key, 1, None, True), {}).SerializeToString()
    assert len(bytes_true) - len(bytes_false) == 2

    assert len(new_resp_enc(None).SerializeToString()) == 0
    assert len(new_resp_enc(PrefetchStatus(0, None)).SerializeToString()) == 4
    assert len(new_resp_enc(PrefetchStatus(0, 0)).SerializeToString()) == 6
    assert len(new_resp_enc(PrefetchStatus(256, 512)).SerializeToString()) == 8

    matrix = [
        ("old", "old", 1),
        ("old", "new", 1),
        ("new", "old", 1),
        ("new", "new", 0),
    ]
    for cli_ver, srv_ver, expected_status_rpcs in matrix:
        storage = _StrictLockStorageManager(
            full_hit_chunks=2, full_owner=L1ManagerId(31)
        )
        module, _ctx, key = _real_lookup_env(
            chunk_size=64, num_chunks=4, storage_manager=storage
        )
        cli_msgs = new_msgs if cli_ver == "new" else old_msgs
        srv_msgs = new_msgs if srv_ver == "new" else old_msgs
        wire_client = _make_wire_compat_client(
            cli_ver=cli_ver,
            srv_ver=srv_ver,
            cli_msgs=cli_msgs,
            srv_msgs=srv_msgs,
            module=module,
            compile_request_codec_for_types=compile_request_codec_for_types,
            compile_request_decoder=compile_request_decoder,
            compile_response_decoder_for_type=compile_response_decoder_for_type,
            compile_response_encoder_for_type=compile_response_encoder_for_type,
        )
        state = LookupState(
            key,
            {"s0": wire_client},  # type: ignore[dict-item]
            tp_size=1,
            tokens_per_chunk=64,
            timeout=5.0,
            blocking_lookup=False,
            return_status=(cli_ver == "new"),
        )
        state.submit()
        assert state.get_result() == 128
        assert wire_client.status_rpcs == expected_status_rpcs
        module.free_lookup_locks(replace(key, end=128), tp_size=1)
        module.end_session(key.request_id)
        assert storage.locked_keys == {}


class _WireCompatClient:
    """Fake RequestClient routing through real protobuf wire encoders/decoders."""

    def __init__(
        self,
        *,
        cli_ver: str,
        cli_msgs: dict[str, Any],
        srv_msgs: dict[str, Any],
        module: LookupModule,
        cli_req_enc: Callable[..., Any],
        cli_resp_dec: Callable[..., Any],
        cli_st_enc: Callable[..., Any],
        cli_st_dec: Callable[..., Any],
        srv_handler: Callable[..., Any],
        srv_req_dec: Callable[..., Any],
        srv_resp_enc: Callable[..., Any],
        srv_st_dec: Callable[..., Any],
        srv_st_enc: Callable[..., Any],
    ) -> None:
        self._cli_ver = cli_ver
        self._cli_msgs = cli_msgs
        self._srv_msgs = srv_msgs
        self._module = module
        self._cli_req_enc = cli_req_enc
        self._cli_resp_dec = cli_resp_dec
        self._cli_st_enc = cli_st_enc
        self._cli_st_dec = cli_st_dec
        self._srv_handler = srv_handler
        self._srv_req_dec = srv_req_dec
        self._srv_resp_enc = srv_resp_enc
        self._srv_st_dec = srv_st_dec
        self._srv_st_enc = srv_st_enc
        self.status_rpcs = 0

    def lookup(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        engine_id: str | None = None,
        return_status: bool = False,
    ) -> MessagingFuture[PrefetchStatus | None]:
        args = (
            (key, tp_size, engine_id, return_status)
            if self._cli_ver == "new"
            else (key, tp_size, engine_id)
        )
        wire_req = self._cli_req_enc(args, {}).SerializeToString()
        srv_req = self._srv_msgs["LookupRequest"].FromString(wire_req)
        srv_out = self._srv_handler(*self._srv_req_dec(srv_req))
        wire_resp = self._srv_resp_enc(srv_out).SerializeToString()
        cli_resp = self._cli_msgs["LookupResponse"].FromString(wire_resp)
        fut: MessagingFuture[PrefetchStatus | None] = MessagingFuture()
        fut.set_result(self._cli_resp_dec(cli_resp))
        return fut

    def query_prefetch_status(self, request_id: str) -> MessagingFuture[PrefetchStatus]:
        self.status_rpcs += 1
        wire_req = self._cli_st_enc((request_id,), {}).SerializeToString()
        srv_req = self._srv_msgs["QueryPrefetchStatusRequest"].FromString(wire_req)
        srv_out = self._module.query_prefetch_status(*self._srv_st_dec(srv_req))
        wire_resp = self._srv_st_enc(srv_out).SerializeToString()
        cli_resp = self._cli_msgs["QueryPrefetchStatusResponse"].FromString(wire_resp)
        fut: MessagingFuture[PrefetchStatus] = MessagingFuture()
        fut.set_result(self._cli_st_dec(cli_resp))
        return fut

    def free_lookup_locks(
        self, key: IPCCacheServerKey, tp_size: int
    ) -> MessagingFuture[None]:
        self._module.free_lookup_locks(key, tp_size)
        fut: MessagingFuture[None] = MessagingFuture()
        fut.set_result(None)
        return fut


def _make_wire_compat_client(
    *,
    cli_ver: str,
    srv_ver: str,
    cli_msgs: dict[str, Any],
    srv_msgs: dict[str, Any],
    module: LookupModule,
    compile_request_codec_for_types: Callable[..., Any],
    compile_request_decoder: Callable[..., Any],
    compile_response_decoder_for_type: Callable[..., Any],
    compile_response_encoder_for_type: Callable[..., Any],
) -> _WireCompatClient:
    cli_payload = (
        (IPCCacheServerKey, int, str | None, bool)
        if cli_ver == "new"
        else (IPCCacheServerKey, int, str | None)
    )
    cli_resp_type = PrefetchStatus | None if cli_ver == "new" else None
    cli_req_enc, _ = compile_request_codec_for_types(
        cli_msgs["LookupRequest"], cli_payload
    )
    cli_resp_dec = compile_response_decoder_for_type(
        cli_msgs["LookupResponse"], cli_resp_type
    )
    cli_st_enc, _ = compile_request_codec_for_types(
        cli_msgs["QueryPrefetchStatusRequest"], (str,)
    )
    cli_st_dec = compile_response_decoder_for_type(
        cli_msgs["QueryPrefetchStatusResponse"], PrefetchStatus
    )

    def legacy_server_lookup(
        key: IPCCacheServerKey, tp_size: int, engine_id: str | None = None
    ) -> None:
        module.lookup(key, tp_size, engine_id, False)
        return None

    srv_handler = module.lookup if srv_ver == "new" else legacy_server_lookup
    srv_resp_type = PrefetchStatus | None if srv_ver == "new" else None
    srv_req_dec, _ = compile_request_decoder(srv_msgs["LookupRequest"], srv_handler)
    srv_resp_enc = compile_response_encoder_for_type(
        srv_msgs["LookupResponse"], srv_resp_type
    )
    srv_st_dec, _ = compile_request_decoder(
        srv_msgs["QueryPrefetchStatusRequest"], module.query_prefetch_status
    )
    srv_st_enc = compile_response_encoder_for_type(
        srv_msgs["QueryPrefetchStatusResponse"], PrefetchStatus
    )
    return _WireCompatClient(
        cli_ver=cli_ver,
        cli_msgs=cli_msgs,
        srv_msgs=srv_msgs,
        module=module,
        cli_req_enc=cli_req_enc,
        cli_resp_dec=cli_resp_dec,
        cli_st_enc=cli_st_enc,
        cli_st_dec=cli_st_dec,
        srv_handler=srv_handler,
        srv_req_dec=srv_req_dec,
        srv_resp_enc=srv_resp_enc,
        srv_st_dec=srv_st_dec,
        srv_st_enc=srv_st_enc,
    )


def test_superseded_inline_lookup_cannot_overwrite_newer_session_record() -> None:
    """Codex V4 BLOCKER 1: pausing old inline lookup A right before committing
    ``record_prefetch_result`` while newer lookup B completes must never let A
    overwrite B's hit count or owners, and A must release only its own locks."""
    storage = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(1))
    module, ctx, base_key = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage
    )
    key_a = replace(base_key, start=0, end=128)
    key_b = replace(base_key, start=0, end=192)
    entered_a = threading.Event()
    resume_a = threading.Event()
    orig_get = ctx.session_manager.get
    a_get_calls = 0

    def paused_get(request_id: str) -> Any:
        nonlocal a_get_calls
        sess = orig_get(request_id)
        if threading.current_thread().name == "lookup-a":
            a_get_calls += 1
            if a_get_calls == 2 and not entered_a.is_set():
                entered_a.set()
                assert resume_a.wait(timeout=5.0)
        return sess

    ctx.session_manager.get = paused_get  # type: ignore[method-assign]
    res_a: list[PrefetchStatus | None] = []
    err_a: list[BaseException] = []

    def run_a() -> None:
        try:
            res_a.append(module.lookup(key_a, tp_size=1, return_status=True))
        except BaseException as exc:
            err_a.append(exc)

    thread_a = threading.Thread(target=run_a, name="lookup-a")
    thread_a.start()
    assert entered_a.wait(timeout=5.0)

    # Restore get() and let newer lookup B hit 3 chunks (192 tokens) inline.
    ctx.session_manager.get = orig_get  # type: ignore[method-assign]
    storage.full_hit_chunks = 3
    assert module.lookup(key_b, tp_size=1, return_status=True) == PrefetchStatus(192)
    sess_after_b = ctx.session_manager.get(base_key.request_id)
    assert sess_after_b is not None and sess_after_b.prefetch_hit_chunks == 3

    resume_a.set()
    thread_a.join(timeout=5.0)
    assert not thread_a.is_alive() and not err_a
    assert res_a == [PrefetchStatus(0)]

    # Session still holds B's 3-chunk hit (192), never overwritten to A's 2 (128).
    sess_final = ctx.session_manager.get(base_key.request_id)
    assert sess_final is not None and sess_final.prefetch_hit_chunks == 3

    # Releasing B's 3 chunks leaves 0 leaked locks (A already released its own 2).
    module.free_lookup_locks(key_b, tp_size=1)
    assert storage.locked_keys == {}


def test_early_status_poll_during_in_flight_inline_lookup_returns_pending() -> None:
    """Codex V4 BLOCKER 3: if a transport error triggers QUERY_PREFETCH_STATUS
    while the server's inline ``lookup()`` is still executing, the server must
    return pending (``restorable_hit_tokens=None``) and deliver the real hit on
    the retry rather than returning 0 and leaking locks."""
    storage = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(4))
    module, _ctx, key = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage
    )
    in_query = threading.Event()
    release_query = threading.Event()

    def pause_once(_handle: PrefetchHandle) -> None:
        if not in_query.is_set():
            in_query.set()
            assert release_query.wait(timeout=5.0)

    storage.query_hook = pause_once
    lookup_out: list[PrefetchStatus | None] = []
    lookup_err: list[BaseException] = []

    def run_lookup() -> None:
        try:
            lookup_out.append(module.lookup(key, tp_size=1, return_status=True))
        except BaseException as exc:
            lookup_err.append(exc)

    t_lookup = threading.Thread(target=run_lookup)
    t_lookup.start()
    assert in_query.wait(timeout=5.0)

    # Early QUERY_PREFETCH_STATUS while inline lookup is still mid-consume -> pending!
    assert module.query_prefetch_status(key.request_id) == PrefetchStatus(
        restorable_hit_tokens=None
    )

    # Early WAIT_PREFETCH_STATUS also waits until lookup publishes its replay!
    wait_out: list[int | None] = []
    t_wait = threading.Thread(
        target=lambda: wait_out.append(
            module.wait_prefetch_status(key.request_id, timeout=5.0)
        )
    )
    t_wait.start()
    time.sleep(0.02)
    assert not wait_out

    release_query.set()
    t_lookup.join(timeout=5.0)
    t_wait.join(timeout=5.0)
    assert not lookup_err
    assert lookup_out == [PrefetchStatus(128)]
    assert wait_out == [128]

    # Second query after replay consumed returns 0; freeing [0, 128) leaves 0 locks.
    assert module.query_prefetch_status(key.request_id) == PrefetchStatus(0)
    module.free_lookup_locks(replace(key, end=128), tp_size=1)
    assert storage.locked_keys == {}


@pytest.mark.parametrize("lose_new_reply", [False, True])
def test_superseded_inline_lookup_returns_zero_and_never_steals_newer_replay(
    lose_new_reply: bool,
) -> None:
    """When superseded inline lookup A aborts mid-consume after newer lookup B
    completed inline, A returns ``PrefetchStatus(0)`` (not ``None``), so A's
    ``LookupState`` resolves to 0 with 0 STATUS RPCs and never steals B's
    one-shot replay or frees B's locks."""
    storage = _StrictLockStorageManager(full_hit_chunks=2, full_owner=L1ManagerId(1))
    module, ctx, base_key = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage
    )
    key_a = replace(base_key, start=0, end=128)
    key_b = replace(base_key, start=0, end=192)
    client_a = _DirectModuleClient(module)
    client_b = _DirectModuleClient(module, defer_lookup_reply=True)
    state_a = LookupState(
        key_a,
        {"s0": client_a},  # type: ignore[dict-item]
        tp_size=1,
        tokens_per_chunk=64,
        timeout=5.0,
        blocking_lookup=False,
    )
    state_b = LookupState(
        key_b,
        {"s0": client_b},  # type: ignore[dict-item]
        tp_size=1,
        tokens_per_chunk=64,
        timeout=5.0,
        blocking_lookup=False,
    )
    entered_a = threading.Event()
    resume_a = threading.Event()
    orig_get = ctx.session_manager.get
    a_calls = 0

    def paused_get(request_id: str) -> Any:
        nonlocal a_calls
        sess = orig_get(request_id)
        if threading.current_thread().name == "state-a":
            a_calls += 1
            if a_calls == 2 and not entered_a.is_set():
                entered_a.set()
                assert resume_a.wait(timeout=5.0)
        return sess

    ctx.session_manager.get = paused_get  # type: ignore[method-assign]
    t_a = threading.Thread(target=state_a.submit, name="state-a")
    t_a.start()
    assert entered_a.wait(timeout=5.0)

    ctx.session_manager.get = orig_get  # type: ignore[method-assign]
    storage.full_hit_chunks = 3
    state_b.submit()

    resume_a.set()
    t_a.join(timeout=5.0)
    assert not t_a.is_alive()
    assert state_a.get_result() == 0
    assert client_a.status_calls == 0

    if lose_new_reply:
        client_b.fail_deferred_lookups(ConnectionError("lost B"))
        assert client_b.status_calls == 1
    else:
        client_b.deliver_deferred_lookups()
        assert client_b.status_calls == 0

    assert state_b.get_result() == 192
    module.free_lookup_locks(key_b, tp_size=1)
    module.end_session(base_key.request_id)
    assert storage.locked_keys == {}


def test_stale_non_inline_consumer_does_not_overwrite_newer_inline_session() -> None:
    """A stale non-inline ``query_prefetch_status`` paused before commit must
    not overwrite the session recorded by a newer inline lookup."""
    storage = _StrictLockStorageManager(
        full_hit_chunks=2, l1_ready=False, full_owner=L1ManagerId(1)
    )
    module, ctx, base_key = _real_lookup_env(
        chunk_size=64, num_chunks=4, storage_manager=storage
    )
    key_a = replace(base_key, start=0, end=128)
    key_b = replace(base_key, start=0, end=192)
    assert module.lookup(key_a, tp_size=1, return_status=True) is None
    storage.complete_pending(module._prefetch_jobs[base_key.request_id].handle)

    entered_poll = threading.Event()
    resume_poll = threading.Event()
    orig_get_or_create = ctx.session_manager.get_or_create

    def paused_get_or_create(request_id: str, hasher: Any = None) -> Any:
        sess = orig_get_or_create(request_id, hasher)
        if threading.current_thread().name == "poll-a" and not entered_poll.is_set():
            entered_poll.set()
            assert resume_poll.wait(timeout=5.0)
        return sess

    ctx.session_manager.get_or_create = paused_get_or_create  # type: ignore[method-assign]
    poll_out: list[PrefetchStatus] = []
    t_poll = threading.Thread(
        target=lambda: poll_out.append(module.query_prefetch_status(key_a.request_id)),
        name="poll-a",
    )
    t_poll.start()
    assert entered_poll.wait(timeout=5.0)

    ctx.session_manager.get_or_create = orig_get_or_create  # type: ignore[method-assign]
    storage.full_hit_chunks = 3
    storage.l1_ready = True
    assert module.lookup(key_b, tp_size=1, return_status=True) == PrefetchStatus(192)

    resume_poll.set()
    t_poll.join(timeout=5.0)
    assert not t_poll.is_alive()
    assert poll_out == [PrefetchStatus(128)]

    sess = ctx.session_manager.get(base_key.request_id)
    assert sess is not None and sess.prefetch_hit_chunks == 3
    module.free_lookup_locks(key_b, tp_size=1, extra_ranges=((0, 128),))
    module.end_session(base_key.request_id)
    assert storage.locked_keys == {}
