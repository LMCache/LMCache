# SPDX-License-Identifier: Apache-2.0
"""An expired lookup must not release a later reader's reservation."""

# Standard
from collections.abc import Iterator
from dataclasses import replace
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import device_ops
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    AttnWindowDesc,
    MemoryLayoutDesc,
    ObjectKey,
    ShardReplicationDesc,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.mp_observability.event import Event as CacheEvent
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.multiprocess.engine_context import LayoutDescEntry
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as transfer
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager
import lmcache.v1.distributed.l1_manager.base as l1_manager_module

LookupFixture = tuple[LookupModule, StorageManager, IPCCacheServerKey, ObjectKey]


def finish_write_and_wait_for_store(
    sm: StorageManager, key: ObjectKey, l1_owners: dict[ObjectKey, int]
) -> None:
    """Commit a chunk and wait until its L2 store has released its read lock."""
    completed = Event()

    def on_event(event: CacheEvent) -> None:
        if event.event_type == EventType.L2_STORE_COMPLETED:
            completed.set()

    with patch.object(get_event_bus(), "publish", side_effect=on_event):
        sm.finish_write([key], l1_owners)
        if sm.l2_adapters():
            assert completed.wait(5), "L2 store did not complete"


@pytest.fixture(params=["L1", "L2"])
def lookup(
    request: pytest.FixtureRequest,
) -> Iterator[LookupFixture]:
    """Real storage, prefetch and session lifecycle; use unpinned CPU allocation."""
    tier, readers = (
        request.param if isinstance(request.param, tuple) else (request.param, 1)
    )
    with (
        patch(
            "lmcache.v1.memory_management._allocate_cpu_memory",
            side_effect=lambda size, *a, **kw: torch.empty(size, dtype=torch.uint8),
        ),
        patch("lmcache.v1.memory_management._free_cpu_memory"),
    ):
        sm = StorageManager(
            StorageManagerConfig(
                l1_manager_config=L1ManagerConfig(
                    memory_config=L1MemoryManagerConfig(
                        size_in_bytes=4096, use_lazy=False, align_bytes=64, shm_name=""
                    ),
                    read_ttl_seconds=1,
                ),
                eviction_config=EvictionConfig(eviction_policy="noop"),
                l2_adapter_config=L2AdaptersConfig(
                    [MockL2AdapterConfig(0.001, 1)] if tier == "L2" else []
                ),
            )
        )
        ctx = MagicMock()
        ctx.chunk_size = 4
        hasher = TokenHasher(chunk_size=4, hash_algorithm="blake3")
        ctx.layout_desc_registry.get_chunk_size.return_value = 4
        ctx.layout_desc_registry.get_token_hasher.return_value = hasher
        ctx.session_manager = SessionManager(hasher, cleanup_interval=None)
        ctx.event_bus.has_subscribers.return_value = False
        layout = MemoryLayoutDesc([torch.Size([4])], [torch.float32])
        registration = LayoutDescEntry(
            model_key=("model", readers),
            chunk_size=4,
            token_hasher=hasher,
            layout_desc=layout,
            ref_count=1,
            attn_desc=AttnWindowDesc([-1], world_size=readers),
            shard_replication_desc=ShardReplicationDesc((readers,), (1,)),
            group_layout_descs={0: layout},
        )
        ctx.layout_desc_registry.get_registration.return_value = registration
        ctx.layout_desc_registry.require_registration.return_value = registration
        ctx.stores_unfull_chunks = False
        ctx.storage_manager = sm
        ctx.get_read_owners.return_value = None
        key = IPCCacheServerKey.from_token_ids(
            model_name="model",
            world_size=readers,
            worker_id=None,
            token_ids=(0, 1, 2, 3),
            start=0,
            end=4,
            request_id="A",
        )
        chunk_hash = hasher.compute_packed_chunk_hashes(key.token_bytes)[0]
        obj_key = ObjectKey(
            chunk_hash, "model", ObjectKey.ComputeKVRank(readers, 0, readers, 0)
        )
        reserved = sm.reserve_write([obj_key], layout)
        assert obj_key in reserved
        finish_write_and_wait_for_store(sm, obj_key, l1_owners_of(reserved))
        if tier == "L2":
            sm.clear()
            assert sm.get_l1_usage()[0] == 0  # Next lookup must reload from L2.
        try:
            yield LookupModule(ctx), sm, key, obj_key
        finally:
            ctx.session_manager.close()
            sm.close()


def start_lookup(module: LookupModule, key: IPCCacheServerKey) -> None:
    """Consume the real prefetch result so cleanup has the acquired lock set."""
    module.lookup(key, 1)
    assert module.wait_prefetch_status(key.request_id, timeout=5) == key.end


def lookup_hasher(module: LookupModule, key: IPCCacheServerKey) -> TokenHasher:
    return module.context.layout_desc_registry.get_token_hasher(
        key.model_name, key.world_size
    )


def seed_prompt(
    lookup: LookupFixture,
) -> tuple[IPCCacheServerKey, list[ObjectKey]]:
    """Extend the fixture's one-chunk prompt to three real cached chunks."""
    module, sm, first, _ = lookup
    key = IPCCacheServerKey.from_token_ids(
        model_name=first.model_name,
        world_size=first.world_size,
        worker_id=None,
        token_ids=list(range(12)),
        start=0,
        end=12,
        request_id=first.request_id,
    )
    hashes = lookup_hasher(module, key).compute_packed_chunk_hashes(key.token_bytes)
    kv_rank = ObjectKey.ComputeKVRank(first.world_size, 0, first.world_size, 0)
    keys = [ObjectKey(h, key.model_name, kv_rank) for h in hashes]
    layout = MemoryLayoutDesc([torch.Size([4])], [torch.float32])
    for obj_key in keys[1:]:
        reserved = sm.reserve_write([obj_key], layout)
        assert obj_key in reserved
        finish_write_and_wait_for_store(sm, obj_key, l1_owners_of(reserved))
    return key, keys


def assert_all_reads_released(sm: StorageManager, keys: list[ObjectKey]) -> None:
    """Verify no read lease remains and clearing reclaims the entire test pool.

    L2-loaded temporary objects may disappear on their final release, before
    an explicit delete. Their deletion count is not a read-ownership contract.

    Args:
        sm: Fixture's real storage manager.
        keys: Every object stored by the test.
    """
    assert sm.unsafe_read(keys) == ([], [])
    sm.clear()
    assert sm.get_l1_usage()[0] == 0


@pytest.mark.parametrize("recreate", [False, True])
def test_expired_lookup_cannot_release_new_reader(lookup, recreate: bool) -> None:
    """The same public-API test fails on the original key-only cleanup."""
    module, sm, old, obj_key = lookup
    start_lookup(module, old)
    time.sleep(1.05)
    if recreate:
        sm.clear()
        layout = MemoryLayoutDesc([torch.Size([4])], [torch.float32])
        reserved = sm.reserve_write([obj_key], layout)
        assert obj_key in reserved
        finish_write_and_wait_for_store(sm, obj_key, l1_owners_of(reserved))
    new = replace(old, request_id="B")
    start_lookup(module, new)
    with patch("lmcache.v1.distributed.storage_manager.publish_call_event") as trace:
        module.free_lookup_locks(old, 1)
    sm.clear()
    with sm.read_prefetched_results([obj_key]) as objects:
        assert objects is not None, "old cleanup released the new reader's lock"
    trace.assert_not_called()  # A rejected release must not be replayed.
    module.free_lookup_locks(new, 1)
    sm.clear()
    with sm.read_prefetched_results([obj_key]) as objects:
        assert objects is None, "normal cleanup leaked the new reader's lock"


@pytest.mark.parametrize("lookup", [("L1", 2), ("L2", 2)], indirect=True)
def test_shared_readers_and_legacy_completion(lookup) -> None:
    """Live lookups share a count; individual worker completion stays key-only."""
    module, sm, old, obj_key = lookup
    start_lookup(module, old)
    new = replace(old, request_id="B")
    start_lookup(module, new)
    module.free_lookup_locks(old, 1)
    sm.finish_read_prefetched([obj_key])
    sm.clear()
    with sm.read_prefetched_results([obj_key]) as objects:
        assert objects is not None
    sm.finish_read_prefetched([obj_key])
    sm.clear()
    with sm.read_prefetched_results([obj_key]) as objects:
        assert objects is None


def test_removed_session_cannot_release_another_reader(lookup) -> None:
    """Missing session metadata is not permission to release by key alone."""
    module, sm, old, obj_key = lookup
    start_lookup(module, old)
    module.free_lookup_locks(old, 1)
    module.end_session(old.request_id)
    new = replace(old, request_id="B")
    start_lookup(module, new)
    module.free_lookup_locks(old, 1)
    sm.clear()
    with sm.read_prefetched_results([obj_key]) as objects:
        assert objects is not None
    module.free_lookup_locks(new, 1)


@pytest.fixture
def retriever(lookup, monkeypatch: pytest.MonkeyPatch):
    """Use real lookup storage with only the device stream/backend simulated."""
    lookup_module, sm, key, obj_key = lookup
    ctx = lookup_module.context
    ctx.resolve_obj_keys.return_value = [[obj_key]]
    cache = MagicMock()
    cache.calculate_num_blocks.return_value = 1
    cache.kv_layer_groups_manager = SimpleNamespace(
        num_object_groups=1,
        num_kernel_groups=1,
        get_attn_desc=lambda: AttnWindowDesc([-1]),
    )
    backend = MagicMock()
    monkeypatch.setattr(transfer.DeviceHostFuncDispatcher, "start", lambda self: None)
    monkeypatch.setattr(device_ops, "drain_recorded_completions", lambda: [])
    module = LMCacheDrivenTransferModule(ctx)
    entry = transfer.ContextEntry(
        world_size=1,
        cache_context=cache,
        model_name="model",
        event_backend=backend,
        token_hasher=lookup_hasher(lookup_module, key),
    )
    monkeypatch.setattr(
        module, "get_and_touch_context_entry", MagicMock(return_value=entry)
    )
    pending = []

    def submit(_stream, kind, payload):
        if kind == "finish_read_transfer":
            pending.append(payload)

    monkeypatch.setattr(transfer, "torch_dev", MagicMock())
    monkeypatch.setattr(
        transfer, "downsample_and_stage_block_ids", lambda _cache, ids: ids
    )
    monkeypatch.setattr(transfer, "submit_callback_to_stream", submit)
    monkeypatch.setattr(l1_manager_module, "monotonic", lambda: 1.0)
    yield module, cache, backend, pending
    for receipt in pending:
        sm.finish_read_transfer(receipt)
    module.close()


@pytest.mark.parametrize("free_copy", [True, False])
def test_free_and_transfer_complete_only_their_own_same_generation_reads(
    lookup, retriever, free_copy: bool
) -> None:
    """FREE(A) plus completion(A) cannot remove B, and FREE(B) must not leak A."""
    lookup_module, sm, key, obj_key = lookup
    module, _cache, _backend, pending = retriever
    peer = replace(key, request_id="B")
    start_lookup(lookup_module, key)
    start_lookup(lookup_module, peer)
    assert module.retrieve(replace(key, worker_id=0), 11, [[0]], b"event").result(
        timeout=3
    )[1]
    lookup_module.free_lookup_locks(key if free_copy else peer, 1)
    lookup_module.free_lookup_locks(key if free_copy else peer, 1)
    assert sm.delete_l1_keys([obj_key]) == (0, 1)
    receipt = pending.pop()
    sm.finish_read_transfer(receipt)
    sm.finish_read_transfer(receipt)
    if free_copy:
        assert sm.delete_l1_keys([obj_key]) == (0, 1)
        lookup_module.free_lookup_locks(peer, 1)
    assert sm.unsafe_read([obj_key]) == ([], [])
    sm.clear()
    assert sm.get_l1_usage()[0] == 0


def test_free_wins_before_retrieve_without_reading_peer(lookup, retriever) -> None:
    lookup_module, sm, key, obj_key = lookup
    module, cache, _backend, _pending = retriever
    peer = replace(key, request_id="B")
    start_lookup(lookup_module, key)
    start_lookup(lookup_module, peer)
    lookup_module.free_lookup_locks(key, 1)
    assert not module.retrieve(replace(key, worker_id=0), 11, [[0]], b"event").result(
        timeout=3
    )[1]
    cache.transfer_object_group.assert_not_called()
    assert sm.delete_l1_keys([obj_key]) == (0, 1)
    lookup_module.free_lookup_locks(peer, 1)
    assert sm.unsafe_read([obj_key]) == ([], [])
    sm.clear()
    assert sm.get_l1_usage()[0] == 0


@pytest.mark.parametrize("lookup", [("L1", 3), ("L2", 3)], indirect=True)
def test_mla_workers_failure_and_free_share_one_ownership_ledger(
    lookup, retriever
) -> None:
    """Missing registration leaves shares for FREE; live copies keep their pin."""
    lookup_module, sm, original, obj_key = lookup
    module, _cache, _backend, pending = retriever
    key = original
    peer = replace(original, request_id="B")
    start_lookup(lookup_module, key)
    start_lookup(lookup_module, peer)
    worker = replace(key, worker_id=0)
    assert module.retrieve(worker, 11, [[0]], b"event").result(timeout=3)[1]
    assert not module.retrieve(worker, 11, [[0]], b"event").result(timeout=3)[1]
    entry = module.get_and_touch_context_entry.return_value
    module.get_and_touch_context_entry.return_value = None
    assert module.retrieve(worker, 12, [[0]], b"event").result(timeout=3) == (
        b"",
        False,
    )
    assert module.retrieve(worker, 12, [[0]], b"event").result(timeout=3) == (
        b"",
        False,
    )
    module.get_and_touch_context_entry.return_value = entry
    lookup_module.free_lookup_locks(key, 3)
    sm.finish_read_transfer(pending.pop())
    assert sm.delete_l1_keys([obj_key]) == (0, 1)
    lookup_module.free_lookup_locks(peer, 1)
    assert sm.unsafe_read([obj_key]) == ([], [])
    sm.clear()
    assert sm.get_l1_usage()[0] == 0


@pytest.mark.parametrize("failure_stage", ["event", "callback"])
def test_failed_completion_publication_drains_before_unpin(
    lookup, retriever, monkeypatch: pytest.MonkeyPatch, failure_stage: str
) -> None:
    """Even after FREE, the source stays resident until fallback sync completes."""
    lookup_module, sm, key, obj_key = lookup
    module, cache, backend, _pending = retriever
    start_lookup(lookup_module, key)

    def synchronize():
        monkeypatch.setattr(l1_manager_module, "monotonic", lambda: 1000.0)
        lookup_module.free_lookup_locks(key, 1)
        assert sm.delete_l1_keys([obj_key]) == (0, 1)

    cache.stream.synchronize.side_effect = synchronize
    if failure_stage == "event":
        backend.record_event.side_effect = RuntimeError("publication failed")
    else:
        original_submit = transfer.submit_callback_to_stream

        def submit(stream, kind, payload):
            if kind == "finish_read_transfer":
                raise RuntimeError("publication failed")
            original_submit(stream, kind, payload)

        monkeypatch.setattr(transfer, "submit_callback_to_stream", submit)
    with pytest.raises(RuntimeError, match="publication failed"):
        module.retrieve(replace(key, worker_id=0), 11, [[0]], b"event").result(
            timeout=3
        )
    cache.stream.synchronize.assert_called_once()
    assert sm.unsafe_read([obj_key]) == ([], [])
    sm.clear()
    assert sm.get_l1_usage()[0] == 0


def test_failed_sync_preserves_source_until_copy_is_known_complete(
    lookup, retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    lookup_module, sm, key, obj_key = lookup
    module, cache, _backend, _pending = retriever
    start_lookup(lookup_module, key)
    attempted = []

    def submit(_stream, kind, payload):
        if kind == "finish_read_transfer":
            attempted.append(payload)
            raise RuntimeError("publication failed")

    monkeypatch.setattr(transfer, "submit_callback_to_stream", submit)
    cache.stream.synchronize.side_effect = RuntimeError("sync failed")
    with pytest.raises(RuntimeError, match="sync failed"):
        module.retrieve(replace(key, worker_id=0), 11, [[0]], b"event").result(
            timeout=3
        )
    monkeypatch.setattr(l1_manager_module, "monotonic", lambda: 1000.0)
    lookup_module.free_lookup_locks(key, 1)
    assert sm.delete_l1_keys([obj_key]) == (0, 1)
    # The fake copy is now quiescent; production must not assume this after failure.
    sm.finish_read_transfer(attempted.pop())
    assert sm.unsafe_read([obj_key]) == ([], [])
    sm.clear()
    assert sm.get_l1_usage()[0] == 0


def test_failed_original_pin_retires_claim_without_releasing_new_reader(
    lookup, retriever, monkeypatch: pytest.MonkeyPatch
) -> None:
    lookup_module, sm, key, obj_key = lookup
    module, cache, _backend, pending = retriever
    start_lookup(lookup_module, key)
    monkeypatch.setattr(l1_manager_module, "monotonic", lambda: 1000.0)
    peer = replace(key, request_id="B")
    start_lookup(lookup_module, peer)
    assert not module.retrieve(replace(key, worker_id=0), 11, [[0]], b"event").result(
        timeout=3
    )[1]
    cache.transfer_object_group.assert_not_called()
    lookup_module.free_lookup_locks(key, 1)
    sm.finish_read_transfer(pending.pop())
    assert sm.delete_l1_keys([obj_key]) == (0, 1)
    lookup_module.free_lookup_locks(peer, 1)
    assert sm.unsafe_read([obj_key]) == ([], [])
    sm.clear()
    assert sm.get_l1_usage()[0] == 0


def test_transfer_receipt_survives_session_removal(lookup, retriever) -> None:
    lookup_module, sm, key, obj_key = lookup
    module, _cache, _backend, pending = retriever
    start_lookup(lookup_module, key)
    assert module.retrieve(replace(key, worker_id=0), 11, [[0]], b"event").result(
        timeout=3
    )[1]
    lookup_module.end_session(key.request_id)
    assert sm.delete_l1_keys([obj_key]) == (0, 1)
    sm.finish_read_transfer(pending.pop())
    assert sm.unsafe_read([obj_key]) == ([], [])
    sm.clear()
    assert sm.get_l1_usage()[0] == 0


@pytest.mark.parametrize("prefix_missing", [False, True])
def test_apc_retry_releases_the_original_tail(
    lookup: LookupFixture, prefix_missing: bool
) -> None:
    """A shorter full retry must not lose the earlier APC tail's reservation."""
    module, sm, _, _ = lookup
    key, keys = seed_prompt(lookup)
    module.lookup(replace(key, start=4), 1)
    assert module.wait_prefetch_status(key.request_id, timeout=5) == 12
    if prefix_missing:
        assert sm.delete_l1_keys(keys[:1])[1] == 0
        for _descriptor, adapter in sm.l2_adapters():
            adapter.delete(keys[:1])
    module.lookup(key, 1)
    hit = module.wait_prefetch_status(key.request_id, timeout=5)
    assert hit == (0 if prefix_missing else 12)
    module.free_lookup_locks(replace(key, end=hit), 1, ((4, 12),))
    assert_all_reads_released(sm, keys)


def test_repeated_apc_cleanup_cannot_release_peer(lookup: LookupFixture) -> None:
    """The same old range is one reservation, even across repeated FREE calls."""
    module, sm, _, _ = lookup
    key, keys = seed_prompt(lookup)
    for request in (replace(key, start=4), key):
        module.lookup(request, 1)
        assert module.wait_prefetch_status(request.request_id, timeout=5) == 12
    peer = replace(key, request_id="peer")
    module.lookup(peer, 1)
    assert module.wait_prefetch_status(peer.request_id, timeout=5) == 12
    module.free_lookup_locks(key, 1, ((4, 12),))
    module.free_lookup_locks(replace(key, end=0), 1, ((4, 12),))
    assert sm.delete_l1_keys(keys) == (0, 3)
    module.free_lookup_locks(peer, 1)
    assert_all_reads_released(sm, keys)


@pytest.mark.parametrize("complete_before_retry", [False, True])
@pytest.mark.parametrize("lookup", [("L1", 2), ("L2", 2)], indirect=True)
def test_apc_snapshot_excludes_claimed_worker_reads(
    lookup: LookupFixture, retriever, complete_before_retry: bool
) -> None:
    """Old APC cleanup cannot reclaim a share already owned by a transfer."""
    module, sm, _, _ = lookup
    transfer_module, _cache, _backend, pending = retriever
    original, keys = seed_prompt(lookup)
    key = original
    old = replace(key, start=4)
    module.lookup(old, 2)
    assert module.wait_prefetch_status(old.request_id, timeout=5) == 12
    worker = replace(old, worker_id=0, end=8)
    with patch.object(module.context, "resolve_obj_keys", return_value=[[keys[1]]]):
        assert transfer_module.retrieve(worker, 11, [[0]], b"event").result(timeout=3)[
            1
        ]
    receipt = pending.pop()
    if complete_before_retry:
        sm.finish_read_transfer(receipt)

    module.lookup(key, 2)
    assert module.wait_prefetch_status(key.request_id, timeout=5) == 12
    peer = replace(key, request_id="peer")
    module.lookup(peer, 1)
    assert module.wait_prefetch_status(peer.request_id, timeout=5) == 12
    module.free_lookup_locks(key, 2, ((4, 12),))
    module.free_lookup_locks(replace(key, end=0), 2, ((4, 12),))
    if not complete_before_retry:
        sm.finish_read_transfer(receipt)
    assert sm.delete_l1_keys(keys) == (0, 3)
    module.free_lookup_locks(peer, 1)
    assert_all_reads_released(sm, keys)


def test_replay_tail_free_without_an_abandoned_attempt(lookup: LookupFixture) -> None:
    """A current full-prompt replay tail needs no old APC reservation."""
    module, sm, _, _ = lookup
    key, keys = seed_prompt(lookup)
    module.lookup(key, 1)
    assert module.wait_prefetch_status(key.request_id, timeout=5) == 12
    module.free_lookup_locks(replace(key, start=8), 1)
    assert sm.delete_l1_keys(keys[2:]) == (1, 0)
    module.free_lookup_locks(replace(key, end=8), 1)
    assert_all_reads_released(sm, keys)


def test_pending_apc_cleanup_declines_replacement_without_losing_locks(
    lookup: LookupFixture,
) -> None:
    """A bounded reservation slot declines work without returning an old hit."""
    module, sm, _, _ = lookup
    key, keys = seed_prompt(lookup)
    for request in (replace(key, start=4), key):
        module.lookup(request, 1)
        assert module.wait_prefetch_status(request.request_id, timeout=5) == 12
    module.lookup(key, 1)
    assert module.wait_prefetch_status(key.request_id, timeout=5) == 0
    assert module.query_prefetch_status(key.request_id) == 0
    module.free_lookup_locks(key, 1, ((4, 12),))
    assert_all_reads_released(sm, keys)


def test_apc_resolution_failure_does_not_consume_the_reservation(
    lookup: LookupFixture,
) -> None:
    """Resolving object keys must succeed before cleanup is claimed."""
    module, sm, _, _ = lookup
    key, keys = seed_prompt(lookup)
    for request in (replace(key, start=4), key):
        module.lookup(request, 1)
        assert module.wait_prefetch_status(request.request_id, timeout=5) == 12
    module.free_lookup_locks(key, 1)
    with patch.object(
        lookup_hasher(module, key),
        "compute_packed_chunk_hashes",
        side_effect=ValueError("resolution failed"),
    ):
        with pytest.raises(ValueError, match="resolution failed"):
            module.free_lookup_locks(replace(key, end=0), 1, ((4, 12),))
    module.free_lookup_locks(replace(key, end=0), 1, ((4, 12),))
    assert_all_reads_released(sm, keys)


def test_partial_apc_release_cannot_be_retried_against_a_peer(
    lookup: LookupFixture,
) -> None:
    """An unknown partial release must not grant a second decrement."""
    module, sm, _, _ = lookup
    key, keys = seed_prompt(lookup)
    for request in (replace(key, start=4), key):
        module.lookup(request, 1)
        assert module.wait_prefetch_status(request.request_id, timeout=5) == 12
    peer = replace(key, request_id="peer")
    module.lookup(peer, 1)
    assert module.wait_prefetch_status(peer.request_id, timeout=5) == 12
    module.free_lookup_locks(key, 1)
    release = sm.finish_read_prefetched

    def partially_release(
        objects: list[ObjectKey],
        *,
        read_locks: int = 1,
        l1_owners: dict[ObjectKey, int] | None = None,
        read_generations: dict[ObjectKey, int] | None = None,
    ) -> None:
        release(
            objects[:1],
            read_locks=read_locks,
            l1_owners=l1_owners,
            read_generations=read_generations,
        )
        raise RuntimeError("release outcome unknown")

    with patch.object(sm, "finish_read_prefetched", side_effect=partially_release):
        with pytest.raises(RuntimeError, match="release outcome unknown"):
            module.free_lookup_locks(replace(key, end=0), 1, ((4, 12),))
    module.free_lookup_locks(replace(key, end=0), 1, ((4, 12),))
    assert sm.delete_l1_keys(keys) == (0, 3)
    module.free_lookup_locks(peer, 1)
    assert sm.unsafe_read(keys[:2]) == ([], [])
    sm.clear()
    assert sm.delete_l1_keys(keys[2:]) == (0, 1)  # Unknown remainder awaits TTL.
