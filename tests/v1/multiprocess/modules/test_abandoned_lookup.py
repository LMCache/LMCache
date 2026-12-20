# SPDX-License-Identifier: Apache-2.0
"""Tests for a lookup whose request ends before the engine asks for its
result: its prefetch task is abandoned when the session is destroyed."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from dataclasses import replace
from typing import Callable
from unittest.mock import MagicMock, patch
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    L1ManagerId,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchHandle,
    PrefetchResult,
    ShardReplicationDesc,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescRegistry,
    MPCacheServerContext,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import Session, SessionManager
from tests.v1.distributed.utils import delete_l1_keys, wait_until

REQUEST_ID = "req-abandoned"
CHUNK_SIZE = 256
NUM_CHUNKS = 3
OWNERS = {
    ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(i), model_name="m", kv_rank=0
    ): L1ManagerId(11)
    for i in range(2)
}


def _lookup_key(end: int = NUM_CHUNKS * CHUNK_SIZE) -> IPCCacheServerKey:
    """Build a lookup for the same request, optionally shortened to a prefix."""
    return IPCCacheServerKey.from_token_ids(
        "m", 1, None, tuple(range(NUM_CHUNKS * CHUNK_SIZE)), 0, end, REQUEST_ID
    )


def _module_with_unconsumed_lookup(
    session_ttl: float = 600.0,
) -> tuple[LookupModule, MagicMock]:
    """Send one LOOKUP through a lookup module and leave its result unqueried.

    Returns:
        The module and its context: a mock, except for a real session manager.
    """
    token_hasher = TokenHasher(chunk_size=CHUNK_SIZE)
    ctx = MagicMock()
    ctx.event_bus.has_subscribers.return_value = False
    ctx.layout_desc_registry = LayoutDescRegistry()
    ctx.layout_desc_registry.register(
        "m", 1, MemoryLayoutDesc([], []), CHUNK_SIZE, "blake3"
    )
    ctx.session_manager = SessionManager(
        token_hasher, ttl=session_ttl, cleanup_interval=None
    )
    ctx.storage_manager.submit_prefetch_task.return_value = PrefetchHandle(
        prefetch_request_id=7,
        external_request_id=REQUEST_ID,
        total_requested_keys=NUM_CHUNKS,
        submit_time=0.0,
    )
    module = LookupModule(ctx)
    module.lookup(_lookup_key(), 1)
    return module, ctx


def _end_session(module: LookupModule, ctx: MagicMock) -> None:
    module.end_session(REQUEST_ID)


def _expire_session(module: LookupModule, ctx: MagicMock) -> None:
    assert ctx.session_manager.cleanup_expired() == 1


@contextmanager
def _one_chunk_cache(
    read_ttl: int = 60,
) -> Iterator[
    tuple[MPCacheServerContext, LookupModule, IPCCacheServerKey, list[ObjectKey]]
]:
    """Seed one real L1 hit so eviction can detect missing or extra releases."""
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            L1MemoryManagerConfig(size_in_bytes=1 << 20, use_lazy=False, shm_name=""),
            read_ttl_seconds=read_ttl,
        ),
        eviction_config=EvictionConfig("noop"),
    )
    layout = MemoryLayoutDesc([torch.Size([1024])], [torch.float32])
    key = _lookup_key(CHUNK_SIZE)
    with (
        closing(MPCacheServerContext(config, chunk_size=CHUNK_SIZE)) as ctx,
        closing(LookupModule(ctx)) as module,
    ):
        ctx.layout_desc_registry.register("m", 1, layout, CHUNK_SIZE, "blake3")
        hashes = ctx.default_token_hasher.compute_packed_chunk_hashes(
            key.token_bytes, end=key.end
        )
        (keys,) = ipc_key_to_object_keys(
            key, hashes, [0], DEFAULT_SHARD_REPLICATION_DESC
        )
        storage = ctx.storage_manager
        reserved, owners = storage.reserve_write(keys, layout)
        storage.finish_write(list(reserved), owners)
        yield ctx, module, key, keys


@pytest.mark.parametrize(
    ("polling", "expired"),
    [(False, False), (True, False), (True, True)],
    ids=["unpolled", "during_wait", "during_wait_after_read_ttl"],
)
def test_replacing_unconsumed_lookup_releases_only_the_old_read_lock(
    polling: bool,
    expired: bool,
) -> None:
    """A retry keeps its own hit locked until END_SESSION, then permits eviction."""
    with _one_chunk_cache(1 if expired else 60) as (ctx, module, key, keys):
        storage = ctx.storage_manager

        module.lookup(key, 1)
        if polling:
            query = storage.query_prefetch_status

            def replace_during_query(handle: PrefetchHandle) -> PrefetchResult | None:
                result = query(handle)
                if expired:
                    manager = storage.l1_managers()[0]
                    assert wait_until(lambda: manager.is_key_evictable(keys[0]))
                with ThreadPoolExecutor(1) as pool:
                    pool.submit(module.lookup, key, 1).result(timeout=5)
                return result

            with patch.object(
                storage, "query_prefetch_status", side_effect=replace_during_query
            ):
                assert module.wait_prefetch_status(REQUEST_ID, timeout=1) == 0
        else:
            module.lookup(key, 1)
        assert delete_l1_keys(storage, keys) == (0, 1)
        module.end_session(REQUEST_ID)

        assert delete_l1_keys(storage, keys) == (1, 0)
        assert (
            storage.report_status()["prefetch_controller"]["completed_results_count"]
            == 0
        )


def test_release_during_poll_waits_for_the_lock_record() -> None:
    """FREE racing a poll that took the result must still release the hit."""
    with _one_chunk_cache() as (ctx, module, key, keys), ThreadPoolExecutor(2) as pool:
        storage = ctx.storage_manager
        query = storage.query_prefetch_status
        taken = threading.Event()
        resume = threading.Event()

        def pause_after_query(handle: PrefetchHandle) -> PrefetchResult | None:
            result = query(handle)
            if result is not None:
                taken.set()
                assert resume.wait(5)
            return result

        module.lookup(key, 1)
        with patch.object(
            storage, "query_prefetch_status", side_effect=pause_after_query
        ):
            poll = pool.submit(module.query_prefetch_status, REQUEST_ID)
            assert taken.wait(5)
            release = pool.submit(module.free_lookup_locks, key, 1)
            wait([release], timeout=0.2)
            resume.set()
            assert poll.result(timeout=5).restorable_hit_tokens == CHUNK_SIZE
            release.result(timeout=5)
        assert delete_l1_keys(storage, keys) == (1, 0)


def test_late_free_does_not_consume_another_sessions_lookup() -> None:
    """A FREE already resolving a session cannot claim its successor's job."""
    with _one_chunk_cache() as (ctx, module, key, keys):
        module.lookup(key, 1)
        manager = ctx.session_manager
        get_session = manager.get
        previous = get_session(REQUEST_ID)

        def reuse_after_get(request_id: str) -> Session | None:
            original = get_session(request_id)
            if original is previous:
                module.end_session(request_id)
                module.lookup(key, 1)
            return original

        with patch.object(manager, "get", side_effect=reuse_after_get):
            module.free_lookup_locks(key, 1)

        assert module.wait_prefetch_status(REQUEST_ID, timeout=1) == CHUNK_SIZE
        module.free_lookup_locks(key, 1)
        assert delete_l1_keys(ctx.storage_manager, keys) == (1, 0)


def test_free_during_retry_preserves_the_newly_consumed_hit() -> None:
    """FREE resolving an old job must not use a retry's lock record."""
    with _one_chunk_cache() as (ctx, module, key, keys):
        storage = ctx.storage_manager
        query = storage.query_prefetch_status

        def retry_after_query(handle: PrefetchHandle) -> PrefetchResult | None:
            result = query(handle)
            with patch.object(storage, "query_prefetch_status", query):
                module.lookup(key, 1)
                assert module.wait_prefetch_status(REQUEST_ID, timeout=1) == CHUNK_SIZE
            return result

        module.lookup(key, 1)
        with patch.object(
            storage, "query_prefetch_status", side_effect=retry_after_query
        ):
            module.free_lookup_locks(key, 1)

        assert delete_l1_keys(storage, keys) == (0, 1)
        module.free_lookup_locks(key, 1)
        assert delete_l1_keys(storage, keys) == (1, 0)


def test_failed_tail_probe_releases_already_consumed_full_chunks() -> None:
    """An invalid tail hint must not strand the prefix's already acquired locks."""
    with _one_chunk_cache() as (ctx, module, key, keys):
        bad_hint = {"lmcache.hint.unfull_chunk_grid": "invalid"}
        module.lookup(replace(key, request_configs=bad_hint), 1)
        with pytest.raises(ValueError):
            module.query_prefetch_status(REQUEST_ID)
        assert delete_l1_keys(ctx.storage_manager, keys) == (1, 0)
        assert module.report_status()["active_prefetch_jobs"] == 0


def test_retry_preserves_locks_already_handed_to_the_engine() -> None:
    """Only the engine can release a consumed lookup, even after a retry."""
    with _one_chunk_cache() as (ctx, module, key, keys):
        module.lookup(key, 1)
        assert module.wait_prefetch_status(REQUEST_ID, timeout=1) == CHUNK_SIZE
        module.lookup(key, 1)
        module.end_session(REQUEST_ID)
        assert delete_l1_keys(ctx.storage_manager, keys) == (0, 1)
        ctx.storage_manager.finish_read(keys)
        assert delete_l1_keys(ctx.storage_manager, keys) == (1, 0)


def test_session_ending_during_hashing_skips_submission() -> None:
    """A session already gone at the post-hash check cannot start a new load."""
    module, ctx = _module_with_unconsumed_lookup()
    ctx.storage_manager.submit_prefetch_task.reset_mock()

    def end_after_hashing(event: EventType) -> bool:
        if event == EventType.MP_LOOKUP:
            module.end_session(REQUEST_ID)
        return False

    ctx.event_bus.has_subscribers.side_effect = end_after_hashing
    module.lookup(_lookup_key(), 1)
    ctx.storage_manager.submit_prefetch_task.assert_not_called()


def test_end_session_during_submission_abandons_the_late_handle() -> None:
    """A task accepted after session removal must not become an orphan."""
    module, ctx = _module_with_unconsumed_lookup()
    late_handle = PrefetchHandle(8, REQUEST_ID, NUM_CHUNKS, 0.0)

    def end_request(*args: object, **kwargs: object) -> PrefetchHandle:
        with ThreadPoolExecutor(1) as pool:
            pool.submit(module.end_session, REQUEST_ID).result(timeout=5)
        return late_handle

    ctx.storage_manager.submit_prefetch_task.side_effect = end_request
    module.lookup(_lookup_key(), 1)
    assert module.report_status()["active_prefetch_jobs"] == 0
    ctx.storage_manager.abandon_prefetch_task.assert_called_with(late_handle)


def test_late_submission_does_not_replace_a_newer_lookup() -> None:
    """Keep the latest lookup even if the first submit returns last."""
    module, ctx = _module_with_unconsumed_lookup()
    earlier = PrefetchHandle(8, REQUEST_ID, NUM_CHUNKS, 0.0)
    later = PrefetchHandle(9, REQUEST_ID, NUM_CHUNKS, 0.0)
    key = _lookup_key()

    def retry(*args: object, **kwargs: object) -> PrefetchHandle:
        ctx.storage_manager.submit_prefetch_task.side_effect = None
        ctx.storage_manager.submit_prefetch_task.return_value = later
        with ThreadPoolExecutor(1) as pool:
            pool.submit(module.lookup, key, 1).result(timeout=5)
        return earlier

    ctx.storage_manager.submit_prefetch_task.side_effect = retry
    module.lookup(key, 1)
    ctx.storage_manager.abandon_prefetch_task.assert_called_with(earlier)
    module.end_session(REQUEST_ID)
    ctx.storage_manager.abandon_prefetch_task.assert_called_with(later)


def test_delayed_session_cleanup_preserves_a_reused_request_id() -> None:
    """A destroy listener for an older session cannot take a newer job."""
    module, ctx = _module_with_unconsumed_lookup()

    def reuse_request_id(session: object) -> None:
        module.lookup(_lookup_key(), 1)

    ctx.session_manager.destroy_listeners.insert(0, reuse_request_id)
    module.end_session(REQUEST_ID)
    assert module.report_status()["active_prefetch_jobs"] == 1
    ctx.session_manager.destroy_listeners.remove(reuse_request_id)
    module.end_session(REQUEST_ID)


def test_late_poll_does_not_recreate_an_ended_session() -> None:
    """A poll between session removal and its destroy listener returns a miss."""
    module, ctx = _module_with_unconsumed_lookup()
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[Bitmap(NUM_CHUNKS, 2)],
        l1_hit_cells=[Bitmap(NUM_CHUNKS, 2)],
        l2_hit_cells=[Bitmap(NUM_CHUNKS)],
        l1_owners=OWNERS,
    )
    hits: list[int | None] = []

    def poll(session: object) -> None:
        hits.append(module.query_prefetch_status(REQUEST_ID).restorable_hit_tokens)

    ctx.session_manager.destroy_listeners.insert(0, poll)
    module.end_session(REQUEST_ID)
    assert hits == [0]
    assert ctx.session_manager.active_count() == 0


def test_pending_poll_reports_a_miss_when_its_session_ends() -> None:
    """An in-flight poll must see removal even before its destroy listener runs."""
    module, ctx = _module_with_unconsumed_lookup()
    removed = threading.Event()
    resume = threading.Event()

    def delay_cleanup(session: Session) -> None:
        removed.set()
        resume.wait(5)

    with ThreadPoolExecutor(1) as pool:

        def end_during_query(handle: PrefetchHandle) -> None:
            pool.submit(module.end_session, REQUEST_ID)
            assert removed.wait(5)

        ctx.session_manager.destroy_listeners.insert(0, delay_cleanup)
        ctx.storage_manager.query_prefetch_status.side_effect = end_during_query
        try:
            assert module.query_prefetch_status(REQUEST_ID).restorable_hit_tokens == 0
        finally:
            resume.set()


def test_finishing_a_poll_does_not_remove_a_replacement_lookup() -> None:
    """A new lookup can arrive while the old result is being reported."""
    module, ctx = _module_with_unconsumed_lookup()
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[Bitmap(NUM_CHUNKS)],
        l1_hit_cells=[Bitmap(NUM_CHUNKS)],
        l2_hit_cells=[Bitmap(NUM_CHUNKS)],
    )

    def retry(event: Event) -> None:
        if event.event_type == EventType.MP_LOOKUP_PREFETCH_END:
            with ThreadPoolExecutor(1) as pool:
                pool.submit(module.lookup, _lookup_key(), 1).result(timeout=5)

    ctx.event_bus.publish.side_effect = retry
    assert module.query_prefetch_status(REQUEST_ID).restorable_hit_tokens == 0
    assert module.report_status()["active_prefetch_jobs"] == 1
    module.end_session(REQUEST_ID)


def test_first_store_does_not_reset_a_concurrent_lookup() -> None:
    """A STORE resolving its first key must preserve a concurrent poll's locks."""
    with _one_chunk_cache() as (ctx, module, key, keys):
        hasher = ctx.layout_desc_registry.get_token_hasher("m", 1)
        store_key = replace(_lookup_key(2 * CHUNK_SIZE), start=CHUNK_SIZE)

        def lookup_during_store() -> IPCCacheServerKey:
            with ThreadPoolExecutor(1) as pool:
                pool.submit(module.lookup, key, 1).result(timeout=5)
            assert module.wait_prefetch_status(REQUEST_ID, timeout=1) == CHUNK_SIZE
            return store_key

        with patch.object(
            IPCCacheServerKey, "no_worker_id_version", side_effect=lookup_during_store
        ):
            ctx.resolve_obj_keys(replace(store_key, worker_id=0), [0], hasher)

        assert delete_l1_keys(ctx.storage_manager, keys) == (0, 1)
        module.free_lookup_locks(key, 1)
        assert delete_l1_keys(ctx.storage_manager, keys) == (1, 0)


def test_free_before_registration_has_no_locks_to_release() -> None:
    """A failed lookup before registration can be explicitly released."""
    ctx = MagicMock()
    ctx.default_token_hasher = TokenHasher(CHUNK_SIZE)
    ctx.session_manager = SessionManager(
        ctx.default_token_hasher, cleanup_interval=None
    )
    ctx.layout_desc_registry = LayoutDescRegistry()
    with closing(LookupModule(ctx)) as module:
        module.lookup(_lookup_key(), 1)
        module.free_lookup_locks(_lookup_key(), 1)
        ctx.storage_manager.finish_read.assert_not_called()
        module.end_session(REQUEST_ID)


def test_store_after_registration_uses_registered_chunk_size() -> None:
    """The first STORE after an unregistered miss may use larger chunks."""
    ctx = MagicMock()
    ctx.default_token_hasher = TokenHasher(CHUNK_SIZE)
    ctx.session_manager = SessionManager(
        ctx.default_token_hasher, cleanup_interval=None
    )
    ctx.layout_desc_registry = LayoutDescRegistry()
    ctx.event_bus.has_subscribers.return_value = False
    key = _lookup_key(2 * CHUNK_SIZE)
    with closing(LookupModule(ctx)) as module:
        module.lookup(key, 1)
        ctx.layout_desc_registry.register(
            "m", 1, MemoryLayoutDesc([], []), 2 * CHUNK_SIZE, "blake3"
        )
        hasher = ctx.layout_desc_registry.get_token_hasher("m", 1)
        (keys,) = MPCacheServerContext.resolve_obj_keys(
            ctx, replace(key, worker_id=0), [0], hasher
        )
        assert [k.chunk_hash for k in keys] == hasher.compute_packed_chunk_hashes(
            key.token_bytes, end=key.end
        )
        module.end_session(REQUEST_ID)
        ctx.storage_manager.touch_cached_keys.assert_called_once_with(keys)


def test_retry_after_registration_uses_registered_chunk_size() -> None:
    """A miss before registration must not bind later work to the default size."""
    ctx = MagicMock()
    ctx.default_token_hasher = TokenHasher(2 * CHUNK_SIZE)
    ctx.session_manager = SessionManager(
        ctx.default_token_hasher, cleanup_interval=None
    )
    ctx.layout_desc_registry = LayoutDescRegistry()
    ctx.event_bus.has_subscribers.return_value = False
    with closing(LookupModule(ctx)) as module:
        module.lookup(_lookup_key(), 1)
        ctx.layout_desc_registry.register(
            "m", 1, MemoryLayoutDesc([], []), CHUNK_SIZE, "blake3"
        )
        module.lookup(_lookup_key(), 1)
        session = ctx.session_manager.get(REQUEST_ID)
        assert session is not None
        assert len(session.get_hashes(0)) == NUM_CHUNKS


@pytest.mark.parametrize("registered", [False, True], ids=["no_layout", "empty"])
@pytest.mark.parametrize("destroy_session", [_end_session, _expire_session])
def test_early_miss_cleanup_without_a_status_poll(
    registered: bool, destroy_session: Callable[[LookupModule, MagicMock], None]
) -> None:
    """An unpolled miss follows the session even without a storage task."""
    ctx = MagicMock()
    ctx.default_token_hasher = TokenHasher(CHUNK_SIZE)
    ctx.session_manager = SessionManager(
        ctx.default_token_hasher, ttl=-1.0, cleanup_interval=None
    )
    ctx.layout_desc_registry = LayoutDescRegistry()
    if registered:
        ctx.layout_desc_registry.register(
            "m", 1, MemoryLayoutDesc([], []), CHUNK_SIZE, "blake3"
        )
    end = 0 if registered else CHUNK_SIZE
    with closing(LookupModule(ctx)) as module:
        module.lookup(_lookup_key(end), 1)
        assert module.report_status()["active_prefetch_jobs"] == 1
        destroy_session(module, ctx)
        assert module.report_status()["active_prefetch_jobs"] == 0


@pytest.mark.parametrize(
    ("destroy_session", "session_ttl"),
    [(_end_session, 600.0), (_expire_session, -1.0)],
    ids=["end_session", "session_ttl"],
)
def test_ended_request_abandons_its_unconsumed_lookup(
    destroy_session: Callable[[LookupModule, MagicMock], None], session_ttl: float
) -> None:
    """The lookup's prefetch task is handed back to the storage manager,
    which owns every release, and the lookup no longer counts as active."""
    module, ctx = _module_with_unconsumed_lookup(session_ttl)
    active_before = module.report_status()["active_prefetch_jobs"]

    destroy_session(module, ctx)

    ctx.storage_manager.abandon_prefetch_task.assert_called_once_with(
        ctx.storage_manager.submit_prefetch_task.return_value
    )
    ctx.storage_manager.finish_read.assert_not_called()
    assert active_before == 1
    assert module.report_status()["active_prefetch_jobs"] == 0


def test_ended_request_with_a_consumed_lookup_releases_nothing() -> None:
    """Once the engine has the result, the retrieve or FREE_LOOKUP_LOCKS owns
    the release; releasing again would strip another reader's lock."""
    module, ctx = _module_with_unconsumed_lookup()
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[Bitmap(NUM_CHUNKS, 2)],
        l1_hit_cells=[Bitmap(NUM_CHUNKS, 2)],
        l2_hit_cells=[Bitmap(NUM_CHUNKS)],
        l1_owners=OWNERS,
    )
    assert (
        module.query_prefetch_status(REQUEST_ID).restorable_hit_tokens == 2 * CHUNK_SIZE
    )

    module.end_session(REQUEST_ID)

    ctx.storage_manager.abandon_prefetch_task.assert_not_called()
    ctx.storage_manager.finish_read.assert_not_called()


def test_unregister_during_lookup_keeps_original_readers() -> None:
    """The prefetch declares the reader count of the engine that looked up,
    so abandoning it after that engine unregistered releases that many."""
    ctx = MagicMock()
    registry = ctx.layout_desc_registry = LayoutDescRegistry()
    model = ("m", 2, MemoryLayoutDesc([], []))
    registry.register(*model, 512, "blake3", engine_id="b")
    registry.register(
        *model,
        CHUNK_SIZE,
        "blake3",
        shard_replication_desc=ShardReplicationDesc((2,)),
        engine_id="a",
    )
    ctx.session_manager = SessionManager(TokenHasher(CHUNK_SIZE), cleanup_interval=None)
    module = LookupModule(ctx)
    key = IPCCacheServerKey.from_token_ids(
        "m", 2, None, tuple(range(CHUNK_SIZE)), 0, CHUNK_SIZE, REQUEST_ID
    )

    def retire_a(event: EventType) -> bool:
        if event is EventType.MP_LOOKUP:
            with ThreadPoolExecutor(1) as pool:
                pool.submit(registry.unregister, "m", 2, "a").result(timeout=5)
        return False

    ctx.event_bus.has_subscribers.side_effect = retire_a
    module.lookup(key, 2, engine_id="a")
    (row,) = ctx.storage_manager.submit_prefetch_task.call_args.args[0].key_groups
    module.end_session(REQUEST_ID)
    assert registry.get_chunk_size("m", 2) == 512
    assert row.num_kv_readers == 2
    ctx.storage_manager.abandon_prefetch_task.assert_called_once_with(
        ctx.storage_manager.submit_prefetch_task.return_value
    )
    ctx.storage_manager.finish_read.assert_not_called()
