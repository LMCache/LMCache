# SPDX-License-Identifier: Apache-2.0
"""Tests for a lookup whose request ends before the engine asks for its
result: its read locks are released when the session is destroyed."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from typing import Callable
from unittest.mock import MagicMock

# Third Party
import pytest

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    AttnWindowDesc,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchHandle,
    PrefetchResult,
    ShardReplicationDesc,
)
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager

REQUEST_ID = "req-abandoned"
CHUNK_SIZE = 256
NUM_CHUNKS = 3
OWNERS = {
    ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(i), model_name="m", kv_rank=0): 11
    for i in range(2)
}


def _module_with_unconsumed_lookup(
    session_ttl: float = 600.0,
) -> tuple[LookupModule, MagicMock]:
    """Send one LOOKUP through a lookup module and leave its result unqueried.

    Returns:
        The module and its context: a mock with a real registry and session manager.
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
    num_tokens = NUM_CHUNKS * CHUNK_SIZE
    key = IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(num_tokens)),
        start=0,
        end=num_tokens,
        request_id=REQUEST_ID,
    )
    module.lookup(key, 1)
    return module, ctx


def _end_session(module: LookupModule, ctx: MagicMock) -> None:
    module.end_session(REQUEST_ID)


def _expire_session(module: LookupModule, ctx: MagicMock) -> None:
    assert ctx.session_manager.cleanup_expired() == 1


@pytest.mark.parametrize(
    ("destroy_session", "session_ttl"),
    [(_end_session, 600.0), (_expire_session, -1.0)],
    ids=["end_session", "session_ttl"],
)
def test_ended_request_releases_the_locks_of_its_unconsumed_lookup(
    destroy_session: Callable[[LookupModule, MagicMock], None], session_ttl: float
) -> None:
    """The locks the storage manager hands over are released on the L1 that
    holds them, and the lookup no longer counts as active."""
    module, ctx = _module_with_unconsumed_lookup(session_ttl)
    ctx.storage_manager.abandon_prefetch_task.return_value = OWNERS
    active_before = module.report_status()["active_prefetch_jobs"]

    destroy_session(module, ctx)

    ctx.storage_manager.finish_read_prefetched.assert_called_once_with(
        list(OWNERS), read_locks=1, l1_owners=OWNERS
    )
    assert active_before == 1
    assert module.report_status()["active_prefetch_jobs"] == 0


def test_ended_request_releases_nothing_the_storage_manager_keeps() -> None:
    """A lookup still in progress, or one whose locks are past their TTL, is
    abandoned but not released here: the storage manager hands over no lock."""
    module, ctx = _module_with_unconsumed_lookup()
    ctx.storage_manager.abandon_prefetch_task.return_value = {}

    module.end_session(REQUEST_ID)

    ctx.storage_manager.abandon_prefetch_task.assert_called_once_with(
        ctx.storage_manager.submit_prefetch_task.return_value
    )
    ctx.storage_manager.finish_read_prefetched.assert_not_called()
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
    assert module.query_prefetch_status(REQUEST_ID) == 2 * CHUNK_SIZE

    module.end_session(REQUEST_ID)

    ctx.storage_manager.abandon_prefetch_task.assert_not_called()
    ctx.storage_manager.finish_read_prefetched.assert_not_called()


def test_unregister_during_lookup_keeps_original_readers() -> None:
    """A pending lookup retains its original layout and reader count."""
    ctx = MagicMock()
    registry = ctx.layout_desc_registry = LayoutDescRegistry()
    model = ("m", 2, MemoryLayoutDesc([], []))
    registry.register(
        *model,
        CHUNK_SIZE,
        "blake3",
        shard_replication_desc=ShardReplicationDesc((2,)),
    )
    ctx.session_manager = SessionManager(TokenHasher(CHUNK_SIZE), cleanup_interval=None)
    module = LookupModule(ctx)
    key = IPCCacheServerKey.from_token_ids(
        "m", 2, None, tuple(range(CHUNK_SIZE)), 0, CHUNK_SIZE, REQUEST_ID
    )

    def reregister(event: EventType) -> bool:
        if event is EventType.MP_LOOKUP:
            with ThreadPoolExecutor(1) as pool:
                pool.submit(registry.unregister, "m", 2).result(timeout=5)
            registry.register(*model, 512, "blake3")
        return False

    ctx.event_bus.has_subscribers.side_effect = reregister
    module.lookup(key, 2)
    rows = ctx.storage_manager.submit_prefetch_task.call_args.args[0].key_groups
    assert len(rows) == 1
    owners = dict.fromkeys(rows[0].keys, 11)
    ctx.storage_manager.abandon_prefetch_task.return_value = owners
    module.end_session(REQUEST_ID)
    assert registry.get_chunk_size("m", 2) == 512
    ctx.storage_manager.finish_read_prefetched.assert_called_once_with(
        list(owners), read_locks=2, l1_owners=owners
    )


def _consume_hits(
    module: LookupModule, ctx: MagicMock, hits: int, owner: int
) -> list[ObjectKey]:
    storage = ctx.storage_manager
    keys = storage.submit_prefetch_task.call_args.args[0].key_groups[0].keys
    owners = dict.fromkeys(keys[:hits], owner)
    storage.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[Bitmap(len(keys), hits)],
        l1_hit_cells=[Bitmap(len(keys), hits)],
        l2_hit_cells=[Bitmap(len(keys))],
        l1_owners=owners,
    )
    ctx.get_read_owners.return_value = owners
    assert module.query_prefetch_status(REQUEST_ID) is not None
    return keys[:hits]


def test_retry_uses_new_hasher_for_release_and_session_hashes() -> None:
    module, ctx = _module_with_unconsumed_lookup()
    _consume_hits(module, ctx, 0, 11)
    session = ctx.session_manager.get(REQUEST_ID)
    assert len(session.get_hashes(0)) == NUM_CHUNKS
    registry = ctx.layout_desc_registry
    registry.unregister("m", 1)
    registry.register("m", 1, MemoryLayoutDesc([], []), 512, "blake3")
    key = IPCCacheServerKey.from_token_ids(
        "m", 1, None, tuple(range(1024)), 0, 1024, REQUEST_ID
    )
    module.lookup(key, 1)
    keys = _consume_hits(module, ctx, 2, 22)
    module.free_lookup_locks(key, 1)
    ctx.storage_manager.finish_read_prefetched.assert_called_once_with(
        keys, read_locks=1, l1_owners=dict.fromkeys(keys, 22)
    )
    assert [TokenHasher.hash_to_bytes(h) for h in session.get_hashes(0)] == [
        k.chunk_hash for k in keys
    ]


def test_retry_releases_previous_window_on_original_l1() -> None:
    module, ctx = _module_with_unconsumed_lookup()
    keys = _consume_hits(module, ctx, NUM_CHUNKS, 11)
    ctx.layout_desc_registry.register(
        "m",
        1,
        MemoryLayoutDesc([], []),
        CHUNK_SIZE,
        "blake3",
        attn_desc=AttnWindowDesc(num_chunks_in_sw=[1], world_size=1),
    )
    end = NUM_CHUNKS * CHUNK_SIZE
    key = IPCCacheServerKey.from_token_ids(
        "m", 1, None, tuple(range(end)), 0, end, REQUEST_ID
    )
    module.lookup(key, 1)
    _consume_hits(module, ctx, 0, 22)
    module.free_lookup_locks(key, 1, extra_ranges=((0, end),))
    ctx.storage_manager.finish_read_prefetched.assert_called_once_with(
        keys, read_locks=1, l1_owners=dict.fromkeys(keys, 11)
    )
