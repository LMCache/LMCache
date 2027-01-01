# SPDX-License-Identifier: Apache-2.0
"""Tests for a lookup whose request ends before the engine asks for its
result: its prefetch task is abandoned when the session is destroyed."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from typing import Callable
from unittest.mock import MagicMock, patch

# Third Party
import pytest

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    L1ManagerId,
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
    ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(i), model_name="m", kv_rank=0
    ): L1ManagerId(11)
    for i in range(2)
}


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


@pytest.mark.parametrize("has_session", [False, True])
def test_end_without_lookup_still_releases_l0_ownership(has_session: bool) -> None:
    """GPU-only followers end their block lifecycle without creating a session."""
    ctx = MagicMock()
    ctx.session_manager = SessionManager(TokenHasher(CHUNK_SIZE), cleanup_interval=None)
    module = LookupModule(ctx)
    if has_session:
        ctx.session_manager.get_or_create(REQUEST_ID)

    with patch("lmcache.v1.multiprocess.modules.lookup.logger.warning") as warn:
        module.end_session(REQUEST_ID)
    events = [call.args[0] for call in ctx.event_bus.publish.call_args_list]
    assert [event.event_type for event in events] == [
        EventType.MP_VLLM_END_SESSION,
        EventType.MP_REQUEST_END,
    ]
    assert events[0].metadata["request_id"] == events[1].session_id == REQUEST_ID
    assert ctx.session_manager.get(REQUEST_ID) is None
    ctx.storage_manager.touch_cached_keys.assert_not_called()
    if has_session:
        # A real session with a missing lookup key is still anomalous.
        warn.assert_called_once()
    else:
        warn.assert_not_called()


def _end_session(module: LookupModule, ctx: MagicMock) -> None:
    module.end_session(REQUEST_ID)


def _expire_session(module: LookupModule, ctx: MagicMock) -> None:
    assert ctx.session_manager.cleanup_expired() == 1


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
