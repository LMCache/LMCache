# SPDX-License-Identifier: Apache-2.0
"""
Tests for the FREE_LOOKUP_LOCKS RPC contract, request-transport round-trip,
server handler, and client-side adapter API.
"""

# Standard
from unittest.mock import MagicMock, patch

# Third Party
import pytest

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    L1ManagerId,
    ObjectKey,
    PrefetchHandle,
    PrefetchResult,
    ShardReplicationDesc,
    ipc_key_to_object_keys,
)
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.modules.lookup import LookupModule, _PrefetchJob
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.session import Session
from lmcache.v1.transport.rpc import get_rpc_spec

# Test helpers
from tests.v1.mp_scheduler_adapter_test_utils import (
    make_request_client,
    make_scheduler_adapter,
)
from tests.v1.multiprocess.transport_test_utils import (
    REQUEST_TRANSPORTS,
    RequestTransport,
    create_cache_key,
    request_server_url,
    start_lookup_request_server,
)

# ============================================================================
# Protocol definition tests
# ============================================================================


def test_free_locks_payload_classes():
    """FREE_LOOKUP_LOCKS payload should be [key, tp_size, extra_ranges]."""
    payload_classes = get_rpc_spec("free_lookup_locks").payload_types
    assert len(payload_classes) == 3
    assert payload_classes[0] is IPCCacheServerKey
    assert payload_classes[1] is int


def test_free_locks_response_class():
    """FREE_LOOKUP_LOCKS should have no response (None)."""
    response_class = get_rpc_spec("free_lookup_locks").response_type
    assert response_class is type(None)


# ============================================================================
# Request-transport round-trip test
# ============================================================================


class _FreeLocksHandler:
    """Record FREE_LOOKUP_LOCKS calls from a request server."""

    def __init__(self) -> None:
        self.call: tuple | None = None

    @request_handler(HandlerType.BLOCKING)
    def free_lookup_locks(
        self,
        key: IPCCacheServerKey,
        tp_size: int,
        extra_ranges: tuple[tuple[int, int], ...] = (),
    ) -> None:
        """Record the decoded request payload."""
        self.call = (key, tp_size, extra_ranges)


@pytest.mark.parametrize("request_transport", REQUEST_TRANSPORTS)
def test_free_locks_request_transport(request_transport: RequestTransport) -> None:
    """FREE_LOOKUP_LOCKS round-trips over every request transport."""
    key = create_cache_key(0)
    handler = _FreeLocksHandler()
    server_url = request_server_url(
        request_transport,
        15571,
    )
    server = start_lookup_request_server(request_transport, server_url, handler)
    client = RequestClientFactory.create(server_url)
    try:
        assert client.free_lookup_locks(key, 1, ((256, 512),)).result(timeout=5) is None
        assert handler.call is not None
        got_key, got_tp, got_ranges = handler.call
        assert (got_key, got_tp) == (key, 1)
        assert [tuple(r) for r in got_ranges] == [(256, 512)]
    finally:
        client.close()
        server.close()


# ============================================================================
# Server handler tests
# ============================================================================


def _make_free_locks_ctx(
    chunk_hashes: list[bytes],
    windows: list[int],
    hit_chunks: int,
    locked_gids: tuple = (),
    lookup_start: int = 0,
    world_size: int = 1,
    shard_replication_desc: ShardReplicationDesc = DEFAULT_SHARD_REPLICATION_DESC,
) -> MagicMock:
    """Build a mock engine context for free_lookup_locks tests.

    Args:
        chunk_hashes: Hashes returned for every resolved [start, end) range.
        windows: Per-object-group windows for the registered AttnWindowDesc.
        hit_chunks: Prefetch hit length recorded on the session (-1 for
            "never recorded").
        locked_gids: The lock model recorded on the session; empty means
            "every group" (legacy std-lookup behavior).
        lookup_start: ``start`` of the session's lookup key; releases are
            floored to it.
        world_size: KV world size of the registered AttnWindowDesc.
        shard_replication_desc: The registered ShardReplicationDesc.

    Returns:
        The configured MagicMock context.
    """
    ctx = MagicMock()
    ctx.get_read_owners.return_value = None
    token_hasher = MagicMock()
    token_hasher.chunk_size = 256
    token_hasher.compute_packed_chunk_hashes.return_value = chunk_hashes
    ctx.layout_desc_registry.get_chunk_size.return_value = 256
    ctx.layout_desc_registry.get_token_hasher.return_value = token_hasher
    session = ctx.session_manager.get.return_value
    ctx.session_manager.get_or_create.return_value = session
    session.hasher = token_hasher
    ctx.layout_desc_registry.require_registration.return_value = session.lookup_layout
    session.lookup_layout.token_hasher = token_hasher
    session.lookup_layout.attn_desc = AttnWindowDesc(
        num_chunks_in_sw=windows, world_size=world_size
    )
    session.lookup_layout.shard_replication_desc = shard_replication_desc
    session.prefetch_hit_chunks = hit_chunks
    session.prefetch_locked_gids = tuple(locked_gids)
    session.take_current_streaming_owners.return_value = None
    session.take_abandoned_streaming_owners.return_value = None
    session.lookup_ipc_key = _free_locks_key(1024, start=lookup_start, end=1024)
    return ctx


def test_server_free_lookup_locks_calls_finish_read():
    """LookupModule.free_lookup_locks should resolve hash keys and call
    finish_read on the storage manager."""
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    ctx = _make_free_locks_ctx([b"hash0"], windows=[-1], hit_chunks=1)

    module = LookupModule(ctx)

    # Build a key
    key = create_cache_key(0).no_worker_id_version()

    sentinel_obj_keys = [MagicMock()]
    with patch(
        "lmcache.v1.multiprocess.modules.lookup.ipc_key_to_object_keys",
        return_value=[sentinel_obj_keys],
    ):
        module.free_lookup_locks(key, 1)

    module.context.storage_manager.finish_read.assert_called_once_with(
        sentinel_obj_keys, read_locks=1, l1_owners=None
    )


def _free_locks_key(
    num_tokens: int, start: int, end: int, world_size: int = 1
) -> IPCCacheServerKey:
    """Build a lookup-style (worker_id=None) key over [start, end)."""
    return IPCCacheServerKey.from_token_ids(
        model_name="testmodel",
        world_size=world_size,
        worker_id=None,
        token_ids=tuple(range(num_tokens)),
        start=start,
        end=end,
        request_id="req-sw",
    )


def _released_chunks(finish_read_mock: MagicMock) -> set[tuple[int, bytes]]:
    """Collect (object_group_id, chunk_hash) pairs released by the module."""
    (obj_keys,), kwargs = finish_read_mock.call_args
    assert kwargs == {"read_locks": 1, "l1_owners": None}
    return {(k.object_group_id, k.chunk_hash) for k in obj_keys}


def test_server_free_lookup_locks_sliding_window_skips_unlocked_chunks():
    """A sliding-window group must release only its locked suffix.

    Hit of 4 chunks, windows [1, -1], freed range [0, 3): the window group
    locked only chunk 3, which is outside the range, so only the
    full-attention group's chunks 0-2 are released.
    """
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    hashes = [b"h0", b"h1", b"h2"]
    ctx = _make_free_locks_ctx(hashes, windows=[1, -1], hit_chunks=4)
    module = LookupModule(ctx)

    module.free_lookup_locks(_free_locks_key(1024, start=0, end=768), 1)

    released = _released_chunks(ctx.storage_manager.finish_read)
    assert released == {(1, b"h0"), (1, b"h1"), (1, b"h2")}


def test_server_free_lookup_locks_sliding_window_releases_locked_suffix():
    """Freeing the whole hit range releases the window group's suffix.

    Hit of 4 chunks, windows [1, -1], freed range [0, 4): the window group
    releases chunk 3, the full-attention group releases chunks 0-3.
    """
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    hashes = [b"h0", b"h1", b"h2", b"h3"]
    ctx = _make_free_locks_ctx(hashes, windows=[1, -1], hit_chunks=4)
    module = LookupModule(ctx)

    module.free_lookup_locks(_free_locks_key(1024, start=0, end=1024), 1)

    released = _released_chunks(ctx.storage_manager.finish_read)
    assert released == {
        (0, b"h3"),
        (1, b"h0"),
        (1, b"h1"),
        (1, b"h2"),
        (1, b"h3"),
    }


def test_server_free_lookup_locks_caps_release_at_hit_length():
    """Chunks beyond the hit length were never locked and must not be freed."""
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    hashes = [b"h0", b"h1", b"h2", b"h3"]
    ctx = _make_free_locks_ctx(hashes, windows=[-1], hit_chunks=2)
    module = LookupModule(ctx)

    module.free_lookup_locks(_free_locks_key(1024, start=0, end=1024), 1)

    released = _released_chunks(ctx.storage_manager.finish_read)
    assert released == {(0, b"h0"), (0, b"h1")}


def test_server_free_lookup_locks_floors_release_to_the_lookup_start():
    """A FREE over [0, end) must not reach below the lookup's own ``start``.

    The APC-covered skip looks up ``[start, end)`` only, so chunks below
    ``start`` were never locked; the engine still frees from 0 because the
    retrieve-skip range starts there.
    """
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    # Session lookup covered [2, 4); mocked hashes stand for that range.
    hashes = [b"h2", b"h3"]
    ctx = _make_free_locks_ctx(hashes, windows=[-1], hit_chunks=4, lookup_start=512)
    module = LookupModule(ctx)

    module.free_lookup_locks(_free_locks_key(1024, start=0, end=1024), 1)

    released = _released_chunks(ctx.storage_manager.finish_read)
    assert released == {(0, b"h2"), (0, b"h3")}
    # The range was floored before hashing: [512, 1024), not [0, 1024).
    token_hasher = ctx.layout_desc_registry.get_token_hasher.return_value
    hash_call = token_hasher.compute_packed_chunk_hashes.call_args
    assert hash_call.kwargs["start"] == 512


def test_server_free_lookup_locks_extra_range_resolves_with_its_own_hit():
    """An extra range is an abandoned lookup's lock model, end == its hit.

    The session now describes the *replacement* lookup (hit 8 here), so
    resolving the stale range with the session hit would translate a
    sliding-window group to the wrong chunks. The range's own end is the
    abandoned lookup's hit boundary: window group releases chunk 3 only.
    """
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    hashes = [b"h2", b"h3"]  # the stale range [2, 4)
    ctx = _make_free_locks_ctx(hashes, windows=[1, -1], hit_chunks=8)
    module = LookupModule(ctx)

    # Primary range empty; only the stale range [512, 1024) is released.
    module.free_lookup_locks(
        _free_locks_key(1024, start=0, end=0), 1, extra_ranges=((512, 1024),)
    )

    released = _released_chunks(ctx.storage_manager.finish_read)
    # Window 1 with hit=4 (the range end): only chunk 3; full attention:
    # chunks 2-3 (floored to the range start).
    assert released == {(0, b"h3"), (1, b"h2"), (1, b"h3")}


def test_completed_streaming_lookup_does_not_mask_later_normal_release():
    ctx = _make_free_locks_ctx([b"h0"], windows=[-1], hit_chunks=1)
    session = Session("req-sw", ctx.layout_desc_registry.get_token_hasher.return_value)
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    key = _free_locks_key(256, 0, 256)
    session.begin_lookup(key)
    session.add_streaming_range(0, 256, {})
    session.record_prefetch_result(1, (0,), {})
    module = LookupModule(ctx)
    module.free_lookup_locks(key, 1)

    session.begin_lookup(key)
    session.record_prefetch_result(1, (0,), {})
    module.free_lookup_locks(_free_locks_key(256, 0, 0), 1, extra_ranges=((0, 256),))

    ctx.storage_manager.finish_read.assert_called_once()
    assert session.current_streaming_range_owners(0, 256) is None
    assert session.take_abandoned_streaming_owners(0, 256) is None


def test_abandoned_streaming_range_is_released_once_after_relookup():
    ctx = _make_free_locks_ctx([b"h0"], windows=[-1], hit_chunks=1)
    session = Session("req-sw", ctx.layout_desc_registry.get_token_hasher.return_value)
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    key = _free_locks_key(256, 0, 256)
    obj = ipc_key_to_object_keys(key, [b"h0"], [0], DEFAULT_SHARD_REPLICATION_DESC)[0][
        0
    ]
    owners = {obj: 7}
    session.begin_lookup(key)
    session.add_streaming_range(0, 256, owners)
    session.record_prefetch_result(1, (0,), owners)
    session.begin_lookup(key)
    session.record_prefetch_result(1, (0,), {})

    LookupModule(ctx).free_lookup_locks(
        _free_locks_key(256, 0, 0), 1, extra_ranges=((0, 256),)
    )

    ctx.storage_manager.finish_read.assert_called_once_with(
        [obj], read_locks=1, l1_owners=owners
    )
    assert session.take_abandoned_streaming_owners(0, 256) == {}


def test_clipped_abandoned_streaming_range_releases_only_remaining_l1_owners():
    """A multi-server common hit can end before this server's old hit."""
    hashes = [b"h0", b"fs", b"hot", b"tail"]
    ctx = _make_free_locks_ctx(hashes, windows=[-1], hit_chunks=4, lookup_start=256)
    hasher = ctx.layout_desc_registry.get_token_hasher.return_value
    hasher.compute_packed_chunk_hashes.side_effect = (
        lambda _tokens, *, start=0, end=1024: hashes[start // 256 : end // 256]
    )
    old_key = _free_locks_key(1024, 256, 1024)
    cold, hot, tail = ipc_key_to_object_keys(
        old_key, hashes[1:], [0], DEFAULT_SHARD_REPLICATION_DESC
    )[0]
    session = Session(old_key.request_id, hasher)
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    session.begin_lookup(old_key)
    session.add_streaming_range(256, 1024, {hot: 7, tail: 7})
    session.record_prefetch_result(4, (0,), {hot: 7, tail: 7})
    module = LookupModule(ctx)

    module.free_lookup_locks(_free_locks_key(1024, 768, 1024), 1)
    session.begin_lookup(_free_locks_key(1024, 0, 1024))
    # The new lookup owns the block that was FS-only in the abandoned one.
    session.record_prefetch_result(2, (0,), {cold: 7})
    ctx.storage_manager.finish_read.reset_mock()
    for _ in range(2):
        module.free_lookup_locks(
            _free_locks_key(1024, 0, 0), 1, extra_ranges=((256, 768),)
        )

    ctx.storage_manager.finish_read.assert_called_once_with(
        [hot], read_locks=1, l1_owners={hot: 7}
    )


def test_repeated_current_streaming_free_releases_each_read_lock_once():
    ctx = _make_free_locks_ctx([b"tail"], windows=[-1], hit_chunks=2)
    key = _free_locks_key(512, 256, 512)
    tail = ipc_key_to_object_keys(key, [b"tail"], [0], DEFAULT_SHARD_REPLICATION_DESC)[
        0
    ][0]
    session = Session(
        key.request_id, ctx.layout_desc_registry.get_token_hasher.return_value
    )
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    session.begin_lookup(_free_locks_key(512, 0, 512))
    session.add_streaming_range(0, 512, {tail: 7})
    session.record_prefetch_result(2, (0,), {tail: 7})
    module = LookupModule(ctx)

    module.free_lookup_locks(key, 1)
    module.free_lookup_locks(key, 1)

    ctx.storage_manager.finish_read.assert_called_once_with(
        [tail], read_locks=1, l1_owners={tail: 7}
    )


def test_identical_abandoned_streaming_ranges_release_in_lookup_order():
    ctx = _make_free_locks_ctx([b"h0"], windows=[-1], hit_chunks=1)
    session = Session("req-sw", ctx.layout_desc_registry.get_token_hasher.return_value)
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    key = _free_locks_key(256, 0, 256)
    obj = ipc_key_to_object_keys(key, [b"h0"], [0], DEFAULT_SHARD_REPLICATION_DESC)[0][
        0
    ]
    for owner in (7, 8):
        session.begin_lookup(key)
        session.add_streaming_range(0, 256, {obj: owner})
        session.record_prefetch_result(1, (0,), {obj: owner})
    session.begin_lookup(key)
    session.record_prefetch_result(1, (0,), {})

    LookupModule(ctx).free_lookup_locks(
        _free_locks_key(256, 0, 0), 1, extra_ranges=((0, 256), (0, 256))
    )

    assert [
        call.kwargs["l1_owners"]
        for call in ctx.storage_manager.finish_read.call_args_list
    ] == [{obj: 7}, {obj: 8}]


def test_current_streaming_free_uses_current_owners_when_old_range_matches() -> None:
    """A cold chunk in the old lookup can be L1-resident in the new lookup."""
    ctx = _make_free_locks_ctx([b"h0"], windows=[-1], hit_chunks=2)
    key = _free_locks_key(512, 0, 512)
    obj = ipc_key_to_object_keys(key, [b"h0"], [0], DEFAULT_SHARD_REPLICATION_DESC)[0][
        0
    ]
    session = Session(
        key.request_id, ctx.layout_desc_registry.get_token_hasher.return_value
    )
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    session.begin_lookup(_free_locks_key(512, 0, 256))
    session.add_streaming_range(0, 256, {})
    session.record_prefetch_result(1, (0,), {})
    session.begin_lookup(key)
    session.add_streaming_range(0, 512, {obj: L1ManagerId(7)})
    session.record_prefetch_result(2, (0,), {obj: L1ManagerId(7)})

    LookupModule(ctx).free_lookup_locks(
        _free_locks_key(512, 0, 256), 1, extra_ranges=((0, 256),)
    )

    ctx.storage_manager.finish_read.assert_called_once_with(
        [obj], read_locks=1, l1_owners={obj: L1ManagerId(7)}
    )


def test_abandoned_streaming_free_releases_its_unfull_tail() -> None:
    """Free the abandoned lookup's L1 tail using its recorded owner."""
    ctx = _make_free_locks_ctx([b"h1"], windows=[-1], hit_chunks=2)
    old_key = _free_locks_key(700, 256, 700)
    new_key = _free_locks_key(700, 0, 700)
    tail = ipc_key_to_object_keys(
        old_key, [b"partial"], [0], DEFAULT_SHARD_REPLICATION_DESC
    )[0][0]
    session = Session(
        old_key.request_id, ctx.layout_desc_registry.get_token_hasher.return_value
    )
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    session.begin_lookup(old_key)
    session.add_streaming_range(256, 512, {})
    session.extend_current_streaming_range(700, {tail: L1ManagerId(7)})
    session.record_prefetch_result(2, (0,), {tail: L1ManagerId(7)})
    session.begin_lookup(new_key)
    session.record_prefetch_result(2, (0,), {})

    LookupModule(ctx).free_lookup_locks(
        _free_locks_key(700, 0, 0), 1, extra_ranges=((256, 700),)
    )

    ctx.storage_manager.finish_read.assert_called_once_with(
        [tail], read_locks=1, l1_owners={tail: L1ManagerId(7)}
    )


def test_retrieved_streaming_range_is_retired_at_next_lookup():
    ctx = _make_free_locks_ctx([b"h0"], windows=[-1], hit_chunks=1)
    session = Session("req-sw", ctx.layout_desc_registry.get_token_hasher.return_value)
    key = _free_locks_key(256, 0, 256)
    session.begin_lookup(key)
    session.add_streaming_range(0, 256, {})
    session.record_prefetch_result(1, (0,), {})
    session.finish_current_streaming_retrieve()
    session.begin_lookup(key)
    assert session.current_streaming_range_owners(0, 256) is None
    assert session.take_abandoned_streaming_owners(0, 256) is None


def test_freeing_exact_abandoned_range_keeps_a_shorter_prior_range():
    ctx = _make_free_locks_ctx([b"h0", b"h1"], windows=[-1], hit_chunks=2)
    session = Session("req-sw", ctx.layout_desc_registry.get_token_hasher.return_value)
    key = _free_locks_key(512, 0, 512)
    session.begin_lookup(key)
    session.add_streaming_range(0, 256, {})
    session.record_prefetch_result(1, (0,), {})
    session.begin_lookup(key)
    session.add_streaming_range(0, 512, {})
    session.record_prefetch_result(2, (0,), {})
    session.begin_lookup(key)
    session.record_prefetch_result(2, (0,), {})
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session

    LookupModule(ctx).free_lookup_locks(
        _free_locks_key(512, 0, 0), 1, extra_ranges=((0, 512),)
    )

    assert session.take_abandoned_streaming_owners(0, 512) == {}
    assert session.take_abandoned_streaming_owners(0, 256) == {}


def test_server_free_lookup_locks_without_result_releases_nothing():
    """Without a lookup result there is no ownership record.

    Nothing is released and the locks expire with the TTL; guessing could
    strip a concurrent reader's lock.
    """
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    hashes = [b"h0", b"h1", b"h2"]
    ctx = _make_free_locks_ctx(hashes, windows=[1, -1], hit_chunks=-1)
    module = LookupModule(ctx)

    module.free_lookup_locks(_free_locks_key(1024, start=0, end=768), 1)

    ctx.storage_manager.finish_read.assert_not_called()


def test_server_free_lookup_locks_consumes_pending_result_first():
    """An unconsumed result supplies the exact hit length and retained owners."""
    ctx = _make_free_locks_ctx([b"h0", b"h1", b"h2"], windows=[-1], hit_chunks=-1)
    session = ctx.session_manager.get.return_value
    session.record_prefetch_result.side_effect = lambda hit, gids, owners=None: (
        setattr(session, "prefetch_hit_chunks", hit),
        setattr(session, "prefetch_locked_gids", gids),
    )
    free_key = _free_locks_key(1024, start=0, end=768)
    # The L1 of each key the lookup locked (the hit's two chunks).
    owners = {
        obj_key: 1
        for obj_key in ipc_key_to_object_keys(
            free_key, [b"h0", b"h1"], [0], DEFAULT_SHARD_REPLICATION_DESC
        )[0]
    }
    ctx.get_read_owners.return_value = owners
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[Bitmap(3, 2)],
        l1_hit_cells=[Bitmap(3, 2)],
        l2_hit_cells=[Bitmap(3)],
        l1_owners=owners,
    )
    module = LookupModule(ctx)
    module._prefetch_jobs["req-sw"] = _PrefetchJob(
        handle=PrefetchHandle(
            prefetch_request_id=0,
            external_request_id="req-sw",
            total_requested_keys=3,
            submit_time=0.0,
        ),
        row_windows=(-1,),
        request_id="req-sw",
        requested_tokens=768,
        token_hasher=ctx.layout_desc_registry.get_token_hasher.return_value,
    )

    module.free_lookup_locks(free_key, 1)

    session.record_prefetch_result.assert_called_once_with(2, (0,), owners)
    assert "req-sw" not in module._prefetch_jobs
    ctx.event_bus.publish.assert_called_once()
    assert (
        ctx.event_bus.publish.call_args.args[0].event_type
        == EventType.MP_LOOKUP_PREFETCH_END
    )
    ctx.storage_manager.finish_read.assert_called_once()
    (obj_keys,), kwargs = ctx.storage_manager.finish_read.call_args
    assert {(k.object_group_id, k.chunk_hash) for k in obj_keys} == {
        (0, b"h0"),
        (0, b"h1"),
    }
    assert kwargs == {"read_locks": 1, "l1_owners": owners}


def test_server_free_lookup_locks_while_prefetch_running_releases_nothing():
    """A running prefetch retains its locks and can still be polled later."""
    ctx = _make_free_locks_ctx([b"h0", b"h1", b"h2"], windows=[-1], hit_chunks=-1)
    ctx.storage_manager.query_prefetch_status.return_value = None
    module = LookupModule(ctx)
    module._prefetch_jobs["req-sw"] = _PrefetchJob(
        handle=PrefetchHandle(
            prefetch_request_id=0,
            external_request_id="req-sw",
            total_requested_keys=3,
            submit_time=0.0,
        ),
        row_windows=(-1,),
        request_id="req-sw",
        requested_tokens=768,
        token_hasher=ctx.layout_desc_registry.get_token_hasher.return_value,
    )

    module.free_lookup_locks(_free_locks_key(1024, start=0, end=768), 1)

    ctx.storage_manager.finish_read.assert_not_called()
    assert "req-sw" in module._prefetch_jobs
    (
        ctx.session_manager.get_or_create.return_value.record_prefetch_result
    ).assert_not_called()


def test_server_free_lookup_locks_no_matching_chunks():
    """LookupModule.free_lookup_locks with no chunks in range should be a no-op."""
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    ctx = MagicMock()
    ctx.get_read_owners.return_value = None
    ctx.default_token_hasher.chunk_size = 256
    ctx.default_token_hasher.compute_packed_chunk_hashes.return_value = []

    module = LookupModule(ctx)

    # Key with start == end means no chunks to free
    key = IPCCacheServerKey.from_token_ids(
        model_name="testmodel",
        world_size=1,
        worker_id=None,
        token_ids=tuple(range(256)),
        start=0,
        end=0,
        request_id="req-empty",
    )

    module.free_lookup_locks(key, 1)

    module.context.storage_manager.finish_read.assert_not_called()


def test_server_handler_registered():
    """LookupModule should have a free_lookup_locks method."""
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    assert hasattr(LookupModule, "free_lookup_locks")
    assert callable(LookupModule.free_lookup_locks)


# ============================================================================
# Client adapter tests
# ============================================================================


def test_adapter_free_lookup_locks_sends_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LMCacheMPSchedulerAdapter.free_lookup_locks should send a FREE_LOOKUP_LOCKS
    request with the correct key payload and extra ranges."""
    client = make_request_client(chunk_size=256)
    adapter = make_scheduler_adapter(monkeypatch, {"tcp://test:0": client}, 16)

    adapter.free_lookup_locks(
        packed_token_ids=pack_token_ids(range(512)),
        start=0,
        end=512,
        request_id="req-1",
        request_configs={"lmcache.skip_save": True},
        extra_ranges=((256, 512),),
    )

    client.free_lookup_locks.assert_called_once()
    key, tp_size, extra_ranges = client.free_lookup_locks.call_args.args
    assert isinstance(key, IPCCacheServerKey)
    assert key.worker_id is None
    assert key.model_name == "test_model"
    assert key.request_id == "req-1"
    assert key.request_configs == {"lmcache.skip_save": True}
    assert tp_size == 1
    assert extra_ranges == ((256, 512),)


def test_adapter_free_lookup_locks_key_matches_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The key created by free_lookup_locks should match the key created by
    maybe_submit_lookup_request (no_worker_id_version, same start/end)."""
    client = make_request_client(chunk_size=256)
    adapter = make_scheduler_adapter(monkeypatch, {"tcp://test:0": client}, 16)
    token_ids = list(range(512))

    assert adapter.maybe_submit_lookup_request(
        "req-1", pack_token_ids(token_ids), request_configs={"lmcache.skip_save": True}
    )
    lookup_key = client.lookup.call_args.args[0]

    adapter.free_lookup_locks(
        packed_token_ids=pack_token_ids(token_ids),
        start=0,
        end=512,
        request_id="req-1",
        request_configs={"lmcache.skip_save": True},
    )
    free_key, tp_size, extra_ranges = client.free_lookup_locks.call_args.args
    assert tp_size == 1
    assert extra_ranges == ()

    # Keys should be identical
    assert lookup_key.model_name == free_key.model_name
    assert lookup_key.world_size == free_key.world_size
    assert lookup_key.worker_id == free_key.worker_id
    assert lookup_key.worker_id is None
    assert lookup_key.start == free_key.start
    assert lookup_key.end == free_key.end
    assert lookup_key.request_id == free_key.request_id
    assert lookup_key.token_bytes == free_key.token_bytes
    assert lookup_key.request_configs == free_key.request_configs


def test_server_free_lookup_locks_honors_the_session_lock_model():
    """A prefetch that locked only a subset of groups (the CB prefix leg:
    recurrent + attention, never aux) must release exactly that subset --
    releasing an unlocked group would drop another request's lock on the
    shared object key."""
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    hashes = [b"h0", b"h1", b"h2"]
    ctx = _make_free_locks_ctx(
        hashes, windows=[1, -1, -1], hit_chunks=3, locked_gids=(0, 1)
    )
    module = LookupModule(ctx)
    key = _free_locks_key(768, 0, 768)

    class _Key(str):
        """A readable stand-in for ObjectKey: the release groups by
        ``object_group_id``."""

        object_group_id: int

    def _key(gid: int, h: bytes) -> _Key:
        k = _Key(f"g{gid}-{h.decode()}")
        k.object_group_id = gid
        return k

    with patch(
        "lmcache.v1.multiprocess.modules.lookup.ipc_key_to_object_keys",
        side_effect=lambda k, hs, gids, shard_replication_desc: [
            [_key(gids[0], h) for h in hs]
        ],
    ):
        module.free_lookup_locks(key, 1)

    released = ctx.storage_manager.finish_read.call_args[0][0]
    # Group 0 (recurrent, window 1): only the boundary chunk. Group 1
    # (attention): the whole hit prefix. Group 2 (standalone aux): NOTHING.
    assert released == ["g0-h2", "g1-h0", "g1-h1", "g1-h2"]


def test_server_free_lookup_locks_releases_replicated_groups_per_reader():
    """A replicated group's one object was locked once per worker, so its
    key releases that many locks; the sharded group releases the key's single
    lock on every rank's key."""
    ctx = _make_free_locks_ctx(
        [b"h0"],
        windows=[-1, -1],
        hit_chunks=1,
        world_size=2,
        shard_replication_desc=ShardReplicationDesc(group_tp_replicas=(2, 1)),
    )
    module = LookupModule(ctx)

    module.free_lookup_locks(_free_locks_key(256, 0, 256, world_size=2), 1)

    released = {
        kwargs["read_locks"]: {(k.object_group_id, k.kv_rank) for k in args[0]}
        for args, kwargs in ctx.storage_manager.finish_read.call_args_list
    }
    rank0, rank1 = (
        ObjectKey.ComputeKVRank(
            world_size=2, global_rank=w, local_world_size=2, local_rank=w
        )
        for w in range(2)
    )
    assert released == {2: {(0, rank0)}, 1: {(1, rank0), (1, rank1)}}


def test_server_free_lookup_locks_releases_dcp_shards_per_shard_reader():
    """Under DCP a replicated group's ``tp_replicas`` consecutive ranks hold
    one object per token shard, each locked once per rank holding that
    shard: TP=4, DCP=2 releases two
    locks on each of the shard-0 and shard-1 keys."""
    ctx = _make_free_locks_ctx(
        [b"h0"],
        windows=[-1],
        hit_chunks=1,
        world_size=4,
        shard_replication_desc=ShardReplicationDesc(
            group_tp_replicas=(4,), group_dcp_shards=(2,)
        ),
    )
    module = LookupModule(ctx)

    module.free_lookup_locks(_free_locks_key(256, 0, 256, world_size=4), 1)

    released = {
        kwargs["read_locks"]: {k.kv_rank for k in args[0]}
        for args, kwargs in ctx.storage_manager.finish_read.call_args_list
    }
    shard0, shard1 = (
        ObjectKey.ComputeKVRank(
            world_size=4, global_rank=w, local_world_size=4, local_rank=w
        )
        for w in range(2)
    )
    assert released == {2: {shard0, shard1}}


def test_disjoint_frees_for_one_lookup_both_land():
    """One lookup can be released by several disjoint FREEs.

    A multi-L1 hit mismatch frees the over-hit tail via
    ``_free_inconsistent_lookup_locks``; ``update_state_after_alloc`` then
    frees the head on every server. Both rebuild their range from the same
    lock model, so neither may consume it.
    """
    ctx = _make_free_locks_ctx([b"h0", b"h1", b"h2", b"h3"], windows=[-1], hit_chunks=4)
    module = LookupModule(ctx)

    module.free_lookup_locks(_free_locks_key(1024, start=512, end=1024), 1)
    module.free_lookup_locks(_free_locks_key(1024, start=0, end=512), 1)

    assert ctx.storage_manager.finish_read.call_count == 2
