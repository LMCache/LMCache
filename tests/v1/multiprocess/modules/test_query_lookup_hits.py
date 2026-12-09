# SPDX-License-Identifier: Apache-2.0
"""Tests for the key rows the LOOKUP handler submits to the storage manager."""

# Standard
from unittest.mock import MagicMock

# First Party
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    GroupedObjectKeys,
    ipc_key_to_object_keys,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    lookup_service_pb2 as lookup_pb,
)
from lmcache.v1.transport.grpc.messages import cache_key_to_proto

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
    ctx.layout_desc_registry.find.return_value = MagicMock()  # non-None layout
    # lookup() requires a registered per-group layout map (it error-returns
    # without one); one entry per object group, keyed by object_group_id.
    ctx.layout_desc_registry.find_shard_replication_desc.return_value = (
        DEFAULT_SHARD_REPLICATION_DESC
    )
    ctx.layout_desc_registry.find_group_layout_descs.return_value = {
        gid: MagicMock() for gid in range(num_groups)
    }
    ctx.layout_desc_registry.find_attn_desc.return_value = AttnWindowDesc(
        num_chunks_in_sw=[-1] * num_groups
    )
    token_hasher = MagicMock()
    token_hasher.compute_packed_chunk_hashes.return_value = chunk_hashes
    ctx.layout_desc_registry.get_chunk_size.return_value = 16
    ctx.layout_desc_registry.get_token_hasher.return_value = token_hasher

    module = LookupModule(ctx)
    module.lookup(
        lookup_pb.LookupRequest(
            key=cache_key_to_proto(_lookup_key(world_size=world_size)), tp_size=1
        )
    )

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
    ctx.layout_desc_registry.find.return_value = MagicMock()
    token_hasher = MagicMock()
    token_hasher.compute_packed_chunk_hashes.return_value = []
    ctx.layout_desc_registry.get_chunk_size.return_value = 16
    ctx.layout_desc_registry.get_token_hasher.return_value = token_hasher
    key = IPCCacheServerKey(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids(range(32)),
        start=0,
        end=16,
        request_id="r",
    )

    LookupModule(ctx).lookup(
        lookup_pb.LookupRequest(key=cache_key_to_proto(key), tp_size=1)
    )

    token_hasher.compute_packed_chunk_hashes.assert_called_once_with(
        pack_token_ids(range(32)), start=0, end=16
    )
