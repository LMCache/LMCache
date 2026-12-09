# SPDX-License-Identifier: Apache-2.0
"""Covered-prefix LRU touch order for hybrid (multi-object-group) models.

A lookup whose key starts past chunk 0 (an APC-covered prefix) refreshes the
covered objects' recency without locking or prefetching them. The touch order
decides what the LRU evicts first: a group-major touch lets eviction drop one
whole object group before the other, leaving no complete prefix chunk for a
hybrid model, while a chunk-major touch drops trailing chunks and keeps the
prefix servable. These tests drive the real ``LookupModule.lookup`` and the
real ``LRUEvictionPolicy``; only the engine context is mocked.
"""

# Standard
from unittest.mock import MagicMock

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    ObjectKey,
    ShardReplicationDesc,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    lookup_service_pb2 as lookup_pb,
)
from lmcache.v1.transport.grpc.messages import cache_key_to_proto

CHUNK_SIZE = 16


def _make_key(n_chunks: int, world_size: int) -> IPCCacheServerKey:
    """Build a lookup key whose engine-covered prefix is the whole request.

    Args:
        n_chunks: Number of full chunks in the prompt.
        world_size: KV world size the key fans out to.

    Returns:
        A key with ``start == end``, so the lookup only touches the prefix.
    """
    n_tokens = n_chunks * CHUNK_SIZE
    return IPCCacheServerKey.from_token_ids(
        model_name="hybrid",
        world_size=world_size,
        worker_id=None,
        token_ids=range(n_tokens),
        start=n_tokens,
        end=n_tokens,
        request_id="r",
    )


def _make_ctx(
    n_chunks: int,
    num_groups: int,
    shard_replication_desc: ShardReplicationDesc,
) -> MagicMock:
    """Mock the engine context enough to drive ``LookupModule.lookup``.

    Args:
        n_chunks: Number of chunk hashes the token hasher returns.
        num_groups: Object groups the layout registry reports.
        shard_replication_desc: Per-group shard geometry the lookup resolves.

    Returns:
        A context whose storage manager records the touched keys.
    """
    ctx = MagicMock()
    token_hasher = MagicMock()
    token_hasher.compute_packed_chunk_hashes.return_value = [
        bytes([chunk]) * 4 for chunk in range(n_chunks)
    ]
    ctx.layout_desc_registry.get_chunk_size.return_value = CHUNK_SIZE
    ctx.layout_desc_registry.get_token_hasher.return_value = token_hasher
    ctx.layout_desc_registry.find.return_value = MagicMock()
    ctx.layout_desc_registry.find_attn_desc.return_value = MagicMock(
        num_chunks_in_sw=[-1] * num_groups, num_object_groups=num_groups
    )
    ctx.layout_desc_registry.find_shard_replication_desc.return_value = (
        shard_replication_desc
    )
    ctx.layout_desc_registry.find_group_layout_descs.return_value = {
        group: MagicMock() for group in range(num_groups)
    }
    return ctx


def _evicted_half(created: list[ObjectKey], touched: list[ObjectKey]) -> set[ObjectKey]:
    """Evict 50% of a fresh LRU after seeding it and applying one touch.

    Every key is touched, so the touch order alone decides the relative
    recency; the seed order only has to contain all of them.

    Args:
        created: Every tracked key, in any order.
        touched: The keys of the lookup's covered-prefix touch, in order.

    Returns:
        The keys the policy chose to evict.
    """
    policy = LRUEvictionPolicy()
    policy.on_keys_created(created)
    policy.on_keys_touched(touched)
    return {
        obj_key
        for action in policy.get_eviction_actions(0.5)
        for obj_key in action.keys
    }


def _kept_per_chunk(
    per_group: list[list[ObjectKey]], n_chunks: int, evicted: set[ObjectKey]
) -> list[list[int]]:
    """Count the surviving objects per chunk, then per object group.

    Args:
        per_group: ``ipc_key_to_object_keys`` rows, one per object group.
        n_chunks: Number of chunks every row covers.
        evicted: Keys the eviction policy chose.

    Returns:
        ``kept[chunk][group]``: objects of that group and chunk not evicted.
    """
    kept: list[list[int]] = [[0] * len(per_group) for _ in range(n_chunks)]
    for group_index, group_keys in enumerate(per_group):
        stride = len(group_keys) // n_chunks
        for chunk in range(n_chunks):
            kept[chunk][group_index] = sum(
                obj_key not in evicted
                for obj_key in group_keys[chunk * stride : (chunk + 1) * stride]
            )
    return kept


def test_covered_prefix_touch_keeps_chunk_major_across_groups():
    """A 50% eviction keeps two complete prefix chunks of a two-group model.

    Four chunks times two per-rank groups are eight objects. A chunk-major
    touch orders both groups' chunk 0 first, so eviction drops chunks 2-3 of
    both groups and keeps chunks 0-1 servable. A group-major touch instead
    keeps one whole group and nothing of the other, which no prefix can use.
    """
    n_chunks = 4
    num_groups = 2
    ctx = _make_ctx(n_chunks, num_groups, DEFAULT_SHARD_REPLICATION_DESC)
    key = _make_key(n_chunks, world_size=1)

    LookupModule(ctx).lookup(
        lookup_pb.LookupRequest(key=cache_key_to_proto(key), tp_size=1)
    )

    touched = ctx.storage_manager.touch_cached_keys.call_args.args[0]
    hashes = ctx.layout_desc_registry.get_token_hasher.return_value
    per_group = ipc_key_to_object_keys(
        key,
        hashes.compute_packed_chunk_hashes.return_value,
        list(range(num_groups)),
        DEFAULT_SHARD_REPLICATION_DESC,
    )
    group_major = [obj_key for group_keys in per_group for obj_key in group_keys]

    kept = _kept_per_chunk(per_group, n_chunks, _evicted_half(group_major, touched))

    assert kept == [[1, 1], [1, 1], [0, 0], [0, 0]], (
        f"kept per chunk/group = {kept}; expected both groups' chunks 0-1 "
        f"intact. A group-major touch evicts one whole group instead."
    )


def test_covered_prefix_touch_keeps_chunk_major_with_heterogeneous_replication():
    """Groups with different ranks per chunk stay chunk-major.

    Object group 0 is replicated over all four ranks (one object per chunk);
    group 1 is stored per rank (four objects per chunk), the hybrid geometry
    ``ShardReplicationDesc`` documents. The rows therefore differ in length,
    so an element-wise ``zip(*per_group)`` cannot interleave them. After a
    50% eviction only chunks 2-3 go, and each group keeps chunks 0-1 whole.
    """
    n_chunks = 4
    num_groups = 2
    world_size = 4
    shard_replication_desc = ShardReplicationDesc(
        group_tp_replicas=(world_size, 1),
        group_dcp_shards=(1, 1),
    )
    ctx = _make_ctx(n_chunks, num_groups, shard_replication_desc)
    key = _make_key(n_chunks, world_size=world_size)

    LookupModule(ctx).lookup(
        lookup_pb.LookupRequest(key=cache_key_to_proto(key), tp_size=1)
    )

    touched = ctx.storage_manager.touch_cached_keys.call_args.args[0]
    hashes = ctx.layout_desc_registry.get_token_hasher.return_value
    per_group = ipc_key_to_object_keys(
        key,
        hashes.compute_packed_chunk_hashes.return_value,
        list(range(num_groups)),
        shard_replication_desc,
    )
    group_major = [obj_key for group_keys in per_group for obj_key in group_keys]

    kept = _kept_per_chunk(per_group, n_chunks, _evicted_half(group_major, touched))

    assert kept == [[1, 4], [1, 4], [0, 0], [0, 0]], (
        f"kept per chunk/group = {kept}; expected both groups' chunks 0-1 "
        f"intact with all ranks of the sharded group."
    )
