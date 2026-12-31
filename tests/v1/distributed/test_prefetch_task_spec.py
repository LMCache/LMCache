# SPDX-License-Identifier: Apache-2.0
"""Validation and layout tests for the grouped prefetch interface types.

Pure-Python: no storage manager, GPU or native bitmap is needed.
"""

# Standard
from dataclasses import replace

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchLockMode,
    PrefetchTaskSpec,
    ShardReplicationDesc,
    ipc_key_to_grouped_object_keys,
    ipc_key_to_object_keys,
)

LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([2, 3])], dtypes=[torch.float16])


def _keys(n: int, gid: int = 0, kv_rank: int = 0) -> list[ObjectKey]:
    return [
        ObjectKey(
            chunk_hash=ObjectKey.IntHash2Bytes(i),
            model_name="m",
            kv_rank=kv_rank,
            object_group_id=gid,
        )
        for i in range(n)
    ]


def _row(
    n: int,
    gid: int = 0,
    kv_rank: int = 0,
    window: int = -1,
    num_kv_readers: int = 1,
) -> GroupedObjectKeys:
    return GroupedObjectKeys(
        keys=_keys(n, gid, kv_rank),
        object_group_id=gid,
        layout_desc=LAYOUT,
        sliding_window_size=window,
        num_kv_readers=num_kv_readers,
    )


def _ipc_key(
    world_size: int,
    worker_id: int | None = None,
    request_configs: dict[str, object] | None = None,
) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        model_name="m",
        world_size=world_size,
        worker_id=worker_id,
        token_ids=(0,),
        start=0,
        end=0,
        request_id="r",
        cache_salt="salt",
        request_configs=request_configs,
    )


class TestGroupedObjectKeys:
    @pytest.mark.parametrize("window", [-1, 1, 4])
    def test_valid_windows(self, window):
        assert _row(2, window=window).sliding_window_size == window

    @pytest.mark.parametrize("window", [0, -2])
    def test_invalid_window_raises(self, window):
        with pytest.raises(ValueError):
            _row(2, window=window)

    def test_default_single_reader(self):
        assert _row(2).num_kv_readers == 1

    def test_num_kv_readers_below_one_raises(self):
        with pytest.raises(ValueError):
            _row(2, num_kv_readers=0)


class TestPrefetchTaskSpecValidation:
    def test_defaults(self):
        spec = PrefetchTaskSpec(key_groups=[_row(3)])
        assert spec.fetching_policy == "prefix"
        assert spec.lock_mode is PrefetchLockMode.LOCK

    def test_empty_key_groups_raises(self):
        with pytest.raises(ValueError):
            PrefetchTaskSpec(key_groups=[])

    def test_unknown_fetching_policy_raises(self):
        with pytest.raises(ValueError):
            PrefetchTaskSpec(key_groups=[_row(1)], fetching_policy="sparse")  # type: ignore[arg-type]

    @pytest.mark.parametrize("policy", ["prefix", "full", "whole_chunk"])
    def test_requires_equal_group_sizes(self, policy):
        rows = [_row(2, gid=0), _row(3, gid=1)]
        with pytest.raises(ValueError):
            PrefetchTaskSpec(key_groups=rows, fetching_policy=policy)


class TestPrefetchTaskSpecShape:
    def test_group_size(self):
        rows = [
            _row(4, gid=0, kv_rank=0),
            _row(4, gid=0, kv_rank=1),
            _row(4, gid=2, kv_rank=0, window=2),
            _row(4, gid=2, kv_rank=1, window=2),
        ]
        assert PrefetchTaskSpec(key_groups=rows).group_size == 4

    def test_groups_may_appear_in_any_order(self):
        rows = [_row(3, gid=1), _row(3, gid=0), _row(3, gid=1, kv_rank=1)]
        for policy in ("prefix", "full", "whole_chunk"):
            assert (
                PrefetchTaskSpec(key_groups=rows, fetching_policy=policy).group_size
                == 3
            )


class TestIpcKeyToGroupedObjectKeys:
    @pytest.mark.parametrize(
        ("num_public", "chunk_size", "public"),
        [(0, None, 0), (2, None, 2), (9, None, 3), (2, 256, 0)],
    )
    def test_public_prefix_across_groups_and_ranks(
        self, num_public: int, chunk_size: int | None, public: int
    ) -> None:
        """Both orders select the same public hashes, retaining rank and tags."""
        hashes = [b"c0", b"c1", b"c2"]
        attn = AttnWindowDesc(num_chunks_in_sw=[-1, 2], world_size=2)
        layouts = {0: LAYOUT, 1: LAYOUT}
        key = _ipc_key(2, request_configs={"lmcache.tag.adapter": "v1"})
        tenants = []
        for salt in ("acme", "globex"):
            ipc = replace(key, cache_salt=salt)
            flat = ipc_key_to_object_keys(
                ipc,
                hashes,
                [0, 1],
                DEFAULT_SHARD_REPLICATION_DESC,
                chunk_size,
                num_public=num_public,
            )
            rows = ipc_key_to_grouped_object_keys(
                ipc,
                hashes,
                [0, 1],
                layouts,
                attn,
                DEFAULT_SHARD_REPLICATION_DESC,
                chunk_size,
                num_public=num_public,
            )
            assert len(rows) == 4
            for index, row in enumerate(rows):
                assert row.keys == flat[index // 2][index % 2 :: 2]
                assert [k.chunk_hash for k in row.keys] == hashes
                assert [k.cache_salt for k in row.keys] == (
                    [""] * public + [salt] * (3 - public)
                )
                assert all(k.identity.tags["adapter"] == "v1" for k in row.keys)
            tenants.append({k for row in rows for k in row.keys})
        assert len(tenants[0] & tenants[1]) == 4 * public
        assert len(tenants[0] - tenants[1]) == 4 * (3 - public)

    @pytest.mark.parametrize("invalid", [-1, True, 1.5, "2", None])
    def test_invalid_public_count(self, invalid: object) -> None:
        """Even empty input requires a valid count in both expanders."""
        key = _ipc_key(1)
        attn = AttnWindowDesc(num_chunks_in_sw=[-1], world_size=1)
        with pytest.raises(ValueError, match="num_public"):
            ipc_key_to_object_keys(
                key,
                [],
                [0],
                DEFAULT_SHARD_REPLICATION_DESC,
                num_public=invalid,  # type: ignore[arg-type]
            )
        with pytest.raises(ValueError, match="num_public"):
            ipc_key_to_grouped_object_keys(
                key,
                [],
                [0],
                {0: LAYOUT},
                attn,
                DEFAULT_SHARD_REPLICATION_DESC,
                num_public=invalid,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize("request_configs", [{}, {"encryption_key": "key-1"}])
    def test_request_configs_reach_flat_and_grouped_keys_as_independent_copies(
        self, request_configs: dict[str, object]
    ) -> None:
        """Expanded keys can be enriched without mutating sibling keys."""
        ipc_key = _ipc_key(2, request_configs=request_configs)
        hashes = [b"c0", b"c1"]
        attn = AttnWindowDesc(num_chunks_in_sw=[-1, -1], world_size=2)

        flat = ipc_key_to_object_keys(
            ipc_key, hashes, [0, 1], DEFAULT_SHARD_REPLICATION_DESC
        )
        grouped = ipc_key_to_grouped_object_keys(
            ipc_key,
            hashes,
            [0, 1],
            {0: LAYOUT, 1: LAYOUT},
            attn,
            DEFAULT_SHARD_REPLICATION_DESC,
        )

        keys = [key for group_keys in flat for key in group_keys]
        keys.extend(key for row in grouped for key in row.keys)

        assert all(key.extra_attributes == request_configs for key in keys)
        assert all(key.extra_attributes is not request_configs for key in keys)
        assert len({id(key.extra_attributes) for key in keys}) == len(keys)

        keys[0].extra_attributes["numa_node"] = 0
        assert all("numa_node" not in key.extra_attributes for key in keys[1:])
        assert "numa_node" not in request_configs

    def test_rows_are_group_major_rank_minor_and_chunk_ordered(self):
        hashes = [b"c0", b"c1", b"c2"]
        attn = AttnWindowDesc(num_chunks_in_sw=[-1, 2, 1], world_size=2)
        layouts = {0: LAYOUT, 1: LAYOUT, 2: LAYOUT}
        rows = ipc_key_to_grouped_object_keys(
            _ipc_key(2), hashes, [0, 2], layouts, attn, DEFAULT_SHARD_REPLICATION_DESC
        )

        assert [r.object_group_id for r in rows] == [0, 0, 2, 2]
        assert [r.sliding_window_size for r in rows] == [-1, -1, 1, 1]
        assert all(r.layout_desc is LAYOUT for r in rows)
        for row in rows:
            assert [k.chunk_hash for k in row.keys] == hashes
            assert {k.object_group_id for k in row.keys} == {row.object_group_id}
            assert {k.cache_salt for k in row.keys} == {"salt"}
            assert len({k.kv_rank for k in row.keys}) == 1
        # Same rank order in every group; ranks distinct within a group.
        assert rows[0].keys[0].kv_rank != rows[1].keys[0].kv_rank
        assert [rows[0].keys[0].kv_rank, rows[1].keys[0].kv_rank] == [
            rows[2].keys[0].kv_rank,
            rows[3].keys[0].kv_rank,
        ]

    def test_matches_flat_expansion(self):
        """The rows hold exactly the keys ``ipc_key_to_object_keys`` produces."""
        hashes = [b"c0", b"c1"]
        attn = AttnWindowDesc(num_chunks_in_sw=[-1, -1], world_size=2)
        rows = ipc_key_to_grouped_object_keys(
            _ipc_key(2),
            hashes,
            [0, 1],
            {0: LAYOUT, 1: LAYOUT},
            attn,
            DEFAULT_SHARD_REPLICATION_DESC,
        )
        flat = ipc_key_to_object_keys(
            _ipc_key(2), hashes, [0, 1], DEFAULT_SHARD_REPLICATION_DESC
        )
        assert sorted((k for r in rows for k in r.keys), key=repr) == sorted(
            (k for g in flat for k in g), key=repr
        )

    @pytest.mark.parametrize("hashes", [[], [b"c0"], [b"c0", b"c1", b"c2"]])
    def test_one_row_per_rank_with_every_chunk(self, hashes: list[bytes]):
        attn = AttnWindowDesc(num_chunks_in_sw=[-1], world_size=8)
        rows = ipc_key_to_grouped_object_keys(
            _ipc_key(8), hashes, [0], {0: LAYOUT}, attn, DEFAULT_SHARD_REPLICATION_DESC
        )

        assert len(rows) == 8
        assert len({row.keys[0].kv_rank for row in rows if row.keys}) == (
            8 if hashes else 0
        )
        for row in rows:
            assert [k.chunk_hash for k in row.keys] == hashes
            assert len({k.kv_rank for k in row.keys}) <= 1
            assert all(
                k == ObjectKey(k.chunk_hash, "m", k.kv_rank, 0, "salt")
                for k in row.keys
            )

    def test_missing_chunk_hash_raises(self):
        attn = AttnWindowDesc(num_chunks_in_sw=[-1], world_size=2)
        hashes = [b"c0", None]
        with pytest.raises(TypeError):
            ipc_key_to_grouped_object_keys(
                _ipc_key(2),
                hashes,
                [0],
                {0: LAYOUT},
                attn,
                DEFAULT_SHARD_REPLICATION_DESC,
            )
        with pytest.raises(TypeError):
            ipc_key_to_object_keys(
                _ipc_key(2), hashes, [0], DEFAULT_SHARD_REPLICATION_DESC
            )

    def test_worker_specific_key_yields_one_row_per_group(self):
        attn = AttnWindowDesc(num_chunks_in_sw=[-1], world_size=2)
        rows = ipc_key_to_grouped_object_keys(
            _ipc_key(2, worker_id=1),
            [b"c0"],
            [0],
            {0: LAYOUT},
            attn,
            DEFAULT_SHARD_REPLICATION_DESC,
        )
        assert len(rows) == 1

    def test_missing_layout_raises(self):
        attn = AttnWindowDesc(num_chunks_in_sw=[-1, -1])
        with pytest.raises(ValueError):
            ipc_key_to_grouped_object_keys(
                _ipc_key(1),
                [b"c0"],
                [0, 1],
                {0: LAYOUT},
                attn,
                DEFAULT_SHARD_REPLICATION_DESC,
            )

    def test_group_outside_attn_desc_raises(self):
        attn = AttnWindowDesc(num_chunks_in_sw=[-1])
        with pytest.raises(ValueError):
            ipc_key_to_grouped_object_keys(
                _ipc_key(1),
                [b"c0"],
                [1],
                {1: LAYOUT},
                attn,
                DEFAULT_SHARD_REPLICATION_DESC,
            )


def _kv_rank(world_size: int, worker_id: int) -> int:
    """The encoded kv rank an ObjectKey carries for ``worker_id``."""
    return ObjectKey.ComputeKVRank(
        world_size=world_size,
        global_rank=worker_id,
        local_world_size=world_size,
        local_rank=worker_id,
    )


class TestTpReplicatedGroups:
    """``ShardReplicationDesc.group_tp_replicas``: every worker's key for a
    replicated group is the first of its ``tp_replicas`` consecutive ranks,
    so those ranks share one object."""

    ATTN = AttnWindowDesc(num_chunks_in_sw=[-1, 1], world_size=4)
    SHARDS = ShardReplicationDesc(group_tp_replicas=(4, 1))

    def test_lookup_expands_a_replicated_group_to_one_key(self):
        per_group = ipc_key_to_object_keys(_ipc_key(4), [b"c0"], [0, 1], self.SHARDS)
        assert [k.kv_rank for k in per_group[0]] == [_kv_rank(4, 0)]
        assert [k.kv_rank for k in per_group[1]] == [_kv_rank(4, r) for r in range(4)]

    def test_every_worker_key_resolves_a_replicated_group_to_rank_zero(self):
        per_group = ipc_key_to_object_keys(
            _ipc_key(4, worker_id=3), [b"c0"], [0, 1], self.SHARDS
        )
        assert [k.kv_rank for k in per_group[0]] == [_kv_rank(4, 0)]
        assert [k.kv_rank for k in per_group[1]] == [_kv_rank(4, 3)]

    def test_grouped_rows_of_a_replicated_group_count_every_worker(self):
        rows = ipc_key_to_grouped_object_keys(
            _ipc_key(4),
            [b"c0", b"c1"],
            [0, 1],
            {0: LAYOUT, 1: LAYOUT},
            self.ATTN,
            self.SHARDS,
        )
        assert [
            (row.object_group_id, row.keys[0].kv_rank, row.num_kv_readers)
            for row in rows
        ] == [(0, _kv_rank(4, 0), 4)] + [(1, _kv_rank(4, r), 1) for r in range(4)]


class TestDcpShardedReplicatedGroups:
    """``ShardReplicationDesc.group_dcp_shards``: a replicated group's
    ``tp_replicas`` consecutive ranks are split into token shards, worker
    ``w`` holding shard ``w % dcp_shards``,
    so TP=4, DCP=2 keeps two objects per chunk, each read by two workers."""

    ATTN = AttnWindowDesc(num_chunks_in_sw=[-1, 1], world_size=4)
    SHARDS = ShardReplicationDesc(group_tp_replicas=(4, 1), group_dcp_shards=(2, 1))

    def test_lookup_expands_a_run_to_one_key_per_shard(self):
        per_group = ipc_key_to_object_keys(_ipc_key(4), [b"c0"], [0, 1], self.SHARDS)
        assert [k.kv_rank for k in per_group[0]] == [_kv_rank(4, 0), _kv_rank(4, 1)]
        assert [k.kv_rank for k in per_group[1]] == [_kv_rank(4, r) for r in range(4)]

    @pytest.mark.parametrize("worker_id,shard_rank", [(0, 0), (1, 1), (2, 0), (3, 1)])
    def test_worker_key_resolves_to_its_shard(self, worker_id: int, shard_rank: int):
        per_group = ipc_key_to_object_keys(
            _ipc_key(4, worker_id=worker_id), [b"c0"], [0, 1], self.SHARDS
        )
        assert [k.kv_rank for k in per_group[0]] == [_kv_rank(4, shard_rank)]
        assert [k.kv_rank for k in per_group[1]] == [_kv_rank(4, worker_id)]

    def test_grouped_rows_count_the_readers_of_each_shard(self):
        rows = ipc_key_to_grouped_object_keys(
            _ipc_key(4), [b"c0"], [0, 1], {0: LAYOUT, 1: LAYOUT}, self.ATTN, self.SHARDS
        )
        assert [
            (row.object_group_id, row.keys[0].kv_rank, row.num_kv_readers)
            for row in rows
        ] == [(0, _kv_rank(4, 0), 2), (0, _kv_rank(4, 1), 2)] + [
            (1, _kv_rank(4, r), 1) for r in range(4)
        ]

    def test_dcp_shards_must_parallel_tp_replicas(self):
        with pytest.raises(ValueError, match="group_dcp_shards"):
            ShardReplicationDesc(group_tp_replicas=(4, 1), group_dcp_shards=(2,))
