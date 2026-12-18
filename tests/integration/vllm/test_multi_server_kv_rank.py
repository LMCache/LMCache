# SPDX-License-Identifier: Apache-2.0
"""Tests for global KV rank addressing in multi-server TP deployments."""

# Third Party
import msgspec
import pytest

# First Party
from lmcache.integration.vllm.vllm_multi_process_adapter import ParallelStrategy
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    ObjectKey,
    ShardReplicationDesc,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.multiprocess.modules.kv_events import CommittedKVResidency


def _make_worker_keys(
    *,
    vllm_world_size: int,
    tp_size: int,
    n_servers: int,
    worker_id: int,
    tokens: list[int],
    hashes: list[bytes],
) -> list[ObjectKey]:
    strategy = ParallelStrategy(
        vllm_world_size=vllm_world_size,
        vllm_worker_id=worker_id,
        tp_size=tp_size,
        pp_size=1,
        n_servers=n_servers,
    )
    ipc_key = IPCCacheServerKey.from_token_ids(
        "Qwen/Qwen3-14B",
        strategy.kv_world_size,
        strategy.kv_worker_id,
        tokens,
        0,
        len(tokens),
        "r",
        global_world_size=strategy.kv_global_world_size,
        global_rank_offset=strategy.kv_rank_offset,
    )
    return ipc_key_to_object_keys(
        ipc_key, hashes, [0], DEFAULT_SHARD_REPLICATION_DESC
    )[0]


def test_single_server_keys_unchanged() -> None:
    tokens = list(range(1000, 1512))
    hashes = TokenHasher(chunk_size=256).compute_chunk_hashes(tokens)

    for worker in range(4):
        strategy = ParallelStrategy(
            vllm_world_size=4,
            vllm_worker_id=worker,
            tp_size=4,
            pp_size=1,
            n_servers=1,
        )
        assert strategy.kv_global_world_size == 0
        assert strategy.kv_rank_offset == 0

        obj_keys = _make_worker_keys(
            vllm_world_size=4,
            tp_size=4,
            n_servers=1,
            worker_id=worker,
            tokens=tokens,
            hashes=hashes,
        )
        expected_rank = ObjectKey.ComputeKVRank(4, worker, 4, worker)
        assert all(k.kv_rank == expected_rank for k in obj_keys)


def test_multi_server_tp_workers_have_distinct_object_keys_and_fs_names() -> None:
    tokens = list(range(1000, 1512))
    hashes = TokenHasher(chunk_size=256).compute_chunk_hashes(tokens)

    per_worker = [
        _make_worker_keys(
            vllm_world_size=4,
            tp_size=4,
            n_servers=2,
            worker_id=w,
            tokens=tokens,
            hashes=hashes,
        )
        for w in range(4)
    ]

    chunk0_keys = [keys[0] for keys in per_worker]
    chunk0_ranks = [k.kv_rank for k in chunk0_keys]
    assert chunk0_ranks == [
        ObjectKey.ComputeKVRank(4, 0, 2, 0),
        ObjectKey.ComputeKVRank(4, 1, 2, 1),
        ObjectKey.ComputeKVRank(4, 2, 2, 0),
        ObjectKey.ComputeKVRank(4, 3, 2, 1),
    ]
    assert len(set(chunk0_keys)) == 4

    # Must not collide with a single-server TP=2 deployment either.
    single_tp2_key = _make_worker_keys(
        vllm_world_size=2,
        tp_size=2,
        n_servers=1,
        worker_id=0,
        tokens=tokens,
        hashes=hashes,
    )[0]
    assert single_tp2_key.kv_rank == ObjectKey.ComputeKVRank(2, 0, 2, 0)
    assert single_tp2_key not in chunk0_keys

    # Shared FS L2 filenames must be distinct across servers.
    fs_names = [encode_fs_filename(k) for k in chunk0_keys]
    assert len(set(fs_names)) == 4


def test_scheduler_lookup_expansion_matches_multi_server_workers() -> None:
    tokens = list(range(1000, 1512))
    hashes = TokenHasher(chunk_size=256).compute_chunk_hashes(tokens)

    sched_s0 = IPCCacheServerKey.from_token_ids(
        "Qwen/Qwen3-14B",
        2,
        None,
        tokens,
        0,
        512,
        "r",
        global_world_size=4,
        global_rank_offset=0,
    )
    sched_s1 = IPCCacheServerKey.from_token_ids(
        "Qwen/Qwen3-14B",
        2,
        None,
        tokens,
        0,
        512,
        "r",
        global_world_size=4,
        global_rank_offset=2,
    )

    s0_keys = ipc_key_to_object_keys(
        sched_s0, hashes[:1], [0], DEFAULT_SHARD_REPLICATION_DESC
    )[0]
    s1_keys = ipc_key_to_object_keys(
        sched_s1, hashes[:1], [0], DEFAULT_SHARD_REPLICATION_DESC
    )[0]
    assert [k.kv_rank for k in s0_keys] == [
        ObjectKey.ComputeKVRank(4, 0, 2, 0),
        ObjectKey.ComputeKVRank(4, 1, 2, 1),
    ]
    assert [k.kv_rank for k in s1_keys] == [
        ObjectKey.ComputeKVRank(4, 2, 2, 0),
        ObjectKey.ComputeKVRank(4, 3, 2, 1),
    ]

    # no_worker_id_version must preserve global parallel geometry.
    worker2_key = IPCCacheServerKey.from_token_ids(
        "Qwen/Qwen3-14B",
        2,
        0,
        tokens,
        0,
        512,
        "r",
        global_world_size=4,
        global_rank_offset=2,
    )
    assert worker2_key.no_worker_id_version() == sched_s1


def test_committed_kv_residency_with_multi_server_rank_offset() -> None:
    class _FakeLayouts:
        def find_group_shard_geometry(
            self, model_name: str, world_size: int
        ) -> tuple[list[int], ShardReplicationDesc] | None:
            if model_name == "Qwen/Qwen3-14B" and world_size == 2:
                return ([0], ShardReplicationDesc())
            return None

    residency = CommittedKVResidency(_FakeLayouts())  # type: ignore[arg-type]
    chunk_hash = ObjectKey.IntHash2Bytes(42)
    k_w2 = ObjectKey(
        chunk_hash=chunk_hash,
        model_name="Qwen/Qwen3-14B",
        kv_rank=ObjectKey.ComputeKVRank(4, 2, 2, 0),
    )
    k_w3 = ObjectKey(
        chunk_hash=chunk_hash,
        model_name="Qwen/Qwen3-14B",
        kv_rank=ObjectKey.ComputeKVRank(4, 3, 2, 1),
    )
    residency.commit(k_w2, "l1_0")
    assert not residency.is_committed(k_w2)
    residency.commit(k_w3, "l1_0")
    assert residency.is_committed(k_w2)
    assert residency.is_committed(k_w3)


def test_ipc_key_global_geometry_validation_and_wire_compat() -> None:
    # Older wire payloads without global_world_size / global_rank_offset decode to 0.
    raw = msgspec.msgpack.encode(
        {
            "model_name": "m",
            "world_size": 2,
            "worker_id": 0,
            "token_bytes": b"\x00\x00\x00\x01",
            "start": 0,
            "end": 1,
            "request_id": "r",
        }
    )
    decoded = msgspec.msgpack.decode(raw, type=IPCCacheServerKey)
    assert decoded.global_world_size == 0
    assert decoded.global_rank_offset == 0

    with pytest.raises(ValueError):
        IPCCacheServerKey.from_token_ids(
            "m", 2, 0, [1], 0, 1, "r", global_world_size=1
        )

    with pytest.raises(ValueError):
        IPCCacheServerKey.from_token_ids(
            "m", 2, 0, [1], 0, 1, "r", global_world_size=4, global_rank_offset=3
        )
