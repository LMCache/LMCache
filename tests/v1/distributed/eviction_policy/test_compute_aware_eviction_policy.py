# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for :class:`ComputeAwareEvictionPolicy`."""

# Standard
from typing import cast
import argparse
import json
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed.api import (
    CHUNK_POSITION_ATTRIBUTE,
    PARENT_CHUNK_HASH_ATTRIBUTE,
    MemoryLayoutDesc,
    ObjectKey,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
    add_storage_manager_args,
    parse_args_to_config,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.eviction import L1EvictionPolicy, L2EvictionPolicy
from lmcache.v1.distributed.eviction_policy import (
    ComputeAwareEvictionPolicy,
    CreateEvictionPolicy,
)
from lmcache.v1.distributed.internal_api import EvictionDestination, L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdaptersConfig,
    add_l2_adapters_args,
    parse_args_to_l2_adapters_config,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext


def _key(
    chunk_id: int,
    *,
    model_name: str = "model",
    kv_rank: int = 0,
    object_group_id: int = 0,
    cache_salt: str = "",
    pos: int | None = None,
    parent_id: int | None = None,
) -> ObjectKey:
    """Create a test ``ObjectKey`` with optional chunk position/parent metadata."""
    extra: dict[str, object] = {}
    if pos is not None:
        extra[CHUNK_POSITION_ATTRIBUTE] = pos
    if parent_id is not None:
        extra[PARENT_CHUNK_HASH_ATTRIBUTE] = ObjectKey.IntHash2Bytes(parent_id)
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name=model_name,
        kv_rank=kv_rank,
        object_group_id=object_group_id,
        cache_salt=cache_salt,
        extra_attributes=extra,
    )


def _chain(
    ids: list[int],
    *,
    start_pos: int = 0,
    parent_id: int | None = None,
    with_metadata: bool = True,
    model_name: str = "model",
    kv_rank: int = 0,
    object_group_id: int = 0,
    cache_salt: str = "",
) -> list[ObjectKey]:
    """Create a contiguous prefix chain of keys."""
    keys: list[ObjectKey] = []
    prev = parent_id
    for offset, cid in enumerate(ids):
        pos = start_pos + offset
        keys.append(
            _key(
                cid,
                model_name=model_name,
                kv_rank=kv_rank,
                object_group_id=object_group_id,
                cache_salt=cache_salt,
                pos=pos if with_metadata else None,
                parent_id=prev if (with_metadata and pos > 0) else None,
            )
        )
        prev = cid
    return keys


def _resident(l1_manager: L1ManagerInterface, keys: list[ObjectKey]) -> list[bool]:
    """Check which keys are currently resident in ``l1_manager``."""
    read = l1_manager.reserve_read(keys)
    found = [k for k in keys if read[k][0] is L1Error.SUCCESS]
    if found:
        l1_manager.finish_read(found)
    return [k in found for k in keys]


def _tracked_count(policy: ComputeAwareEvictionPolicy) -> int:
    """Return tracked key count through the public ``capture()`` interface."""
    return len(cast(list[object], policy.capture()["entries"]))


def _write_l1(
    manager: StorageManager,
    keys: list[ObjectKey],
    layout: MemoryLayoutDesc,
) -> None:
    """Write ``keys`` into ``manager`` via the public reserve/finish API."""
    reserved = manager.reserve_write(keys, layout)
    assert set(reserved) == set(keys)
    manager.finish_write(keys, l1_owners_of(reserved))


class TestComputeAwareConfigurationAndE2E:
    """End-to-end config, StorageManager L1 eviction, and key-resolution tests."""

    def test_factory_and_cli_config_accept_compute_aware(self) -> None:
        """Factory, legacy CLI, multi-L1 JSON, and L2 JSON all wire ComputeAware."""
        policy = CreateEvictionPolicy(EvictionConfig(eviction_policy="ComputeAware"))
        assert isinstance(policy, ComputeAwareEvictionPolicy)

        parser = argparse.ArgumentParser()
        add_storage_manager_args(parser)
        args = parser.parse_args(
            ["--l1-size-gb", "1", "--eviction-policy", "ComputeAware"]
        )
        config = parse_args_to_config(args)
        assert config.eviction_config.eviction_policy == "ComputeAware"
        assert isinstance(
            CreateEvictionPolicy(config.eviction_config), ComputeAwareEvictionPolicy
        )

        multi_l1_spec = {
            "type": "DRAM",
            "tag": "_default",
            "size_gb": 0.1,
            "eviction": {"eviction_policy": "ComputeAware"},
        }
        multi_args = parser.parse_args(["--l1-manager", json.dumps(multi_l1_spec)])
        multi_cfg = parse_args_to_config(multi_args)
        assert multi_cfg.eviction_config.eviction_policy == "ComputeAware"

        l2_parser = argparse.ArgumentParser()
        add_l2_adapters_args(l2_parser)
        l2_spec = {
            "type": "mock",
            "max_size_gb": 1,
            "mock_bandwidth_gb": 10,
            "eviction": {"eviction_policy": "ComputeAware"},
        }
        l2_args = l2_parser.parse_args(["--l2-adapter", json.dumps(l2_spec)])
        l2_cfg = parse_args_to_l2_adapters_config(l2_args)
        assert l2_cfg.adapters[0].eviction_config is not None
        assert l2_cfg.adapters[0].eviction_config.eviction_policy == "ComputeAware"

    def test_storage_manager_l1_eviction_preserves_deep_prefix_over_shallow_one_hits(
        self,
    ) -> None:
        """Through StorageManager, shallow one-hit chunks evict before a deep chain."""
        pool_bytes = 64 * 1024 * 1024
        sm_config = StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=pool_bytes,
                    use_lazy=False,
                    align_bytes=0x1000,
                    shm_name="",
                ),
                write_ttl_seconds=600,
                read_ttl_seconds=300,
            ),
            eviction_config=EvictionConfig(
                eviction_policy="ComputeAware",
                trigger_watermark=0.8,
                eviction_ratio=0.25,
            ),
            l2_adapter_config=L2AdaptersConfig(adapters=[]),
        )
        manager = StorageManager(sm_config)
        try:
            (l1_manager,) = manager.l1_managers()
            _, total_bytes = l1_manager.get_memory_usage()
            # 12 objects stay below 0.8 watermark (~11/14 < 0.8), 14 crosses it.
            object_bytes = total_bytes // 15 // 4096 * 4096
            layout = MemoryLayoutDesc(
                shapes=[torch.Size([object_bytes])], dtypes=[torch.uint8]
            )

            deep_chain = _chain(list(range(100, 108)), start_pos=0)
            _write_l1(manager, deep_chain, layout)

            shallow_keys = [_key(200 + i, pos=0) for i in range(6)]
            for sk in shallow_keys:
                _write_l1(manager, [sk], layout)

            deadline = time.monotonic() + 10.0
            while all(_resident(l1_manager, shallow_keys)):
                assert time.monotonic() < deadline, (
                    "Expected ComputeAware eviction to reclaim shallow one-hit chunks"
                )
                time.sleep(0.05)

            # Deep prefix chain remains completely intact (no prefix holes).
            assert _resident(l1_manager, deep_chain) == [True] * len(deep_chain)
            assert any(not present for present in _resident(l1_manager, shallow_keys))
        finally:
            manager.close()

    def test_resolve_obj_keys_populates_chunk_position_and_parent_hash(self) -> None:
        """MPCacheServerContext.resolve_obj_keys sets depth and parent hash."""
        sm_config = StorageManagerConfig(
            l1_manager_config=L1ManagerConfig(
                memory_config=L1MemoryManagerConfig(
                    size_in_bytes=16 * 1024 * 1024,
                    use_lazy=False,
                    align_bytes=0x1000,
                    shm_name="",
                ),
                write_ttl_seconds=600,
                read_ttl_seconds=300,
            ),
            eviction_config=EvictionConfig(eviction_policy="ComputeAware"),
            l2_adapter_config=L2AdaptersConfig(adapters=[]),
        )
        chunk_size = 4
        ctx = MPCacheServerContext(sm_config, chunk_size=chunk_size)
        try:
            layout = MemoryLayoutDesc(
                shapes=[torch.Size([4, 2])], dtypes=[torch.float16]
            )
            ctx.layout_desc_registry.register(
                model_name="test-model",
                world_size=1,
                layout_desc=layout,
                chunk_size=chunk_size,
                hash_algorithm="blake3",
            )
            token_hasher = ctx.layout_desc_registry.get_token_hasher("test-model", 1)

            tokens_turn1 = pack_token_ids(list(range(12)))
            key_turn1 = IPCCacheServerKey(
                model_name="test-model",
                world_size=1,
                worker_id=0,
                token_bytes=tokens_turn1,
                start=0,
                end=12,
                request_id="req-1",
            )
            (turn1_keys,) = ctx.resolve_obj_keys(key_turn1, [0], token_hasher)
            assert len(turn1_keys) == 3
            assert turn1_keys[0].extra_attributes[CHUNK_POSITION_ATTRIBUTE] == 0
            assert PARENT_CHUNK_HASH_ATTRIBUTE not in turn1_keys[0].extra_attributes
            assert turn1_keys[1].extra_attributes[CHUNK_POSITION_ATTRIBUTE] == 1
            assert (
                turn1_keys[1].extra_attributes[PARENT_CHUNK_HASH_ATTRIBUTE]
                == turn1_keys[0].chunk_hash
            )
            assert turn1_keys[2].extra_attributes[CHUNK_POSITION_ATTRIBUTE] == 2
            assert (
                turn1_keys[2].extra_attributes[PARENT_CHUNK_HASH_ATTRIBUTE]
                == turn1_keys[1].chunk_hash
            )

            # Incremental store starting at chunk 3 must link to chunk 2's hash.
            tokens_turn2 = pack_token_ids(list(range(20)))
            key_turn2 = IPCCacheServerKey(
                model_name="test-model",
                world_size=1,
                worker_id=0,
                token_bytes=tokens_turn2,
                start=12,
                end=20,
                request_id="req-1",
            )
            (turn2_keys,) = ctx.resolve_obj_keys(key_turn2, [0], token_hasher)
            assert len(turn2_keys) == 2
            assert turn2_keys[0].extra_attributes[CHUNK_POSITION_ATTRIBUTE] == 3
            assert (
                turn2_keys[0].extra_attributes[PARENT_CHUNK_HASH_ATTRIBUTE]
                == turn1_keys[2].chunk_hash
            )
            assert turn2_keys[1].extra_attributes[CHUNK_POSITION_ATTRIBUTE] == 4
            assert (
                turn2_keys[1].extra_attributes[PARENT_CHUNK_HASH_ATTRIBUTE]
                == turn2_keys[0].chunk_hash
            )
        finally:
            ctx.close()


class TestComputeAwareConstructor:
    """Parameter validation tests."""

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"sample_size": 0},
            {"sample_size": -5},
            {"sample_size": True},
            {"base_cost": 0.0},
            {"base_cost": -1.0},
            {"base_cost": float("nan")},
            {"base_cost": float("inf")},
            {"base_cost": True},
            {"depth_weight": -0.1},
            {"depth_weight": float("nan")},
            {"depth_weight": float("inf")},
            {"depth_weight": False},
        ],
    )
    def test_invalid_constructor_args_raise_value_error(
        self, kwargs: dict[str, object]
    ) -> None:
        with pytest.raises(ValueError):
            ComputeAwareEvictionPolicy(**kwargs)  # type: ignore[arg-type]


class TestComputeAwareLeafFirst:
    """Tests for prefix-tree leaf invariants and peeling behavior."""

    def test_chain_peels_strictly_from_leaf_to_root(self) -> None:
        policy = ComputeAwareEvictionPolicy()
        chain = _chain([1, 2, 3, 4])
        policy.on_keys_created(chain)

        # Single batch eviction of 100% peels from deepest leaf to root.
        (action,) = policy.get_eviction_actions(1.0)
        assert action.keys == [chain[3], chain[2], chain[1], chain[0]]

        # Incremental single-key evictions with confirmed removal follow same order.
        for expected in reversed(chain):
            (step,) = policy.get_eviction_actions(0.01)
            assert step.keys == [expected]
            policy.on_keys_removed(step.keys)
        assert _tracked_count(policy) == 0

    def test_branching_prefix_protects_shared_parent_until_all_branches_peeled(
        self,
    ) -> None:
        policy = ComputeAwareEvictionPolicy()
        root = _chain([1, 2])
        branch_a = _chain([3], start_pos=2, parent_id=2)
        branch_b = _chain([4], start_pos=2, parent_id=2)
        policy.on_keys_created(root)
        policy.on_keys_created(branch_a)
        policy.on_keys_created(branch_b)

        # First two victims must be the two leaves (branch_a[0], branch_b[0]);
        # shared parent root[1] cannot be evicted before both branches are gone.
        (action,) = policy.get_eviction_actions(1.0)
        assert set(action.keys[:2]) == {branch_a[0], branch_b[0]}
        assert action.keys[2:] == [root[1], root[0]]

    def test_child_arriving_before_parent_links_on_parent_arrival(self) -> None:
        policy = ComputeAwareEvictionPolicy()
        child = _key(2, pos=1, parent_id=1)
        parent = _key(1, pos=0)
        policy.on_keys_created([child])
        policy.on_keys_created([parent])

        # Once parent arrives, child is the only leaf.
        (action,) = policy.get_eviction_actions(0.5)
        assert action.keys == [child]

    def test_incremental_multi_turn_growth_demotes_old_leaf(self) -> None:
        policy = ComputeAwareEvictionPolicy()
        turn1 = _chain([10, 11], start_pos=0)
        turn2 = _chain([12, 13], start_pos=2, parent_id=11)
        policy.on_keys_created(turn1)
        policy.on_keys_created(turn2)

        (action,) = policy.get_eviction_actions(1.0)
        assert action.keys == [turn2[1], turn2[0], turn1[1], turn1[0]]

    def test_fallback_chaining_groups_by_identity_tuple_without_metadata(self) -> None:
        policy = ComputeAwareEvictionPolicy()
        g0 = _chain([1, 2], with_metadata=False, object_group_id=0)
        g1 = _chain([3, 4], with_metadata=False, object_group_id=1)
        policy.on_keys_created([g0[0], g1[0], g0[1], g1[1]])

        (action,) = policy.get_eviction_actions(1.0)
        # Leaves (g0[1], g1[1]) must precede their respective roots (g0[0], g1[0]).
        assert action.keys.index(g0[1]) < action.keys.index(g0[0])
        assert action.keys.index(g1[1]) < action.keys.index(g1[0])


class TestComputeAwareScoringAndClock:
    """Tests for compute-aware scoring formula and per-request logical clock."""

    def test_shallow_one_hit_evicted_before_older_expensive_deep_leaf(self) -> None:
        policy = ComputeAwareEvictionPolicy(base_cost=1.0, depth_weight=1.0)
        # Clock 1: deep prefix chain (pos=0..7, leaf cost = 8.0)
        deep = _chain(list(range(1, 9)), start_pos=0)
        policy.on_keys_created(deep)
        # Clock 2: shallow one-hit chunk (pos=0, leaf cost = 1.0)
        shallow = _key(100, pos=0)
        policy.on_keys_created([shallow])
        # Clock 3: advance clock by touching an unrelated chunk
        other = _chain([200, 201, 202, 203, 204], start_pos=0)
        policy.on_keys_created(other)

        # At clock=3:
        #   shallow: score = 1.0 / (3 - 2) = 1.0
        #   deep[7]: score = 8.0 / (3 - 1) = 4.0
        #   other[4]: score = 5.0 / max(1, 3 - 3) = 5.0
        (action,) = policy.get_eviction_actions(0.01)
        assert action.keys == [shallow]

    def test_per_request_touch_advances_clock_once_and_ignores_untracked(self) -> None:
        policy = ComputeAwareEvictionPolicy(base_cost=1.0, depth_weight=1.0)
        k_old = _key(1, pos=0)
        k_fresh = _key(2, pos=0)
        policy.on_keys_created([k_old])  # clock 1
        policy.on_keys_created([k_fresh])  # clock 2

        # Touching untracked keys must not advance clock.
        policy.on_keys_touched([_key(999, pos=0)])

        # Touching k_old advances clock to 3; now k_fresh (clock 2, age 1, score 1)
        # ties in score with k_old (clock 3, age max(1,0)=1, score 1), so tie-breaker
        # last_access_clock picks k_fresh (clock 2 < clock 3).
        policy.on_keys_touched([k_old])
        (action,) = policy.get_eviction_actions(0.5)
        assert action.keys == [k_fresh]

    def test_tie_breaking_uses_older_clock_then_deeper_pos(self) -> None:
        policy = ComputeAwareEvictionPolicy(base_cost=1.0, depth_weight=1.0)
        # Deep leaf (pos=1, cost=2) at clock 1, shallow leaf (pos=0, cost=1) at
        # clock 2, then advance clock to 3 -> both have score 1.0:
        #   deep (pos=1): 2 / (3 - 1) = 1.0, last_access_clock = 1
        #   shallow (pos=0): 1 / (3 - 2) = 1.0, last_access_clock = 2
        # Older last_access_clock (1 < 2) wins the tie.
        deep = _chain([1, 2], start_pos=0)
        shallow = _key(10, pos=0)
        anchor = _chain([20, 21, 22, 23, 24], start_pos=0)
        policy.on_keys_created(deep)  # clock 1
        policy.on_keys_created([shallow])  # clock 2
        policy.on_keys_created(anchor)  # clock 3

        (action,) = policy.get_eviction_actions(0.01)
        assert action.keys == [deep[1]]

        # With depth_weight=0.0, all positions share cost=1.0; same clock ties break
        # by -pos (deeper suffix evicted first).
        flat = ComputeAwareEvictionPolicy(base_cost=1.0, depth_weight=0.0)
        k_shallow = _key(30, pos=0)
        k_deep = _key(31, pos=5)
        flat.on_keys_created([k_shallow, k_deep])
        (flat_action,) = flat.get_eviction_actions(0.5)
        assert flat_action.keys == [k_deep]

    def test_reserved_then_created_does_not_double_advance_and_abandoned_is_evictable(
        self,
    ) -> None:
        policy = ComputeAwareEvictionPolicy(base_cost=1.0, depth_weight=0.0)
        listener = L1EvictionPolicy(policy)
        k1 = _key(1, pos=0)
        k2 = _key(2, pos=0)
        abandoned = _key(3, pos=0)

        listener.on_l1_keys_reserved_write([k1])  # clock 1
        listener.on_l1_keys_reserved_write([k2])  # clock 2
        # Completing k1 must NOT advance k1's clock past k2.
        listener.on_l1_keys_write_finished([k1])
        listener.on_l1_keys_write_finished([k2])

        (action,) = policy.get_eviction_actions(0.5)
        assert action.keys == [k1]

        # Abandoned reservation (never finished) is still tracked and evictable.
        listener.on_l1_keys_reserved_write([abandoned])
        assert _tracked_count(policy) == 3
        (all_action,) = policy.get_eviction_actions(1.0)
        assert abandoned in all_action.keys

    def test_duplicate_keys_in_reserved_and_created_batch_keep_single_clock(
        self,
    ) -> None:
        policy = ComputeAwareEvictionPolicy(base_cost=1.0, depth_weight=0.0)
        k_a = _key(1)
        k_b = _key(2)
        k_c = _key(3)

        policy.on_keys_reserved([k_a, k_a, k_b])
        clock_after_reserve = policy.capture()["request_clock"]
        # Duplicate k_a in on_keys_created must not consume pending admission
        # twice or advance the clock and split k_a/k_b timestamps.
        policy.on_keys_created([k_a, k_a, k_b])
        assert policy.capture()["request_clock"] == clock_after_reserve
        assert _tracked_count(policy) == 2

        # Fallback chaining on [k_a, k_a, k_b] must still link k_b -> k_a (leaf first).
        (action,) = policy.get_eviction_actions(1.0)
        assert action.keys == [k_b, k_a]

        # Duplicate keys in direct on_keys_created advance clock once.
        policy.on_keys_created([k_c, k_c])
        assert policy.capture()["request_clock"] == cast(int, clock_after_reserve) + 1


class TestComputeAwareEvictionContract:
    """Tests for filtering, non-mutation, destinations, sampling, and listeners."""

    def test_ineligible_leaf_protects_entire_ancestor_chain(self) -> None:
        policy = ComputeAwareEvictionPolicy()
        pinned_chain = _chain([1, 2, 3], start_pos=0)
        free_chain = _chain([10, 11], start_pos=0)
        policy.on_keys_created(pinned_chain)
        policy.on_keys_created(free_chain)

        # Leaf pinned_chain[2] is locked; none of pinned_chain may be evicted.
        (action,) = policy.get_eviction_actions(
            1.0, key_eligible_filter=lambda k: k != pinned_chain[2]
        )
        assert action.keys == [free_chain[1], free_chain[0]]

    def test_ineligible_parent_allows_evicting_eligible_leaf_only(self) -> None:
        policy = ComputeAwareEvictionPolicy()
        chain = _chain([1, 2, 3], start_pos=0)
        policy.on_keys_created(chain)

        # Middle chunk chain[1] is locked: leaf chain[2] can be evicted, then
        # peeling stops at chain[1] (protecting both chain[1] and chain[0]).
        (action,) = policy.get_eviction_actions(
            1.0, key_eligible_filter=lambda k: k != chain[1]
        )
        assert action.keys == [chain[2]]

    def test_get_eviction_actions_non_mutating_and_ratio_boundaries(self) -> None:
        policy = ComputeAwareEvictionPolicy(
            default_destination=EvictionDestination.L2_CACHE
        )
        assert policy.get_eviction_actions(0.5) == []

        chain = _chain([1, 2, 3], start_pos=0)
        policy.on_keys_created(chain)
        assert policy.get_eviction_actions(0.0) == []
        assert policy.get_eviction_actions(-0.5) == []

        first = policy.get_eviction_actions(0.01)
        second = policy.get_eviction_actions(0.01)
        assert first == second
        assert first[0].keys == [chain[2]]
        assert first[0].destination == EvictionDestination.L2_CACHE
        assert _tracked_count(policy) == 3

        policy.register_eviction_destination(EvictionDestination.DISCARD)
        (full_action,) = policy.get_eviction_actions(2.0)
        assert full_action.destination == EvictionDestination.DISCARD
        assert full_action.keys == [chain[2], chain[1], chain[0]]

    def test_sampling_is_deterministic_with_seed(self) -> None:
        leaves = [_key(i, pos=0) for i in range(50)]
        p1 = ComputeAwareEvictionPolicy(sample_size=8, seed=42)
        p2 = ComputeAwareEvictionPolicy(sample_size=8, seed=42)
        for key in leaves:
            p1.on_keys_created([key])
            p2.on_keys_created([key])

        (a1,) = p1.get_eviction_actions(0.2)
        (a2,) = p2.get_eviction_actions(0.2)
        assert a1.keys == a2.keys
        assert len(a1.keys) == 10

    def test_l2_listener_drives_full_lifecycle(self) -> None:
        policy = ComputeAwareEvictionPolicy()
        listener = L2EvictionPolicy(policy)
        chain = _chain([1, 2, 3], start_pos=0)

        listener.on_l2_keys_stored(chain, [1, 1, 1])
        listener.on_l2_keys_accessed(chain)
        (action,) = policy.get_eviction_actions(0.34)
        assert action.keys == [chain[2]]
        listener.on_l2_keys_deleted(action.keys)
        assert _tracked_count(policy) == 2

    def test_multi_node_cycle_upserts_never_create_unevictable_cycles(self) -> None:
        """Upserting conflicting parent edges must never form unevictable cycles."""
        policy = ComputeAwareEvictionPolicy()
        key_a = _key(1, pos=0)
        key_b = _key(2, pos=1, parent_id=1)
        policy.on_keys_created([key_a, key_b])

        # Upsert A with pos=2 and parent=B: must remain acyclic and fully evictable.
        policy.on_keys_created([_key(1, pos=2, parent_id=2)])
        (action,) = policy.get_eviction_actions(1.0)
        assert set(action.keys) == {key_a, key_b}
        assert action.keys == [key_a, key_b]

        # 3-node chain A -> B -> C followed by upserting A(pos=3, parent=C).
        p3 = ComputeAwareEvictionPolicy()
        c_a, c_b, c_c = _chain([10, 11, 12], start_pos=0)
        p3.on_keys_created([c_a, c_b, c_c])
        p3.on_keys_created([_key(10, pos=3, parent_id=12)])
        (a3,) = p3.get_eviction_actions(1.0)
        assert set(a3.keys) == {c_a, c_b, c_c}

        # Waiting child B(pos=1, parent=A) before A(pos=0, parent=B) arrives.
        pw = ComputeAwareEvictionPolicy()
        wb = _key(21, pos=1, parent_id=20)
        wa = _key(20, pos=0, parent_id=21)
        pw.on_keys_created([wb])
        pw.on_keys_created([wa])
        (aw,) = pw.get_eviction_actions(1.0)
        assert aw.keys == [wb, wa]

    def test_parent_removal_and_readmission_reattaches_resident_child(self) -> None:
        """Removing a parent preserves child linkage so re-admitted parent stays
        protected while the child is resident and locked."""
        policy = ComputeAwareEvictionPolicy()
        parent, child = _chain([1, 2], start_pos=0)
        policy.on_keys_created([parent, child])

        # Parent removed while child stays resident.
        policy.on_keys_removed([parent])
        assert _tracked_count(policy) == 1

        # Re-admit parent (e.g. prefetched back from L2); child is locked.
        policy.on_keys_created([_key(1, pos=0)])
        assert _tracked_count(policy) == 2
        assert (
            policy.get_eviction_actions(1.0, key_eligible_filter=lambda k: k != child)
            == []
        )

        # Unlocking allows normal leaf-first peeling [child, parent].
        (action,) = policy.get_eviction_actions(1.0)
        assert action.keys == [child, parent]

        # If child is removed while parent is absent, later parent re-admission
        # leaves parent as an ordinary evictable leaf.
        policy.on_keys_removed([parent])
        policy.on_keys_removed([child])
        policy.on_keys_created([_key(1, pos=0)])
        (leaf_action,) = policy.get_eviction_actions(1.0)
        assert leaf_action.keys == [parent]

    def test_wide_leaf_batch_eviction_maintains_zero_prefix_holes(self) -> None:
        """Wide-leaf sampled batch eviction hits target count with zero holes."""
        policy = ComputeAwareEvictionPolicy(sample_size=32, seed=7)
        resident: set[ObjectKey] = set()
        parent_map: dict[ObjectKey, ObjectKey | None] = {}
        cid = 1
        for _ in range(300):
            ids = [cid, cid + 1, cid + 2, cid + 3]
            cid += 4
            chain = _chain(ids, start_pos=0)
            policy.on_keys_created(chain)
            resident.update(chain)
            for idx, key in enumerate(chain):
                parent_map[key] = chain[idx - 1] if idx > 0 else None

        (action,) = policy.get_eviction_actions(0.1)
        assert len(action.keys) == 120
        assert len(set(action.keys)) == 120
        policy.on_keys_removed(action.keys)
        resident.difference_update(action.keys)

        for key in resident:
            parent = parent_map[key]
            assert parent is None or parent in resident


class TestComputeAwareCheckpoint:
    """Durable checkpoint capture/restore tests."""

    def test_name_and_json_roundtrip_capture_restore(self) -> None:
        policy = ComputeAwareEvictionPolicy(base_cost=1.0, depth_weight=1.0)
        assert policy.name == "compute_aware_eviction_policy"

        deep = _chain([1, 2, 3, 4], start_pos=0)
        shallow = _key(99, pos=0)
        policy.on_keys_created(deep)  # clock 1
        policy.on_keys_created([shallow])  # clock 2
        policy.on_keys_touched(deep)  # clock 3

        captured = policy.capture()
        roundtripped = json.loads(json.dumps(captured))

        restored = ComputeAwareEvictionPolicy(base_cost=1.0, depth_weight=1.0)
        restored.restore(roundtripped)

        assert _tracked_count(restored) == _tracked_count(policy)
        assert restored.get_eviction_actions(1.0) == policy.get_eviction_actions(1.0)

    def test_restore_rejects_cycles_duplicates_and_bad_depths_atomically(self) -> None:
        """Malformed checkpoints raise ValueError without mutating existing state."""
        policy = ComputeAwareEvictionPolicy()
        existing = _chain([100, 101], start_pos=0)
        policy.on_keys_created(existing)
        snapshot_before = policy.capture()

        def _entry(cid: int, pos: int, parent_id: int | None) -> dict[str, object]:
            encoded = _key(cid).to_encoded_object_key()
            return {
                "key": {
                    "chunk_hash_hex": encoded.chunk_hash_hex,
                    "model_name": encoded.model_name,
                    "kv_rank": encoded.kv_rank,
                    "object_group_id": encoded.object_group_id,
                    "cache_salt": encoded.cache_salt,
                    "tags": {},
                },
                "pos": pos,
                "last_access_clock": 1,
                "parent_chunk_hash_hex": (
                    ObjectKey.IntHash2Bytes(parent_id).hex()
                    if parent_id is not None
                    else None
                ),
            }

        invalid_states: list[dict[str, object]] = [
            # Duplicate keys
            {"request_clock": 1, "entries": [_entry(1, 0, None), _entry(1, 0, None)]},
            # Self-loop
            {"request_clock": 1, "entries": [_entry(1, 1, 1)]},
            # 2-node cycle A <-> B
            {"request_clock": 1, "entries": [_entry(1, 0, 2), _entry(2, 1, 1)]},
            # Non-increasing depth (parent pos 2 >= child pos 1)
            {"request_clock": 1, "entries": [_entry(1, 2, None), _entry(2, 1, 1)]},
        ]

        for bad_state in invalid_states:
            with pytest.raises(ValueError):
                policy.restore(bad_state)
            assert policy.capture() == snapshot_before
