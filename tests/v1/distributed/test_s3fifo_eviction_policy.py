# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the MP S3-FIFO eviction policy."""

# Standard
import argparse
import json
import math
import threading

# Third Party
import msgspec
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    add_storage_manager_args,
    parse_args_to_config,
)
from lmcache.v1.distributed.eviction import L1EvictionPolicy, L2EvictionPolicy
from lmcache.v1.distributed.eviction_policy import (
    CreateEvictionPolicy,
    LRUEvictionPolicy,
    S3FIFOEvictionPolicy,
)
from lmcache.v1.distributed.internal_api import EvictionDestination
from lmcache.v1.distributed.l2_adapters.config import (
    add_l2_adapters_args,
    parse_args_to_l2_adapters_config,
)
from lmcache.v1.mp_coordinator.persistence.durable_component import PersistenceType


def _key(chunk_id: int, cache_salt: str = "") -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="model",
        kv_rank=0,
        cache_salt=cache_salt,
    )


def _complete_eviction(
    policy: S3FIFOEvictionPolicy,
    ratio: float,
    key_eligible_filter=None,
) -> list[ObjectKey]:
    actions = policy.get_eviction_actions(
        ratio, key_eligible_filter=key_eligible_filter
    )
    assert len(actions) == 1
    policy.on_keys_removed(actions[0].keys)
    return actions[0].keys


def _run_prefix_scan_workload(
    policy: S3FIFOEvictionPolicy | LRUEvictionPolicy,
    *,
    capacity: int,
    hot_prefixes: list[list[ObjectKey]],
    scan_docs: list[list[ObjectKey]],
    watermark: float = 0.85,
    eviction_ratio: float = 0.2,
) -> tuple[int, int]:
    """Replay a deterministic hot-prefix + one-time-scan workload.

    Models an LLM KV cache where a set of shared hot prefixes (e.g. system
    prompts / multi-turn agent histories) is reused periodically while
    one-time long-document scans stream through.

    Returns:
        ``(hits, lookups)`` counted during the post-scan hot-prefix probe phase.
    """
    resident: set[ObjectKey] = set()

    def _maybe_evict() -> None:
        while len(resident) > int(capacity * watermark):
            actions = policy.get_eviction_actions(eviction_ratio)
            if not actions:
                break
            victims = actions[0].keys
            for k in victims:
                resident.discard(k)
            policy.on_keys_removed(victims)

    def _access_prefix(prefix: list[ObjectKey]) -> int:
        # Prefix-match semantics: hit longest contiguous resident prefix.
        hit_len = 0
        for key in prefix:
            if key in resident:
                hit_len += 1
            else:
                break
        if hit_len > 0:
            policy.on_keys_touched(prefix[:hit_len])
        missing = prefix[hit_len:]
        if missing:
            policy.on_keys_reserved(missing)
            for key in missing:
                resident.add(key)
            policy.on_keys_created(missing)
            _maybe_evict()
        return hit_len

    # 1. Warm hot prefixes so they are reused at least twice before scans.
    for _ in range(3):
        for prefix in hot_prefixes:
            _access_prefix(prefix)

    # 2. Stream one-time long-document scans through the cache.
    for doc in scan_docs:
        _access_prefix(doc)

    # 3. Probe how many hot-prefix chunks survived the scan burst.
    hits = 0
    lookups = 0
    for prefix in hot_prefixes:
        lookups += len(prefix)
        for key in prefix:
            if key in resident:
                hits += 1
            else:
                break
    return hits, lookups


class TestS3FIFOInitAndBasics:
    @pytest.mark.parametrize(
        "bad_ratio",
        [-0.5, 0.0, 1.0, 1.5, math.nan, math.inf, -math.inf, True, False],
    )
    def test_invalid_small_queue_ratio_raises_value_error(
        self, bad_ratio: object
    ) -> None:
        with pytest.raises(ValueError, match="small_queue_ratio"):
            S3FIFOEvictionPolicy(small_queue_ratio=bad_ratio)  # type: ignore[arg-type]

    def test_empty_policy_defaults_and_contracts(self) -> None:
        policy = S3FIFOEvictionPolicy()
        assert policy.support_isolation is False
        assert policy.persistence_type == PersistenceType.CHECKPOINT
        assert policy.name == "s3fifo_state"
        assert policy.get_num_tracked_keys() == 0
        assert policy.get_eviction_actions(0.5) == []
        # Touching or removing unknown keys is a safe no-op.
        policy.on_keys_touched([_key(999)])
        policy.on_keys_removed([_key(999)])
        assert policy.get_num_tracked_keys() == 0


class TestS3FIFOProbationAndPromotion:
    def test_cold_keys_evict_in_fifo_order_and_enter_ghost_after_removal(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.5)
        keys = [_key(i) for i in range(1, 5)]
        for key in keys:
            policy.on_keys_created([key])

        evicted = _complete_eviction(policy, 0.5)

        assert evicted == keys[:2]
        assert policy.get_num_tracked_keys() == 2
        state = policy.get_debug_state()
        assert state["small"] == keys[2:]
        assert state["main"] == []
        assert state["ghost"] == keys[:2]

    def test_batch_order_evicts_later_suffix_chunks_first(self) -> None:
        policy = S3FIFOEvictionPolicy()
        keys = [_key(i) for i in range(1, 4)]
        policy.on_keys_created(keys)

        actions = policy.get_eviction_actions(0.34)

        assert actions[0].keys == [keys[2]]

    def test_touched_small_key_promotes_to_main_instead_of_evicting(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.5)
        k1, k2, k3, k4 = (_key(i) for i in range(1, 5))
        for k in (k1, k2, k3, k4):
            policy.on_keys_created([k])

        # Touch k1 (oldest in small); k2 stays cold at freq=0.
        policy.on_keys_touched([k1])
        evicted = _complete_eviction(policy, 0.25)

        assert evicted == [k2]
        state = policy.get_debug_state()
        assert k1 in state["main"]
        assert state["main_freqs"][k1] == 0
        assert state["ghost"] == [k2]

    def test_touch_saturates_at_three_without_reordering_queue(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.5)
        k1, k2 = _key(1), _key(2)
        policy.on_keys_created([k1])
        policy.on_keys_created([k2])

        for _ in range(10):
            policy.on_keys_touched([k1])

        state = policy.get_debug_state()
        # FIFO order in small is unchanged (k1 remains ahead of k2) and freq caps at 3.
        assert state["small"] == [k1, k2]
        assert state["small_freqs"][k1] == 3
        assert state["small_freqs"][k2] == 0

    def test_main_queue_gives_second_chances_and_does_not_populate_ghost(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.2)
        hot, warm, cold = _key(1), _key(2), _key(3)
        # Put all three into small, touch them, and promote them into main.
        for k in (hot, warm, cold):
            policy.on_keys_created([k])
            policy.on_keys_touched([k])

        # Add a sacrificial cold key so an eviction pass drains small and promotes
        # hot/warm/cold into main while evicting the sacrificial key.
        sacrificial = _key(4)
        policy.on_keys_created([sacrificial])
        evicted_first = _complete_eviction(policy, 0.25)
        assert evicted_first == [sacrificial]

        # All three are now in main with freq=0. Boost hot (freq=2) and warm (freq=1).
        policy.on_keys_touched([hot, hot, warm])
        state = policy.get_debug_state()
        assert state["main"] == [hot, warm, cold]
        assert state["main_freqs"] == {hot: 2, warm: 1, cold: 0}

        # Evict 1 key from main: hot decrements 2->1 & moves to tail;
        # warm decrements 1->0 & moves to tail; cold (freq=0) is evicted!
        evicted_main = _complete_eviction(policy, 0.34)
        assert evicted_main == [cold]
        state_after = policy.get_debug_state()
        assert state_after["main"] == [hot, warm]
        assert state_after["main_freqs"] == {hot: 1, warm: 0}
        # Main evictions do NOT enter ghost (only sacrificial from small is in ghost).
        assert cold not in state_after["ghost"]


class TestS3FIFOGhostAndLifecycle:
    def test_ghost_hit_admits_directly_to_main(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.5)
        k1, k2 = _key(1), _key(2)
        policy.on_keys_created([k1])
        policy.on_keys_created([k2])

        assert _complete_eviction(policy, 0.5) == [k1]
        assert policy.get_debug_state()["ghost"] == [k1]

        # Re-creating k1 hits ghost -> admitted directly to main, removed from ghost.
        policy.on_keys_created([k1])
        state = policy.get_debug_state()
        assert state["main"] == [k1]
        assert state["main_freqs"][k1] == 0
        assert state["ghost"] == []

    def test_ghost_queue_bounded_by_main_capacity_share(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.2)
        # Establish observed capacity = 10 -> small_target = 2, ghost_limit = 8.
        initial = [_key(i) for i in range(10)]
        for k in initial:
            policy.on_keys_created([k])
        assert _complete_eviction(policy, 1.0) == initial

        # Evict 5 more cold keys to exceed ghost_limit (8).
        extra = [_key(i) for i in range(10, 15)]
        for k in extra:
            policy.on_keys_created([k])
        _complete_eviction(policy, 1.0)

        ghost = policy.get_debug_state()["ghost"]
        assert len(ghost) <= 8
        # Most recently evicted keys remain in ghost FIFO.
        assert ghost[-5:] == extra

    def test_selecting_without_removal_keeps_keys_resident_and_out_of_ghost(
        self,
    ) -> None:
        policy = S3FIFOEvictionPolicy()
        k1 = _key(1)
        policy.on_keys_created([k1])

        actions = policy.get_eviction_actions(1.0)
        assert actions[0].keys == [k1]
        assert policy.get_num_tracked_keys() == 1
        assert policy.get_debug_state()["ghost"] == []

    def test_explicit_removal_does_not_add_to_ghost(self) -> None:
        policy = S3FIFOEvictionPolicy()
        k1, k2 = _key(1), _key(2)
        policy.on_keys_created([k1])
        policy.on_keys_created([k2])

        policy.on_keys_removed([k1])
        state = policy.get_debug_state()
        assert state["small"] == [k2]
        assert state["ghost"] == []

    def test_reserve_then_create_does_not_count_as_hit(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.5)
        k1, k2 = _key(1), _key(2)
        policy.on_keys_reserved([k1, k2])
        policy.on_keys_created([k1, k2])

        state = policy.get_debug_state()
        assert state["small"] == [k2, k1]
        assert state["small_freqs"] == {k2: 0, k1: 0}
        assert state["main"] == []

        # Explicit touch still increments frequency and protects k2 on eviction.
        policy.on_keys_touched([k2])
        assert _complete_eviction(policy, 0.5) == [k1]
        assert policy.get_debug_state()["main"] == [k2]

    def test_ghost_hit_during_reserve_admits_to_main_without_extra_freq(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.5)
        k1, k2 = _key(1), _key(2)
        policy.on_keys_created([k1])
        policy.on_keys_created([k2])
        assert _complete_eviction(policy, 0.5) == [k1]

        policy.on_keys_reserved([k1])
        policy.on_keys_created([k1])
        state = policy.get_debug_state()
        assert state["main"] == [k1]
        assert state["main_freqs"][k1] == 0
        assert state["ghost"] == []


class TestS3FIFORatioFilterAndDestination:
    @pytest.mark.parametrize(
        ("ratio", "expected_count"),
        [
            (-1.0, 0),
            (0.0, 0),
            (1e-9, 1),
            (0.25, 2),
            (0.5, 5),
            (1.0, 10),
            (2.0, 10),
        ],
    )
    def test_expected_ratio_clamping_and_minimum_selection(
        self, ratio: float, expected_count: int
    ) -> None:
        policy = S3FIFOEvictionPolicy()
        for i in range(10):
            policy.on_keys_created([_key(i)])

        actions = policy.get_eviction_actions(ratio)
        if expected_count == 0:
            assert actions == []
        else:
            assert len(actions) == 1
            assert len(actions[0].keys) == expected_count
            assert len(set(actions[0].keys)) == expected_count

    def test_key_eligible_filter_skips_locked_keys_across_queues(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.5)
        keys = [_key(i) for i in range(1, 5)]
        for k in keys:
            policy.on_keys_created([k])

        # Lock keys[0] in small -> keys[1] is chosen instead.
        actions = policy.get_eviction_actions(
            0.25, key_eligible_filter=lambda k: k != keys[0]
        )
        assert actions[0].keys == [keys[1]]

        # Lock every key -> no eviction action returned.
        assert (
            policy.get_eviction_actions(1.0, key_eligible_filter=lambda _: False) == []
        )

    def test_ratio_one_evicts_all_eligible_keys_even_after_promotion(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.5)
        keys = [_key(i) for i in range(1, 7)]
        for k in keys:
            policy.on_keys_created([k])
        # Touch half of small so they promote to main during the eviction sweep.
        policy.on_keys_touched(keys[:3])

        evicted = _complete_eviction(policy, 1.0)
        assert len(evicted) == 6
        assert set(evicted) == set(keys)
        assert policy.get_num_tracked_keys() == 0

    def test_destination_registration_overrides_default(self) -> None:
        policy = S3FIFOEvictionPolicy(default_destination=EvictionDestination.L2_CACHE)
        policy.on_keys_created([_key(1)])
        assert (
            policy.get_eviction_actions(0.5)[0].destination
            == EvictionDestination.L2_CACHE
        )

        policy.register_eviction_destination(EvictionDestination.DISCARD)
        policy.register_eviction_destination(EvictionDestination.DISCARD)
        assert (
            policy.get_eviction_actions(0.5)[0].destination
            == EvictionDestination.DISCARD
        )


class TestS3FIFOCheckpointPersistence:
    def test_capture_and_restore_round_trip_preserves_eviction_order(self) -> None:
        policy = S3FIFOEvictionPolicy(
            small_queue_ratio=0.4, section_name="custom_s3fifo"
        )
        assert policy.name == "custom_s3fifo"

        k1, k2, k3, k4, k5 = (_key(i, cache_salt=f"u{i % 2}") for i in range(1, 6))
        for k in (k1, k2, k3, k4, k5):
            policy.on_keys_created([k])
        policy.on_keys_touched([k1, k2, k2])
        # Evict k3 (k1, k2 promote to main with freq=0; k3 goes to ghost).
        assert _complete_eviction(policy, 0.2) == [k3]
        policy.on_keys_touched([k1, k1])  # main_freqs[k1] = 2

        snapshot = policy.capture()
        encoded = msgspec.msgpack.encode(snapshot)
        decoded = msgspec.msgpack.decode(encoded)

        restored = S3FIFOEvictionPolicy(small_queue_ratio=0.4)
        restored.restore(decoded)

        assert restored.get_debug_state() == policy.get_debug_state()
        # Both original and restored pick identical victims on the next eviction.
        assert (
            restored.get_eviction_actions(0.5)[0].keys
            == policy.get_eviction_actions(0.5)[0].keys
        )

    def test_restore_rejects_malformed_state(self) -> None:
        policy = S3FIFOEvictionPolicy()
        with pytest.raises(KeyError):
            policy.restore({"small": []})
        with pytest.raises(ValueError, match="capacity"):
            policy.restore({"small": [], "main": [], "ghost": [], "capacity": -5})


class TestS3FIFOConfigurationAndListeners:
    def test_factory_creates_s3fifo_policy(self) -> None:
        policy = CreateEvictionPolicy(EvictionConfig(eviction_policy="S3FIFO"))
        assert isinstance(policy, S3FIFOEvictionPolicy)

    def test_l1_cli_accepts_s3fifo(self) -> None:
        parser = argparse.ArgumentParser()
        add_storage_manager_args(parser)
        args = parser.parse_args(["--l1-size-gb", "1", "--eviction-policy", "S3FIFO"])

        config = parse_args_to_config(args)

        assert config.eviction_config.eviction_policy == "S3FIFO"

    def test_l1_manager_json_accepts_s3fifo(self) -> None:
        parser = argparse.ArgumentParser()
        add_storage_manager_args(parser)
        spec = {
            "type": "DRAM",
            "tag": "dram0",
            "size_gb": 1,
            "use_lazy": False,
            "eviction": {"eviction_policy": "S3FIFO"},
        }
        args = parser.parse_args(["--l1-manager", json.dumps(spec)])

        config = parse_args_to_config(args)

        assert config.l1_manager_configs[0].eviction is not None
        assert config.l1_manager_configs[0].eviction.eviction_policy == "S3FIFO"

    def test_l2_adapter_config_accepts_s3fifo(self) -> None:
        parser = argparse.ArgumentParser()
        add_l2_adapters_args(parser)
        spec = {
            "type": "mock",
            "max_size_gb": 1,
            "mock_bandwidth_gb": 10,
            "eviction": {"eviction_policy": "S3FIFO"},
        }
        args = parser.parse_args(["--l2-adapter", json.dumps(spec)])

        config = parse_args_to_l2_adapters_config(args)

        assert config.adapters[0].eviction_config is not None
        assert config.adapters[0].eviction_config.eviction_policy == "S3FIFO"

    def test_l1_listener_drives_s3fifo_lifecycle(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.5)
        listener = L1EvictionPolicy(policy)
        k1, k2 = _key(1), _key(2)

        listener.on_l1_keys_reserved_write([k1, k2])
        listener.on_l1_keys_write_finished([k1, k2])

        state = policy.get_debug_state()
        assert state["small"] == [k2, k1]
        assert state["small_freqs"] == {k2: 0, k1: 0}

        listener.on_l1_keys_accessed([k2])
        action = policy.get_eviction_actions(0.5)[0]
        listener.on_l1_keys_deleted_by_manager(action.keys)

        assert action.keys == [k1]
        assert policy.get_debug_state()["main"] == [k2]
        assert policy.get_debug_state()["ghost"] == [k1]

    def test_l2_listener_drives_s3fifo_lifecycle(self) -> None:
        policy = S3FIFOEvictionPolicy(small_queue_ratio=0.5)
        listener = L2EvictionPolicy(policy)
        k1, k2 = _key(1), _key(2)

        listener.on_l2_keys_stored([k1, k2], [1, 1])
        listener.on_l2_keys_accessed([k2])
        action = policy.get_eviction_actions(0.5)[0]
        listener.on_l2_keys_deleted(action.keys)

        assert action.keys == [k1]
        assert policy.get_debug_state()["main"] == [k2]
        assert policy.get_debug_state()["ghost"] == [k1]


class TestS3FIFOConcurrencyAndScanResistance:
    def test_concurrent_operations_remain_consistent(self) -> None:
        policy = S3FIFOEvictionPolicy()
        errors: list[Exception] = []

        def writer(offset: int) -> None:
            try:
                for i in range(200):
                    key = _key(offset + (i % 40))
                    policy.on_keys_reserved([key])
                    policy.on_keys_created([key])
                    policy.on_keys_touched([key])
            except Exception as exc:
                errors.append(exc)

        def evictor() -> None:
            try:
                for _ in range(100):
                    actions = policy.get_eviction_actions(0.25)
                    for action in actions:
                        policy.on_keys_removed(action.keys)
            except Exception as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=writer, args=(0,)),
            threading.Thread(target=writer, args=(20,)),
            threading.Thread(target=evictor),
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors
        state = policy.get_debug_state()
        small_set = set(state["small"])
        main_set = set(state["main"])
        ghost_set = set(state["ghost"])
        # Resident queues and ghost queue must be pairwise disjoint.
        assert small_set.isdisjoint(main_set)
        assert small_set.isdisjoint(ghost_set)
        assert main_set.isdisjoint(ghost_set)
        assert policy.get_num_tracked_keys() == len(small_set) + len(main_set)

    def test_s3fifo_resists_one_time_scan_pollution_better_than_lru(self) -> None:
        # 8 hot shared prefixes x 4 chunks = 32 hot chunks; cache capacity = 64.
        hot_prefixes = [[_key(1000 * p + c) for c in range(4)] for p in range(1, 9)]
        # 20 one-time long-document scans x 6 chunks = 120 cold chunks (~2x cache).
        scan_docs = [[_key(100_000 + 100 * d + c) for c in range(6)] for d in range(20)]

        s3fifo_hits, total = _run_prefix_scan_workload(
            S3FIFOEvictionPolicy(small_queue_ratio=0.1),
            capacity=64,
            hot_prefixes=hot_prefixes,
            scan_docs=scan_docs,
        )
        lru_hits, _ = _run_prefix_scan_workload(
            LRUEvictionPolicy(),
            capacity=64,
            hot_prefixes=hot_prefixes,
            scan_docs=scan_docs,
        )

        # Under a 2x capacity scan burst, LRU flushes all hot prefixes (0% hit),
        # while S3-FIFO filters scans in its small queue and preserves hot prefixes.
        assert lru_hits == 0
        assert s3fifo_hits == total
