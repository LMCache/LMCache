# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for :class:`IsolatedLRUEvictionPolicy`.
"""

# Standard
import tracemalloc

# Third Party
import numpy as np
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.eviction_policy.isolated_lru import (
    IsolatedLRUEvictionPolicy,
)
from lmcache.v1.distributed.internal_api import EvictionDestination
from lmcache.v1.mp_coordinator.utils.encoding import encode_key


def _key(chunk_id: int, cache_salt: str = "") -> ObjectKey:
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="m",
        kv_rank=0,
        cache_salt=cache_salt,
    )


class TestSupportIsolation:
    def test_support_isolation_is_true(self):
        """``IsolatedLRUEvictionPolicy`` reports isolation support so
        the controller routes to the by-cache_salt eviction branch."""
        assert IsolatedLRUEvictionPolicy().support_isolation is True


class TestPerSaltTracking:
    def test_keys_bucketed_by_salt(self):
        """Each ``cache_salt`` lives in its own LRU list; buckets do
        not bleed into each other."""
        p = IsolatedLRUEvictionPolicy()
        p.on_keys_created([_key(1, "alice"), _key(2, "bob"), _key(3, "alice")])
        assert p.get_num_tracked_keys("alice") == 2
        assert p.get_num_tracked_keys("bob") == 1
        assert p.get_num_tracked_keys("charlie") == 0
        assert sorted(p.get_tracked_salts()) == ["alice", "bob"]

    def test_empty_bucket_dropped_after_removal(self):
        """When a bucket empties the policy forgets the salt entirely
        — keeps status / list snapshots compact."""
        p = IsolatedLRUEvictionPolicy()
        p.on_keys_created([_key(1, "alice")])
        p.on_keys_removed([_key(1, "alice")])
        assert "alice" not in p.get_tracked_salts()

    def test_touch_updates_order(self):
        """Touching a key moves it to MRU. After ``on_keys_created``
        the reversed-insertion rule leaves ``k2`` as LRU (first out).
        Touching ``k2`` must promote it so ``k1`` becomes the LRU
        victim — this specifically exercises ``move_to_end`` on an
        existing entry (a no-op touch on the already-MRU key would
        pass the test trivially and hide bugs in the touch path)."""
        p = IsolatedLRUEvictionPolicy()
        k1 = _key(1, "alice")
        k2 = _key(2, "alice")
        p.on_keys_created([k1, k2])
        # Default LRU order now: [k2 (oldest), k1 (newest)].
        p.on_keys_touched([k2])
        # Expected after touch: [k1 (oldest), k2 (newest)].
        actions = p.get_eviction_actions(expected_ratio=0.5, cache_salt="alice")
        evicted = actions[0].keys
        assert evicted == [k1], (
            f"k1 should be LRU after touching k2; got {[k.chunk_hash for k in evicted]}"
        )


class TestScopedEviction:
    def test_scoped_eviction_stays_in_bucket(self):
        """Eviction scoped to a salt only returns keys from that
        bucket — other salts' data is untouched."""
        p = IsolatedLRUEvictionPolicy()
        p.on_keys_created([_key(1, "alice"), _key(2, "bob"), _key(3, "alice")])
        actions = p.get_eviction_actions(expected_ratio=1.0, cache_salt="alice")
        assert len(actions) == 1
        evicted_salts = {k.cache_salt for k in actions[0].keys}
        assert evicted_salts == {"alice"}
        assert len(actions[0].keys) == 2

    def test_scoped_eviction_empty_bucket_returns_empty(self):
        p = IsolatedLRUEvictionPolicy()
        p.on_keys_created([_key(1, "alice")])
        # No bob bucket yet.
        actions = p.get_eviction_actions(expected_ratio=1.0, cache_salt="bob")
        assert actions == []

    def test_missing_cache_salt_raises(self):
        """``IsolatedLRU`` is per-bucket only — calling without an
        explicit ``cache_salt`` raises ``ValueError`` rather than
        silently falling back to a global pool."""
        p = IsolatedLRUEvictionPolicy()
        p.on_keys_created([_key(1, "alice")])
        with pytest.raises(ValueError, match="cache_salt"):
            p.get_eviction_actions(expected_ratio=1.0, cache_salt=None)

    @pytest.mark.parametrize(
        "bad_ratio",
        [
            float("nan"),
            float("inf"),
            float("-inf"),
            np.float32("nan"),
            np.float64("inf"),
            True,
            False,
            None,
            "0.5",
            1 + 0j,
        ],
    )
    @pytest.mark.parametrize("salt", ["alice", "empty_salt"])
    def test_invalid_expected_ratio_raises(self, bad_ratio: object, salt: str) -> None:
        """Non-finite, boolean, or non-real ratios must raise ValueError
        rather than silently clamping NaN/Inf to a full bucket wipe."""
        p = IsolatedLRUEvictionPolicy()
        p.on_keys_created([_key(i, "alice") for i in range(5)])
        with pytest.raises(ValueError, match="expected_ratio"):
            p.get_eviction_actions(
                expected_ratio=bad_ratio,  # type: ignore[arg-type]
                cache_salt=salt,
            )

    @pytest.mark.parametrize(
        ("ratio", "expected_count"),
        [
            (-(10**400), 0),
            (-1.0, 0),
            (-0.0, 0),
            (0, 0),
            (1, 5),
            (2.0, 5),
            (10**400, 5),
        ],
    )
    def test_extreme_finite_ratios_clamp_safely(
        self, ratio: float, expected_count: int
    ) -> None:
        """Finite out-of-range ratios, including huge integers, clamp to [0, 1]."""
        p = IsolatedLRUEvictionPolicy()
        p.on_keys_created([_key(i, "alice") for i in range(5)])
        actions = p.get_eviction_actions(expected_ratio=ratio, cache_salt="alice")
        evicted = [k for action in actions for k in action.keys]
        assert len(evicted) == expected_count


class TestEvictionAmount:
    def test_at_least_one_when_ratio_positive(self):
        """Matches ``LRUEvictionPolicy`` — a positive ratio that rounds
        to zero still yields one eviction so the caller makes forward
        progress."""
        p = IsolatedLRUEvictionPolicy()
        p.on_keys_created([_key(i, "alice") for i in range(3)])
        actions = p.get_eviction_actions(expected_ratio=0.01, cache_salt="alice")
        assert len(actions[0].keys) == 1

    def test_zero_ratio_evicts_nothing(self):
        p = IsolatedLRUEvictionPolicy()
        p.on_keys_created([_key(i, "alice") for i in range(3)])
        assert p.get_eviction_actions(expected_ratio=0.0, cache_salt="alice") == []

    def test_eviction_destination_default_is_discard(self):
        p = IsolatedLRUEvictionPolicy()
        p.on_keys_created([_key(1, "alice")])
        actions = p.get_eviction_actions(expected_ratio=1.0, cache_salt="alice")
        assert actions[0].destination == EvictionDestination.DISCARD

    def test_key_eligible_filter_skips_locked_keys(self):
        """The filter is useful for skipping pinned / locked keys. Any
        key for which the filter returns False should be bypassed when
        choosing victims."""
        p = IsolatedLRUEvictionPolicy()
        k1 = _key(1, "alice")
        k2 = _key(2, "alice")
        p.on_keys_created([k1, k2])
        # Only allow k2 to be evicted.
        actions = p.get_eviction_actions(
            expected_ratio=1.0,
            cache_salt="alice",
            key_eligible_filter=lambda k: k == k2,
        )
        assert actions[0].keys == [k2]


@pytest.mark.parametrize("ratio", [0.0, 1e-10])
def test_small_selection_has_bounded_temporary_memory(ratio: float) -> None:
    """Selecting zero or one victim must not allocate a full-bucket snapshot."""
    policy = IsolatedLRUEvictionPolicy()
    policy.on_keys_created([_key(i, "alice") for i in range(16384)])

    tracemalloc.start()
    try:
        actions = policy.get_eviction_actions(ratio, cache_salt="alice")
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert [key for action in actions for key in action.keys] == (
        [_key(16383, "alice")] if ratio else []
    )
    # Leave ample room for the result, but not a 128 KiB list of all keys.
    assert peak_bytes < 32 * 1024


@pytest.mark.parametrize("ratio", [-1.0, 0.0, 1e-10, 0.3, 1.0, 2.0])
@pytest.mark.parametrize("eligible_ids", [None, {0, 1, 2}, {0, 3, 6, 9}, set()])
def test_selection_preserves_order_and_state(
    ratio: float, eligible_ids: set[int] | None
) -> None:
    """Filtered plans preserve recency and isolation until removal is notified."""
    policy = IsolatedLRUEvictionPolicy()
    alice = [_key(i, "alice") for i in range(10)]
    bob = [_key(i, "bob") for i in range(10)]
    policy.on_keys_created(alice + bob)
    policy.on_keys_touched([alice[9]])
    policy.on_keys_removed([alice[4]])
    eviction_order = [alice[i] for i in (8, 7, 6, 5, 3, 2, 1, 0, 9)]
    eligible = set(alice) if eligible_ids is None else {alice[i] for i in eligible_ids}
    target = max(1, int(9 * min(ratio, 1.0))) if ratio > 0 else 0
    expected = [key for key in eviction_order if key in eligible][:target]
    before = policy.capture()

    for _ in range(2):
        actions = policy.get_eviction_actions(
            ratio,
            key_eligible_filter=None if eligible_ids is None else eligible.__contains__,
            cache_salt="alice",
        )
        assert [key for action in actions for key in action.keys] == expected
        assert policy.capture() == before

    assert policy.get_num_tracked_keys("bob") == len(bob)
    policy.on_keys_removed(expected)
    remaining = policy.get_eviction_actions(1.0, cache_salt="alice")
    assert [key for action in remaining for key in action.keys] == [
        key for key in eviction_order if key not in expected
    ]


class TestDurableState:
    def test_the_restored_order_decides_who_is_evicted_first(self):
        """A restore that reorders a bucket silently changes the victim,
        which no other state would reveal."""
        policy = IsolatedLRUEvictionPolicy()
        # Created in reverse, so 3 sits at the LRU head; touching it sends
        # it to the other end and leaves an order creation alone cannot.
        policy.on_keys_created([_key(i) for i in (1, 2, 3)])
        policy.on_keys_touched([_key(3)])

        restored = IsolatedLRUEvictionPolicy()
        restored.restore(policy.capture())

        assert restored.capture()["buckets"][""] == [
            encode_key(_key(2)),
            encode_key(_key(1)),
            encode_key(_key(3)),
        ]
        victims = restored.get_eviction_actions(expected_ratio=0.4, cache_salt="")
        assert [key.chunk_hash for key in victims[0].keys] == [
            ObjectKey.IntHash2Bytes(2)
        ]

    def test_restore_skips_empty_buckets(self) -> None:
        """Empty restored buckets must not appear in ``get_tracked_salts``."""
        policy = IsolatedLRUEvictionPolicy()
        policy.restore(
            {"buckets": {"empty": [], "alice": [encode_key(_key(1, "alice"))]}}
        )
        assert policy.get_tracked_salts() == ["alice"]
        assert policy.get_num_tracked_keys("empty") == 0
        assert policy.get_num_tracked_keys("alice") == 1

    @pytest.mark.parametrize(
        "bad_state",
        [
            None,
            [],
            {},
            {"buckets": None},
            {"buckets": []},
            {"buckets": {123: []}},
            {"buckets": {"alice": "not-a-list"}},
            {"buckets": {"alice": None}},
        ],
    )
    def test_restore_rejects_malformed_state_without_mutating(
        self, bad_state: object
    ) -> None:
        """Malformed checkpoint sections must raise ValueError and leave
        existing buckets intact."""
        policy = IsolatedLRUEvictionPolicy()
        policy.on_keys_created([_key(1, "alice")])
        before = policy.capture()
        with pytest.raises(ValueError):
            policy.restore(bad_state)  # type: ignore[arg-type]
        assert policy.capture() == before


class TestSectionName:
    """The durable section an ordering writes to is its own, so a process
    keeping one ordering per tier can checkpoint them side by side."""

    def test_defaults_to_the_single_ordering_name(self):
        assert IsolatedLRUEvictionPolicy().name == "lru_order"

    def test_a_named_ordering_writes_its_own_section(self):
        assert IsolatedLRUEvictionPolicy(section_name="l1_lru_order").name == (
            "l1_lru_order"
        )

    def test_two_orderings_do_not_share_a_section(self):
        """A checkpoint is keyed by section name, and refuses a duplicate."""
        l1 = IsolatedLRUEvictionPolicy(section_name="l1_lru_order")
        l2 = IsolatedLRUEvictionPolicy()
        l1.on_keys_created([_key(1)])
        l2.on_keys_created([_key(2)])

        assert l1.name != l2.name
        assert l1.capture()["buckets"][""] == [encode_key(_key(1))]
        assert l2.capture()["buckets"][""] == [encode_key(_key(2))]

    def test_the_section_name_does_not_change_ordering_behavior(self):
        policy = IsolatedLRUEvictionPolicy(section_name="l1_lru_order")
        policy.on_keys_created([_key(i) for i in (1, 2)])
        policy.on_keys_touched([_key(1)])

        victims = policy.get_eviction_actions(expected_ratio=0.5, cache_salt="")

        assert [key.chunk_hash for key in victims[0].keys] == [
            ObjectKey.IntHash2Bytes(2)
        ]
