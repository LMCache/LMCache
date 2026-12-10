# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for store policy interface, DefaultStorePolicy and P2PStorePolicy.

Tests are written against the StorePolicy contract defined in store_policy.py.
"""

# Standard
from typing import Literal, cast

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    Tier,
)
from lmcache.v1.distributed.cache_policy.actions import Copy, Location, Move
from lmcache.v1.distributed.cache_policy.events import CacheEvent, EventKind
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.store_policy import (
    BufferOnlyStorePolicy,
    DefaultStorePolicy,
    StorePolicy,
    create_store_policy,
    uses_store_actions,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L2AdapterDescriptor,
    adapter_config_event,
)

# =============================================================================
# Helpers
# =============================================================================


def make_object_key(chunk_id: int) -> ObjectKey:
    """Create a test ObjectKey with the given chunk ID."""
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=0,
    )


def make_descriptor(index: int) -> L2AdapterDescriptor:
    """Create an L2AdapterDescriptor for testing."""
    config = MockL2AdapterConfig(max_size_gb=1.0, mock_bandwidth_gb=10.0)
    return L2AdapterDescriptor(index=index, config=config)


_L1 = Location(Tier.L1, 7)


def keys_stored(keys: list[ObjectKey]) -> CacheEvent:
    """The event a store controller sends for keys newly written to L1."""
    return CacheEvent(EventKind.KEYS_STORED, keys=keys, location=_L1)


def attach(policy: StorePolicy, *adapters: L2AdapterDescriptor) -> None:
    """Tell ``policy`` about attached L2 adapters, as a store controller does."""
    for adapter in adapters:
        policy.on_event(adapter_config_event(adapter, "attached"))


def moves(actions: list) -> list[tuple[int, object, bool]]:
    """Reduce store actions to (adapter index, keys, keep_src), checking that
    each is a ``Move`` from ``_L1`` to an L2 adapter of this server."""
    reduced: list[tuple[int, object, bool]] = []
    for action in actions:
        assert isinstance(action, Move)
        assert action.src == _L1
        assert action.dst is not None and action.dst.tier is Tier.L2
        assert action.dst.instance is None
        reduced.append((action.dst.index, action.keys, action.keep_src))
    return reduced


# =============================================================================
# DefaultStorePolicy Tests
# =============================================================================


class TestDefaultStorePolicyTargets:
    """Test DefaultStorePolicy.select_store_targets behavior."""

    def test_single_adapter_all_keys(self):
        """All keys should be sent to the single adapter."""
        policy = DefaultStorePolicy([])
        keys = [make_object_key(i) for i in range(3)]
        adapters = [make_descriptor(0)]

        result = policy.select_store_targets(keys, adapters)

        assert 0 in result
        assert result[0] == keys

    def test_multiple_adapters_all_keys_to_each(self):
        """All keys should be sent to every adapter."""
        policy = DefaultStorePolicy([])
        keys = [make_object_key(i) for i in range(3)]
        adapters = [make_descriptor(0), make_descriptor(1)]

        result = policy.select_store_targets(keys, adapters)

        assert len(result) == 2
        assert result[0] == keys
        assert result[1] == keys

    def test_empty_adapters_returns_empty(self):
        """No adapters means no store targets."""
        policy = DefaultStorePolicy([])
        keys = [make_object_key(0)]

        result = policy.select_store_targets(keys, [])

        assert result == {}

    def test_empty_keys_returns_empty_lists(self):
        """Empty keys list should produce empty lists for each adapter."""
        policy = DefaultStorePolicy([])
        adapters = [make_descriptor(0)]

        result = policy.select_store_targets([], adapters)

        assert 0 in result
        assert result[0] == []

    def test_returns_copies_not_references(self):
        """Returned lists should be independent copies of the input."""
        policy = DefaultStorePolicy([])
        keys = [make_object_key(0)]
        adapters = [make_descriptor(0)]

        result = policy.select_store_targets(keys, adapters)

        # Mutating the result should not affect the input
        result[0].append(make_object_key(99))
        assert len(keys) == 1


class TestDefaultStorePolicyDeletions:
    """Test DefaultStorePolicy.select_l1_deletions behavior."""

    def test_never_deletes(self):
        """DefaultStorePolicy should never delete from L1."""
        policy = DefaultStorePolicy([])
        keys = [make_object_key(i) for i in range(5)]

        result = policy.select_l1_deletions(keys, make_descriptor(0))

        assert result == []

    def test_empty_keys_returns_empty(self):
        """Empty input should return empty output."""
        policy = DefaultStorePolicy([])

        result = policy.select_l1_deletions([], make_descriptor(0))

        assert result == []


# =============================================================================
# P2PStorePolicy Tests
# =============================================================================

_LOCAL_DRAM = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
_LOCAL_CXL = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)


class _StubL1:
    """The part of an L1 manager a store policy reads."""

    def __init__(self, tags: MemoryTags, used_bytes: int, total_bytes: int = 1000):
        self._tags = tags
        self._usage = (used_bytes, total_bytes)

    def get_memory_tags(self) -> MemoryTags:
        return self._tags

    def get_memory_usage(self) -> tuple[int, int]:
        return self._usage


def make_peer_descriptor(
    index: int, write_enabled: bool = True, threshold: float = 0.7
) -> L2AdapterDescriptor:
    """Create the descriptor of a P2P adapter for one peer."""
    config = P2PL2AdapterConfig(
        peer_mq_server_url=f"tcp://peer{index}:5555",
        peer_transfer_channel_server_url=f"peer{index}:7600",
        write_enabled=write_enabled,
        write_l1_usage_threshold=threshold,
    )
    return L2AdapterDescriptor(index=index, config=config)


def make_p2p_policy(used_bytes: int, tags: MemoryTags = _LOCAL_DRAM):
    """Create the registered ``p2p`` policy over one L1 of 1000 bytes."""
    l1_manager = cast(L1ManagerInterface, _StubL1(tags, used_bytes))
    return create_store_policy("p2p", [l1_manager])


class TestP2PStorePolicyTargets:
    """Test where P2PStorePolicy sends newly written keys."""

    @pytest.mark.parametrize(
        ("used_bytes", "threshold", "stored_to_peer"),
        [
            pytest.param(699, 0.7, False, id="below-the-threshold"),
            pytest.param(700, 0.7, True, id="at-the-threshold"),
            pytest.param(950, 0.7, True, id="above-the-threshold"),
            pytest.param(600, 0.5, True, id="the-adapters-own-threshold-counts"),
        ],
    )
    def test_peer_gets_keys_only_from_the_usage_threshold_on(
        self, used_bytes: int, threshold: float, stored_to_peer: bool
    ):
        """Objects stay local while the DRAM L1 has room; other adapters get
        every key either way."""
        policy = make_p2p_policy(used_bytes)
        keys = [make_object_key(i) for i in range(3)]
        adapters = [make_descriptor(0), make_peer_descriptor(1, threshold=threshold)]

        targets = policy.select_store_targets(keys, adapters)

        assert targets[0] == keys
        assert (targets.get(1) == keys) is stored_to_peer
        assert set(targets) == ({0, 1} if stored_to_peer else {0})

    def test_write_disabled_peer_never_gets_keys(self):
        """A peer this server only reads from gets no store task at all."""
        policy = make_p2p_policy(used_bytes=1000)
        keys = [make_object_key(0)]

        targets = policy.select_store_targets(
            keys, [make_peer_descriptor(0, write_enabled=False)]
        )

        assert targets == {}

    def test_write_enabled_peers_take_turns(self):
        """Each store task goes to exactly one peer, rotating over the peers
        that accept writes."""
        policy = make_p2p_policy(used_bytes=900)
        adapters = [
            make_peer_descriptor(0),
            make_peer_descriptor(1, write_enabled=False),
            make_peer_descriptor(2),
        ]

        chosen = [
            sorted(policy.select_store_targets([make_object_key(i)], adapters))
            for i in range(4)
        ]

        assert chosen == [[0], [2], [0], [2]]

    def test_without_a_local_dram_l1_no_peer_is_chosen(self):
        """Only the local DRAM L1 is transferable to a peer."""
        policy = make_p2p_policy(used_bytes=1000, tags=_LOCAL_CXL)

        targets = policy.select_store_targets(
            [make_object_key(0)], [make_peer_descriptor(0)]
        )

        assert targets == {}


class TestP2PStorePolicyDeletions:
    """Test which L1 copies P2PStorePolicy drops after a store."""

    @pytest.mark.parametrize(
        ("adapter", "deleted"),
        [
            pytest.param(make_peer_descriptor(0), True, id="write-enabled-peer"),
            pytest.param(
                make_peer_descriptor(0, write_enabled=False),
                False,
                id="write-disabled-peer",
            ),
            pytest.param(make_descriptor(0), False, id="other-adapter"),
        ],
    )
    def test_local_copy_is_dropped_only_after_a_store_into_a_peer(
        self, adapter: L2AdapterDescriptor, deleted: bool
    ):
        policy = make_p2p_policy(used_bytes=900)
        keys = [make_object_key(i) for i in range(2)]

        result = policy.select_l1_deletions(keys, adapter)

        assert result == (keys if deleted else [])


# =============================================================================
# Store actions: get_store_actions answers a KEYS_STORED event
# =============================================================================


class TestAdapterConfigEvent:
    """Test the event that tells a policy about an L2 adapter."""

    def test_names_the_adapter_location_state_and_type(self):
        event = adapter_config_event(make_descriptor(3), "draining")

        assert event.kind is EventKind.CONFIG_CHANGED
        assert event.keys is None
        assert event.location == Location(Tier.L2, 3)
        assert event.attrs == {"state": "draining", "type": "mock"}

    def test_carries_the_settings_the_adapter_config_exposes(self):
        event = adapter_config_event(
            make_peer_descriptor(0, write_enabled=True, threshold=0.5), "attached"
        )

        assert event.attrs == {
            "state": "attached",
            "type": "p2p",
            "write_enabled": True,
            "write_l1_usage_threshold": 0.5,
        }


class TestBuiltInStoreActions:
    """Test what ``default`` and ``skip_l1`` do with newly written keys."""

    @pytest.mark.parametrize(
        ("name", "keep_src"),
        [
            pytest.param("default", True, id="default-keeps-the-L1-copy"),
            pytest.param("skip_l1", False, id="skip_l1-drops-the-L1-copy"),
        ],
    )
    def test_every_attached_adapter_gets_every_key(self, name: str, keep_src: bool):
        policy = create_store_policy(name, [])
        keys = [make_object_key(i) for i in range(3)]
        attach(policy, make_descriptor(0), make_descriptor(4))

        actions = policy.get_store_actions(keys_stored(keys))

        assert moves(actions) == [(0, keys, keep_src), (4, keys, keep_src)]

    def test_without_adapters_nothing_is_done(self):
        policy = create_store_policy("default", [])

        assert policy.get_store_actions(keys_stored([make_object_key(0)])) == []

    @pytest.mark.parametrize("state", ["draining", "removed"])
    def test_adapter_that_stops_taking_stores_gets_no_keys(
        self, state: Literal["draining", "removed"]
    ):
        policy = create_store_policy("default", [])
        keys = [make_object_key(0)]
        attach(policy, make_descriptor(0), make_descriptor(1))

        policy.on_event(adapter_config_event(make_descriptor(0), state))

        assert moves(policy.get_store_actions(keys_stored(keys))) == [(1, keys, True)]

    def test_attaching_an_adapter_twice_stores_once(self):
        policy = create_store_policy("default", [])
        keys = [make_object_key(0)]

        attach(policy, make_descriptor(0), make_descriptor(0))

        assert moves(policy.get_store_actions(keys_stored(keys))) == [(0, keys, True)]

    def test_other_events_do_not_change_the_adapters(self):
        policy = create_store_policy("default", [])
        keys = [make_object_key(0)]
        attach(policy, make_descriptor(0))

        policy.on_event(keys_stored(keys))
        policy.on_event(
            CacheEvent(EventKind.KEYS_EVICTED, keys=keys, location=Location(Tier.L2, 0))
        )

        assert moves(policy.get_store_actions(keys_stored(keys))) == [(0, keys, True)]

    def test_actions_do_not_share_the_event_key_list(self):
        policy = create_store_policy("default", [])
        keys = [make_object_key(0)]
        attach(policy, make_descriptor(0))

        (action,) = policy.get_store_actions(keys_stored(keys))
        action.keys.append(make_object_key(99))

        assert len(keys) == 1


class TestP2PStoreActions:
    """Test what ``p2p`` does with newly written keys."""

    @pytest.mark.parametrize(
        ("used_bytes", "threshold", "moved_to_peer"),
        [
            pytest.param(699, 0.7, False, id="below-the-threshold"),
            pytest.param(700, 0.7, True, id="at-the-threshold"),
            pytest.param(600, 0.5, True, id="the-adapters-own-threshold-counts"),
        ],
    )
    def test_keys_move_to_a_peer_only_from_the_usage_threshold_on(
        self, used_bytes: int, threshold: float, moved_to_peer: bool
    ):
        """Other adapters get a copy either way; a peer takes the keys over,
        so the local copy is dropped."""
        policy = make_p2p_policy(used_bytes)
        keys = [make_object_key(i) for i in range(3)]
        attach(policy, make_descriptor(0), make_peer_descriptor(1, threshold=threshold))

        actions = policy.get_store_actions(keys_stored(keys))

        expected = [(0, keys, True)]
        if moved_to_peer:
            expected.append((1, keys, False))
        assert moves(actions) == expected

    def test_write_disabled_peer_never_gets_keys(self):
        policy = make_p2p_policy(used_bytes=1000)
        attach(policy, make_peer_descriptor(0, write_enabled=False))

        assert policy.get_store_actions(keys_stored([make_object_key(0)])) == []

    def test_write_enabled_peers_take_turns(self):
        policy = make_p2p_policy(used_bytes=900)
        attach(
            policy,
            make_peer_descriptor(0),
            make_peer_descriptor(1, write_enabled=False),
            make_peer_descriptor(2),
        )

        chosen = []
        for i in range(4):
            actions = policy.get_store_actions(keys_stored([make_object_key(i)]))
            chosen.append([index for index, _, _ in moves(actions)])

        assert chosen == [[0], [2], [0], [2]]

    def test_draining_peer_is_skipped(self):
        policy = make_p2p_policy(used_bytes=900)
        keys = [make_object_key(0)]
        attach(policy, make_peer_descriptor(0), make_peer_descriptor(1))

        policy.on_event(adapter_config_event(make_peer_descriptor(0), "draining"))

        for _ in range(2):
            assert moves(policy.get_store_actions(keys_stored(keys))) == [
                (1, keys, False)
            ]

    def test_without_a_local_dram_l1_no_peer_is_chosen(self):
        policy = make_p2p_policy(used_bytes=1000, tags=_LOCAL_CXL)
        attach(policy, make_peer_descriptor(0))

        assert policy.get_store_actions(keys_stored([make_object_key(0)])) == []


class _OldStylePolicy(StorePolicy):
    """A policy written before ``get_store_actions`` existed."""

    def select_store_targets(self, keys, adapters):
        return {}

    def select_l1_deletions(self, keys, adapter):
        return []


class _OldStyleOverBuiltIn(DefaultStorePolicy):
    """Written like ``BufferOnlyStorePolicy`` used to be: a built-in with only
    the L1 deletion decision replaced."""

    def select_l1_deletions(self, keys, adapter):
        return list(keys)


class _ActionsOverOldStyle(_OldStyleOverBuiltIn):
    def get_store_actions(self, event):
        return [Copy(event.keys, event.location, Location(Tier.L2, 0))]


class TestUsesStoreActions:
    """Test which form of the decision a store controller asks a policy for."""

    @pytest.mark.parametrize(
        ("policy_cls", "expected"),
        [
            pytest.param(DefaultStorePolicy, True, id="default"),
            pytest.param(BufferOnlyStorePolicy, True, id="skip_l1"),
            pytest.param(_OldStylePolicy, False, id="old-methods-only"),
            pytest.param(
                _OldStyleOverBuiltIn, False, id="old-method-overrides-a-built-in"
            ),
            pytest.param(
                _ActionsOverOldStyle, True, id="actions-override-an-old-method"
            ),
        ],
    )
    def test_most_derived_decision_method_wins(
        self, policy_cls: type[StorePolicy], expected: bool
    ):
        assert uses_store_actions(policy_cls([])) is expected

    def test_p2p_policy_uses_actions(self):
        assert uses_store_actions(make_p2p_policy(used_bytes=0)) is True
