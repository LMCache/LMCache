# SPDX-License-Identifier: Apache-2.0
"""
Unit tests for plan_store_actions: how a store controller reads the actions a
store policy returns.
"""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    ObjectKey,
    Tier,
)
from lmcache.v1.distributed.cache_policy.actions import (
    Copy,
    Delete,
    Location,
    Move,
    Pin,
    PolicyAction,
)
from lmcache.v1.distributed.storage_controllers.store_plan import (
    StorePlan,
    plan_store_actions,
)

_L1 = Location(Tier.L1, 7)


def make_object_key(chunk_id: int) -> ObjectKey:
    """Create a test ObjectKey with the given chunk ID."""
    return ObjectKey(
        chunk_hash=ObjectKey.IntHash2Bytes(chunk_id),
        model_name="test_model",
        kv_rank=0,
    )


def l2(index: int) -> Location:
    return Location(Tier.L2, index)


def plan(actions: list[PolicyAction]) -> StorePlan:
    """Plan for the store controller of ``_L1`` with L2 adapters 0 and 1."""
    return plan_store_actions(actions, _L1, [0, 1])


class TestStores:
    def test_no_actions_is_an_empty_plan(self):
        assert plan([]) == StorePlan()

    def test_copy_stores_and_keeps_the_l1_copy(self):
        keys = [make_object_key(0), make_object_key(1)]

        result = plan([Copy(keys, _L1, l2(1))])

        assert result == StorePlan(stores={1: keys})

    def test_move_stores_and_drops_the_l1_copy_afterwards(self):
        keys = [make_object_key(0), make_object_key(1)]

        result = plan([Move(keys, _L1, l2(0), keep_src=False)])

        assert result == StorePlan(stores={0: keys}, drop_after_store={0: set(keys)})

    def test_dropping_is_per_adapter(self):
        """A key copied to one adapter and moved to another is dropped from L1
        only once the adapter it moved to holds it."""
        keys = [make_object_key(0)]

        result = plan([Copy(keys, _L1, l2(0)), Move(keys, _L1, l2(1), keep_src=False)])

        assert result == StorePlan(
            stores={0: keys, 1: keys}, drop_after_store={1: set(keys)}
        )

    def test_actions_for_one_adapter_become_one_store(self):
        """A policy that drops only some keys says so with a move and a copy
        to the same adapter; each key is still stored once."""
        a, b, c = (make_object_key(i) for i in range(3))

        result = plan(
            [
                Move([a, b], _L1, l2(0), keep_src=False),
                Copy([b, c], _L1, l2(0)),
            ]
        )

        assert result == StorePlan(stores={0: [a, b, c]}, drop_after_store={0: {a, b}})


class TestDeletions:
    @pytest.mark.parametrize(
        "make_action",
        [
            pytest.param(lambda keys: Delete(keys, _L1), id="delete"),
            pytest.param(
                lambda keys: Move(keys, _L1, None, keep_src=False),
                id="move-without-destination",
            ),
        ],
    )
    def test_both_ways_to_delete_mean_the_same(self, make_action):
        keys = [make_object_key(0), make_object_key(1)]

        result = plan([make_action(keys)])

        assert result == StorePlan(deletions=keys)


class TestRejected:
    @pytest.mark.parametrize(
        "action",
        [
            pytest.param(Pin([make_object_key(0)], _L1), id="pin"),
            pytest.param(
                Copy([make_object_key(0)], Location(Tier.L1, 8), l2(0)),
                id="move-from-another-l1",
            ),
            pytest.param(
                Delete([make_object_key(0)], l2(0)), id="delete-somewhere-else"
            ),
            pytest.param(
                Copy([make_object_key(0)], _L1, l2(5)), id="adapter-not-taking-stores"
            ),
            pytest.param(
                Copy([make_object_key(0)], _L1, Location(Tier.L1, 8)),
                id="destination-not-an-l2-adapter",
            ),
            pytest.param(
                Copy([make_object_key(0)], _L1, Location(Tier.L2, 0, "other-server")),
                id="destination-on-another-server",
            ),
            pytest.param(
                Copy(
                    [
                        GroupedObjectKeys(
                            keys=[make_object_key(0)],
                            object_group_id=0,
                            layout_desc=MemoryLayoutDesc(shapes=[], dtypes=[]),
                        )
                    ],
                    _L1,
                    l2(0),
                ),
                id="grouped-keys",
            ),
        ],
    )
    def test_action_the_controller_cannot_run_is_set_aside(self, action):
        result = plan([action])

        assert result.stores == {}
        assert result.drop_after_store == {}
        assert result.deletions == []
        assert [rejected for rejected, _ in result.rejected] == [action]
        assert result.rejected[0][1]

    def test_rejecting_one_action_keeps_the_others(self):
        keys = [make_object_key(0)]
        pin = Pin(keys, _L1)

        result = plan([pin, Copy(keys, _L1, l2(0))])

        assert result.stores == {0: keys}
        assert [rejected for rejected, _ in result.rejected] == [pin]
