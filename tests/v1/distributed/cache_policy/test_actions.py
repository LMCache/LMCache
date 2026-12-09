# SPDX-License-Identifier: Apache-2.0
"""The action vocabulary: shorthand constructors and the actions that cannot
be built."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.distributed.cache_policy.actions import (
    Copy,
    Delete,
    Location,
    Move,
    Pin,
    Unpin,
    new_action_id,
)

L0 = Location(Tier.L0)
L1 = Location(Tier.L1)
L2 = Location(Tier.L2)


def _keys() -> list[ObjectKey]:
    return [ObjectKey(ObjectKey.IntHash2Bytes(i), "policy-test", 0) for i in range(2)]


def test_location_names_exactly_one_tier() -> None:
    with pytest.raises(ValueError):
        Location(Tier.ALL)


def test_copy_is_a_move_that_keeps_its_source() -> None:
    keys = _keys()

    action = Copy(keys, L1, L2)

    assert isinstance(action, Move)
    assert (action.keys, action.src, action.dst) == (keys, L1, L2)
    assert action.keep_src is True


def test_delete_names_the_keys_and_where_they_leave() -> None:
    keys = _keys()

    action = Delete(keys, L1)

    assert not isinstance(action, Move)
    assert (action.keys, action.location) == (keys, L1)


def test_delete_cannot_target_the_engine() -> None:
    with pytest.raises(ValueError):
        Delete(_keys(), L0)


def test_unpin_releases_the_keys_at_the_location() -> None:
    keys = _keys()

    action = Unpin(keys, L2)

    assert (action.keys, action.location) == (keys, L2)
    assert action.pinned is False


def test_every_action_gets_its_own_id() -> None:
    keys = _keys()

    ids = [
        Copy(keys, L1, L2).id,
        Move(keys, L1, L2, keep_src=False).id,
        Delete(keys, L1).id,
        Pin(keys, L1).id,
        Unpin(keys, L1).id,
        new_action_id(),
    ]

    assert len(set(ids)) == len(ids)


def test_move_out_of_the_engine_must_keep_its_source() -> None:
    with pytest.raises(ValueError):
        Move(_keys(), L0, L1, keep_src=False)


def test_an_action_keeps_the_id_it_is_given() -> None:
    action_id = new_action_id()

    action = Move(_keys(), L1, L2, keep_src=True, id=action_id)

    assert action.id == action_id


def test_move_into_the_engine_may_drop_its_source() -> None:
    action = Move(_keys(), L1, L0, keep_src=False)

    assert action.dst == L0
