# SPDX-License-Identifier: Apache-2.0
"""Tests for StoreController's shape grouping of newly written keys."""

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.storage_controllers.store_controller import (
    _group_keys_by_shape,
)


def test_group_keys_by_shape_separates_object_groups() -> None:
    """Keys of different object groups do not share a store task, even when
    they share model name and kv rank."""
    keys = [
        ObjectKey(b"a", "hybrid", 0, object_group_id=0),
        ObjectKey(b"b", "hybrid", 0, object_group_id=1),
        ObjectKey(b"c", "hybrid", 0, object_group_id=0),
        ObjectKey(b"d", "hybrid", 1, object_group_id=0),
        ObjectKey(b"e", "other", 0, object_group_id=0),
    ]
    grouped = _group_keys_by_shape(keys)

    assert grouped == {
        ("hybrid", 0, 0): [keys[0], keys[2]],
        ("hybrid", 0, 1): [keys[1]],
        ("hybrid", 1, 0): [keys[3]],
        ("other", 0, 0): [keys[4]],
    }
