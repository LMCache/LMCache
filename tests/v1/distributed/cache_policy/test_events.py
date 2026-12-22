# SPDX-License-Identifier: Apache-2.0
"""The shape of a cache event, and its match with the coordinator's events."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.cache_policy.events import CacheEvent, CacheEventType
from lmcache.v1.mp_coordinator import api as coordinator_api

L1 = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL, id="_default")


def test_every_key_has_a_size() -> None:
    keys = _keys()

    event = CacheEvent(CacheEventType.STORE, L1, keys, [4096, 0])
    assert dict(zip(event.keys, event.sizes, strict=True)) == {
        keys[0]: 4096,
        keys[1]: 0,
    }

    with pytest.raises(ValueError):
        CacheEvent(CacheEventType.STORE, L1, keys, [4096])


def test_config_event_carries_no_keys() -> None:
    assert CacheEvent(CacheEventType.CONFIG, L1, [], []).keys == []

    with pytest.raises(ValueError):
        CacheEvent(CacheEventType.CONFIG, L1, _keys(), [0, 0])


def test_shared_types_have_the_coordinator_values() -> None:
    shared = {member.name: member.value for member in coordinator_api.CacheEventType}

    assert shared == {name: CacheEventType[name].value for name in shared}


def _keys() -> list[ObjectKey]:
    return [ObjectKey(ObjectKey.IntHash2Bytes(i), "policy-test", 0) for i in range(2)]
