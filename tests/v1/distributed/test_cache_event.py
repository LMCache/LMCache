# SPDX-License-Identifier: Apache-2.0
"""The shape of a cache event."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import (
    CacheEvent,
    CacheEventType,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)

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


def _keys() -> list[ObjectKey]:
    return [ObjectKey(ObjectKey.IntHash2Bytes(i), "policy-test", 0) for i in range(2)]
