# SPDX-License-Identifier: Apache-2.0
"""A policy decides only what it overrides; asking for the rest raises."""

# Standard
from collections.abc import Callable

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import (
    CacheEvent,
    CacheEventType,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
)
from lmcache.v1.distributed.cache_policy.actions import Delete, PolicyAction
from lmcache.v1.distributed.cache_policy.policy import CachePolicy
from lmcache.v1.multiprocess.kv_load_policy import KVLoadContext

L1 = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL, id="_default")
REQUEST = KVLoadContext(
    request_id="r",
    model_name="m",
    chunk_size=256,
    num_lookup_tokens=0,
    request_configs=None,
)


class _EvictingPolicy(CachePolicy):
    """Decides evictions and nothing else."""

    def get_eviction_actions(self) -> list[PolicyAction]:
        return [Delete(keys=[], location=L1)]


@pytest.mark.parametrize(
    "ask",
    [
        lambda policy: policy.get_lookup_actions([], REQUEST),
        lambda policy: policy.get_write_actions([]),
        lambda policy: policy.get_store_actions([], L1),
        lambda policy: policy.get_load_actions([], {}, "prefix"),
        lambda policy: policy.get_eviction_actions(),
        lambda policy: policy.get_actions(),
    ],
    ids=["lookup", "write", "store", "load", "eviction", "actions"],
)
def test_a_decision_the_policy_does_not_override_raises(
    ask: Callable[[CachePolicy], list[PolicyAction]],
) -> None:
    with pytest.raises(NotImplementedError, match="CachePolicy"):
        ask(CachePolicy())


def test_on_event_does_nothing_unless_overridden() -> None:
    CachePolicy().on_event(CacheEvent(CacheEventType.STORE, L1, [], []))


def test_overriding_one_decision_leaves_the_others_raising() -> None:
    policy = _EvictingPolicy()

    assert policy.get_eviction_actions() == [Delete(keys=[], location=L1)]
    with pytest.raises(NotImplementedError, match="_EvictingPolicy"):
        policy.get_write_actions([])
    with pytest.raises(NotImplementedError, match="_EvictingPolicy"):
        policy.get_actions()
