# SPDX-License-Identifier: Apache-2.0
"""Feature state survives TP takes and is discarded at session end."""

# Standard
from concurrent.futures import ThreadPoolExecutor

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.multiprocess.modules.blend.request_state import (
    BlendRequestState,
    SparseReadLocks,
)


def _locks() -> SparseReadLocks:
    key = IPCCacheServerKey.from_token_ids("m", 2, None, [], request_id="req")
    obj = ObjectKey(chunk_hash=b"hash", model_name="m", kv_rank=0, object_group_id=0)
    return SparseReadLocks(key, {b"hash": [obj]}, {obj: 2})


def test_take_is_exactly_once_even_across_workers() -> None:
    state = BlendRequestState()
    locks = _locks()
    assert state.replace_locks(locks) is None
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(state.take_locks, ["req"] * 4))
    assert sum(result is locks for result in results) == 1
    assert state.get_owners("req") == locks.owners
    assert state.remove("req") is None
    assert state.get_owners("req") is None


def test_repeated_lookup_returns_old_reservation_for_release() -> None:
    state = BlendRequestState()
    first, second = _locks(), _locks()
    state.replace_locks(first)
    assert state.replace_locks(second) is first
    assert state.remove("req") is second
    assert state.remove("req") is None


def test_coverage_and_owners_are_snapshots_and_removed_together() -> None:
    state = BlendRequestState()
    locks = _locks()
    state.replace_locks(locks)
    owners = state.get_owners("req")
    assert owners is not None
    owners.clear()
    assert state.get_owners("req") == locks.owners
    covered = {1, 2}
    state.set_cached_chunks("req", covered)
    covered.clear()
    assert state.get_cached_chunks("req") == {1, 2}
    state.get_cached_chunks("req").clear()
    assert state.get_cached_chunks("req") == {1, 2}
    state.remove("req")
    assert state.get_cached_chunks("req") == set()
    assert state.get_owners("req") is None
