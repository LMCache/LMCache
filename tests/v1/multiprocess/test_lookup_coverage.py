# SPDX-License-Identifier: Apache-2.0
"""Opted-in lookup retains one attention hole and exact owner-held suffixes."""

# Standard

# Third Party
import pytest

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.distributed.api import PrefetchResult
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import Session
from tests.v1.multiprocess.test_lookup_load_policy import CHUNK_SIZE, _ctx, _key


def _bits(pattern: str) -> Bitmap:
    result = Bitmap(len(pattern))
    for i, value in enumerate(pattern):
        if value == "1":
            result.set(i)
    return result


@pytest.mark.parametrize(
    "pattern,expected",
    [
        ("011", 3),
        ("101", 3),
        ("110", 3),
        ("111", 3),
        ("000", 0),
        ("100", 1),
        ("010", 0),
    ],
)
def test_lookup_coverage_preserves_one_hole_and_releases_only_owned_keys(
    pattern: str, expected: int
) -> None:
    ctx = _ctx()
    session = Session("req-1", ctx.layout_desc_registry.get_token_hasher())
    ctx.session_manager.get_or_create.return_value = session
    ctx.session_manager.get.return_value = session
    key = _key({"holemiss_coverage": True})
    module = LookupModule(ctx)
    module.lookup(key, tp_size=1)
    spec = ctx.storage_manager.submit_prefetch_task.call_args.args[0]
    assert spec.fetching_policy == "full"
    keys = spec.key_groups[0].keys
    present = {key: 7 for i, key in enumerate(keys) if pattern[i] == "1"}
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[_bits(pattern)],
        l1_hit_cells=[_bits("000")],
        l2_hit_cells=[_bits(pattern)],
        l1_owners=present,
    )
    assert module.query_prefetch_status("req-1") == expected * CHUNK_SIZE
    held = {key: owner for key, owner in present.items() if keys.index(key) < expected}
    assert session.get_prefetch_owners() == held
    released = {
        key
        for call in ctx.storage_manager.finish_read_prefetched.call_args_list
        for key in call.args[0]
    }
    assert released == set(present) - set(held)
    # Abandoning the load must not unlock the nonexistent hole or another reader.
    module.free_lookup_locks(key, tp_size=1)
    released = {
        key
        for call in ctx.storage_manager.finish_read_prefetched.call_args_list
        for key in call.args[0]
    }
    assert released == set(present)


def test_legacy_lookup_keeps_prefix_semantics() -> None:
    ctx = _ctx()
    module = LookupModule(ctx)
    module.lookup(_key(None), tp_size=1)
    spec = ctx.storage_manager.submit_prefetch_task.call_args.args[0]
    assert spec.fetching_policy == "prefix"
    ctx.storage_manager.query_prefetch_status.return_value = PrefetchResult(
        hit_cells=[_bits("101")],
        l1_hit_cells=[_bits("000")],
        l2_hit_cells=[_bits("101")],
    )
    assert module.query_prefetch_status("req-1") == CHUNK_SIZE
