# SPDX-License-Identifier: Apache-2.0
"""Admission of a second LOOKUP while its warm-up still holds read locks."""

# Standard
from dataclasses import replace
from typing import cast
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import L1ManagerId, MemoryLayoutDesc, PrefetchPriority
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.multiprocess.engine_context import (
    LayoutDescRegistry,
    MPCacheServerContext,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager
from tests.v1.distributed.utils import l1_managers_of, record_l1_managers, wait_until


@pytest.mark.parametrize("other_first", [False, True])
def test_partial_warmup_does_not_block_relookup_or_other_requests(
    monkeypatch: pytest.MonkeyPatch,
    other_first: bool,
) -> None:
    """Only three of six objects are in L2. With an eight-object budget,
    a small lookup behind the re-lookup must also complete. A larger one
    queued first must let the re-lookup run before the warm-up unlocks.
    """
    record_l1_managers(monkeypatch)
    chunk = 16
    size = 1024 * 1024
    layout = MemoryLayoutDesc([torch.Size([size])], [torch.uint8])
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(size_in_bytes=16 * size, use_lazy=False)
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(
            adapters=[MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10)]
        ),
    )
    ctx = MPCacheServerContext(config, chunk_size=chunk)
    try:
        ctx.layout_desc_registry.register("m", 1, layout, chunk, "blake3")
        module = LookupModule(ctx)
        warm = IPCCacheServerKey.from_token_ids(
            "m", 1, None, range(6 * chunk), end=6 * chunk, request_id="warm"
        )
        sm = ctx.storage_manager
        (l1,) = l1_managers_of(sm)
        adapter = cast(MockL2Adapter, sm.l2_adapters()[0][1])
        store = replace(warm, request_id="store", worker_id=0, end=3 * chunk)
        (keys,) = ctx.resolve_obj_keys(store, [0], ctx.default_token_hasher)
        other = replace(warm, request_id="other", cache_salt="other")
        other_store = replace(other, request_id="other-store", worker_id=0, end=chunk)
        (other_keys,) = ctx.resolve_obj_keys(other_store, [0], ctx.default_token_hasher)
        keys += other_keys
        _, owners = sm.reserve_write(keys, layout)
        sm.finish_write(keys, owners)
        assert wait_until(
            lambda: all(
                adapter.debug_has_key(k) and l1.is_key_evictable(k) for k in keys
            )
        )
        sm.clear()

        module.lookup(warm, 1)
        assert module.wait_prefetch_status("warm", 5) == 3 * chunk
        assert l1.get_prefetch_locked_bytes() == 3 * size

        if other_first:
            module.lookup(other, 1)
        second = replace(
            warm,
            request_id="second",
            request_configs={"lmcache.hint.held_lookup_id": "warm"},
        )
        module.lookup(second, 1)
        if not other_first:
            module.lookup(replace(other, end=chunk), 1)
        assert module.wait_prefetch_status("second", 5) == 3 * chunk
        if not other_first:
            assert module.wait_prefetch_status("other", 5) == chunk
            module.free_lookup_locks(replace(other, end=chunk), 1)
        module.free_lookup_locks(replace(second, end=3 * chunk), 1)
        assert l1.get_prefetch_locked_bytes() == 3 * size
        module.free_lookup_locks(replace(warm, end=3 * chunk), 1)
        if other_first:
            assert module.wait_prefetch_status("other", 5) == chunk
            module.free_lookup_locks(replace(other, end=chunk), 1)
        assert l1.get_prefetch_locked_bytes() == 0
    finally:
        ctx.close()


def test_relookup_counts_only_retained_objects_of_each_group() -> None:
    """A three-chunk hit retains three KV objects but only one state object.
    Neither an unrelated lookup nor one naming an ended session gets credit.
    """
    ctx = MagicMock()
    ctx.event_bus.has_subscribers.return_value = False
    ctx.session_manager = SessionManager(TokenHasher(16), cleanup_interval=None)
    ctx.layout_desc_registry = LayoutDescRegistry()
    kv = MemoryLayoutDesc([torch.Size([8])], [torch.float16])
    state = MemoryLayoutDesc([torch.Size([3])], [torch.float32])
    ctx.layout_desc_registry.register(
        "m",
        1,
        kv,
        16,
        "blake3",
        attn_desc=AttnWindowDesc([-1, 1]),
        group_layout_descs={0: kv, 1: state},
    )
    module = LookupModule(ctx)
    warm = IPCCacheServerKey.from_token_ids(
        "m", 1, None, range(96), end=96, request_id="warm"
    )
    module.lookup(warm, 1)
    submit = ctx.storage_manager.submit_prefetch_task
    first = submit.call_args.args[0]
    assert (first.held_bytes, first.priority) == (0, PrefetchPriority.NORMAL)
    full, window = first.key_groups
    retained = [*full.keys[:3], window.keys[2]]
    ctx.session_manager.get("warm").record_prefetch_result(
        3, (0, 1), dict.fromkeys(retained, L1ManagerId(0))
    )

    key = replace(
        warm,
        request_id="second",
        request_configs={"lmcache.hint.held_lookup_id": "warm"},
    )
    module.lookup(key, 1)
    second = submit.call_args.args[0]
    assert second.held_bytes == 3 * 16 + 12
    assert second.priority == PrefetchPriority.HIGH

    module.lookup(replace(key, request_id="other", cache_salt="other"), 1)
    unrelated = submit.call_args.args[0]
    assert (unrelated.held_bytes, unrelated.priority) == (0, PrefetchPriority.NORMAL)

    module.end_session("warm")
    module.lookup(replace(key, request_id="late"), 1)
    late = submit.call_args.args[0]
    assert (late.held_bytes, late.priority) == (0, PrefetchPriority.NORMAL)
