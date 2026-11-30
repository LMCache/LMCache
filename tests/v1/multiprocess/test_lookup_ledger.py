# SPDX-License-Identifier: Apache-2.0
"""Lookup ownership and session destruction through public interfaces."""

# Standard
from unittest.mock import MagicMock, patch

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    ipc_key_to_object_keys,
)
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.lookup_ledger import LookupLockLedger
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import SessionManager


def _key(worker_id: int | None = None) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        "model", 2, worker_id, list(range(16)), end=16, request_id="req"
    )


@pytest.mark.parametrize("expired", [False, True])
def test_context_drops_lookup_record_on_remove_or_expiry(expired: bool) -> None:
    with (
        patch("lmcache.v1.multiprocess.engine_context.StorageManager"),
        patch("lmcache.v1.multiprocess.engine_context.get_event_bus"),
    ):
        ctx = MPCacheServerContext(MagicMock(), chunk_size=4, session_ttl_seconds=-1)
    try:
        ctx.session_manager.get_or_create("req")
        ctx.lookup_ledger.begin_lookup(_key())
        ctx.lookup_ledger.record_prefetch_result("req", 2, (0,), {})
        assert ctx.get_read_owners("req") == {}
        if expired:
            assert ctx.session_manager.cleanup_expired() == 1
        else:
            ctx.session_manager.remove("req")
        assert ctx.lookup_ledger.lock_state("req") is None
        with pytest.raises(ValueError, match="live prefetch record"):
            ctx.get_read_owners("req")
    finally:
        ctx.close()


def test_end_session_takes_record_before_destroy_listener_and_touches() -> None:
    hasher = TokenHasher(chunk_size=4)
    ctx = MagicMock()
    ctx.lookup_ledger = LookupLockLedger()
    ctx.session_manager = SessionManager(hasher, cleanup_interval=None)
    ctx.session_manager.destroy_listeners.append(
        lambda session: ctx.lookup_ledger.release(session.request_id)
    )
    session = ctx.session_manager.get_or_create("req")
    session.update_from_key(_key())
    ctx.lookup_ledger.ensure(_key(0))
    ctx.layout_desc_registry.find_attn_desc.return_value.num_object_groups = 1
    ctx.layout_desc_registry.find_shard_replication_desc.return_value = (
        DEFAULT_SHARD_REPLICATION_DESC
    )
    expected = ipc_key_to_object_keys(
        _key(),
        [hasher.hash_to_bytes(h) for h in session.get_hashes(0)],
        [0],
        DEFAULT_SHARD_REPLICATION_DESC,
    )[0]
    LookupModule(ctx).end_session("req")
    ctx.storage_manager.touch_cached_keys.assert_called_once()
    assert set(ctx.storage_manager.touch_cached_keys.call_args.args[0]) == set(expected)
    assert len(expected) == 8
    assert ctx.session_manager.get("req") is None
    assert ctx.lookup_ledger.lock_state("req") is None
