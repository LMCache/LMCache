# SPDX-License-Identifier: Apache-2.0
"""Lookup ownership and session destruction through public interfaces."""

# Standard
from dataclasses import fields
from unittest.mock import MagicMock, patch

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    ObjectKey,
    ipc_key_to_object_keys,
)
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.lookup_ledger import LookupLockLedger
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.session import Session, SessionManager


def _key(worker_id: int | None = None) -> IPCCacheServerKey:
    return IPCCacheServerKey.from_token_ids(
        "model", 2, worker_id, list(range(16)), end=16, request_id="req"
    )


def test_session_contains_only_token_and_hash_state() -> None:
    assert {f.name for f in fields(Session)} == {
        "request_id",
        "hasher",
        "tokens",
        "chunk_hashes",
        "last_prefix_hash",
        "num_chunks_processed",
        "client_hashed_tokens",
        "_lock",
    }


def test_store_key_does_not_reset_an_existing_lookup() -> None:
    ledger = LookupLockLedger()
    ledger.begin_lookup(_key())
    ledger.record_prefetch_result("req", 2, (1,), {})
    ledger.ensure(_key(1))
    state = ledger.lock_state("req")
    assert state is not None and state.hit_chunks == 2
    assert state.key.worker_id is None
    assert state.locked_gids == (1,)


def test_store_only_key_is_recorded_without_worker_id() -> None:
    ledger = LookupLockLedger()
    ledger.ensure(_key(1))
    state = ledger.release("req")
    assert state is not None and state.key == _key()
    assert state.key.worker_id is None
    assert state.hit_chunks == -1
    assert ledger.release("req") is None


def test_new_lookup_resets_result_and_snapshots_are_independent() -> None:
    ledger = LookupLockLedger()
    owner = ObjectKey(chunk_hash=b"h", model_name="model", kv_rank=0, object_group_id=0)
    owners = {owner: 3}
    ledger.begin_lookup(_key())
    ledger.record_prefetch_result("req", 2, (0,), owners)
    owners.clear()
    state = ledger.lock_state("req")
    assert state is not None and state.owners == {owner: 3}
    state.owners.clear()
    snapshot = ledger.lock_state("req")
    assert snapshot is not None and snapshot.owners == {owner: 3}
    ledger.begin_lookup(_key())
    state = ledger.lock_state("req")
    assert state is not None and state.hit_chunks == -1
    assert state.owners == {} and state.locked_gids == ()


def test_late_result_does_not_recreate_a_finished_request() -> None:
    ledger = LookupLockLedger()
    ledger.begin_lookup(_key())
    ledger.release("req")
    ledger.record_prefetch_result("req", 2, (0,), {})
    assert ledger.lock_state("req") is None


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
