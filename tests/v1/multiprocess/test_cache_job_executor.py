# SPDX-License-Identifier: Apache-2.0
"""Ordered drops and asynchronous demotions through the cache move handler."""

# Standard
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, call

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.distributed.cache_policy.actions import (
    ActionResult,
    ActionStatus,
    Delete,
    Location,
    Move,
    Pin,
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.multiprocess.cache_control.job_executor import JobExecutor


@pytest.fixture
def logger(monkeypatch):
    """The executor's logger, replaced so a test can read what was logged."""
    mock = Mock()
    monkeypatch.setattr(
        "lmcache.v1.multiprocess.cache_control.job_executor.logger", mock
    )
    return mock


def _skips(logger):
    """The skip messages ``logger`` received, formatted."""
    return [
        c.args[0] % c.args[1:]
        for c in logger.debug.call_args_list
        if " skipped: " in c.args[0]
    ]


@pytest.mark.parametrize(
    ("status", "keep_src"),
    [
        (ActionStatus.SUCCEEDED, False),
        (ActionStatus.FAILED, False),
        (ActionStatus.SUCCEEDED, True),
    ],
)
def test_drop_precedes_store_and_only_successful_moves_delete(status, keep_src):
    l1 = Location(Tier.L1, 0, "mp")
    l2 = Location(Tier.L2, 0, "mp")
    old = ObjectKey(chunk_hash=b"old", model_name="m", kv_rank=0)
    key = ObjectKey(chunk_hash=b"new", model_name="m", kv_rank=0)
    actions = Mock()
    actions.store.return_value = True
    actions.l2.cache_pinned_keys.return_value = set()
    actions.drop_l1.return_value = {key: L1Error.SUCCESS}
    dram = SimpleNamespace(l1_manager_id=0, delete=actions.drop_l1)
    storage = SimpleNamespace(
        _l1_managers=[dram],
        l1_managers=lambda: [dram],
        l2_adapters=lambda: [(SimpleNamespace(index=0), actions.l2)],
        submit_job_request=actions.store,
    )

    storage.delete_l1_keys = partial(StorageManager.delete_l1_keys, storage)

    move = Move([key], l1, l2, keep_src=keep_src)
    JobExecutor(storage).execute([Delete([old], l2), move])

    callback = actions.store.call_args.args[4]
    assert actions.mock_calls == [
        call.l2.cache_pinned_keys(),
        call.l2.delete([old]),
        call.store(move.id, 0, 0, [key], callback),
    ]

    callback(ActionResult(move.id, status))

    if status is ActionStatus.SUCCEEDED and not keep_src:
        actions.drop_l1.assert_called_once_with([key], force=False)
    else:
        actions.drop_l1.assert_not_called()


@pytest.mark.parametrize(
    ("dst_tier", "reason"),
    [
        (Tier.L1, "moves run only from L1 to L2 on one instance"),
        (Tier.L2, "no store route from L1 index 0 to L2 index 0"),
    ],
)
def test_a_move_the_server_cannot_run_is_logged(logger, dst_tier, reason):
    key = ObjectKey(chunk_hash=b"key", model_name="m", kv_rank=0)
    storage = SimpleNamespace(submit_job_request=Mock(return_value=False))
    move = Move(
        [key], Location(Tier.L1, 0, "mp"), Location(dst_tier, 0, "mp"), keep_src=False
    )

    JobExecutor(storage).execute([move])

    assert _skips(logger) == [f"Cache action {move.id} skipped: {reason}"]


def test_pin_unpin_and_delete_target_the_l2_adapter_id(logger):
    location = Location(Tier.L2, 1, "mp")
    key = ObjectKey(chunk_hash=b"key", model_name="m", kv_rank=0)
    pinned = ObjectKey(chunk_hash=b"pinned", model_name="m", kv_rank=0)
    adapter = Mock()
    adapter.cache_pinned_keys.return_value = {pinned}
    other = Mock()
    storage = SimpleNamespace(
        l2_adapters=lambda: [
            (SimpleNamespace(index=0), other),
            (SimpleNamespace(index=1), adapter),
        ],
    )
    actions = [
        Pin([key], location, True, 10),
        Pin([key], location, False),
        Delete([pinned, key], location),
        Delete([key], Location(Tier.L2, 5, "mp")),
    ]

    JobExecutor(storage).execute(actions)

    assert adapter.mock_calls == [
        call.set_cache_pins([key], True, 10),
        call.set_cache_pins([key], False, None),
        call.cache_pinned_keys(),
        call.delete([key]),
    ]
    assert not other.mock_calls
    assert _skips(logger) == [
        f"Cache action {actions[3].id} skipped: no L2 index 5 on this server"
    ]


def test_pin_and_unpin_target_the_l1_manager_id(logger):
    key = ObjectKey(chunk_hash=b"key", model_name="m", kv_rank=0)
    other = Mock(l1_manager_id=0)
    manager = Mock(l1_manager_id=1)
    actions = [
        Pin([key], Location(Tier.L1, 1, "mp"), True, 10),
        Pin([key], Location(Tier.L1, 1, "mp"), False),
        Pin([key], Location(Tier.L1, 7, "mp")),
    ]

    JobExecutor(SimpleNamespace(l1_managers=lambda: [other, manager])).execute(actions)

    assert manager.mock_calls == [
        call.set_cache_pins([key], True, 10),
        call.set_cache_pins([key], False, None),
    ]
    assert not other.mock_calls
    assert _skips(logger) == [
        f"Cache action {actions[2].id} skipped: no L1 index 7 on this server"
    ]


@pytest.mark.parametrize("manager_id", [0, 7])
def test_l1_delete_uses_the_selected_manager_without_forcing(logger, manager_id):
    key = ObjectKey(chunk_hash=b"key", model_name="m", kv_rank=0)
    dram = Mock()
    dram.l1_manager_id = 0
    dram.delete.return_value = {key: L1Error.KEY_IS_LOCKED}
    other = Mock()
    other.l1_manager_id = 1
    storage = SimpleNamespace(
        _l1_managers=[dram, other], l1_managers=lambda: [dram, other]
    )
    storage.delete_l1_keys = partial(StorageManager.delete_l1_keys, storage)

    action = Delete([key], Location(Tier.L1, manager_id, "mp"))
    JobExecutor(storage).execute([action])
    if manager_id == 0:
        dram.delete.assert_called_once_with([key], force=False)
        assert _skips(logger) == []
    else:
        dram.delete.assert_not_called()
        assert _skips(logger) == [
            f"Cache action {action.id} skipped: no L1 index 7 on this server"
        ]
    other.delete.assert_not_called()


def test_a_move_without_destination_deletes_at_its_source():
    key = ObjectKey(chunk_hash=b"key", model_name="m", kv_rank=0)
    adapter = Mock()
    adapter.cache_pinned_keys.return_value = set()
    storage = SimpleNamespace(l2_adapters=lambda: [(SimpleNamespace(index=0), adapter)])
    action = Move([key], Location(Tier.L2, 0, "mp"), None, keep_src=False)

    JobExecutor(storage).execute([action])
    adapter.delete.assert_called_once_with([key])
