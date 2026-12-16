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
)
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.multiprocess.cache_control.job_executor import JobExecutor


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
    result = JobExecutor(storage).execute([Delete([old], l2), move])

    callback = actions.store.call_args.args[4]
    assert actions.mock_calls == [
        call.l2.delete([old]),
        call.store(move.id, 0, 0, [key], callback),
    ]
    assert result == {"actions": 2, "delete": 1, "store_queued": 1}

    callback(ActionResult(move.id, status))

    if status is ActionStatus.SUCCEEDED and not keep_src:
        actions.drop_l1.assert_called_once_with([key], force=False)
    else:
        actions.drop_l1.assert_not_called()


def test_an_l2_delete_targets_the_adapter_id():
    key = ObjectKey(chunk_hash=b"key", model_name="m", kv_rank=0)
    adapter = Mock()
    other = Mock()
    storage = SimpleNamespace(
        l2_adapters=lambda: [
            (SimpleNamespace(index=0), other),
            (SimpleNamespace(index=1), adapter),
        ],
    )
    actions = [
        Delete([key], Location(Tier.L2, 1, "mp")),
        Delete([key], Location(Tier.L2, 5, "mp")),
    ]

    result = JobExecutor(storage).execute(actions)

    assert adapter.mock_calls == [call.delete([key])]
    assert not other.mock_calls
    assert result == {"actions": 2, "delete": 1, "skipped": 1}


@pytest.mark.parametrize(("manager_id", "expected"), [(0, "delete"), (7, "skipped")])
def test_l1_delete_uses_the_selected_manager_without_forcing(manager_id, expected):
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
    assert JobExecutor(storage).execute([action]) == {"actions": 1, expected: 1}
    if manager_id == 0:
        dram.delete.assert_called_once_with([key], force=False)
    else:
        dram.delete.assert_not_called()
    other.delete.assert_not_called()


def test_a_move_without_destination_deletes_at_its_source():
    key = ObjectKey(chunk_hash=b"key", model_name="m", kv_rank=0)
    adapter = Mock()
    storage = SimpleNamespace(l2_adapters=lambda: [(SimpleNamespace(index=0), adapter)])
    action = Move([key], Location(Tier.L2, 0, "mp"), None, keep_src=False)

    assert JobExecutor(storage).execute([action]) == {"actions": 1, "delete": 1}
    adapter.delete.assert_called_once_with([key])
