# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for distributed tests."""

# Standard
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, ClassVar
import time
import weakref

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    L1ManagerId,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchHandle,
    PrefetchResult,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import L1ManagerConfig
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.storage_controllers.write_policy import (
    WritePolicy,
    register_write_policy,
)
from lmcache.v1.platform import current_device_spec

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.storage_manager import StorageManager

ROUND_ROBIN_WRITE_POLICY = "test-round-robin"


SCRIPTED_WRITE_POLICY = "test-scripted"

WriteAnswer = Callable[
    [list[ObjectKey], list[L1ManagerInterface]], dict[L1ManagerId, list[ObjectKey]]
]


class RoundRobinWritePolicy(WritePolicy):
    """Spread keys over the L1 managers in turn, continuing across calls.

    The first key ever seen goes to the first manager, the next to the second,
    and so on, so single-key calls alternate managers too.
    """

    def __init__(self) -> None:
        self._next = 0

    def select_write_targets(
        self, keys: list[ObjectKey], l1_managers: list[L1ManagerInterface]
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        targets: dict[L1ManagerId, list[ObjectKey]] = {}
        for key in keys:
            owner = l1_managers[self._next % len(l1_managers)].l1_manager_id
            self._next += 1
            targets.setdefault(owner, []).append(key)
        return targets


class ScriptedWritePolicy(WritePolicy):
    """Answer with whatever the test installed in ``ScriptedWritePolicy.answer``."""

    answer: ClassVar[WriteAnswer | None] = None

    def select_write_targets(
        self, keys: list[ObjectKey], l1_managers: list[L1ManagerInterface]
    ) -> dict[L1ManagerId, list[ObjectKey]]:
        assert ScriptedWritePolicy.answer is not None, "test did not script an answer"
        return ScriptedWritePolicy.answer(keys, l1_managers)


register_write_policy(ROUND_ROBIN_WRITE_POLICY, RoundRobinWritePolicy)
register_write_policy(SCRIPTED_WRITE_POLICY, ScriptedWritePolicy)


def should_use_lazy_alloc() -> bool:
    """Return whether the current platform supports lazy L1 allocation."""
    return current_device_spec.is_pin_supported


def wait_until(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    """Poll ``predicate`` until it is true or ``timeout`` seconds pass.

    Use it when an adapter signals completion before the condition the test
    checks becomes true, e.g. a listener callback that runs after the eventfd
    fires.

    Args:
        predicate: Condition to check.
        timeout: Maximum number of seconds to wait.

    Returns:
        True if ``predicate`` became true before the timeout.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def wait_for_prefetch_result(
    sm: "StorageManager", handle: PrefetchHandle, timeout: float = 10.0
) -> PrefetchResult | None:
    """Poll ``query_prefetch_status`` until the task's result is available.

    Args:
        sm: The storage manager the task was submitted to.
        handle: The task's handle.
        timeout: Maximum number of seconds to wait.

    Returns:
        The task's result, consumed from the storage manager, or None if the
        task did not finish before the timeout.
    """
    deadline = time.monotonic() + timeout
    while True:
        result = sm.query_prefetch_status(handle)
        if result is not None or time.monotonic() >= deadline:
            return result
        time.sleep(0.01)


def single_row_spec(
    keys: list[ObjectKey],
    layout_desc: MemoryLayoutDesc,
    num_kv_readers: int = 1,
    **spec_kwargs: Any,
) -> PrefetchTaskSpec:
    """A prefetch spec with one key row: object group 0, a single kv rank.

    ``num_kv_readers`` is the row's read-lock count; ``spec_kwargs`` are
    forwarded to :class:`PrefetchTaskSpec` (e.g. ``fetching_policy``,
    ``lock_mode``).
    """
    return PrefetchTaskSpec(
        key_groups=[
            GroupedObjectKeys(
                keys=keys,
                object_group_id=0,
                layout_desc=layout_desc,
                num_kv_readers=num_kv_readers,
            )
        ],
        **spec_kwargs,
    )


def ranked_spec(
    keys_by_rank: list[list[ObjectKey]],
    layout_desc: MemoryLayoutDesc,
    **spec_kwargs: Any,
) -> PrefetchTaskSpec:
    """A single-object-group prefetch spec with one key row per kv rank.

    ``keys_by_rank[r]`` is the chunk-ordered key list of kv rank ``r``.
    ``spec_kwargs`` are forwarded to :class:`PrefetchTaskSpec`.
    """
    return PrefetchTaskSpec(
        key_groups=[
            GroupedObjectKeys(keys=keys, object_group_id=0, layout_desc=layout_desc)
            for keys in keys_by_rank
        ],
        **spec_kwargs,
    )


# The L1 managers created while ``record_l1_managers`` is active, by owner id.
# Weak, so a closed storage manager's L1 memory is not kept alive.
_RECORDED_L1_MANAGERS: "weakref.WeakValueDictionary[L1ManagerId, L1ManagerInterface]"
_RECORDED_L1_MANAGERS = weakref.WeakValueDictionary()


def record_l1_managers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Record the L1 managers of every storage manager built after this call.

    The storage manager creates its L1 managers itself and does not hand them
    out. The conftest of each test package that inspects L1 state calls this
    for every test, so ``l1_managers_of`` can find them.

    Args:
        monkeypatch: The test's monkeypatch fixture. Recording ends with
            the test.
    """
    # First Party
    import lmcache.v1.distributed.storage_manager as storage_manager_module

    create = storage_manager_module.create_l1_managers

    def record(configs: Sequence[L1ManagerConfig]) -> list[L1ManagerInterface]:
        managers = create(configs)
        for manager in managers:
            _RECORDED_L1_MANAGERS[manager.l1_manager_id] = manager
        return managers

    monkeypatch.setattr(storage_manager_module, "create_l1_managers", record)


def l1_managers_of(sm: "StorageManager") -> list[L1ManagerInterface]:
    """Return the L1 managers of ``sm``, in write-placement order.

    ``sm`` must have been built while ``record_l1_managers`` was active. The
    managers are matched through the owner ids of ``describe_l1_memory``.
    """
    return [_RECORDED_L1_MANAGERS[owner] for owner in sm.describe_l1_memory()]


def delete_l1_keys(
    sm: "StorageManager", keys: list[ObjectKey], force: bool = False
) -> tuple[int, int]:
    """Delete ``keys`` from every L1 of ``sm`` and report what happened.

    ``StorageManager.delete_keys`` returns nothing, so the outcome is read
    from L1 residency before and after the call.

    Returns:
        ``(deleted, kept)``: how many keys were resident and are gone, and
        how many are still resident (locked, when ``force`` is False).
    """

    def resident() -> set[ObjectKey]:
        return {
            key
            for key in keys
            if any(
                manager.get_object_state(key) is not None  # type: ignore[attr-defined]
                for manager in l1_managers_of(sm)
            )
        }

    before = resident()
    sm.delete_keys(
        keys,
        l1_memory_tags=frozenset(
            info.memory_tags for info in sm.describe_l1_memory().values()
        ),
        l2_memory_tags=None,
        force=force,
    )
    after = resident()
    return len(before - after), len(after)
