# SPDX-License-Identifier: Apache-2.0
"""Execute an ordered batch of cache actions.
See lmcache/v1/distributed/cache_policy/actions.py for the action types."""

# Standard
from collections.abc import Sequence

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.distributed.cache_policy.actions import (
    ActionId,
    ActionResult,
    ActionStatus,
    Location,
    Move,
    Pin,
    PolicyAction,
)
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.multiprocess.cache_control.errors import InvalidRequest

logger = init_logger(__name__)

MAX_ACTIONS_PER_REQUEST = 10_000


class JobExecutor:
    """Apply coordinator actions through the existing storage manager.

    A location's ``index`` is an L1 manager id or an L2 adapter id on this server.
    """

    def __init__(self, storage: StorageManager) -> None:
        self._storage = storage

    def execute(self, actions: Sequence[PolicyAction]) -> None:
        """Apply ``actions`` in order, logging those this server cannot run."""
        if len(actions) > MAX_ACTIONS_PER_REQUEST:
            raise InvalidRequest(f"too many actions (limit={MAX_ACTIONS_PER_REQUEST})")
        for action in actions:
            self._apply(action)

    def _move(self, action: Move, dst: Location, keys: list[ObjectKey]) -> None:
        src = action.src
        if (
            src.instance != dst.instance
            or src.tier is not Tier.L1
            or dst.tier is not Tier.L2
        ):
            logger.debug(
                "Cache action %d skipped: moves run only from L1 to L2 on one instance",
                action.id,
            )
            return

        def on_done(result: ActionResult) -> None:
            if result.status is not ActionStatus.SUCCEEDED:
                logger.debug(
                    "Cache action %d: store %s: %s",
                    result.id,
                    result.status.name,
                    result.reason,
                )
            elif not action.keep_src:
                self._drop(action.id, src, keys)

        if not self._storage.submit_job_request(
            action.id, src.index, dst.index, keys, on_done
        ):
            logger.debug(
                "Cache action %d skipped: no store route from L1 index %d to "
                "L2 index %d",
                action.id,
                src.index,
                dst.index,
            )

    def _apply(self, action: PolicyAction) -> None:
        keys = _distinct_keys(action)
        if isinstance(action, Pin):
            self._pin(action, keys)
            return
        if isinstance(action, Move):
            if action.dst is not None:
                self._move(action, action.dst, keys)
                return
            # A move without a destination deletes at its source.
            # This is pending on my question on PR #7314.
            loc = action.src
        else:
            loc = action.location
        self._drop(action.id, loc, keys)

    def _drop(self, action_id: ActionId, loc: Location, keys: list[ObjectKey]) -> None:
        if loc.tier is Tier.L1:
            if any(m.l1_manager_id == loc.index for m in self._storage.l1_managers()):
                self._storage.delete_l1_keys(keys, l1_manager_id=loc.index)
                return
        elif loc.tier is Tier.L2:
            for descriptor, adapter in self._storage.l2_adapters():
                if descriptor.index == loc.index:
                    pinned = adapter.cache_pinned_keys()
                    adapter.delete([key for key in keys if key not in pinned])
                    return
        logger.debug(
            "Cache action %d skipped: no %s index %d on this server",
            action_id,
            loc.tier.name,
            loc.index,
        )

    def _pin(self, action: Pin, keys: list[ObjectKey]) -> None:
        loc = action.location
        if loc.tier is Tier.L1:
            for manager in self._storage.l1_managers():
                if manager.l1_manager_id == loc.index:
                    manager.set_cache_pins(keys, action.pinned, action.ttl_s)
                    return
        elif loc.tier is Tier.L2:
            for descriptor, adapter in self._storage.l2_adapters():
                if descriptor.index == loc.index:
                    adapter.set_cache_pins(keys, action.pinned, action.ttl_s)
                    return
        logger.debug(
            "Cache action %d skipped: no %s index %d on this server",
            action.id,
            loc.tier.name,
            loc.index,
        )


def _distinct_keys(action: PolicyAction) -> list[ObjectKey]:
    """Return ``action``'s keys without repeats.

    Raises:
        TypeError: If ``action`` carries the key groups of a lookup instead
            of a flat list of keys.
    """
    keys = [key for key in action.keys if isinstance(key, ObjectKey)]
    if len(keys) != len(action.keys):
        raise TypeError("cache actions carry a flat list of ObjectKey")
    return list(dict.fromkeys(keys))
