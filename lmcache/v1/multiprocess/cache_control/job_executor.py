# SPDX-License-Identifier: Apache-2.0
"""Execute an ordered batch of cache actions.
See lmcache/v1/distributed/cache_policy/actions.py for the action types."""

# Standard
from collections import Counter
from collections.abc import Sequence

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.distributed.cache_policy.actions import (
    ActionResult,
    ActionStatus,
    Delete,
    Location,
    Move,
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

    def execute(self, actions: Sequence[Move | Delete]) -> dict[str, int]:
        """Apply ``actions`` in order and count their outcomes."""
        if len(actions) > MAX_ACTIONS_PER_REQUEST:
            raise InvalidRequest(f"too many actions (limit={MAX_ACTIONS_PER_REQUEST})")
        counts: Counter[str] = Counter()
        for action in actions:
            counts[self._apply(action)] += 1
        return {"actions": len(actions), **counts}

    def _move(self, action: Move, dst: Location, keys: list[ObjectKey]) -> bool:
        src = action.src
        if (
            src.instance != dst.instance
            or src.tier is not Tier.L1
            or dst.tier is not Tier.L2
        ):
            return False

        def on_done(result: ActionResult) -> None:
            if result.status is not ActionStatus.SUCCEEDED:
                logger.debug(
                    "Cache action %d: store %s: %s",
                    result.id,
                    result.status.name,
                    result.reason,
                )
            elif not action.keep_src:
                self._drop(src, keys)

        return self._storage.submit_job_request(
            action.id, src.index, dst.index, keys, on_done
        )

    def _apply(self, action: Move | Delete) -> str:
        keys = _distinct_keys(action)
        if isinstance(action, Move):
            if action.dst is not None:
                moved = self._move(action, action.dst, keys)
                return "store_queued" if moved else "skipped"
            # A move without a destination deletes at its source.
            # This is pending on my question on PR #7314.
            loc = action.src
        else:
            loc = action.location
        return "delete" if self._drop(loc, keys) else "skipped"

    def _drop(self, loc: Location, keys: list[ObjectKey]) -> bool:
        if loc.tier is Tier.L1:
            if not any(
                m.l1_manager_id == loc.index for m in self._storage.l1_managers()
            ):
                return False
            self._storage.delete_l1_keys(keys, l1_manager_id=loc.index)
            return True
        if loc.tier is Tier.L2:
            for descriptor, adapter in self._storage.l2_adapters():
                if descriptor.index == loc.index:
                    adapter.delete(keys)
                    return True
        return False


def _distinct_keys(action: Move | Delete) -> list[ObjectKey]:
    """Return ``action``'s keys without repeats.

    Raises:
        TypeError: If ``action`` carries the key groups of a lookup instead
            of a flat list of keys.
    """
    keys = [key for key in action.keys if isinstance(key, ObjectKey)]
    if len(keys) != len(action.keys):
        raise TypeError("cache actions carry a flat list of ObjectKey")
    return list(dict.fromkeys(keys))
