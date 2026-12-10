# SPDX-License-Identifier: Apache-2.0
"""
Turns the actions of a store decision into the work a store controller runs.

A store policy answers a ``KEYS_STORED`` event with actions. The store
controller of one L1 can run three of them: store keys from its L1 into one of
its L2 adapters (keeping or dropping the L1 copy), and delete keys from its
L1. ``plan_store_actions`` sorts a policy's answer into that work and sets
aside what the controller cannot run.
"""

# Standard
from collections.abc import Collection
from dataclasses import dataclass, field

# First Party
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.distributed.cache_policy.actions import (
    Location,
    Move,
    Pin,
    PolicyAction,
)


@dataclass
class StorePlan:
    """The work one store decision asks of a store controller.

    Attributes:
        stores: L2 adapter index to the keys to store there, each key once,
            in the order the policy named them.
        drop_after_store: L2 adapter index to the keys whose L1 copy is
            deleted once that adapter holds them.
        deletions: Keys to delete from L1 without storing them.
        rejected: Actions the controller cannot run, each with the reason.
    """

    stores: dict[int, list[ObjectKey]] = field(default_factory=dict)
    drop_after_store: dict[int, set[ObjectKey]] = field(default_factory=dict)
    deletions: list[ObjectKey] = field(default_factory=list)
    rejected: list[tuple[PolicyAction, str]] = field(default_factory=list)


def plan_store_actions(
    actions: list[PolicyAction],
    l1: Location,
    adapter_indexes: Collection[int],
) -> StorePlan:
    """Sort a store decision into the work of one L1's store controller.

    Args:
        actions: What the store policy returned.
        l1: The L1 whose store controller runs the actions.
        adapter_indexes: Indexes of the L2 adapters that take new stores.

    Returns:
        The plan. A ``Move`` from ``l1`` to one of the adapters becomes a
        store; with ``keep_src=False`` its keys are also dropped from ``l1``
        after the store. Several moves to one adapter are merged into one
        store. A ``Delete`` at ``l1`` and a ``Move`` from ``l1`` without a
        destination both become deletions. Every other action is rejected: a
        ``Pin``, an action on another location, a ``Move`` to anything but
        one of the adapters, and an action whose keys are not object keys.
    """
    plan = StorePlan()
    for action in actions:
        reason = _why_not_runnable(action, l1, adapter_indexes)
        if reason:
            plan.rejected.append((action, reason))
            continue
        keys = [key for key in action.keys if isinstance(key, ObjectKey)]
        if isinstance(action, Move) and action.dst is not None:
            stored = plan.stores.setdefault(action.dst.index, [])
            stored.extend(key for key in keys if key not in stored)
            if not action.keep_src:
                plan.drop_after_store.setdefault(action.dst.index, set()).update(keys)
        else:
            plan.deletions.extend(keys)
    return plan


def _why_not_runnable(
    action: PolicyAction, l1: Location, adapter_indexes: Collection[int]
) -> str:
    """Return why the store controller of ``l1`` cannot run ``action``, or
    an empty string when it can."""
    if isinstance(action, Pin):
        return "a store decision cannot pin"
    if not all(isinstance(key, ObjectKey) for key in action.keys):
        return "a store decision acts on object keys"
    if (action.src if isinstance(action, Move) else action.location) != l1:
        return f"it does not act on {l1}"
    if isinstance(action, Move) and action.dst is not None:
        dst = action.dst
        if (
            dst.tier is not Tier.L2
            or dst.instance is not None
            or dst.index not in adapter_indexes
        ):
            return f"{dst} is not an L2 adapter taking stores"
    return ""
