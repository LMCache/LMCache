# SPDX-License-Identifier: Apache-2.0
"""
Store policy interface and default implementation for L1-to-L2 storage decisions.

The store policy makes two decisions after data is written to L1:
1. Which L2 adapter(s) should each key be stored to?
2. After a successful L2 store, should the key be deleted from L1?
"""

# Standard
from abc import ABC, abstractmethod

# First Party
from lmcache.v1.common.frozen_interface import frozen_interface
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.storage_controllers.policy_loader import (
    resolve_external_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor


@frozen_interface
class StorePolicy(ABC):
    """
    Abstract interface for store decisions.

    The store policy is called by the StoreController to decide:
    1. Which adapter(s) to store each key to (select_store_targets).
    2. Which keys to delete from L1 after successful L2 store
       (select_l1_deletions).

    Args:
        l1_managers: Every L1 manager of the storage manager, in
            write-placement order. A policy may read their memory tags,
            memory usage or configuration to decide.
    """

    def __init__(self, l1_managers: list[L1ManagerInterface]) -> None:
        self._l1_managers = l1_managers

    @abstractmethod
    def select_store_targets(
        self,
        keys: list[ObjectKey],
        adapters: list[L2AdapterDescriptor],
    ) -> dict[int, list[ObjectKey]]:
        """
        Decide which keys to store to which L2 adapters.

        Args:
            keys: Keys that were just written to L1 and are
                candidates for L2 storage.
            adapters: Descriptors of available L2 adapters.

        Returns:
            Mapping from adapter index to list of keys to store
            to that adapter. Keys absent from all lists are NOT
            stored to L2.
        """

    @abstractmethod
    def select_l1_deletions(
        self,
        keys: list[ObjectKey],
        adapter: L2AdapterDescriptor,
    ) -> list[ObjectKey]:
        """
        Decide which keys to delete from L1 after successful L2 store.

        Args:
            keys: Keys that were successfully stored to L2.
            adapter: Descriptor of the L2 adapter that stored them.

        Returns:
            Keys to delete from L1. Empty list means keep all.
        """


# -----------------------------------------------------------------------------
# Registry: store policy name -> policy class
# -----------------------------------------------------------------------------

_STORE_POLICY_REGISTRY: dict[str, type[StorePolicy]] = {}


def register_store_policy(
    name: str,
    policy_cls: type[StorePolicy],
) -> None:
    """
    Register a store policy class under a name.

    Each policy module should call this at import time.

    Args:
        name: Policy name (e.g. "default").
        policy_cls: A concrete StorePolicy subclass.
    """
    if name in _STORE_POLICY_REGISTRY:
        raise ValueError(f"Store policy already registered: {name!r}")
    _STORE_POLICY_REGISTRY[name] = policy_cls


def get_registered_store_policies() -> list[str]:
    """Return the list of registered store policy names."""
    return list(_STORE_POLICY_REGISTRY)


def create_store_policy(
    name: str, l1_managers: list[L1ManagerInterface]
) -> StorePolicy:
    """
    Create a registered or explicitly selected external store policy.

    Args:
        name: Registered policy name or ``package.module:Class`` path to a
            concrete StorePolicy subclass with a no-argument constructor.
        l1_managers: Every L1 manager of the storage manager, in
            write-placement order, passed to registered policies.

    Returns:
        A new StorePolicy instance.

    Raises:
        ValueError: The name is unknown or the external class is invalid.
        ImportError: The selected external module cannot be imported.
        AttributeError: The selected module does not define the named class.
        Exception: The selected policy constructor raises.
    """
    if name not in _STORE_POLICY_REGISTRY:
        if ":" in name:
            policy_cls = resolve_external_policy(
                name,
                StorePolicy,  # type: ignore[type-abstract]
            )
            # An external subclass supplies its own no-argument constructor.
            policy = policy_cls()  # type: ignore[call-arg]
            if not callable(policy.select_store_targets):
                raise ValueError(f"Policy {name!r} must implement select_store_targets")
            if not callable(policy.select_l1_deletions):
                raise ValueError(f"Policy {name!r} must implement select_l1_deletions")
            return policy
        known = ", ".join(sorted(_STORE_POLICY_REGISTRY)) or "(none)"
        raise ValueError(
            f"Unknown store policy {name!r}. Known: {known}, or 'package.module:Class'"
        )
    return _STORE_POLICY_REGISTRY[name](l1_managers)


class DefaultStorePolicy(StorePolicy):
    """
    Default store policy: store all keys to all adapters,
    never delete from L1.
    """

    def select_store_targets(
        self,
        keys: list[ObjectKey],
        adapters: list[L2AdapterDescriptor],
    ) -> dict[int, list[ObjectKey]]:
        """
        Store all keys to all adapters.

        Args:
            keys: Keys that were just written to L1.
            adapters: Descriptors of available L2 adapters.

        Returns:
            Mapping from every adapter index to the full list of keys.
        """
        return {ad.index: list(keys) for ad in adapters}

    def select_l1_deletions(
        self,
        keys: list[ObjectKey],
        adapter: L2AdapterDescriptor,
    ) -> list[ObjectKey]:
        """
        Never delete from L1.

        Args:
            keys: Keys that were successfully stored to L2.
            adapter: Descriptor of the L2 adapter that stored them.

        Returns:
            Empty list (keep all keys in L1).
        """
        return []


class BufferOnlyStorePolicy(DefaultStorePolicy):
    """
    Buffer-only store policy: store all keys to all adapters,
    then delete them from L1 immediately.

    Use this with NoOpEvictionPolicy to avoid useless LRU
    tracking overhead when L1 is a pure write buffer.

    Inherits ``select_store_targets`` from ``DefaultStorePolicy``
    (store all keys to all adapters) and only overrides the L1
    deletion decision.
    """

    def select_l1_deletions(
        self,
        keys: list[ObjectKey],
        adapter: L2AdapterDescriptor,
    ) -> list[ObjectKey]:
        """
        Delete all keys from L1 after successful L2 store.

        Args:
            keys: Keys that were successfully stored to L2.
            adapter: Descriptor of the L2 adapter that stored them.

        Returns:
            All keys (remove everything from L1).
        """
        return list(keys)


register_store_policy("default", DefaultStorePolicy)
register_store_policy("skip_l1", BufferOnlyStorePolicy)
