# SPDX-License-Identifier: Apache-2.0
"""
Store policy interface and default implementations for L1-to-L2 storage
decisions.

After keys are written to an L1, the store policy answers one question: what
happens to them next. It answers with actions: copy them to an L2 adapter,
move them there (the L1 copy is dropped once the adapter holds them), delete
them from L1, or nothing.
"""

# Standard
from abc import ABC
from collections.abc import Mapping

# First Party
from lmcache.v1.distributed.api import ObjectKey, Tier
from lmcache.v1.distributed.cache_policy.actions import (
    Copy,
    Location,
    Move,
    PolicyAction,
)
from lmcache.v1.distributed.cache_policy.events import CacheEvent, EventKind
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor


# No abstract method: a subclass implements either get_store_actions or the
# deprecated select_store_targets and select_l1_deletions.
class StorePolicy(ABC):  # noqa: B024
    """
    Interface for store decisions.

    The StoreController of an L1 delivers every event to ``on_event`` and
    asks ``get_store_actions`` what to do with newly written keys. A policy
    keeps what it needs to know (which L2 adapters exist, their settings) as
    its own state, updated in ``on_event``; each controller has its own
    policy instance and calls it from one thread at a time.

    ``select_store_targets`` and ``select_l1_deletions`` are the deprecated
    form of the same decision. A subclass that overrides one of them below
    the class that provides ``get_store_actions`` is still asked through
    them (see ``uses_store_actions``).

    Args:
        l1_managers: Every L1 manager of the storage manager, in
            write-placement order. A policy may read their memory tags,
            memory usage or configuration to decide.
    """

    def __init__(self, l1_managers: list[L1ManagerInterface]) -> None:
        self._l1_managers = l1_managers
        # L2 adapter index -> settings, for the adapters that take new
        # stores, in the order they were attached.
        self._l2_adapters: dict[int, Mapping[str, int | float | str]] = {}

    def on_event(self, event: CacheEvent) -> None:
        """
        Update the policy's state from an event.

        The base class tracks the L2 adapters that take new stores: a
        ``CONFIG_CHANGED`` event at an L2 location adds the adapter when its
        ``state`` attr is ``"attached"`` and forgets it otherwise. A subclass
        that keeps more state overrides this and calls ``super().on_event``.

        Args:
            event: What happened.
        """
        location = event.location
        if (
            event.kind is not EventKind.CONFIG_CHANGED
            or location is None
            or location.tier is not Tier.L2
        ):
            return
        if event.attrs["state"] == "attached":
            self._l2_adapters[location.index] = event.attrs
        else:
            self._l2_adapters.pop(location.index, None)

    def get_store_actions(self, event: CacheEvent) -> list[PolicyAction]:
        """
        Decide what happens to keys that were just written to L1.

        Args:
            event: A ``KEYS_STORED`` event; ``event.keys`` are the new keys
                and ``event.location`` is the L1 that holds them.

        Returns:
            Actions for the store controller of that L1. A ``Move`` from
            ``event.location`` to ``Location(Tier.L2, adapter_index)`` stores
            the keys into that adapter; with ``keep_src=False`` the L1 copy
            is deleted once the adapter holds them. A ``Delete`` at
            ``event.location`` (or a ``Move`` without a destination) deletes
            the keys from L1 without storing them. Keys in no action stay in
            L1 only. Any other action is logged and skipped.
        """
        raise NotImplementedError

    def select_store_targets(
        self,
        keys: list[ObjectKey],
        adapters: list[L2AdapterDescriptor],
    ) -> dict[int, list[ObjectKey]]:
        """
        Decide which keys to store to which L2 adapters.

        Deprecated: implement ``get_store_actions`` instead.

        Args:
            keys: Keys that were just written to L1 and are
                candidates for L2 storage.
            adapters: Descriptors of available L2 adapters.

        Returns:
            Mapping from adapter index to list of keys to store
            to that adapter. Keys absent from all lists are NOT
            stored to L2.
        """
        raise NotImplementedError

    def select_l1_deletions(
        self,
        keys: list[ObjectKey],
        adapter: L2AdapterDescriptor,
    ) -> list[ObjectKey]:
        """
        Decide which keys to delete from L1 after successful L2 store.

        Deprecated: implement ``get_store_actions`` instead.

        Args:
            keys: Keys that were successfully stored to L2.
            adapter: Descriptor of the L2 adapter that stored them.

        Returns:
            Keys to delete from L1. Empty list means keep all.
        """
        raise NotImplementedError

    def _stored_keys(self, event: CacheEvent) -> tuple[list[ObjectKey], Location]:
        """Return the keys and the L1 of a ``KEYS_STORED`` event."""
        if event.keys is None or event.location is None:
            raise ValueError("A KEYS_STORED event names its keys and its L1")
        return [key for key in event.keys if isinstance(key, ObjectKey)], event.location


def uses_store_actions(policy: StorePolicy) -> bool:
    """
    Tell which form of the store decision a policy implements.

    The most derived class that defines any of the three decision methods
    wins. So a policy written before ``get_store_actions`` existed keeps
    working, including one that subclasses a built-in policy and overrides
    only ``select_l1_deletions``.

    Args:
        policy: The store policy.

    Returns:
        ``True`` when the policy is asked through ``get_store_actions``,
        ``False`` when it is asked through the deprecated
        ``select_store_targets`` and ``select_l1_deletions``.
    """
    for cls in type(policy).__mro__:
        defined = vars(cls)
        if "get_store_actions" in defined:
            return cls is not StorePolicy
        if "select_store_targets" in defined or "select_l1_deletions" in defined:
            return False
    return False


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
    Create a store policy instance by name.

    Args:
        name: Registered policy name.
        l1_managers: Every L1 manager of the storage manager, in
            write-placement order.

    Returns:
        A new StorePolicy instance.

    Raises:
        ValueError: If no policy is registered under the given name.
    """
    if name not in _STORE_POLICY_REGISTRY:
        known = ", ".join(sorted(_STORE_POLICY_REGISTRY)) or "(none)"
        raise ValueError(f"Unknown store policy {name!r}. Known: {known}")
    return _STORE_POLICY_REGISTRY[name](l1_managers)


class DefaultStorePolicy(StorePolicy):
    """
    Default store policy: store all keys to all adapters,
    never delete from L1.
    """

    def get_store_actions(self, event: CacheEvent) -> list[PolicyAction]:
        """
        Copy the new keys to every L2 adapter.

        Args:
            event: A ``KEYS_STORED`` event at the L1 that holds the keys.

        Returns:
            One ``Copy`` per adapter that takes new stores.
        """
        keys, l1 = self._stored_keys(event)
        return [
            Copy(list(keys), l1, Location(Tier.L2, index))
            for index in self._l2_adapters
        ]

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

    def get_store_actions(self, event: CacheEvent) -> list[PolicyAction]:
        """
        Move the new keys to every L2 adapter.

        Args:
            event: A ``KEYS_STORED`` event at the L1 that holds the keys.

        Returns:
            One ``Move`` with ``keep_src=False`` per adapter that takes new
            stores: the L1 copy is dropped as soon as one adapter holds it.
        """
        keys, l1 = self._stored_keys(event)
        return [
            Move(list(keys), l1, Location(Tier.L2, index), keep_src=False)
            for index in self._l2_adapters
        ]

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
