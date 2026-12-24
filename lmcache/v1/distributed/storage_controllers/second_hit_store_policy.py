# SPDX-License-Identifier: Apache-2.0
"""
Scan-resistant L1-to-L2 write admission store policy (``second_hit``).

Applies the S3-FIFO / 2Q flash-admission principle to LMCache's tiered storage:
L1 acts as the fast probation filter, a bounded key-only ghost history tracks
recently observed object identities, and L2 receives only objects that exhibit
reuse.
"""

# Standard
from collections import OrderedDict

# First Party
from lmcache.v1.distributed.api import ObjectKey, ObjectKeyIdentity
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.storage_controllers.deferred_store_policy import (
    DeferredStorePolicy,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    register_store_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor

DEFAULT_MAX_HISTORY_ENTRIES = 262_144
"""Default maximum number of ``ObjectKeyIdentity`` entries kept in the ghost history."""


class SecondHitStorePolicy(DeferredStorePolicy):
    """
    Scan-resistant L2 store policy that admits a key only on its second
    observation.

    On a key's initial L1 write (``select_store_targets``), if its
    ``ObjectKeyIdentity`` is absent from the bounded ghost history, the policy
    records the identity and declines L2 storage. The key is admitted to all
    provided L2 adapters when either:

    1. It receives a real cache-hit access in L1 while still resident
       (``select_access_targets``), regardless of whether the bounded ghost
       history still retains its entry, or
    2. It is written to L1 again while its identity is still present in the
       bounded ghost history after an earlier L1 eviction
       (``select_store_targets``).

    One-hit scans written once and evicted without reuse are never stored to L2.
    Hot objects admitted to L2 are kept in L1 (``select_l1_deletions`` returns
    an empty list).

    Thread safety:
        Not internally locked. Per the ``StorePolicy`` contract, methods are
        called exclusively from the owning ``StoreController`` loop thread.

    Args:
        l1_managers: Every L1 manager of the storage manager, in
            write-placement order.
        max_history_entries: Maximum number of distinct ``ObjectKeyIdentity``
            entries retained in the bounded ghost history. Must be >= 1.

    Raises:
        ValueError: If ``max_history_entries`` is less than 1.
    """

    def __init__(
        self,
        l1_managers: list[L1ManagerInterface],
        max_history_entries: int = DEFAULT_MAX_HISTORY_ENTRIES,
    ) -> None:
        if max_history_entries < 1:
            raise ValueError(
                f"max_history_entries must be >= 1, got {max_history_entries}"
            )
        super().__init__(l1_managers)
        self._max_history_entries = max_history_entries
        # Bounded ghost history of observed object identities; oldest entries
        # are evicted when len exceeds _max_history_entries and repeated hits
        # refresh recency. Accessed only on StoreController's loop thread.
        self._seen_history: OrderedDict[ObjectKeyIdentity, None] = OrderedDict()

    def select_store_targets(
        self,
        keys: list[ObjectKey],
        adapters: list[L2AdapterDescriptor],
    ) -> dict[int, list[ObjectKey]]:
        """
        Evaluate newly written L1 keys against the bounded ghost history.

        Keys whose ``ObjectKeyIdentity`` is already in the ghost history
        (post-eviction re-writes) are refreshed and admitted to every adapter
        in ``adapters``. First-time identities are recorded in the ghost
        history and declined on this write.

        Duplicate identities within a single ``keys`` batch count as a single
        observation. When ``keys`` or ``adapters`` is empty, no targets are
        returned and the ghost history is unchanged.

        Args:
            keys: Keys that just finished writing to L1.
            adapters: Descriptors of eligible L2 adapters.

        Returns:
            Mapping from each adapter index in ``adapters`` to an independent
            list of admitted keys, or an empty dict if no keys are admitted or
            ``adapters`` is empty.
        """
        if not keys or not adapters:
            return {}

        admitted: list[ObjectKey] = []
        seen_in_batch: set[ObjectKeyIdentity] = set()
        for key in keys:
            identity = key.identity
            if identity in seen_in_batch:
                continue
            seen_in_batch.add(identity)
            if identity in self._seen_history:
                self._seen_history.move_to_end(identity)
                admitted.append(key)
            else:
                self._record_seen(identity)

        if not admitted:
            return {}
        return {ad.index: list(admitted) for ad in adapters}

    def select_access_targets(
        self,
        keys: list[ObjectKey],
        adapters: list[L2AdapterDescriptor],
    ) -> dict[int, list[ObjectKey]]:
        """
        Admit L1-resident deferred keys that received a real cache-hit access
        to every adapter in ``adapters``.

        Because each key in ``keys`` is currently resident in L1 from a prior
        write and just received a non-maintenance read-hit access, it has
        definitively been observed twice even if the bounded ghost history has
        evicted its earlier entry.

        Duplicate identities within a single ``keys`` batch are deduplicated.
        When ``keys`` or ``adapters`` is empty, no targets are returned and the
        ghost history is unchanged.

        Args:
            keys: L1-resident deferred keys that just received a cache-hit
                access.
            adapters: Descriptors of active L2 adapters that have not yet
                received a store for ``keys``.

        Returns:
            Mapping from each adapter index in ``adapters`` to an independent
            list of admitted keys, or an empty dict when ``keys`` or
            ``adapters`` is empty.
        """
        if not keys or not adapters:
            return {}

        admitted: list[ObjectKey] = []
        seen_in_batch: set[ObjectKeyIdentity] = set()
        for key in keys:
            identity = key.identity
            if identity in seen_in_batch:
                continue
            seen_in_batch.add(identity)
            if identity in self._seen_history:
                self._seen_history.move_to_end(identity)
            else:
                self._record_seen(identity)
            admitted.append(key)

        return {ad.index: list(admitted) for ad in adapters}

    def select_l1_deletions(
        self,
        keys: list[ObjectKey],
        adapter: L2AdapterDescriptor,
    ) -> list[ObjectKey]:
        """
        Keep all admitted hot objects in L1 after L2 storage completes.

        Args:
            keys: Keys that were successfully stored to L2.
            adapter: Descriptor of the L2 adapter that stored them.

        Returns:
            Empty list (keep all keys in L1).
        """
        return []

    def _record_seen(self, identity: ObjectKeyIdentity) -> None:
        """Insert ``identity`` into the bounded ghost history, evicting the
        oldest entry when capacity is exceeded."""
        self._seen_history[identity] = None
        if len(self._seen_history) > self._max_history_entries:
            self._seen_history.popitem(last=False)


register_store_policy("second_hit", SecondHitStorePolicy)
