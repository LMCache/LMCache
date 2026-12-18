# SPDX-License-Identifier: Apache-2.0
"""
Abstract store-policy extension for deferred L1-to-L2 write admission.

Policies that decline keys on initial L1 write completion and reconsider them
when those L1-resident keys receive subsequent read-hit accesses subclass
``DeferredStorePolicy``. Policies that only decide on initial writes subclass
``StorePolicy`` directly and incur zero L1 access-tracking overhead.
"""

# Standard
from abc import ABC, abstractmethod

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.storage_controllers.store_policy import StorePolicy
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor


class DeferredStorePolicy(StorePolicy, ABC):
    """
    Store policy contract for policies that defer initial L1 writes and
    re-evaluate resident keys upon L1 read-hit accesses.

    ``StoreController`` enables L1 access tracking and deferred-adapter
    bookkeeping only when its policy implements this contract, leaving
    write-only policies (such as ``DefaultStorePolicy``,
    ``BufferOnlyStorePolicy``, and ``P2PStorePolicy``) untouched with zero
    access-path overhead.
    """

    @abstractmethod
    def select_access_targets(
        self,
        keys: list[ObjectKey],
        adapters: list[L2AdapterDescriptor],
    ) -> dict[int, list[ObjectKey]]:
        """
        Select L2 store targets for L1-resident keys that were declined on
        initial write and subsequently received a real cache-hit access in L1.

        Args:
            keys: L1-resident keys that still have unrouted active adapters
                from an earlier write or access evaluation and were just
                accessed in L1 (excluding maintenance recency touches).
            adapters: Descriptors of active L2 adapters that have not yet
                received a store for ``keys`` during their current L1
                residency.

        Returns:
            Mapping from adapter index to list of keys to store to that
            adapter. Keys absent from an adapter's list remain deferred for
            that adapter until a future access, L1 deletion, or rewrite.
        """
