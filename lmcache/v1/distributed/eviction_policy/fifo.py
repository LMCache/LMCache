# SPDX-License-Identifier: Apache-2.0
"""
FIFO (First In, First Out) eviction policy implementation
"""

# Standard
from dataclasses import replace
from typing import cast

# First Party
from lmcache.v1.distributed.api import REPLACES_UNFULL_CHUNK_ATTRIBUTE, ObjectKey
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy


class FIFOEvictionPolicy(LRUEvictionPolicy):
    """
    FIFO eviction policy: keys are evicted in the order they were created.

    Same bookkeeping as :class:`LRUEvictionPolicy`, except that an access does
    not refresh a key. The unfull-chunk L1 uses it: a tail is read by the
    request that replaces it with a newer tail a few seconds later, so
    refreshing on read would keep exactly the tails nobody will read again.
    A new tail that names the tail it replaces
    (:data:`REPLACES_UNFULL_CHUNK_ATTRIBUTE`) moves that one to the eviction
    end instead, once the new tail is written.
    """

    def on_keys_created(self, keys: list[ObjectKey]):
        """Track new keys in creation order, and move each key they name as
        replaced to the eviction end.

        A named key the policy does not track (deleted, evicted, temporary,
        or in another L1) is ignored.

        Args:
            keys: The keys that have been created.
        """
        super().on_keys_created(keys)
        replaced = [
            ObjectKey(
                identity=replace(
                    key.identity,
                    chunk_hash=cast(
                        bytes, key.extra_attributes[REPLACES_UNFULL_CHUNK_ATTRIBUTE]
                    ),
                )
            )
            for key in keys
            if REPLACES_UNFULL_CHUNK_ATTRIBUTE in key.extra_attributes
        ]
        if not replaced:
            return
        with self._lock:
            for key in replaced:
                if key in self._order:
                    self._order.move_to_end(key, last=False)

    def on_keys_reserved(self, keys: list[ObjectKey]) -> None:
        """Track reserved keys in creation order, without moving the keys
        they name as replaced: a store that never finishes replaces nothing.
        :meth:`on_keys_created` moves them once the write finishes.

        Args:
            keys: The keys reserved for creation.
        """
        # Not super().on_keys_reserved: its default calls self.on_keys_created.
        LRUEvictionPolicy.on_keys_created(self, keys)

    def on_keys_touched(self, keys: list[ObjectKey]):
        """Ignore accesses: the eviction order stays the creation order.

        Args:
            keys: The keys that have been accessed.
        """
