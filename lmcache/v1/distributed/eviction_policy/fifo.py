# SPDX-License-Identifier: Apache-2.0
"""
FIFO (First In, First Out) eviction policy implementation
"""

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.eviction_policy.lru import LRUEvictionPolicy


class FIFOEvictionPolicy(LRUEvictionPolicy):
    """
    FIFO eviction policy: keys are evicted in the order they were created.

    Same bookkeeping as :class:`LRUEvictionPolicy`, except that an access does
    not refresh a key. The unfull-chunk L1 uses it: a tail is read by the
    request that replaces it with a newer tail a few seconds later, so
    refreshing on read would keep exactly the tails nobody will read again.
    """

    def on_keys_touched(self, keys: list[ObjectKey]):
        """Ignore accesses: the eviction order stays the creation order.

        Args:
            keys: The keys that have been accessed.
        """
