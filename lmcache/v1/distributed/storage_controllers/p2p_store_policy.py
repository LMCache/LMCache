# SPDX-License-Identifier: Apache-2.0
"""
Store policy for a server that extends its DRAM with P2P peers.

Objects stay in the local DRAM L1 while it has room. Once its usage reaches a
threshold, a newly written object is stored into one peer's L1 instead and its
local copy is dropped. L2 adapters that are not P2P adapters are treated as by
the default policy.
"""

# First Party
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    Tier,
)
from lmcache.v1.distributed.cache_policy.actions import (
    Copy,
    Location,
    Move,
    PolicyAction,
)
from lmcache.v1.distributed.cache_policy.events import CacheEvent
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.store_policy import (
    StorePolicy,
    register_store_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor

# The L1 whose objects a P2P adapter can transfer: the local DRAM L1.
_LOCAL_DRAM = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)


def _peer_write_config(adapter: L2AdapterDescriptor) -> P2PL2AdapterConfig | None:
    """Return the adapter's config when it stores objects into a peer."""
    config = adapter.config
    if isinstance(config, P2PL2AdapterConfig) and config.write_enabled:
        return config
    return None


class P2PStorePolicy(StorePolicy):
    """
    Keep objects local below a DRAM usage threshold, store them into a peer
    above it.

    A store task goes to at most one peer: the write-enabled P2P adapters take
    turns. A P2P adapter with writes disabled never gets a task.

    Args:
        l1_managers: Every L1 manager of the storage manager, in
            write-placement order. The one with local DRAM memory tags is the
            L1 whose usage is compared with the threshold.
    """

    def __init__(self, l1_managers: list[L1ManagerInterface]) -> None:
        super().__init__(l1_managers)
        self._local_dram_l1 = next(
            (m for m in l1_managers if m.get_memory_tags() == _LOCAL_DRAM), None
        )
        self._next_peer = 0

    def get_store_actions(self, event: CacheEvent) -> list[PolicyAction]:
        """
        Copy the new keys to every non-P2P adapter and, above the usage
        threshold, move them to one write-enabled peer.

        Args:
            event: A ``KEYS_STORED`` event at the L1 that holds the keys.

        Returns:
            One ``Copy`` per non-P2P adapter that takes new stores. One
            ``Move`` with ``keep_src=False`` to a peer when the local DRAM
            L1's used fraction is at or above that peer adapter's
            ``write_l1_usage_threshold``: the peer takes the keys over.
        """
        keys, l1 = self._stored_keys(event)
        actions: list[PolicyAction] = [
            Copy(list(keys), l1, Location(Tier.L2, index))
            for index, attrs in self._l2_adapters.items()
            if "write_l1_usage_threshold" not in attrs
        ]
        peer_index = self._peer_to_store_into(
            [
                (index, float(attrs["write_l1_usage_threshold"]))
                for index, attrs in self._l2_adapters.items()
                if attrs.get("write_enabled")
            ]
        )
        if peer_index is not None:
            actions.append(
                Move(list(keys), l1, Location(Tier.L2, peer_index), keep_src=False)
            )
        return actions

    def select_store_targets(
        self,
        keys: list[ObjectKey],
        adapters: list[L2AdapterDescriptor],
    ) -> dict[int, list[ObjectKey]]:
        """
        Send the keys to every non-P2P adapter and, above the usage
        threshold, to one write-enabled peer.

        Args:
            keys: Keys that were just written to L1.
            adapters: Descriptors of available L2 adapters.

        Returns:
            Mapping from adapter index to the keys to store there. A peer is
            included only when the local DRAM L1's used fraction is at or
            above that peer adapter's ``write_l1_usage_threshold``.
        """
        targets = {
            ad.index: list(keys)
            for ad in adapters
            if not isinstance(ad.config, P2PL2AdapterConfig)
        }
        peer_index = self._peer_to_store_into(
            [
                (ad.index, config.write_l1_usage_threshold)
                for ad in adapters
                if (config := _peer_write_config(ad)) is not None
            ]
        )
        if peer_index is not None:
            targets[peer_index] = list(keys)
        return targets

    def select_l1_deletions(
        self,
        keys: list[ObjectKey],
        adapter: L2AdapterDescriptor,
    ) -> list[ObjectKey]:
        """
        Drop the local copies of keys that now live on a peer.

        Args:
            keys: Keys that were successfully stored to L2.
            adapter: Descriptor of the L2 adapter that stored them.

        Returns:
            All keys when ``adapter`` stores into a peer, otherwise none.
        """
        if _peer_write_config(adapter) is None:
            return []
        return list(keys)

    def _peer_to_store_into(self, peers: list[tuple[int, float]]) -> int | None:
        """Return the adapter index of the peer whose turn it is, when the
        local DRAM L1 is at or above that peer's usage threshold.

        Args:
            peers: (adapter index, ``write_l1_usage_threshold``) of each
                write-enabled peer adapter.
        """
        if not peers or self._local_dram_l1 is None:
            return None
        peer_index, threshold = peers[self._next_peer % len(peers)]
        used_bytes, total_bytes = self._local_dram_l1.get_memory_usage()
        if used_bytes < threshold * total_bytes:
            return None
        self._next_peer += 1
        return peer_index


register_store_policy("p2p", P2PStorePolicy)
