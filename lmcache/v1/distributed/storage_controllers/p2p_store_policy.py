# SPDX-License-Identifier: Apache-2.0
"""
Store policy for a server that extends its DRAM with P2P peers.

Objects stay in the local DRAM L1 while it has room. Once its usage reaches a
threshold, a newly written object is stored into one peer's L1 instead and its
local copy is dropped. L2 adapters that are not P2P adapters are treated as by
the default policy.
"""

# Standard
from collections import Counter
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from ipaddress import ip_address

# Third Party
from prometheus_client import Counter as PrometheusCounter

# First Party
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.store_policy import (
    StorePolicy,
    register_store_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor

# The L1 whose objects a P2P adapter can transfer: the local DRAM L1.
_LOCAL_DRAM = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)


_UNMATCHED = PrometheusCounter(
    "lmcache_mp_p2p_store_to_unmatched_chunks_total",
    "Chunks whose requested P2P destination could not be resolved.",
    ["model"],
)
# finish_write calls listeners synchronously, including on the completion
# dispatcher thread. Never attach a routing hint to a resident cache key.
current_destination: ContextVar[str | None] = ContextVar("store_to", default=None)


def get_store_destination(configs: Mapping[str, object] | None) -> str | None:
    """Read lmcache.p2p.store_to from trusted router/sidecar infrastructure only.

    Routers must strip client-supplied values before populating this field.
    The value selects a registered peer and is never used as a network address.
    """
    target = (configs or {}).get("lmcache.p2p.store_to")
    return target if isinstance(target, str) and target else None


@contextmanager
def store_destination(target: str | None) -> Iterator[None]:
    """Scope a trusted router destination to one L1 completion."""
    token = current_destination.set(target)
    try:
        yield
    finally:
        current_destination.reset(token)


def _resolve(target: str, adapters: list[L2AdapterDescriptor]) -> int | None:
    peers = [
        (a.index, a.config)
        for a in adapters
        if isinstance(a.config, P2PL2AdapterConfig)
    ]
    matches = [p for p in peers if p[1].peer_instance_id == target]
    if not matches:
        try:
            host = str(ip_address(target))
        except ValueError:
            return None
        matches = [p for p in peers if p[1].peer_host == host]
    # Include read-only peers in ambiguity detection.
    if len(matches) != 1 or not matches[0][1].write_enabled:
        return None
    return matches[0][0]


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

    A directed push selects one peer regardless of usage. Without a hint,
    write-enabled peers take turns above the threshold.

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

    def select_store_targets(
        self,
        keys: list[ObjectKey],
        adapters: list[L2AdapterDescriptor],
        store_to: str | None = None,
    ) -> dict[int, list[ObjectKey]]:
        """
        Send the keys to every non-P2P adapter and, above the usage
        threshold, to one write-enabled peer.

        Args:
            keys: Keys that were just written to L1.
            adapters: Descriptors of available L2 adapters.
            store_to: Trusted router hint overriding threshold placement.

        Returns:
            Mapping from adapter index to keys. A stale or ambiguous hint
            suppresses peer placement without affecting other adapters.
        """
        targets = {
            ad.index: list(keys)
            for ad in adapters
            if not isinstance(ad.config, P2PL2AdapterConfig)
        }
        peers = [
            (ad.index, config)
            for ad in adapters
            if (config := _peer_write_config(ad)) is not None
        ]
        if store_to is not None and self._local_dram_l1 is not None:
            # Read-only peers ignore hints. With writes enabled but no peers
            # discovered yet, the router needs to see the unmatched count.
            if not peers and len(targets) != len(adapters):
                return targets
            index = _resolve(store_to, adapters)
            if index is None:
                for model, n in Counter(k.model_name for k in keys).items():
                    _UNMATCHED.labels(model).inc(n)
            else:
                targets[index] = list(keys)
            return targets
        if not peers or self._local_dram_l1 is None:
            return targets

        peer_index, peer_config = peers[self._next_peer % len(peers)]
        used_bytes, total_bytes = self._local_dram_l1.get_memory_usage()
        if used_bytes >= peer_config.write_l1_usage_threshold * total_bytes:
            self._next_peer += 1
            targets[peer_index] = list(keys)
        return targets

    @staticmethod
    def is_peer(adapter: L2AdapterDescriptor) -> bool:
        """Whether this adapter accepts peer writes."""
        return _peer_write_config(adapter) is not None

    def retain_local(self, adapter: L2AdapterDescriptor) -> bool:
        """Snapshot retention at submission, before the peer acknowledges."""
        config = _peer_write_config(adapter)
        if config is None or self._local_dram_l1 is None:
            return False
        used, total = self._local_dram_l1.get_memory_usage()
        return used < config.write_l1_usage_threshold * total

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


register_store_policy("p2p", P2PStorePolicy)
