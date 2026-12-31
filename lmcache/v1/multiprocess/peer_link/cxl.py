# SPDX-License-Identifier: Apache-2.0
"""Peers of one shared CXL pool: each maps the others' Device-DAX L1."""

# Standard
from typing import cast

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.config import L1ManagerConfig
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters.config import L2AdapterConfigBase
from lmcache.v1.distributed.l2_adapters.cxl_peer_l2_adapter import (
    CxlPeerL2AdapterConfig,
    DevDaxSlab,
)
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.config import P2PConfig
from lmcache.v1.multiprocess.peer_link.api import PeerInstance, PeerLink


class CxlPeerLink(PeerLink):
    """Peers map this server's slab of the pool, and it maps theirs.

    Args:
        p2p_config: Peer-to-peer configuration, in load mode cxl.
        storage_manager: The storage manager that holds the Device-DAX L1.
        l1_config: The startup config of that L1; None if there is none.

    Raises:
        ValueError: If the L1 cannot lend a slab.
    """

    def __init__(
        self,
        p2p_config: P2PConfig,
        storage_manager: StorageManager,
        l1_config: L1ManagerConfig | None,
    ) -> None:
        super().__init__(
            storage_manager,
            MemoryTags(segment=MemorySegment.CXL, residency=MemoryResidency.LOCAL),
        )
        self._slab = DevDaxSlab.lent_by(l1_config, p2p_config.cxl_pool_id)
        self._device_path = cast(
            str, cast(L1ManagerConfig, l1_config).memory_config.devdax_path
        )
        self._lookup_timeout = p2p_config.lookup_timeout
        self._slab_ptr = cast(L1MemoryDesc, self._l1[1].memory_desc).ptr

    def start(self) -> None:
        """Do nothing: peers map the slab themselves."""

    def select_peers(self, instances: list[PeerInstance]) -> list[PeerInstance]:
        """Return the latest registration of each slab of this pool.

        A server that restarts under a new instance id takes its slab over,
        while the coordinator may still list the dead one.
        """
        latest: dict[str, PeerInstance] = {}
        for inst in sorted(instances, key=lambda inst: inst.registration_time):
            slab = DevDaxSlab.from_metadata(inst.metadata)
            if slab is not None and slab.pool_id == self._slab.pool_id:
                latest[self.memory_key(inst)] = inst
        return list(latest.values())

    def memory_key(self, peer: PeerInstance) -> str:
        """Return the pool and offset of the peer's slab."""
        slab = self._slab_of(peer)
        return f"cxl:{slab.pool_id}@{slab.offset}"

    def takes_over(self, new: PeerInstance, old: PeerInstance) -> bool:
        """Return whether both registered the same slab: the new owner may
        already overwrite what was borrowed from the old one."""
        return self.memory_key(new) == self.memory_key(old)

    def adapter_config(self, peer: PeerInstance) -> L2AdapterConfigBase:
        """Return the config that maps the peer's slab through this host's
        path of the pool."""
        return CxlPeerL2AdapterConfig(
            f"grpc://{peer.ip}:{peer.mq_port}",
            self._device_path,
            self._slab_of(peer),
            self._lookup_timeout,
        )

    def can_serve(self, obj: MemoryObj) -> bool:
        """Return whether obj is in the slab, not a range added later."""
        return 0 <= obj.data_ptr - self._slab_ptr < self._slab.size

    @staticmethod
    def _slab_of(peer: PeerInstance) -> DevDaxSlab:
        """Return the slab of a peer that select_peers returned."""
        return cast(DevDaxSlab, DevDaxSlab.from_metadata(peer.metadata))
