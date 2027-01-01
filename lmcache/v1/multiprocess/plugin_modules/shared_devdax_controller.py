# SPDX-License-Identifier: Apache-2.0
"""P2P over a shared CXL pool: replaces the P2P controller in load mode cxl."""

# Standard
from dataclasses import replace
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
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.config import CoordinatorConfig, P2PConfig
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.modules.p2p_controller import P2PController, PeerInstance


class SharedDevDaxController(P2PController):
    """Lends this server's Device-DAX slab to the peers of its pool and maps
    theirs. Takes the arguments of P2PController."""

    _l1_tags = MemoryTags(segment=MemorySegment.CXL, residency=MemoryResidency.LOCAL)

    def __init__(
        self,
        ctx: MPCacheServerContext,
        p2p_config: P2PConfig,
        coordinator_config: CoordinatorConfig,
        instance_id: str,
    ) -> None:
        self._slab = DevDaxSlab.lent_by(ctx.devdax_l1_config, p2p_config.cxl_pool_id)
        # Read once: describing a grown Device-DAX L1 warns every time.
        for owner, l1 in ctx.storage_manager.describe_l1_memory().items():
            if l1.memory_tags == self._l1_tags:
                self._p2p_l1_id = owner
                self._slab_ptr = cast(L1MemoryDesc, l1.memory_desc).ptr
        # Peer id -> the slab its adapter maps.
        self._mapped: dict[str, DevDaxSlab] = {}
        super().__init__(ctx, p2p_config, coordinator_config, instance_id)

    def discovery_metadata(self) -> dict[str, str]:
        """Return the slab this server lends, for its peers to map."""
        return self._slab.to_metadata()

    def _start_transfer_channel(self) -> None:
        """Do nothing: peers map the slab themselves."""

    def _can_serve(self, obj: MemoryObj) -> bool:
        """Return whether obj is in the slab, not a range added later."""
        return 0 <= obj.data_ptr - self._slab_ptr < self._slab.size

    def _fetch_instances(self) -> list[PeerInstance]:
        """Return this server and the latest registration of each other slab
        of its pool: a server back under a new id is listed next to its dead
        entry for a while. A peer's url names its slab, as a transfer url
        names the memory of other peers."""
        latest: dict[int, PeerInstance] = {}
        instances = super()._fetch_instances()
        for inst in sorted(instances, key=lambda inst: inst.registration_time):
            slab = DevDaxSlab.from_metadata(inst.metadata)
            if slab is not None and slab.pool_id == self._slab.pool_id:
                latest[slab.offset] = inst
        pool = self._slab.pool_id
        return [
            inst
            if inst.instance_id == self._instance_id
            else replace(inst, p2p_advertised_url=f"cxl:{pool}@{offset}")
            for offset, inst in latest.items()
        ]

    def _reconcile(self, upstream: dict[str, PeerInstance]) -> tuple[int, int]:
        # A slab another peer or a new session took over may be overwritten:
        # no grace.
        holders = {peer.p2p_advertised_url: id_ for id_, peer in upstream.items()}
        taken = [
            id_
            for id_, adapter in self._adapters.items()
            if holders.get(adapter.p2p_advertised_url, id_) != id_
            or (id_ in upstream and self._slab_of(upstream[id_]) != self._mapped[id_])
        ]
        for id_ in taken:
            self._remove_adapter(id_)
        added, removed = super()._reconcile(upstream)
        return added, removed + len(taken)

    def _adapter_config(self, inst: PeerInstance) -> L2AdapterConfigBase:
        own_l1 = cast(L1ManagerConfig, self._ctx.devdax_l1_config)
        self._mapped[inst.instance_id] = self._slab_of(inst)
        return CxlPeerL2AdapterConfig(
            f"grpc://{inst.ip}:{inst.mq_port}",
            cast(str, own_l1.memory_config.devdax_path),
            self._mapped[inst.instance_id],
            self._p2p_config.lookup_timeout,
        )

    @staticmethod
    def _slab_of(peer: PeerInstance) -> DevDaxSlab:
        """Return the slab of a peer that _fetch_instances returned."""
        return cast(DevDaxSlab, DevDaxSlab.from_metadata(peer.metadata))
