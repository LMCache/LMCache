# SPDX-License-Identifier: Apache-2.0
"""P2P peering of servers that map one shared CXL pool (load mode cxl).

Each server's L1 is its own slab of the pool. A server registers its slab's
descriptor with the coordinator; a server of the same pool connects to it
with a cxl_peer adapter, which maps the slab and borrows objects in place.
A lookup hit is a plain offset into that slab. Experimental.
"""

# Standard
from collections.abc import Hashable
from dataclasses import dataclass

# First Party
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.config import ShadowL1ManagerConfig, StorageManagerConfig
from lmcache.v1.distributed.l1_manager import DevDaxL1Manager
from lmcache.v1.distributed.l2_adapters.cxl_peer_l2_adapter import (
    DEFAULT_READ_WINDOW_S,
    CxlPeerL2AdapterConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.memory_allocators.devdax_memory_allocator import CxlArenaDescriptor
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.modules.p2p_peering import P2PPeering, PeerInstance

CXL_METADATA_KEY = "lmcache.cxl.arena"
"""Registration metadata key of a server's CxlArenaDescriptor, as JSON."""

_CXL_LOCAL = MemoryTags(segment=MemorySegment.CXL, residency=MemoryResidency.LOCAL)


@dataclass(frozen=True)
class _Slab:
    """This server's slab of the pool and the L1 that owns it."""

    l1_manager: DevDaxL1Manager
    arena: CxlArenaDescriptor
    device_path: str


def _slab(storage_manager: StorageManager) -> _Slab:
    """Return this server's slab.

    Raises:
        ValueError: If the server has no single Device-DAX L1 with a pool id.
    """
    l1_manager = storage_manager.get_l1_manager_by_tags(_CXL_LOCAL)
    if isinstance(l1_manager, DevDaxL1Manager):
        arena = l1_manager.cxl_arena
        path = l1_manager.config.memory_config.devdax_path
        if arena is not None and path is not None:
            return _Slab(l1_manager, arena, path)
    raise ValueError("--p2p-load-mode cxl needs a Device-DAX L1 with --cxl-pool-id")


class CxlPoolPeering(P2PPeering):
    """Lend the owned slab of a CXL pool and borrow from the pool's others."""

    @staticmethod
    def check_storage_config(config: StorageManagerConfig) -> None:
        """Require one owning L1, a Device-DAX slab with a pool id.

        Raises:
            ValueError: Otherwise: peers can only read the one slab a server
                registers.
        """
        owning = [
            c
            for c in config.l1_manager_configs
            if not isinstance(c, ShadowL1ManagerConfig)
        ]
        if len(owning) != 1 or not owning[0].memory_config.cxl_pool_id:
            raise ValueError(
                "--p2p-load-mode cxl needs a single L1 that is a slab of the "
                "shared pool: set --l1-devdax-path and --cxl-pool-id, with no "
                "other L1 manager."
            )

    @staticmethod
    def registration_metadata(storage_manager: StorageManager) -> dict[str, str]:
        """Return the owned slab's descriptor, which peers map."""
        return {CXL_METADATA_KEY: _slab(storage_manager).arena.to_json()}

    @property
    def served_l1_tags(self) -> MemoryTags:
        """Return (CXL, LOCAL): the Device-DAX L1 that owns the slab."""
        return _CXL_LOCAL

    def start(self) -> None:
        """Check the slab L1 and that its read TTL leaves a read window.

        Raises:
            ValueError: Without a slab L1, or if --l1-read-ttl-seconds is not
                above the adapter's read window.
        """
        read_ttl = _slab(self._storage_manager).l1_manager.config.read_ttl_seconds
        if read_ttl <= DEFAULT_READ_WINDOW_S:
            raise ValueError(
                f"--p2p-load-mode cxl needs --l1-read-ttl-seconds ({read_ttl}) "
                f"above the {DEFAULT_READ_WINDOW_S} s read window"
            )

    def close(self) -> None:
        """Nothing to release: each adapter unmaps its peer's slab."""

    def is_self(self, peer: PeerInstance) -> bool:
        """Whether peer registered this server's slab."""
        return (
            peer.metadata.get(CXL_METADATA_KEY)
            == _slab(self._storage_manager).arena.to_json()
        )

    def serves(self, peer: PeerInstance) -> bool:
        """Whether peer registered a valid slab of this server's pool."""
        value = peer.metadata.get(CXL_METADATA_KEY)
        if value is None:
            return False
        try:
            arena = CxlArenaDescriptor.from_json(value)
        except ValueError:
            return False
        return arena.pool_id == _slab(self._storage_manager).arena.pool_id

    def endpoint(self, peer: PeerInstance) -> Hashable:
        """Return peer's slab descriptor: an adapter maps that slab."""
        return peer.metadata[CXL_METADATA_KEY]

    def adapter_config(self, peer: PeerInstance) -> CxlPeerL2AdapterConfig:
        """Return a cxl_peer adapter config that maps peer's slab.

        Raises:
            ValueError: If peer's slab is not a disjoint slab of the pool.
        """
        slab = _slab(self._storage_manager)
        return CxlPeerL2AdapterConfig(
            peer_mq_server_url=f"grpc://{peer.ip}:{peer.mq_port}",
            local_device_path=slab.device_path,
            local_arena=slab.arena,
            peer_arena=CxlArenaDescriptor.from_json(peer.metadata[CXL_METADATA_KEY]),
            lookup_timeout_s=self._p2p_config.lookup_timeout,
            # Every node uses the same L1 read TTL, so the local one is the peer's.
            read_ttl_s=slab.l1_manager.config.read_ttl_seconds,
        )

    def address_of(self, obj: MemoryObj) -> TransferChannelAddress | None:
        """Return obj's offset in the slab's payload; None for an object in
        a runtime-added arena, which peers do not map."""
        offset = _slab(self._storage_manager).l1_manager.get_cxl_offset(obj)
        if offset is None:
            return None
        return TransferChannelAddress(offset=offset, size=obj.get_size())
