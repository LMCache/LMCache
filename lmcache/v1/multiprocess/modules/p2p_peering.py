# SPDX-License-Identifier: Apache-2.0
"""How the servers of one P2P load mode lend their L1 and find each other.

The P2P controller is the same for every load mode. A peering supplies what
differs: which L1 peers read, how an object of it is addressed for a peer,
what a server registers so peers can find it, which registered servers it can
borrow from, and the L2 adapter that connects one. The transfer-channel
peering here serves the l1 and gdr modes; other peerings live in their own
modules.
"""

# Standard
from abc import ABC, abstractmethod
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

# First Party
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.config import (
    StorageManagerConfig,
    l1_exposes_single_memory_region,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    get_l2_adapter_config_class,
)
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.config import P2PConfig

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
    from lmcache.v1.distributed.storage_manager import StorageManager


@dataclass(frozen=True)
class PeerInstance:
    """A server as the coordinator lists it, with what P2P needs of it."""

    instance_id: str
    ip: str
    p2p_advertised_url: str
    mq_port: int
    metadata: dict[str, str] = field(default_factory=dict)
    """Discovery metadata the server registered; see registration_metadata."""


class P2PPeering(ABC):
    """What one load mode decides about lending and borrowing.

    Built from the server's storage manager and P2P config whenever the
    controller needs it, so it keeps no state of its own.

    Args:
        storage_manager: This server's storage manager.
        p2p_config: This server's P2P configuration.
    """

    def __init__(
        self, storage_manager: "StorageManager", p2p_config: P2PConfig
    ) -> None:
        self._storage_manager = storage_manager
        self._p2p_config = p2p_config

    @staticmethod
    @abstractmethod
    def check_storage_config(config: StorageManagerConfig) -> None:
        """Check that the server's L1 configuration can be lent this way.

        Args:
            config: The storage manager configuration, before any shadow L1
                the load mode adds.

        Raises:
            ValueError: With the options to change, if it cannot.
        """

    @staticmethod
    def registration_metadata(storage_manager: "StorageManager") -> dict[str, str]:
        """Return what the server registers with the coordinator for peers;
        nothing by default.

        Args:
            storage_manager: This server's storage manager.
        """
        return {}

    @property
    @abstractmethod
    def served_l1_tags(self) -> MemoryTags:
        """The memory tags of the one L1 peers read (and write) here."""

    @abstractmethod
    def start(self) -> None:
        """Prepare to lend and borrow; called once when P2P starts.

        Raises:
            ValueError: If the server cannot take part in this load mode.
        """

    @abstractmethod
    def close(self) -> None:
        """Release what start acquired; called once every peer adapter of
        this server is gone."""

    @abstractmethod
    def is_self(self, peer: PeerInstance) -> bool:
        """Whether peer's registration is this server's own, as it lends."""

    @abstractmethod
    def serves(self, peer: PeerInstance) -> bool:
        """Whether this server can borrow from peer in this load mode."""

    @abstractmethod
    def endpoint(self, peer: PeerInstance) -> Hashable:
        """What an adapter for peer holds that a second adapter of the same
        peer would share; a new adapter waits until an old one holding it is
        removed."""

    @abstractmethod
    def adapter_config(self, peer: PeerInstance) -> L2AdapterConfigBase:
        """The L2 adapter configuration that connects peer.

        Raises:
            ValueError: If peer's registration is invalid for this mode.
        """

    @abstractmethod
    def address_of(self, obj: MemoryObj) -> TransferChannelAddress | None:
        """Where a peer finds a read-locked object of the served L1.

        Args:
            obj: An object of the served L1, under a read lock.

        Returns:
            Its address for the peer; None if the peer cannot reach it.
        """


_DRAM_LOCAL = MemoryTags(segment=MemorySegment.DRAM, residency=MemoryResidency.LOCAL)


class TransferChannelPeering(P2PPeering):
    """Peers read and write the DRAM L1 over the transfer channel (l1, gdr)."""

    @staticmethod
    def check_storage_config(config: StorageManagerConfig) -> None:
        """Require one L1 the transfer channel can register.

        Raises:
            ValueError: For GDS L1, Device-DAX L1 or several L1 managers.
        """
        if not l1_exposes_single_memory_region(config):
            raise ValueError(
                "P2P requires a single L1 memory region the transfer channel "
                "can register; it is incompatible with GDS L1 (--gds-l1-path) "
                "and Device-DAX L1 (--l1-devdax-path)."
            )

    @property
    def served_l1_tags(self) -> MemoryTags:
        """Return (DRAM, LOCAL): the L1 registered with the transfer channel."""
        return _DRAM_LOCAL

    def start(self) -> None:
        """Register the DRAM L1 with the transfer channel.

        Raises:
            ValueError: There is not exactly one local DRAM L1, it exposes no
                registerable buffer, or the load mode's adapter cannot work
                with the L1 read TTL and the load timeout.
        """
        try:
            l1_manager = self._storage_manager.get_l1_manager_by_tags(_DRAM_LOCAL)
        except ValueError as e:
            raise ValueError(f"P2P requires exactly one local DRAM L1: {e}") from e
        l1_memory_desc = l1_manager.get_l1_memory_desc()
        if l1_memory_desc is None:
            raise ValueError(
                f"P2P requires a registerable L1 buffer; L1 "
                f"{l1_manager.config.tag!r} exposes none"
            )
        initialize_transfer_channel_context(
            self._p2p_config.transfer_engine,
            l1_memory_desc,
            listen_url=self._p2p_config.effective_listen_url,
            advertise_url=self._p2p_config.advertise_url,
        )
        try:
            self._adapter_config_type().check_timeouts(
                l1_manager.config.read_ttl_seconds, self._p2p_config.load_timeout
            )
        except ValueError:
            delete_transfer_channel_context()
            raise

    def close(self) -> None:
        """Close the transfer channel."""
        delete_transfer_channel_context()

    def is_self(self, peer: PeerInstance) -> bool:
        """Whether peer advertises this server's transfer url."""
        return peer.p2p_advertised_url == self._p2p_config.advertise_url

    def serves(self, peer: PeerInstance) -> bool:
        """Whether peer advertises a transfer url."""
        return bool(peer.p2p_advertised_url)

    def endpoint(self, peer: PeerInstance) -> Hashable:
        """Return peer's transfer url: one transfer-channel client per url."""
        return peer.p2p_advertised_url

    def adapter_config(self, peer: PeerInstance) -> L2AdapterConfigBase:
        """Return the load mode's transfer-channel adapter config for peer."""
        return self._adapter_config_type()(
            peer_mq_server_url=f"grpc://{peer.ip}:{peer.mq_port}",
            peer_transfer_channel_server_url=peer.p2p_advertised_url,
            lookup_timeout_s=self._p2p_config.lookup_timeout,
            load_timeout_s=self._p2p_config.load_timeout,
            write_enabled=self._p2p_config.enable_write,
            store_timeout_s=self._p2p_config.store_timeout,
            write_l1_usage_threshold=self._p2p_config.write_l1_usage_threshold,
            # Every node uses the same L1 read TTL, so the local one is the peer's.
            read_ttl_s=self._storage_manager.get_l1_manager_by_tags(
                _DRAM_LOCAL
            ).config.read_ttl_seconds,
        )

    def address_of(self, obj: MemoryObj) -> TransferChannelAddress:
        """Return obj's place in the registered DRAM L1 buffer."""
        return TransferChannelAddress(offset=obj.shm_offset, size=obj.shm_byte_length)

    def _adapter_config_type(self) -> "type[P2PL2AdapterConfig]":
        return cast(
            "type[P2PL2AdapterConfig]",
            get_l2_adapter_config_class(self._p2p_config.adapter_type),
        )
