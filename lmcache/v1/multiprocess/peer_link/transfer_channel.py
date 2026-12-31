# SPDX-License-Identifier: Apache-2.0
"""Peers that reach each other's DRAM L1 over the transfer channel."""

# Standard
from typing import TYPE_CHECKING, cast

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    get_l2_adapter_config_class,
)
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.config import P2PConfig
from lmcache.v1.multiprocess.peer_link.api import PeerInstance, PeerLink

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig


class TransferChannelLink(PeerLink):
    """Peers reach the local DRAM L1 over the transfer channel, and copy
    objects into their own L1 or read them into GPU memory.

    Args:
        p2p_config: Peer-to-peer configuration.
        storage_manager: The storage manager that holds the DRAM L1.
    """

    def __init__(self, p2p_config: P2PConfig, storage_manager: StorageManager) -> None:
        super().__init__(
            storage_manager,
            MemoryTags(segment=MemorySegment.DRAM, residency=MemoryResidency.LOCAL),
        )
        self._config = p2p_config

    def start(self) -> None:
        """Register the local DRAM L1 with the transfer channel.

        Raises:
            ValueError: There is not exactly one local DRAM L1, it exposes
                no registerable memory buffer, or the L1 read TTL does not
                exceed the load timeout enough.
        """
        _, l1_info = self._l1
        if l1_info.memory_desc is None:
            raise ValueError(
                "P2P requires a registerable L1 buffer; the local DRAM L1 exposes none"
            )
        initialize_transfer_channel_context(
            self._config.transfer_engine,
            l1_info.memory_desc,
            listen_url=self._config.effective_listen_url,
            advertise_url=self._config.advertise_url,
        )
        try:
            self._adapter_config_type().check_timeouts(
                l1_info.read_ttl_seconds, self._config.load_timeout
            )
        except ValueError:
            delete_transfer_channel_context()
            raise

    def select_peers(self, instances: list[PeerInstance]) -> list[PeerInstance]:
        """Return the instances that advertise a transfer-channel URL."""
        return [inst for inst in instances if inst.p2p_advertised_url]

    def memory_key(self, peer: PeerInstance) -> str:
        """Return the peer's transfer-channel URL."""
        return peer.p2p_advertised_url

    def takes_over(self, new: PeerInstance, old: PeerInstance) -> bool:
        """Return False: a transfer to a server that is gone fails by itself."""
        return False

    def adapter_config(self, peer: PeerInstance) -> L2AdapterConfigBase:
        """Return the adapter config of the configured load mode for a peer."""
        return self._adapter_config_type()(
            peer_mq_server_url=f"grpc://{peer.ip}:{peer.mq_port}",
            peer_transfer_channel_server_url=peer.p2p_advertised_url,
            lookup_timeout_s=self._config.lookup_timeout,
            load_timeout_s=self._config.load_timeout,
            write_enabled=self._config.enable_write,
            store_timeout_s=self._config.store_timeout,
            write_l1_usage_threshold=self._config.write_l1_usage_threshold,
            # Every node uses the same L1 read TTL, so the local one is the peer's.
            read_ttl_s=self._l1[1].read_ttl_seconds,
        )

    def can_serve(self, obj: MemoryObj) -> bool:
        """Return True: the whole DRAM L1 is registered."""
        return True

    def _adapter_config_type(self) -> "type[P2PL2AdapterConfig]":
        """The adapter config class of the configured load mode."""
        return cast(
            "type[P2PL2AdapterConfig]",
            get_l2_adapter_config_class(
                "p2p_gdr" if self._config.is_borrowing else "p2p"
            ),
        )
