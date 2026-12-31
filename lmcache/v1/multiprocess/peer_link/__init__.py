# SPDX-License-Identifier: Apache-2.0
"""How a server and its P2P peers reach each other's L1, one class per way."""

# First Party
from lmcache.v1.multiprocess.config import P2PConfig
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.peer_link.api import PeerInstance, PeerLink
from lmcache.v1.multiprocess.peer_link.cxl import CxlPeerLink
from lmcache.v1.multiprocess.peer_link.transfer_channel import TransferChannelLink

__all__ = ["PeerInstance", "PeerLink", "create_peer_link"]


def create_peer_link(p2p_config: P2PConfig, ctx: MPCacheServerContext) -> PeerLink:
    """Create the link of the configured load mode.

    Args:
        p2p_config: Peer-to-peer configuration.
        ctx: The engine context that holds this server's L1s.

    Returns:
        The link; not started.

    Raises:
        ValueError: The load mode cannot use this server's L1.
    """
    if p2p_config.load_mode == "cxl":
        return CxlPeerLink(p2p_config, ctx.storage_manager, ctx.devdax_l1_config)
    return TransferChannelLink(p2p_config, ctx.storage_manager)
