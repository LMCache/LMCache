# SPDX-License-Identifier: Apache-2.0
"""Borrow a peer's objects in place from a shared CXL memory pool.

The owner keeps its read lock while this host uses an object; the bytes are
never copied between hosts. This host maps the owner's slab of the pool, a
shadow L1 indexes the borrowed objects, and each one is retrieved from the
mapping straight into GPU memory like any host-memory object. No local L1
capacity is used.
"""

# Standard
from dataclasses import asdict, dataclass
from typing import Any, cast
import json
import math

# Third Party
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
)
from lmcache.v1.distributed.config import ShadowL1ManagerConfig, StorageManagerConfig
from lmcache.v1.distributed.internal_api import L1ManagerInterface, L1MemoryDesc
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import (
    BorrowingPeerL2AdapterBase,
    PeerL2AdapterConfigBase,
)
from lmcache.v1.distributed.memory_manager.shared_devdax_region import (
    SharedDevDaxRegion,
)
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    Lease,
)

logger = init_logger(__name__)

DEVDAX_SLAB_METADATA_KEY = "lmcache.devdax.slab"
"""Registration metadata key of a server's DevDaxSlab, as JSON."""

DEFAULT_READ_WINDOW_S = 5.0
"""Default seconds a lease must have left for a GPU copy from a view to start."""


def check_cxl_peer_storage_config(config: StorageManagerConfig) -> None:
    """Require what peers of a CXL pool can borrow from: one owning L1, a
    Device-DAX one whose read TTL is above the default read window.

    Args:
        config: The storage manager configuration, before any shadow L1.

    Raises:
        ValueError: With the options to change, otherwise.
    """
    owning = [
        c for c in config.l1_manager_configs if not isinstance(c, ShadowL1ManagerConfig)
    ]
    if len(owning) != 1 or not owning[0].memory_config.devdax_path:
        raise ValueError(
            "--p2p-load-mode cxl needs a single L1 that is a slab of the "
            "shared pool: set --l1-devdax-path, with no other L1 manager."
        )
    read_ttl = owning[0].read_ttl_seconds
    if read_ttl <= DEFAULT_READ_WINDOW_S:
        raise ValueError(
            f"--p2p-load-mode cxl needs --l1-read-ttl-seconds ({read_ttl}) "
            f"above the {DEFAULT_READ_WINDOW_S} s read window"
        )


@dataclass(frozen=True)
class DevDaxSlab:
    """One server's slab of a shared CXL pool: what a peer maps.

    Args:
        pool_id: Name of the pool every server of it uses.
        offset: Byte offset of the slab on the pool device.
        size: Bytes in the slab.
        alignment: Allocation alignment; object offsets are multiples of it.
        session_id: New each time the owner starts, so a restarted owner
            registers a different slab and its peers replace their adapter.

    Raises:
        ValueError: If an id is empty or the range is not aligned.
    """

    pool_id: str
    offset: int
    size: int
    alignment: int
    session_id: str

    def __post_init__(self) -> None:
        if not self.pool_id or not self.session_id:
            raise ValueError("A CXL slab needs a pool id and a session id")
        if (
            self.alignment <= 0
            or self.offset < 0
            or self.size <= 0
            or self.offset % self.alignment
        ):
            raise ValueError("A CXL slab needs a positive, aligned range")

    def to_json(self) -> str:
        """Return the slab as canonical JSON, for registration metadata."""
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls, value: str) -> "DevDaxSlab":
        """Decode to_json output.

        Raises:
            ValueError: If it is not a valid slab.
        """
        try:
            fields = json.loads(value)
            return cls(**fields)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid CXL slab: {value!r}") from exc

    @classmethod
    def of_l1(
        cls, l1_manager: L1ManagerInterface, pool_id: str, session_id: str
    ) -> "DevDaxSlab":
        """Return the slab a Device-DAX L1 owns: its primary arena.

        Args:
            l1_manager: The server's Device-DAX L1.
            pool_id: Name of the pool.
            session_id: This server process's session.

        Raises:
            ValueError: If l1_manager is not a Device-DAX L1.
        """
        desc = l1_manager.get_l1_memory_desc()
        memory_config = l1_manager.config.memory_config
        if desc is None or not memory_config.devdax_path:
            raise ValueError("A CXL slab needs a Device-DAX L1 (--l1-devdax-path)")
        return cls(
            pool_id=pool_id,
            offset=memory_config.devdax_offset_in_bytes,
            size=desc.size,
            alignment=desc.align_bytes,
            session_id=session_id,
        )


def _create_cxl_peer_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    return CxlPeerL2Adapter(cast(CxlPeerL2AdapterConfig, config))


class CxlPeerL2AdapterConfig(PeerL2AdapterConfigBase):
    """Configure one peer whose slab is visible through a local CXL device.

    Args:
        peer_mq_server_url: Peer lookup/unlock endpoint.
        local_device_path: Local path to the shared pool.
        local_slab: This node's slab.
        peer_slab: The peer's slab, which this adapter maps.
        lookup_timeout_s: P2P lookup deadline in seconds.
        read_ttl_s: The L1 read-lock TTL, the same on every node; bounds a
            lease. The P2P controller sets it from the local CXL L1.
        read_window_s: Seconds a lease must have left, before the owner's
            lock may lapse, for a GPU copy from the view to start. It bounds
            how long a queued copy may take.

    Raises:
        ValueError: If a deadline or TTL is not positive and finite, if
            read_window_s is not shorter than read_ttl_s, or if pools
            differ or owned slab ranges overlap.
    """

    def __init__(
        self,
        peer_mq_server_url: str,
        local_device_path: str,
        local_slab: DevDaxSlab,
        peer_slab: DevDaxSlab,
        lookup_timeout_s: float = 30.0,
        read_ttl_s: float = 300.0,
        read_window_s: float = DEFAULT_READ_WINDOW_S,
    ) -> None:
        for name, value in (
            ("lookup_timeout_s", lookup_timeout_s),
            ("read_ttl_s", read_ttl_s),
            ("read_window_s", read_window_s),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if read_window_s >= read_ttl_s:
            raise ValueError("read_window_s must be shorter than read_ttl_s")
        super().__init__(peer_mq_server_url, lookup_timeout_s)
        self.local_device_path = local_device_path
        self.local_slab = local_slab
        self.peer_slab = peer_slab
        self.read_ttl_s = read_ttl_s
        self.read_window_s = read_window_s
        local, peer = local_slab, peer_slab
        if local.pool_id != peer.pool_id or (
            local.offset < peer.offset + peer.size
            and peer.offset < local.offset + local.size
        ):
            raise ValueError("CXL peers require the same pool and disjoint slabs")

    @classmethod
    def for_peer(
        cls,
        l1_manager: L1ManagerInterface,
        local_slab: DevDaxSlab,
        peer_mq_server_url: str,
        peer_metadata: dict[str, str],
        lookup_timeout_s: float,
    ) -> "CxlPeerL2AdapterConfig | None":
        """Return the config that borrows from a discovered peer.

        Args:
            l1_manager: This server's Device-DAX L1; gives the device path
                and the read TTL, the same on every node.
            local_slab: This server's slab.
            peer_mq_server_url: The peer's lookup RPC url.
            peer_metadata: The discovery metadata the peer registered.
            lookup_timeout_s: P2P lookup deadline in seconds.

        Returns:
            The config; None if the peer registered no valid slab of
            local_slab's pool.

        Raises:
            ValueError: If the peer's slab overlaps local_slab, or
                l1_manager is not a Device-DAX L1.
        """
        value = peer_metadata.get(DEVDAX_SLAB_METADATA_KEY)
        if value is None:
            return None
        try:
            peer_slab = DevDaxSlab.from_json(value)
        except ValueError:
            return None
        if peer_slab.pool_id != local_slab.pool_id:
            return None
        device_path = l1_manager.config.memory_config.devdax_path
        if not device_path:
            raise ValueError("A CXL peer needs a Device-DAX L1 (--l1-devdax-path)")
        return cls(
            peer_mq_server_url,
            device_path,
            local_slab,
            peer_slab,
            lookup_timeout_s,
            l1_manager.config.read_ttl_seconds,
        )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CxlPeerL2AdapterConfig":
        """Decode a runtime adapter configuration.

        Args:
            d: peer_mq_server_url and local_device_path strings,
                local_slab and peer_slab objects (the fields of DevDaxSlab),
                and optional
                lookup_timeout_s, read_ttl_s and read_window_s
                numbers.

        Returns:
            Validated CXL peer configuration.

        Raises:
            ValueError: If required fields or slabs are invalid.
        """
        for name in ("peer_mq_server_url", "local_device_path"):
            if not isinstance(d.get(name), str) or not d[name]:
                raise ValueError(f"{name} must be a non-empty string")
        return cls(
            d["peer_mq_server_url"],
            d["local_device_path"],
            DevDaxSlab.from_json(json.dumps(d.get("local_slab"))),
            DevDaxSlab.from_json(json.dumps(d.get("peer_slab"))),
            float(d.get("lookup_timeout_s", 30.0)),
            float(d.get("read_ttl_s", 300.0)),
            float(d.get("read_window_s", DEFAULT_READ_WINDOW_S)),
        )

    @classmethod
    def help(cls) -> str:
        """Return the fields of a shared-pool CXL peer."""
        return (
            "CXL peer adapter config fields:\n"
            "- peer_mq_server_url (str): peer request server URL (required)\n"
            "- local_device_path (str): local path of the shared pool (required)\n"
            "- local_slab (object): this node's slab (required)\n"
            "- peer_slab (object): the peer's slab (required)\n"
            "- lookup_timeout_s (float): lookup result deadline in seconds "
            "(optional, default 30)\n"
            "- read_ttl_s (float): the L1 read-lock TTL of every node in seconds "
            "(optional, default 300)\n"
            "- read_window_s (float): lease time a GPU copy from the view needs "
            "to start, in seconds (optional, default 5)"
        )

    def get_wanted_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        """Return (CXL, SHADOW): borrowed objects go into the shadow L1."""
        return (MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW),)


class CxlPeerL2Adapter(BorrowingPeerL2AdapterBase):
    """Borrow a peer's objects as views of its slab in a shared CXL pool.

    The lease bookkeeping, the load that binds the shadow L1's placeholders
    and the owner unlocks are BorrowingPeerL2AdapterBase's. This
    class maps the peer's slab and binds each placeholder to a view of it.
    An owner restart registers a new slab session; the P2P controller then
    replaces this adapter.

    Args:
        config: Same-pool peer configuration.
    """

    _config: CxlPeerL2AdapterConfig

    def __init__(self, config: CxlPeerL2AdapterConfig) -> None:
        # A read from the mapping is a host/GPU copy queued at retrieve and
        # finished asynchronously; the window keeps the owner's lock held for
        # at least that long after a copy is allowed to start.
        super().__init__(
            config,
            read_window_s=config.read_window_s,
            owner_read_ttl_s=config.read_ttl_s,
        )

    def _register_peer_region(self) -> None:
        """Map and GPU-register the configured peer slab.

        Raises:
            RuntimeError: If the mapping or GPU registration fails.
            OSError: If the shared device cannot be opened or mapped.
        """
        slab = self._config.peer_slab
        self._region = SharedDevDaxRegion(
            self._config.local_device_path, slab.offset, slab.size, slab.alignment
        )

    def _unregister_peer_region(self) -> None:
        """Drain the unlocks, then unregister and unmap the peer slab.

        Raises:
            RuntimeError: If a lease is still live.
            BufferError: If a view of the mapping is still referenced, e.g.
                by a reader of an object whose lease expired.
        """
        self._drain_borrows_for_close()
        self._region.close()

    def get_memory_tags(self) -> MemoryTags:
        """Return (CXL, REMOTE): a peer's slab of the shared pool."""
        return MemoryTags(MemorySegment.CXL, MemoryResidency.REMOTE)

    def report_status(self) -> dict[str, Any]:
        """Return the base status with the pool id."""
        return {
            **super().report_status(),
            "type": "CxlPeerL2Adapter",
            "pool_id": self._config.peer_slab.pool_id,
        }

    def _bind_borrowed_object(
        self, obj: BorrowedMemoryObj, address: TransferChannelAddress, lease: Lease
    ) -> bool:
        """Bind the CXL shadow's placeholder to a view of the peer's bytes;
        False if the address is not an extent of the mapped slab."""
        layout = MemoryLayoutDesc(obj.get_shapes(), obj.get_dtypes())
        try:
            view = self._region.view(address.offset, address.size, layout)
        except ValueError:
            logger.warning(
                "Peer object at offset %#x (%d bytes) is not in the mapped slab",
                address.offset,
                address.size,
            )
            return False
        slab = self._config.peer_slab
        obj.bind_view(
            lease,
            view=cast(torch.Tensor, view.raw_tensor),
            address=address.offset,
            source=f"cxl://{slab.pool_id}/{slab.offset}/{slab.session_id}",
        )
        return True


register_l2_adapter_type("cxl_peer", CxlPeerL2AdapterConfig)
register_l2_adapter_factory("cxl_peer", _create_cxl_peer_adapter)
