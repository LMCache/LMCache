# SPDX-License-Identifier: Apache-2.0
"""Borrow a peer's objects in place from a shared CXL pool: GPU DMA copies
them from this host's mapping of the owner's slab, using no local L1."""

# Standard
from dataclasses import asdict, dataclass, fields
from typing import Any, cast
import functools
import json
import math
import time
import uuid
import weakref

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    L1BackendType,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
)
from lmcache.v1.distributed.config import (
    L1ManagerConfig,
    L1MemoryManagerConfig,
    l1_medium_name,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc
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
from lmcache.v1.memory_management import BorrowedMemoryObj, Lease
from lmcache.v1.memory_orchestrator.api import RegionContract

logger = init_logger(__name__)

READ_WINDOW_S = 5.0
"""Seconds an owner's lock must have left for a copy to start."""

# New per process, so peers replace their adapter after a restart.
_SESSION_ID = uuid.uuid4().hex

_METADATA_KEY = "lmcache.devdax.slab"


@dataclass(frozen=True)
class DevDaxSlab:
    """One server's slab of a shared CXL pool, as registered for peers."""

    pool_id: str
    offset: int
    """Byte offset of the slab on the pool device."""
    size: int
    alignment: int
    read_ttl_s: int
    """The owner's L1 read TTL; bounds a borrower's lease."""
    session_id: str
    """New per owner process."""

    @classmethod
    def lent_by(cls, config: L1ManagerConfig | None, pool_id: str) -> "DevDaxSlab":
        """Return the slab a Device-DAX L1 lends: its configured range.

        Args:
            config: The lender's Device-DAX L1; None if it has none.
            pool_id: The pool of the L1's device.

        Raises:
            ValueError: If the L1 is not a Device-DAX one, or its read TTL is
                not above READ_WINDOW_S.
        """
        if config is None or l1_medium_name(config) != L1BackendType.DEVDAX.value:
            raise ValueError("Only a Device-DAX L1 of its own can lend a CXL slab")
        read_ttl = config.read_ttl_seconds
        if read_ttl <= READ_WINDOW_S:
            raise ValueError(
                f"A CXL slab needs an L1 read TTL above {READ_WINDOW_S} s, "
                f"got {read_ttl} s"
            )
        memory = config.memory_config
        return cls(
            pool_id=pool_id,
            offset=memory.devdax_offset_in_bytes,
            size=memory.size_in_bytes,
            alignment=memory.align_bytes,
            read_ttl_s=read_ttl,
            session_id=_SESSION_ID,
        )

    def to_metadata(self) -> dict[str, str]:
        """Return the slab as registration metadata."""
        return {_METADATA_KEY: json.dumps(asdict(self))}

    @classmethod
    def from_metadata(cls, metadata: dict[str, str]) -> "DevDaxSlab | None":
        """Return the slab a server registered; None without a readable one."""
        if _METADATA_KEY not in metadata:
            return None
        return cls._parse(metadata[_METADATA_KEY])

    @classmethod
    @functools.lru_cache(maxsize=1024)
    def _parse(cls, text: str) -> "DevDaxSlab | None":
        # Cached so each bad registration warns once, not every poll.
        try:
            slab = cls(**json.loads(text))
            for field in fields(cls):
                if not isinstance(getattr(slab, field.name), cast(type, field.type)):
                    raise TypeError(f"{field.name} has the wrong type")
                if isinstance(getattr(slab, field.name), bool):
                    raise TypeError(f"{field.name} is a bool")
            if slab.offset < 0 or slab.size <= 0 or slab.alignment <= 0:
                raise ValueError("the slab's range is invalid")
        except (TypeError, ValueError) as e:
            logger.warning("Ignoring an unreadable CXL slab registration: %s", e)
            return None
        return slab


def _create_cxl_peer_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    return CxlPeerL2Adapter(cast(CxlPeerL2AdapterConfig, config))


class CxlPeerL2AdapterConfig(PeerL2AdapterConfigBase):
    """One peer whose slab is visible through a local CXL device.

    Args:
        peer_mq_server_url: Peer lookup/unlock endpoint.
        device_path: This host's path to the shared pool.
        slab: The peer's slab.
        lookup_timeout_s: P2P lookup deadline in seconds.
    """

    def __init__(
        self,
        peer_mq_server_url: str,
        device_path: str,
        slab: DevDaxSlab,
        lookup_timeout_s: float = 30.0,
    ) -> None:
        super().__init__(peer_mq_server_url, lookup_timeout_s)
        self.device_path = device_path
        self.slab = slab

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CxlPeerL2AdapterConfig":
        """Build the config from its fields; slab holds those of DevDaxSlab.

        Raises:
            ValueError: If a required field is missing or unknown.
        """
        try:
            return cls(
                d["peer_mq_server_url"],
                d["device_path"],
                DevDaxSlab(**d["slab"]),
                float(d.get("lookup_timeout_s", 30.0)),
            )
        except (KeyError, TypeError) as e:
            raise ValueError(f"Invalid cxl_peer config: {e}") from e

    @classmethod
    def help(cls) -> str:
        """Return the fields of a shared-pool CXL peer."""
        return (
            "CXL peer adapter config fields:\n"
            "- peer_mq_server_url (str): peer request server URL (required)\n"
            "- device_path (str): local path of the shared pool (required)\n"
            "- slab (object): the peer's slab (required)\n"
            "- lookup_timeout_s (float): lookup deadline (optional, default 30)"
        )

    def get_wanted_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        """Return (CXL, SHADOW): borrowed objects go into the shadow L1."""
        return (MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW),)


class CxlPeerL2Adapter(BorrowingPeerL2AdapterBase):
    """Borrow a peer's objects as views of its slab; leases and unlocks are
    the base class's.

    Args:
        config: The peer and its slab.
    """

    _config: CxlPeerL2AdapterConfig

    def __init__(self, config: CxlPeerL2AdapterConfig) -> None:
        # Views to drop at close.
        self._borrowed: weakref.WeakSet[BorrowedMemoryObj] = weakref.WeakSet()
        # When queued copies are done; inf before the first close attempt.
        self._copies_done_at = math.inf
        super().__init__(
            config,
            read_window_s=READ_WINDOW_S,
            owner_read_ttl_s=config.slab.read_ttl_s,
        )

    def _register_peer_region(self) -> None:
        """Map and GPU-register the peer's slab.

        Raises:
            RuntimeError: If the mapping or GPU registration fails.
            OSError: If the device cannot be opened or mapped.
        """
        slab = self._config.slab
        self._region = SharedDevDaxRegion(
            L1MemoryManagerConfig(
                size_in_bytes=slab.size,
                use_lazy=False,
                align_bytes=slab.alignment,
                shm_name="",
                devdax_path=self._config.device_path,
                devdax_offset_in_bytes=slab.offset,
            ),
            # A peer's slab has no orchestrator: the slab is the contract.
            RegionContract(
                region_id=f"cxl:{slab.pool_id}@{slab.offset}",
                region_epoch=1,
                capacity_bytes=slab.size,
                alignment_bytes=slab.alignment,
                layout_fingerprint=b"",
                visibility_mode="coherent",
                max_batch_entries=0,
                reset_required=False,
            ),
        )

    def _unregister_peer_region(self) -> None:
        """End every lease, wait for queued copies, then unmap the slab.

        The first attempt stops new reads, since a restarted peer may reuse
        its bytes.

        Raises:
            RuntimeError: If objects are still borrowed and READ_WINDOW_S has
                not passed since the first attempt.
            BufferError: If a reader still holds a tensor of the mapping.
        """
        now = time.monotonic()
        if self._copies_done_at == math.inf:
            self._copies_done_at = now + READ_WINDOW_S
        if self.get_local_borrow_count() and now < self._copies_done_at:
            raise RuntimeError(
                "Cannot close CxlPeerL2Adapter with live borrowed objects"
            )
        for obj in list(self._borrowed):
            obj.release()
        self._drain_borrows_for_close()
        self._region.close()

    def get_memory_tags(self) -> MemoryTags:
        """Return (CXL, REMOTE): a peer's slab of the shared pool."""
        return MemoryTags(MemorySegment.CXL, MemoryResidency.REMOTE)

    def report_status(self) -> dict[str, Any]:
        """Return the base status with the adapter type."""
        return {**super().report_status(), "type": "CxlPeerL2Adapter"}

    def _bind_borrowed_object(
        self, obj: BorrowedMemoryObj, address: TransferChannelAddress, lease: Lease
    ) -> None:
        """Bind the placeholder to a view of the peer's bytes."""
        layout = MemoryLayoutDesc(obj.get_shapes(), obj.get_dtypes())
        obj.bind(
            lease,
            view=self._region.view(address.offset, address.size, layout),
            address=address.offset,
            source=self._config.slab.session_id,
        )
        self._borrowed.add(obj)

    def _lease_open(self, expires: float) -> bool:
        """Whether a read may start: never once a close was attempted."""
        return self._copies_done_at == math.inf and super()._lease_open(expires)


register_l2_adapter_type("cxl_peer", CxlPeerL2AdapterConfig)
register_l2_adapter_factory("cxl_peer", _create_cxl_peer_adapter)
