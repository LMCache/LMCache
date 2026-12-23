# SPDX-License-Identifier: Apache-2.0
"""Bounded device staging for reads from a local GDS slab."""

# Standard
from typing import TYPE_CHECKING, cast
import threading

# Third Party
import torch

# First Party
from lmcache.v1.common.utils import round_up
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1ManagerInterface, L1MemoryDesc
from lmcache.v1.gpu_connector.gds_context import (
    GdsIOError,
    SlabDirection,
    get_l1_gds_context,
)
from lmcache.v1.memory_management import GDSMemoryObject
from lmcache.v1.platform import torch_dev, torch_device_type

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.l1_manager import GdsL1Manager

# NIXL addresses a slot by page. Each object's last page belongs to it alone.
GDS_PEER_PAGE = 4096
GDS_PEER_SLOT_BYTES = 256 << 20

# Nonnegative replies are byte offsets in the owner's registered GPU region.
GDS_PEER_REFUSED = -1
GDS_PEER_BUSY = -2

# Ordinary GDS streams checkpoint after 64 submissions. A 256 MiB slot
# crosses at most 15 registration boundaries (16 MiB each), so up to 32
# objects leave every submission visible to synchronize_and_check.
_READS_PER_FENCE = 32


class GdsPeerExport:
    """Own the GPU region advertised to peers and its outstanding read tickets."""

    def __init__(self, manager: L1ManagerInterface) -> None:
        """Register staging with the manager's local GDS slab.

        Args:
            manager: The local GDS L1 serving peer reads.

        Raises:
            ValueError: The process does not see exactly one GPU.
            RuntimeError: Device allocation or registration failed.
        """
        if torch_dev.device_count() != 1:
            raise ValueError("GDS peer reads require exactly one visible GPU")
        self._manager = cast("GdsL1Manager", manager)
        self._slab = get_l1_gds_context(manager.l1_manager_id)
        self._lock = threading.Lock()
        self._free = [GDS_PEER_SLOT_BYTES, 0]
        self._tickets: dict[str, int] = {}
        self._stream_failed = False
        self._closed = False
        capacity = len(self._free) * GDS_PEER_SLOT_BYTES
        raw = torch.empty(
            capacity + GDS_PEER_PAGE, dtype=torch.uint8, device=torch_device_type
        )
        start = -raw.data_ptr() % GDS_PEER_PAGE
        self._buffer = raw.narrow(0, start, capacity)
        self._stream = torch_dev.Stream(device=self._buffer.device)
        with torch_dev.stream(self._stream):
            self._slab.register_gpu_buffer(self._buffer)

    @property
    def descriptor(self) -> L1MemoryDesc:
        """Return the contiguous GPU buffer to register for peer reads."""
        return L1MemoryDesc(
            self._buffer.data_ptr(), self._buffer.numel(), GDS_PEER_PAGE
        )

    def prepare(self, ticket: str, keys: list[ObjectKey], sizes: list[int]) -> int:
        """Read pinned objects into a packed device slot and check completion.

        Args:
            ticket: Unique ID held until release.
            keys: GDS keys in packing order.
            sizes: Expected byte lengths, parallel to keys.

        Returns:
            A page-aligned offset, -1 for a refused read, or -2 when busy.

        Raises:
            RuntimeError: Storage I/O or stream completion failed.
        """
        if (
            not ticket
            or not keys
            or len(keys) != len(sizes)
            or any(n <= 0 for n in sizes)
        ):
            return GDS_PEER_REFUSED
        spans = [round_up(n, GDS_PEER_PAGE) for n in sizes]
        if sum(spans) > GDS_PEER_SLOT_BYTES:
            return GDS_PEER_REFUSED
        # The RPC workers share a single GDS stream. A slot remains pinned
        # after the stream drains until the reader confirms its NIC stopped.
        with self._lock:
            if self._closed or self._stream_failed or ticket in self._tickets:
                return GDS_PEER_REFUSED
            if not self._free:
                return GDS_PEER_BUSY
            offset = self._free[-1]
            if not self._read_slot(offset, keys, sizes, spans):
                return GDS_PEER_REFUSED
            self._tickets[ticket] = self._free.pop()
            return offset

    def release(self, ticket: str) -> None:
        """Return a slot for a stopped read. Unknown tickets are ignored."""
        with self._lock:
            offset = self._tickets.pop(ticket, None)
            if offset is not None:
                self._free.append(offset)

    def close(self) -> None:
        """Drain and deregister once. A failed drain can be retried.

        The controller keeps the tensor alive until NIXL drops its registration.
        """
        with self._lock:
            if self._closed:
                return
            with torch_dev.stream(self._stream):
                self._slab.deregister_gpu_buffer(self._buffer)
            self._closed = True

    def _read_slot(
        self, offset: int, keys: list[ObjectKey], sizes: list[int], spans: list[int]
    ) -> bool:
        """Pin each distinct slab allocation until its storage I/O stops.

        A wave may read a key into several destinations. Validate the entire
        batch before submitting any storage operation.
        """
        pinned = self._manager.pin_read(keys)
        if not pinned:
            return False
        try:
            objects = []
            for key, size in zip(keys, sizes, strict=True):
                obj = pinned[key]
                if obj.get_size() != size:
                    return False
                objects.append(obj)
            self._fill(offset, objects, spans)
            return True
        finally:
            if not self._stream_failed:
                for obj in pinned.values():
                    obj.unpin()

    def _fill(
        self, offset: int, objects: list[GDSMemoryObject], spans: list[int]
    ) -> None:
        """Read into page-aligned slices and clear padding visible to the NIC."""
        with torch_dev.stream(self._stream):
            for start in range(0, len(objects), _READS_PER_FENCE):
                stop = min(start + _READS_PER_FENCE, len(objects))
                try:
                    for i in range(start, stop):
                        buf = self._buffer.narrow(0, offset, spans[i])
                        buf[objects[i].get_size() :].zero_()
                        self._slab.transfer_async(objects[i], buf, SlabDirection.READ)
                        offset += spans[i]
                finally:
                    # Even a failed submit can follow several live reads.
                    self._drain()

    def _drain(self) -> None:
        """A short read is complete. A failed fence leaves the stream unsafe."""
        try:
            self._slab.synchronize_and_check(self._buffer.device, self._stream)
        except GdsIOError:
            raise
        except RuntimeError:
            # An unconfirmed read may still access the slab even past its TTL.
            self._stream_failed = True
            raise
