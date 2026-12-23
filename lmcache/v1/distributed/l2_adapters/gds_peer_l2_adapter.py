# SPDX-License-Identifier: Apache-2.0
"""Borrow a peer's GDS objects and pull prepared batches into NIC DMA slots."""

# Standard
from collections import deque
from typing import Any, Callable, NamedTuple, Sequence, cast
from weakref import WeakKeyDictionary
import time
import uuid

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.common.utils import round_up
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.gdr_peer_l2_adapter import (
    GdrPeerL2Adapter,
    GdrPeerL2AdapterConfig,
)
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.distributed.transfer_channel import TransferChannelClient
from lmcache.v1.gpu_connector.gds_peer import (
    GDS_PEER_BUSY,
    GDS_PEER_PAGE,
    GDS_PEER_SLOT_BYTES,
)
from lmcache.v1.memory_management import BorrowedMemoryObj, Lease, PendingRead
from lmcache.v1.transport.errors import REQUEST_FAILURES
from lmcache.v1.transport.futures import MessagingFuture

logger = init_logger(__name__)

# A busy export may be freed by another reader. A running transfer may
# take longer to cancel, as on the DRAM path.
_PREPARE_RETRY_S = 0.002
_CANCEL_RETRY_S = 0.01


def _create_gds_peer_adapter(
    config: L2AdapterConfigBase, l1_memory_desc: L1MemoryDesc | None = None
) -> L2AdapterInterface:
    """Construct the GDS borrower. Its shadow L1 owns no local memory."""
    return _GdsPeerL2Adapter(cast(_GdsPeerL2AdapterConfig, config))


class _Target(NamedTuple):
    """A borrowed key and its destination within the registered GPU region."""

    key: ObjectKey
    obj: BorrowedMemoryObj
    local: TransferChannelAddress


class _GdsPeerL2AdapterConfig(GdrPeerL2AdapterConfig):
    """GDS borrows use the same TTL and transport deadlines as DRAM borrows."""

    def get_wanted_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        """Bind prepared reads to the GDS shadow."""
        return (MemoryTags(MemorySegment.GDS, MemoryResidency.SHADOW),)


class _PreparedRead(PendingRead):
    """One peer's batches, each prepared, transferred and released in order.

    The NIC watcher polls this read. It never waits on an RPC, and only
    reports a submitted transfer finished once the NIC has stopped.
    """

    def __init__(
        self,
        rpc: P2PClient,
        channel: TransferChannelClient,
        region_id: int,
        batches: deque[list[_Target]],
        deadline: float,
        on_finished: Callable[[], None],
    ) -> None:
        self._rpc = rpc
        self._channel = channel
        self._region_id = region_id
        self._batches = batches
        self._deadline = deadline
        self._on_finished = on_finished
        self._succeeded: bool | None = None
        # At most one prepare, transfer or release is in flight.
        self._prepare: MessagingFuture[int] | None = None
        self._task_id: int | None = None
        self._release: MessagingFuture[None] | None = None
        self._failed = False
        self._retry_prepare_at: float | None = None
        self._retry_cancel_at = 0.0
        self._start_batch()

    def is_finished(self) -> bool:
        """Poll a single stage and latch the result after the final release.

        Raises:
            RuntimeError: A previous poll failed without a transfer ID.
                Neither slot can be reused while the outcome is unknown.
        """
        if self._succeeded is not None:
            return True
        if self._task_id is not None:
            return self._poll_transfer(self._task_id)
        if self._release is not None:
            return self._poll_release(self._release)
        if self._prepare is not None:
            return self._poll_prepare(self._prepare)
        # The NIC watcher polls failed waves again on retirement. Only a
        # busy reply proves that starting another prepare is safe.
        if self._retry_prepare_at is None:
            raise RuntimeError(f"Unconfirmed GDS peer read {self._ticket}")
        now = time.monotonic()
        if now >= self._deadline:
            return self._finish(False)
        if now < self._retry_prepare_at:
            return False
        self._retry_prepare_at = None
        return self._start_batch()

    def succeeded(self) -> bool:
        """Whether every batch arrived before the deadline."""
        return self._succeeded is True

    def _start_batch(self) -> bool:
        """Start the first prepare immediately so independent peers overlap."""
        if not self._batches:
            return self._finish(True)
        batch = self._batches[0]
        if not all(target.obj.is_valid() for target in batch):
            return self._finish(False)
        self._ticket = uuid.uuid4().hex
        self._prepare = self._rpc.p2p_prepare_read(
            self._ticket,
            [target.key for target in batch],
            [target.local.size for target in batch],
        )
        return False

    def _poll_prepare(self, future: MessagingFuture[int]) -> bool:
        """Submit only after the owner has checked every storage completion."""
        if time.monotonic() >= self._deadline:
            # Nothing can land locally. Return even a late export without
            # holding up recomputation or retaining the borrowed objects.
            rpc, ticket = self._rpc, self._ticket

            def release_unused(_: MessagingFuture[int]) -> None:
                rpc.p2p_release_read(ticket)

            future.add_done_callback(release_unused)
            return self._finish(False)
        if not future.query():
            return False
        self._prepare = None
        try:
            offset = future.result()
        except REQUEST_FAILURES:
            logger.exception("Peer could not prepare GDS read %s", self._ticket)
            return self._release_batch(False)
        if offset == GDS_PEER_BUSY:
            self._retry_prepare_at = time.monotonic() + _PREPARE_RETRY_S
            return False
        if offset < 0:
            return self._finish(False)

        batch = self._batches[0]
        if not all(target.obj.is_valid() for target in batch):
            return self._release_batch(False)
        local = [target.local for target in batch]
        remote = []
        for address in local:
            remote.append(TransferChannelAddress(offset, address.size))
            offset += round_up(address.size, GDS_PEER_PAGE)
        try:
            self._task_id = self._channel.submit_read(
                local, remote, local_region=self._region_id
            )
        except (KeyError, ValueError):
            # NIXL resolves the local region and validates page offsets
            # before it posts the transfer.
            logger.exception("Invalid GDS peer transfer region or address")
            return self._release_batch(False)
        return False

    def _poll_transfer(self, task_id: int) -> bool:
        """Keep polling after a failed cancel. A late DONE cannot undo failure."""
        if time.monotonic() < self._retry_cancel_at:
            return False
        try:
            result = self._channel.query_status(task_id)
        except RuntimeError:
            if not self._failed:
                logger.exception("GDS peer read task %d failed", task_id)
        else:
            self._failed |= time.monotonic() >= self._deadline
            if result.is_finished():
                mask = result.succeeded_mask
                return self._release_batch(
                    not self._failed
                    and len(mask) == len(self._batches[0])
                    and all(mask)
                )
            if not self._failed:
                return False

        self._failed = True
        if self._channel.cancel(task_id):
            return self._release_batch(False)
        self._retry_cancel_at = time.monotonic() + _CANCEL_RETRY_S
        return False

    def _release_batch(self, succeeded: bool) -> bool:
        """Return a slot only once no more bytes can land from it."""
        self._task_id = None
        self._failed = not succeeded
        self._batches.popleft()
        self._release = self._rpc.p2p_release_read(self._ticket)
        return False

    def _poll_release(self, future: MessagingFuture[None]) -> bool:
        """Wait for the owner to reclaim capacity before asking for more."""
        if time.monotonic() >= self._deadline:
            return self._finish(False)
        if not future.query():
            return False
        try:
            future.result()
        except REQUEST_FAILURES:
            logger.exception("Could not release peer export %s", self._ticket)
            return self._finish(False)
        self._release = None
        if self._failed:
            return self._finish(False)
        return self._start_batch()

    def _finish(self, succeeded: bool) -> bool:
        self._succeeded = succeeded
        self._on_finished()
        return True


class _GdsPeerL2Adapter(GdrPeerL2Adapter):
    """Bind a shadow to a storage identity and resolve its export at read time."""

    def __init__(self, config: _GdsPeerL2AdapterConfig) -> None:
        if config.write_enabled:
            raise ValueError("GDS peer reads exclude writes")
        config.check_timeouts(config.read_ttl_s, config.load_timeout_s)
        super().__init__(config)
        # The shadow can adopt a new lease. The key outlives any one lease
        # and disappears when the last reader drops the object.
        self._keys: WeakKeyDictionary[BorrowedMemoryObj, ObjectKey] = (
            WeakKeyDictionary()
        )

    def get_memory_tags(self) -> MemoryTags:
        """The backing bytes live in the remote GDS L1."""
        return MemoryTags(MemorySegment.GDS, MemoryResidency.REMOTE)

    def report_status(self) -> dict[str, Any]:
        """Identify the GDS adapter alongside the inherited lease counters."""
        return {**super().report_status(), "type": "GdsPeerL2Adapter"}

    def _start_read(
        self, region_id: int, targets: Sequence[tuple[BorrowedMemoryObj, int]]
    ) -> PendingRead | None:
        """Pack whole objects into slots before requesting any peer I/O."""
        batches: deque[list[_Target]] = deque()
        used = 0
        with self._reads_lock:
            for obj, offset in targets:
                span = round_up(obj.get_size(), GDS_PEER_PAGE)
                if span > GDS_PEER_SLOT_BYTES:
                    return None
                if not batches or used + span > GDS_PEER_SLOT_BYTES:
                    batches.append([])
                    used = 0
                local = TransferChannelAddress(offset, obj.get_size())
                batches[-1].append(_Target(self._keys[obj], obj, local))
                used += span
        return _PreparedRead(
            self._req_client,
            self._tc_client,
            region_id,
            batches,
            time.monotonic() + self._config.load_timeout_s,
            self._read_finished,
        )

    def _start_lookup(
        self, keys: list[ObjectKey], layouts: dict[int, MemoryLayoutDesc]
    ) -> MessagingFuture[int]:
        return self._req_client.p2p_lookup_gds(keys, layouts)

    def _bind_borrowed_object(
        self,
        obj: BorrowedMemoryObj,
        address: TransferChannelAddress,
        lease: Lease,
        key: ObjectKey,
    ) -> None:
        with self._reads_lock:
            self._keys[obj] = key
        super()._bind_borrowed_object(obj, address, lease, key)


register_l2_adapter_type("p2p_gds", _GdsPeerL2AdapterConfig)
register_l2_adapter_factory("p2p_gds", _create_gds_peer_adapter)
