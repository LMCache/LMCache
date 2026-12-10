# SPDX-License-Identifier: Apache-2.0
"""A borrowing peer adapter over an in-memory fake owner (``borrowing_mock``)."""

# Standard
from collections.abc import Callable, Sequence
from typing import Any, Optional, cast
from unittest.mock import MagicMock, patch
import threading

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p_mod
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import (
    PeerL2AdapterBase,
    PeerL2AdapterConfigBase,
)
from lmcache.v1.memory_management import BorrowedMemoryObj, MemoryObj
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import (
    p2p_service_pb2 as p2p_pb,
)
from tests.v1.distributed.p2p_test_utils import (
    lookup_ack,
    lookup_result,
    request_keys,
)


class BorrowingMockL2AdapterConfig(PeerL2AdapterConfigBase):
    """Config of the borrowing mock; the peer URL is never dialed."""

    def __init__(self, lookup_timeout_s: float = 10.0) -> None:
        super().__init__("tcp://fake-owner:0", lookup_timeout_s)

    @classmethod
    def from_dict(cls, d: dict) -> "BorrowingMockL2AdapterConfig":
        return cls(lookup_timeout_s=float(d.get("lookup_timeout_s", 10.0)))

    @classmethod
    def help(cls) -> str:
        return "Borrowing mock adapter config: lookup_timeout_s (float, optional)"

    def get_wanted_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        return (MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW),)


class _Future:
    def __init__(self, value: object) -> None:
        self._value = value

    def result(self, timeout: float | None = None) -> object:
        return self._value

    def add_done_callback(self, fn: Callable[["_Future"], None]) -> None:
        # Already resolved, like a MessagingFuture whose reply has arrived.
        fn(self)


class _DoneRead:
    """A read of the fake owner's bytes that has already landed."""

    def is_finished(self) -> bool:
        return True

    def succeeded(self) -> bool:
        return True


class _DoneReader:
    """Reads the fake owner's bytes; every read has already landed."""

    def read_many(self, region_id: int, targets: Sequence) -> _DoneRead:
        return _DoneRead()


class _FakeOwner:
    """The peer's request server: stores tensors, counts read locks."""

    def __init__(self) -> None:
        self.objects: dict[ObjectKey, MemoryObj] = {}
        self.locks: dict[ObjectKey, int] = {}
        self._lookups: dict[int, list[ObjectKey]] = {}
        self._next_task = 0

    def p2p_lookup_and_lock(
        self, request: p2p_pb.P2pLookupAndLockRequest, **_options: Any
    ) -> _Future:
        task_id = self._next_task
        self._next_task += 1
        self._lookups[task_id] = request_keys(request)
        return _Future(lookup_ack(task_id))

    def p2p_query_lookup_results(
        self, request: p2p_pb.P2pQueryLookupResultsRequest, **_options: Any
    ) -> _Future:
        addresses = []
        for i, key in enumerate(self._lookups.pop(request.task_id)):
            obj = self.objects.get(key)
            if obj is None:
                addresses.append(TransferChannelAddress(offset=-1, size=0))
            else:
                self.locks[key] = self.locks.get(key, 0) + 1
                addresses.append(TransferChannelAddress(offset=i, size=obj.get_size()))
        return _Future(lookup_result(addresses))

    def p2p_unlock_objects(
        self, request: p2p_pb.P2pUnlockObjectsRequest, **_options: Any
    ) -> _Future:
        for key in request_keys(request):
            if self.locks.get(key, 0) > 1:
                self.locks[key] -= 1
            else:
                self.locks.pop(key, None)
        return _Future(p2p_pb.P2pUnlockObjectsResponse())

    def probe(self) -> _Future:
        return _Future(p2p_pb.P2pLookupAndLockResponse())

    def close(self) -> None:
        pass


class BorrowingMockL2Adapter(PeerL2AdapterBase):
    """Borrows views of the fake owner's tensors; a view's lease is its lock.

    Its ``close`` refuses while a view holds a live lease, as a borrower's
    must: the storage manager keeps a failed close for a retry.
    """

    def __init__(self, config: BorrowingMockL2AdapterConfig) -> None:
        self._owner = _FakeOwner()
        # Reservations a lookup took at the owner and no view consumed yet.
        self._reserved: dict[ObjectKey, int] = {}
        self._live_views = 0
        self._views_lock = threading.Lock()
        self._load_results: dict[L2TaskId, Bitmap] = {}
        self._next_load_task = 0
        # Keys whose load reports a miss although they were reserved.
        self.refuse_loads_of: set[ObjectKey] = set()
        self.lookup_count = 0
        # While set, lookup results are withheld so several requests can have
        # lookups of the same key outstanding at once.
        self.hold_lookups = False
        with (
            patch.object(p2p_mod, "P2PClient", return_value=self._owner),
            patch.object(p2p_mod, "PeriodicEventNotifier") as notifier,
        ):
            notifier.get.return_value = MagicMock()
            super().__init__(config)

    # -- test helpers -------------------------------------------------------

    def debug_has_key(self, key: ObjectKey) -> bool:
        return key in self._owner.objects

    def debug_get_locked_key_count(self) -> int:
        return len(self._owner.locks)

    # -- store: the fake owner keeps the bytes -------------------------------

    def submit_store_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        for key, obj in zip(keys, objects, strict=True):
            self._owner.objects[key] = obj
        return super().submit_store_task(keys, objects)

    # -- lookup: the peer base's RPC path, plus an immediate wake-up ----------

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        self.lookup_count += 1
        task_id = super().submit_lookup_and_lock_task(keys, group_layout_descs)
        self._lookup_efd.notify()
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        if self.hold_lookups:
            return None
        return super().query_lookup_and_lock_result(task_id)

    def release_lookups(self) -> None:
        """Stop withholding lookup results and wake the prefetch loop."""
        self.hold_lookups = False
        self._lookup_efd.notify()

    def _process_lookup_result(
        self,
        keys: list[ObjectKey],
        addresses: list[TransferChannelAddress],
        started_at: float,
    ) -> Bitmap:
        bitmap = Bitmap(len(keys))
        for i, (key, address) in enumerate(zip(keys, addresses, strict=True)):
            if address.is_valid():
                bitmap.set(i)
                self._reserved[key] = self._reserved.get(key, 0) + 1
        return bitmap

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        """Return one reservation per key; a key whose reservation a load
        bound into a view is skipped, the view returns it."""
        unlent = [key for key in keys if self._reserved.get(key, 0)]
        for key in unlent:
            self._reserved[key] -= 1
        if unlent:
            PeerL2AdapterBase.submit_unlock(self, unlent)

    # -- borrowing: the load binds the shadow's placeholders -------------------

    def submit_load_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        """Bind each placeholder to a read of the owner's object and to the
        lease that is this adapter's reservation of the key."""
        bitmap = Bitmap(len(keys))
        for i, (key, obj) in enumerate(zip(keys, objects, strict=True)):
            if not self._reserved.get(key, 0) or key in self.refuse_loads_of:
                continue
            self._reserved[key] -= 1
            ended: list[bool] = []
            with self._views_lock:
                self._live_views += 1

            def lease_is_valid(ended: list[bool] = ended) -> bool:
                return not ended

            def end_lease(key: ObjectKey = key, ended: list[bool] = ended) -> None:
                if not ended:
                    ended.append(True)
                    with self._views_lock:
                        self._live_views -= 1
                    PeerL2AdapterBase.submit_unlock(self, [key])

            cast(BorrowedMemoryObj, obj).bind(
                (lease_is_valid, end_lease),
                read_many=_DoneReader().read_many,
                # The owner's slot of the key: two borrows of a key are views
                # of the same bytes.
                address=list(self._owner.objects).index(key),
                source="fake-owner",
            )
            bitmap.set(i)
        task_id = self._next_load_task
        self._next_load_task += 1
        self._load_results[task_id] = bitmap
        self._load_efd.notify()
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        return self._load_results.pop(task_id, None)

    def get_local_borrow_count(self) -> int:
        with self._views_lock:
            return self._live_views

    def close(self) -> None:
        if self.get_local_borrow_count():
            raise RuntimeError("Cannot close with live borrowed objects")
        super().close()

    # -- the rest of the peer contract --------------------------------------

    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(MemorySegment.DRAM, MemoryResidency.REMOTE)

    def _register_peer_region(self) -> None:
        pass

    def _unregister_peer_region(self) -> None:
        pass


def _create_borrowing_mock_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: Optional[L1MemoryDesc] = None,
) -> L2AdapterInterface:
    """Create a BorrowingMockL2Adapter from config."""
    return BorrowingMockL2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_type("borrowing_mock", BorrowingMockL2AdapterConfig)
register_l2_adapter_factory("borrowing_mock", _create_borrowing_mock_adapter)
