# SPDX-License-Identifier: Apache-2.0
"""CXL peer adapter: borrow a peer's objects as views of its slab in a shared
pool. An owner and a borrower own disjoint slabs of one file-backed pool; the
owner's Device-DAX L1 answers the borrower's lookups in process."""

# Standard
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock
import json
import mmap
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    ShadowL1ManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l1_manager import DevDaxL1Manager
from lmcache.v1.distributed.l2_adapters import cxl_peer_l2_adapter as cxl_mod
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p_mod
from lmcache.v1.distributed.l2_adapters.cxl_peer_l2_adapter import (
    CxlPeerL2Adapter,
    CxlPeerL2AdapterConfig,
    DevDaxSlab,
)
from lmcache.v1.distributed.memory_manager import ShadowL1MemoryManager
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.memory_management import BorrowedMemoryObj
from lmcache.v1.platform import current_device_spec
from tests.v1.distributed.utils import wait_for_prefetch_result

pytestmark = pytest.mark.no_shared_allocator
PAGE = mmap.ALLOCATIONGRANULARITY
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([PAGE])], dtypes=[torch.uint8])
KEY = ObjectKey(chunk_hash=b"shared-chunk", model_name="cxl", kv_rank=0)
TTL = 300
URL = "grpc://owner:5555"
# The owner's slab: 4 pages at page 8 of the pool file.
OWNER_SLAB = DevDaxSlab("test-pool", PAGE * 8, PAGE * 4, PAGE, TTL, "owner-session")


def _wait(check: Callable[[], bool]) -> None:
    deadline = time.monotonic() + 10
    while not check():
        if time.monotonic() >= deadline:
            pytest.fail("CXL operation did not complete")
        time.sleep(0.01)


def _slab_config(path: Path, offset: int) -> L1ManagerConfig:
    """A Device-DAX L1 owning the 4-page slab at offset of the pool."""
    return L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=PAGE * 4,
            use_lazy=False,
            align_bytes=PAGE,
            shm_name="",
            devdax_path=str(path),
            devdax_offset_in_bytes=offset,
        ),
        read_ttl_seconds=TTL,
    )


def _done(value: object) -> Future[object]:
    future: Future[object] = Future()
    future.set_result(value)
    return future


class _OwnerClient:
    """The borrower's RPC client, answered in process from the owner's L1."""

    def __init__(self, owner: DevDaxL1Manager) -> None:
        self._owner = owner
        self._lookups: dict[int, list[ObjectKey]] = {}
        self.unlocked: list[ObjectKey] = []

    def p2p_lookup_and_lock(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> Future[object]:
        task_id = len(self._lookups)
        self._lookups[task_id] = keys
        return _done(task_id)

    def p2p_query_lookup_results(self, task_id: int) -> Future[object]:
        addresses = []
        for _, obj in self._owner.reserve_read(self._lookups[task_id]).values():
            if obj is None:
                addresses.append(TransferChannelAddress(offset=-1, size=0))
            else:
                base = self._owner.get_l1_memory_desc().ptr
                addresses.append(
                    TransferChannelAddress(obj.data_ptr - base, obj.get_size())
                )
        return _done(addresses)

    def p2p_unlock_objects(self, keys: list[ObjectKey]) -> Future[object]:
        self.unlocked.extend(keys)
        self._owner.finish_read(keys)
        return _done(None)

    def probe(self) -> Future[object]:
        return _done(None)

    def close(self) -> None:
        pass


class _Peers(SimpleNamespace):
    borrower: StorageManager
    owner: DevDaxL1Manager
    client: _OwnerClient
    path: Path
    borrower_closed: bool = False

    def close_borrower(self) -> None:
        """Close the borrower's storage manager, once."""
        if not self.borrower_closed:
            self.borrower_closed = True
            self.borrower.close()

    def holds_lock(self, key: ObjectKey = KEY) -> bool:
        """Whether a read lock keeps the owner from evicting key."""
        return not self.owner.is_key_evictable(key)

    def store(self, key: ObjectKey = KEY, value: int = 37) -> None:
        """Put a page of value under key in the owner's slab."""
        _, obj = self.owner.reserve_write([key], [False], LAYOUT)[key]
        assert obj is not None and obj.raw_tensor is not None
        obj.raw_tensor.fill_(value)
        self.owner.finish_write([key])

    def config(self, read_ttl_s: int = TTL) -> CxlPeerL2AdapterConfig:
        """The borrower's adapter config for the owner's slab."""
        return CxlPeerL2AdapterConfig.from_dict(
            {
                "peer_mq_server_url": URL,
                "device_path": str(self.path),
                "slab": asdict(replace(OWNER_SLAB, read_ttl_s=read_ttl_s)),
            }
        )


@pytest.fixture
def peers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Peers]:
    """A borrower and an owner on disjoint slabs of one pool file; every peer
    adapter created in the test talks to the owner's L1."""
    # No GPU here: the peer mapping's registration always succeeds.
    monkeypatch.setattr(current_device_spec, "pin_memory", lambda *args: True)
    monkeypatch.setattr(current_device_spec, "unpin_memory", lambda *args: True)
    path = tmp_path / "pool.bin"
    with path.open("wb") as stream:
        stream.truncate(PAGE * 16)
    slab = _slab_config(path, 0)
    eviction = EvictionConfig(eviction_policy="noop")
    borrower = StorageManager(
        StorageManagerConfig(
            l1_manager_config=slab,
            eviction_config=eviction,
            l1_manager_configs=[
                slab,
                ShadowL1ManagerConfig(
                    tag="shadow.cxl",
                    segment=MemorySegment.CXL,
                    read_ttl_seconds=TTL,
                    eviction=eviction,
                ),
            ],
        )
    )
    owner = DevDaxL1Manager(_slab_config(path, PAGE * 8))
    client = _OwnerClient(owner)
    monkeypatch.setattr(p2p_mod, "P2PClient", lambda *_, **__: client)
    peers = _Peers(borrower=borrower, owner=owner, client=client, path=path)
    try:
        yield peers
    finally:
        peers.close_borrower()
        owner.close()


def _lookup(adapter: CxlPeerL2Adapter, keys: list[ObjectKey]) -> list[bool]:
    """Run one lookup to completion; whether each key was a borrowable hit."""
    task_id = adapter.submit_lookup_and_lock_task(keys, {0: LAYOUT})
    deadline = time.monotonic() + 10
    while (bitmap := adapter.query_lookup_and_lock_result(task_id)) is None:
        assert time.monotonic() < deadline, "lookup did not complete"
        time.sleep(0.01)
    return [bitmap.test(i) for i in range(len(keys))]


def _load(
    adapter: CxlPeerL2Adapter, keys: list[ObjectKey]
) -> dict[ObjectKey, BorrowedMemoryObj]:
    """Run the borrower's load over fresh CXL shadow placeholders; the bound
    ones."""
    _, objs = ShadowL1MemoryManager().allocate(LAYOUT, len(keys))
    bitmap = adapter.query_load_result(adapter.submit_load_task(keys, objs))
    assert bitmap is not None
    return {
        key: cast(BorrowedMemoryObj, obj)
        for i, (key, obj) in enumerate(zip(keys, objs, strict=True))
        if bitmap.test(i)
    }


def _borrow(adapter: CxlPeerL2Adapter, key: ObjectKey = KEY) -> BorrowedMemoryObj:
    assert _lookup(adapter, [key]) == [True]
    return _load(adapter, [key])[key]


def test_hit_is_bound_to_a_view_of_the_owners_bytes(peers: _Peers) -> None:
    """A lookup hit is borrowed as a view of the owner's bytes through this
    host's own mapping; releasing it returns the owner's read lock."""
    peers.store()
    adapter = CxlPeerL2Adapter(peers.config())
    missing = ObjectKey(chunk_hash=b"missing", model_name="cxl", kv_rank=0)
    assert _lookup(adapter, [KEY, missing]) == [True, False]
    objects = _load(adapter, [KEY, missing])
    assert list(objects) == [KEY]
    # The controller ends every load with this; the borrowed key stays locked.
    adapter.submit_unlock([KEY, missing])
    obj = objects[KEY]
    assert obj.is_valid() and obj.get_size() == PAGE
    assert obj.tensor is not None and torch.all(obj.tensor == 37)
    assert bytes(obj.byte_array) == bytes([37]) * PAGE
    _, owned = peers.owner.unsafe_read([KEY])[KEY]
    assert owned is not None and obj.data_ptr != owned.data_ptr
    assert adapter.get_local_borrow_count() == 1
    assert peers.holds_lock()

    obj.release()
    obj.release()
    assert not obj.is_valid() and obj.raw_tensor is None
    assert adapter.get_local_borrow_count() == 0
    _wait(lambda: not peers.holds_lock())
    assert peers.client.unlocked == [KEY]

    # A hit no load consumes goes back at its unlock.
    assert _lookup(adapter, [KEY]) == [True]
    adapter.submit_unlock([KEY])
    _wait(lambda: not peers.holds_lock())
    adapter.close()


def test_bind_takes_exactly_one_source() -> None:
    """A placeholder is bound to a read or to a view, never neither or both."""
    _, (obj,) = ShadowL1MemoryManager().allocate(LAYOUT, 1)
    view = MagicMock()
    for sources in ({}, {"read_many": MagicMock(), "view": view}):
        with pytest.raises(ValueError, match="exactly one"):
            cast(BorrowedMemoryObj, obj).bind(
                (lambda: True, lambda: None), address=0, source="owner", **sources
            )


def test_an_address_outside_the_slab_is_a_miss(peers: _Peers) -> None:
    """A hit whose address this host cannot map is a miss, and the rest of the
    batch still loads; its lock goes back at the unlock."""
    bad = ObjectKey(chunk_hash=b"bad", model_name="cxl", kv_rank=0)
    peers.store()
    peers.store(bad)
    answer = peers.client.p2p_query_lookup_results

    def out_of_slab(task_id: int) -> Future[object]:
        good, _ = cast(list, answer(task_id).result())
        return _done([good, TransferChannelAddress(PAGE * 4, PAGE)])

    peers.client.p2p_query_lookup_results = out_of_slab  # type: ignore[method-assign]
    adapter = CxlPeerL2Adapter(peers.config())
    assert _lookup(adapter, [KEY, bad]) == [True, True]
    objects = _load(adapter, [KEY, bad])
    assert list(objects) == [KEY]
    adapter.submit_unlock([KEY, bad])
    _wait(lambda: not peers.holds_lock(bad))
    objects[KEY].release()
    adapter.close()


def test_prefetch_borrows_without_local_capacity(peers: _Peers) -> None:
    """A prefetch borrows through the CXL shadow L1 and uses none of the
    borrower's own L1. The reader's finish gives the owner its lock back."""
    borrower = peers.borrower
    peers.store()
    borrower.add_l2_adapter(peers.config())
    used_before = borrower.get_l1_usage()
    row = GroupedObjectKeys(keys=[KEY], object_group_id=0, layout_desc=LAYOUT)
    handle = borrower.submit_prefetch_task(PrefetchTaskSpec(key_groups=[row]))
    result = wait_for_prefetch_result(borrower, handle)
    assert result is not None and result.hit_cells[0].test(0)
    assert borrower.get_l1_usage() == used_before
    (_, (view,)) = borrower.unsafe_read([KEY], result.l1_owners)
    assert view.tensor is not None and torch.all(view.tensor == 37)
    del view
    assert peers.holds_lock()
    ((_, adapter),) = borrower.l2_adapters()
    borrower.finish_read([KEY], l1_owners=result.l1_owners)
    _wait(lambda: not peers.holds_lock())
    assert adapter.report_status()["local_borrows"] == 0


def test_view_ends_before_the_owners_ttl(
    peers: _Peers, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A view stops being valid once less than the read window is left
    before the owner's read lock can lapse (TTL minus a margin), so a GPU
    copy queued from it has that long to finish. Released after the lapse,
    it sends no unlock: the owner's TTL covers it, and a late unlock could
    release a newer borrow."""
    peers.store()
    # The lock may lapse at 30 - 1 s margin; a copy needs 5 s of it left.
    adapter = CxlPeerL2Adapter(peers.config(read_ttl_s=30))
    obj = _borrow(adapter)
    now = time.monotonic()
    monkeypatch.setattr(time, "monotonic", lambda: now + 23)
    assert obj.is_valid()
    monkeypatch.setattr(time, "monotonic", lambda: now + 24.5)
    assert not obj.is_valid()
    monkeypatch.setattr(time, "monotonic", lambda: now + 29.5)
    obj.release()
    assert peers.client.unlocked == []
    adapter.close()


def test_close_is_retried_after_a_lingering_tensor_is_dropped(peers: _Peers) -> None:
    """A tensor a reader still holds keeps the slab mapped; the refused close
    succeeds once it is dropped."""
    peers.store()
    adapter = CxlPeerL2Adapter(peers.config())
    obj = _borrow(adapter)
    lingering = obj.tensor
    obj.release()
    with pytest.raises(BufferError):
        adapter.close()
    del lingering
    adapter.close()
    assert adapter.get_local_borrow_count() == 0


def test_close_ends_leases_at_once_but_lets_a_queued_copy_finish(
    peers: _Peers, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first close attempt ends every lease for new reads, so a restarted
    owner's stale bytes are not read. It keeps the slab pinned for the read
    window, since a copy may be queued, even one from a lease about to lapse.
    A view never released does not hold up the retry after that."""
    unpinned: list[int] = []
    monkeypatch.setattr(current_device_spec, "unpin_memory", unpinned.append)
    peers.store()
    # The lock may lapse at 30 - 1 s margin; copies start until 24 s.
    adapter = CxlPeerL2Adapter(peers.config(read_ttl_s=30))
    obj = _borrow(adapter)
    start = time.monotonic()
    for now in (start + 24.5, start + 29.0):
        monkeypatch.setattr(time, "monotonic", partial(float, now))
        with pytest.raises(RuntimeError, match="live borrowed objects"):
            adapter.close()
        assert not obj.is_valid() and not unpinned
    monkeypatch.setattr(time, "monotonic", lambda: start + 29.6)
    adapter.close()
    assert len(unpinned) == 1 and obj.raw_tensor is None


def test_close_attempt_ends_an_open_lease(peers: _Peers) -> None:
    """A lease with time left is no longer valid after a refused close, and
    releasing its object lets the retry succeed without waiting."""
    peers.store()
    adapter = CxlPeerL2Adapter(peers.config())
    obj = _borrow(adapter)
    assert obj.is_valid()
    with pytest.raises(RuntimeError, match="live borrowed objects"):
        adapter.close()
    assert not obj.is_valid()
    obj.release()
    adapter.close()
    _wait(lambda: not peers.holds_lock())


def test_slab_lent_by_a_devdax_l1(tmp_path: Path) -> None:
    """A Device-DAX L1 lends its primary range under this process's session;
    an L1 without a buffer, or whose read TTL leaves a copy no time, lends
    nothing."""
    path = tmp_path / "pool.bin"
    with path.open("wb") as stream:
        stream.truncate(PAGE * 16)
    owner = DevDaxL1Manager(_slab_config(path, PAGE * 8))
    try:
        slab = DevDaxSlab.lent_by(owner, "pool")
        assert (slab.pool_id, slab.offset, slab.size, slab.alignment) == (
            "pool",
            PAGE * 8,
            PAGE * 4,
            PAGE,
        )
        assert slab.read_ttl_s == TTL
        assert slab.session_id and DevDaxSlab.lent_by(owner, "pool") == slab
    finally:
        owner.close()
    short_ttl = _slab_config(path, 0)
    short_ttl.read_ttl_seconds = int(cxl_mod.READ_WINDOW_S)
    owner = DevDaxL1Manager(short_ttl)
    try:
        with pytest.raises(ValueError, match="read TTL"):
            DevDaxSlab.lent_by(owner, "pool")
    finally:
        owner.close()
    no_buffer = MagicMock()
    no_buffer.get_l1_memory_desc.return_value = None
    dram = MagicMock()
    dram.get_memory_tags.return_value = MemoryTags(
        MemorySegment.DRAM, MemoryResidency.LOCAL
    )
    for not_devdax in (no_buffer, dram):
        with pytest.raises(ValueError, match="Device-DAX"):
            DevDaxSlab.lent_by(not_devdax, "pool")


def test_slab_survives_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A slab reads back from registration metadata, anything else reads as
    none with one warning however often it is listed."""
    log = MagicMock()
    monkeypatch.setattr(cxl_mod, "logger", log)
    assert DevDaxSlab.from_metadata(OWNER_SLAB.to_metadata()) == OWNER_SLAB
    assert DevDaxSlab.from_metadata({}) is None
    (key,) = OWNER_SLAB.to_metadata()
    unreadables = ["not json", '{"pool_id": "p"}', "[]"] + [
        json.dumps({**asdict(OWNER_SLAB), **field})
        for field in ({"offset": "0"}, {"size": True}, {"size": 0}, {"offset": -1})
    ]
    for unreadable in unreadables:
        for _poll in range(2):
            assert DevDaxSlab.from_metadata({key: unreadable}) is None
    assert log.warning.call_count == len(unreadables)
    with pytest.raises(ValueError, match="cxl_peer config"):
        CxlPeerL2AdapterConfig.from_dict({"device_path": "/dev/dax0.0"})
