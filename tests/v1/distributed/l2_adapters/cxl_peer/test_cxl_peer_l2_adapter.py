# SPDX-License-Identifier: Apache-2.0
"""CXL peer adapter: borrow a peer's objects as views of its slab in a shared
pool. An owner and a borrower own disjoint slabs of one file-backed pool; the
owner's Device-DAX L1 answers the borrower's lookups in process."""

# Standard
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast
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
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p_mod
from lmcache.v1.distributed.l2_adapters.cxl_peer_l2_adapter import (
    DEVDAX_SLAB_METADATA_KEY,
    CxlPeerL2Adapter,
    CxlPeerL2AdapterConfig,
    DevDaxSlab,
    check_cxl_peer_storage_config,
)
from lmcache.v1.distributed.memory_manager import ShadowL1MemoryManager
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.memory_management import BorrowedMemoryObj
from lmcache.v1.platform import current_device_spec

pytestmark = pytest.mark.no_shared_allocator
PAGE = mmap.ALLOCATIONGRANULARITY
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([PAGE])], dtypes=[torch.uint8])
KEY = ObjectKey(chunk_hash=b"shared-chunk", model_name="cxl", kv_rank=0)
TTL = 300
URL = "grpc://owner:5555"
# The owner's slab: 4 pages at page 8 of the pool file.
OWNER_SLAB = DevDaxSlab("test-pool", PAGE * 8, PAGE * 4, PAGE, "owner-session")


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

    def config(self, read_ttl_s: float = TTL) -> CxlPeerL2AdapterConfig:
        """The borrower's adapter config for the owner's slab."""
        return CxlPeerL2AdapterConfig.from_dict(
            {
                "peer_mq_server_url": URL,
                "local_device_path": str(self.path),
                "local_slab": asdict(DevDaxSlab("test-pool", 0, PAGE * 4, PAGE, "b")),
                "peer_slab": asdict(OWNER_SLAB),
                "read_ttl_s": read_ttl_s,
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
    adapter.close()


def test_prefetch_borrows_through_the_shadow_l1_without_local_capacity(
    peers: _Peers,
) -> None:
    """With the borrower's own slab full, a prefetch still borrows the peer's
    object through the CXL shadow L1, and the last reader's finish returns
    the owner's lock."""
    borrower = peers.borrower
    for i in range(4):
        key = ObjectKey(f"local-{i}".encode(), "cxl", 0)
        reserved = borrower.reserve_write([key], LAYOUT)
        assert reserved[key] is not None
        borrower.finish_write([key], {key: cast(int, reserved[key].get_l1_manager())})
    used_before = borrower.get_l1_usage()
    peers.store()
    borrower.add_l2_adapter(peers.config())
    handle = borrower.submit_prefetch_task(
        PrefetchTaskSpec(
            key_groups=[
                GroupedObjectKeys(
                    keys=[KEY], object_group_id=0, layout_desc=LAYOUT, num_kv_readers=2
                )
            ],
        )
    )
    assert borrower.wait_prefetch_status(handle, timeout=10)
    result = borrower.query_prefetch_status(handle)
    assert result is not None and result.hit_cells[0].test(0)
    assert borrower.get_l1_usage() == used_before
    with borrower.read_prefetched_results([KEY], result.l1_owners) as objects:
        assert objects is not None
        view = objects[0]
        assert borrower.get_l1_memory_tags(
            cast(int, view.get_l1_manager())
        ) == MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW)
        assert view.tensor is not None and torch.all(view.tensor == 37)
        del view, objects
    borrower.finish_read_prefetched([KEY], l1_owners=result.l1_owners)
    assert peers.holds_lock()
    borrower.finish_read_prefetched([KEY], l1_owners=result.l1_owners)
    _wait(lambda: not peers.holds_lock())
    assert borrower.get_l1_usage() == used_before


def test_closing_the_server_ends_the_views_it_still_holds(peers: _Peers) -> None:
    """A storage manager that closes with borrowed views ends their leases
    before it closes the adapter, so the owner gets its lock back and the
    slab is unmapped."""
    borrower = peers.borrower
    peers.store()
    borrower.add_l2_adapter(peers.config())
    handle = borrower.submit_prefetch_task(
        PrefetchTaskSpec(
            key_groups=[
                GroupedObjectKeys(keys=[KEY], object_group_id=0, layout_desc=LAYOUT)
            ],
        )
    )
    assert borrower.wait_prefetch_status(handle, timeout=10)
    assert peers.holds_lock()
    ((_, adapter),) = borrower.l2_adapters()
    peers.close_borrower()
    _wait(lambda: not peers.holds_lock())
    assert adapter.report_status()["local_borrows"] == 0


def test_each_borrow_holds_its_own_owner_lock(peers: _Peers) -> None:
    """Two lookups of a key hold two owner locks; each view returns one."""
    peers.store()
    adapter = CxlPeerL2Adapter(peers.config())
    first, second = _borrow(adapter), _borrow(adapter)
    assert first.same_bytes(second)
    first.release()
    _wait(lambda: len(peers.client.unlocked) == 1)
    assert second.is_valid() and peers.holds_lock()
    second.release()
    _wait(lambda: not peers.holds_lock())
    adapter.close()


def test_unborrowed_hit_is_returned_by_unlock(peers: _Peers) -> None:
    """A hit the prefetch controller does not load goes back at its unlock."""
    peers.store()
    adapter = CxlPeerL2Adapter(peers.config())
    assert _lookup(adapter, [KEY]) == [True]
    adapter.submit_unlock([KEY])
    _wait(lambda: not peers.holds_lock())
    assert _load(adapter, [KEY]) == {}
    adapter.close()


def test_hit_outside_the_mapped_slab_is_not_borrowed(
    peers: _Peers, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An address that is no extent of the mapped slab leaves the placeholder
    unbound; the reservation goes back to the owner at the unlock."""
    peers.store()
    adapter = CxlPeerL2Adapter(peers.config())
    answer = peers.client.p2p_query_lookup_results

    def answer_past_the_slab(task_id: int) -> Future[object]:
        addresses = cast(list[TransferChannelAddress], answer(task_id).result())
        return _done([replace(a, offset=OWNER_SLAB.size) for a in addresses])

    monkeypatch.setattr(peers.client, "p2p_query_lookup_results", answer_past_the_slab)
    assert _lookup(adapter, [KEY]) == [True]
    assert _load(adapter, [KEY]) == {}
    adapter.submit_unlock([KEY])
    _wait(lambda: not peers.holds_lock())
    adapter.close()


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


def test_close_refuses_while_views_are_live_then_drains(peers: _Peers) -> None:
    """A close under a live view is refused; once the view is released the
    close returns the reservation no load consumed."""
    peers.store()
    adapter = CxlPeerL2Adapter(peers.config())
    obj = _borrow(adapter)
    # A second hit is reserved but never loaded: close returns it.
    assert _lookup(adapter, [KEY]) == [True]
    with pytest.raises(RuntimeError, match="live borrowed objects"):
        adapter.close()
    assert adapter.report_status()["local_borrows"] == 1
    assert obj.is_valid() and torch.all(cast(torch.Tensor, obj.tensor) == 37)
    obj.release()
    adapter.close()
    adapter.close()
    assert peers.client.unlocked == [KEY, KEY]
    assert not peers.holds_lock()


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


def test_config_validates_the_peer_slab_and_the_timeouts(peers: _Peers) -> None:
    """A peer must be another slab of the same pool, and the read window must
    fit inside the owner's TTL."""
    config = peers.config()
    local, remote = config.local_slab, config.peer_slab
    path = str(peers.path)
    with pytest.raises(ValueError, match="same pool"):
        CxlPeerL2AdapterConfig(URL, path, local, replace(remote, pool_id="other"))
    with pytest.raises(ValueError, match="disjoint"):
        CxlPeerL2AdapterConfig(URL, path, local, replace(remote, offset=0))
    with pytest.raises(ValueError, match="read_ttl_s"):
        CxlPeerL2AdapterConfig(URL, path, local, remote, read_ttl_s=0)
    with pytest.raises(ValueError, match="shorter than read_ttl_s"):
        CxlPeerL2AdapterConfig(
            URL, path, local, remote, read_ttl_s=10, read_window_s=10
        )
    with pytest.raises(ValueError, match="peer_mq_server_url"):
        CxlPeerL2AdapterConfig.from_dict({"local_device_path": path})
    with pytest.raises(ValueError, match="aligned range"):
        replace(remote, offset=1)
    assert DevDaxSlab.from_json(remote.to_json()) == remote
    with pytest.raises(ValueError, match="Invalid CXL slab"):
        DevDaxSlab.from_json('{"pool_id": "p"}')
    assert config.get_wanted_l1_memory_tags() == (
        MemoryTags(MemorySegment.CXL, MemoryResidency.SHADOW),
    )


def test_a_device_dax_l1_describes_its_slab_and_connects_peers_of_its_pool(
    peers: _Peers,
) -> None:
    """A server's slab comes from its Device-DAX L1; a peer's registered slab
    of the same pool yields the adapter config, anything else none."""
    assert DevDaxSlab.of_l1(peers.owner, "test-pool", "s") == DevDaxSlab(
        "test-pool", PAGE * 8, PAGE * 4, PAGE, "s"
    )
    l1 = peers.borrower.get_l1_manager_by_tags(
        MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)
    )
    local = DevDaxSlab.of_l1(l1, "test-pool", "b")

    def connect(metadata: dict[str, str]) -> CxlPeerL2AdapterConfig | None:
        return CxlPeerL2AdapterConfig.for_peer(l1, local, URL, metadata, 30.0)

    config = connect({DEVDAX_SLAB_METADATA_KEY: OWNER_SLAB.to_json()})
    assert config is not None
    assert (config.peer_slab, config.local_slab) == (OWNER_SLAB, local)
    assert (config.local_device_path, config.read_ttl_s) == (str(peers.path), TTL)
    other_pool = replace(OWNER_SLAB, pool_id="other")
    assert connect({DEVDAX_SLAB_METADATA_KEY: other_pool.to_json()}) is None
    assert connect({DEVDAX_SLAB_METADATA_KEY: "not a slab"}) is None
    assert connect({}) is None


def test_storage_check_needs_one_device_dax_l1_with_a_long_read_ttl(
    tmp_path: Path,
) -> None:
    """Peers can only map the one Device-DAX slab a server registers, and the
    owner's lock must outlast the read window."""

    def check(l1: L1ManagerConfig) -> None:
        check_cxl_peer_storage_config(
            StorageManagerConfig(
                l1_manager_config=l1,
                eviction_config=EvictionConfig(eviction_policy="noop"),
            )
        )

    slab = _slab_config(tmp_path / "pool.bin", 0)
    check(slab)
    dram = replace(slab, memory_config=replace(slab.memory_config, devdax_path=None))
    with pytest.raises(ValueError, match="--l1-devdax-path"):
        check(dram)
    with pytest.raises(ValueError, match="--l1-read-ttl-seconds"):
        check(replace(slab, read_ttl_seconds=5))
