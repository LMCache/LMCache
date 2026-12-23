# SPDX-License-Identifier: Apache-2.0
"""Exercise the peer service with real locks, shadow objects and loopback gRPC."""

# Standard
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any, cast
from unittest.mock import MagicMock, patch
import argparse
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelTransferResult,
)
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import parse_args, with_shadow_l1
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l1_manager import GdsL1Manager
from lmcache.v1.distributed.l2_adapters.config import get_l2_adapter_config_class
from lmcache.v1.distributed.l2_adapters.factory import create_l2_adapter_from_registry
from lmcache.v1.distributed.memory_manager import ShadowL1MemoryManager
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.distributed.transfer_channel import TransferChannelContext
from lmcache.v1.distributed.transfer_channel.impl.nixl_impl import (
    NixlTransferChannelContext,
)
from lmcache.v1.gpu_connector.gds_peer import GDS_PEER_SLOT_BYTES
from lmcache.v1.memory_management import BorrowedMemoryObj, PendingRead
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    MPServerConfig,
    add_p2p_args,
    parse_args_to_p2p_config,
)
from lmcache.v1.multiprocess.modules.p2p_controller import P2PController
from lmcache.v1.multiprocess.object_group_transfer import nic_dma
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    DMAFlushResult,
    retrieve_dma_contexts,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    build_dma_contexts,
    run_step,
    select_engine,
)
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.devices.cpu.stub_cpu_device import StubCPUDevice
from tests.v1.distributed.utils import single_row_spec, wait_for_prefetch_result
from tests.v1.gpu_connector.gds_fakes import (
    FakeBackend,
    FakeSlab,
    Streams,
    use_fake_streams,
)
from tests.v1.multiprocess.object_group_transfer import nic_dma_test_utils as nic

_PAGE = 4096
_LAYOUT = MemoryLayoutDesc([torch.Size([_PAGE])], [torch.uint8])
_KEYS = [ObjectKey(bytes([i]), "model", 0) for i in range(3)]
_LOCAL = MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)


@dataclass
class _Peer:
    """The gRPC endpoint, local L1 and registered bytes of a GDS owner."""

    url: str
    manager: StorageManager
    slab: FakeSlab
    source: torch.Tensor
    owner: P2PController


@pytest.fixture
def peer(unused_tcp_port: int, monkeypatch: pytest.MonkeyPatch) -> Iterator[_Peer]:
    """Run one GDS owner with CPU tensors in place of GPU allocations."""
    parser = add_p2p_args(argparse.ArgumentParser())
    cfg = parse_args_to_p2p_config(
        parser.parse_args(
            [
                "--p2p-advertise-url",
                "localhost:7600",
            ]
        )
    )
    assert cfg.load_mode == "l1"
    storage = parse_args(
        [
            "--eviction-policy",
            "LRU",
            "--l1-manager",
            '{"type":"GDS","tag":"gds","size_gb":1,"path":"/unused"}',
        ]
    )
    backend = FakeBackend()
    streams = Streams()
    use_fake_streams(monkeypatch, streams)
    device = StubCPUDevice()
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "lmcache.v1.gpu_connector.gds_context.create_backend",
                return_value=backend,
            )
        )
        register = stack.enter_context(
            patch.object(backend, "register_buffer", wraps=backend.register_buffer)
        )
        manager = StorageManager(storage)
        stack.callback(manager.close)
        l1 = manager.get_l1_manager_by_tags(_LOCAL)
        reserved = l1.reserve_write(_KEYS[:2], [False, False], _LAYOUT)
        for i, key in enumerate(_KEYS[:2]):
            obj = reserved[key][1]
            assert obj is not None
            offset = obj.metadata.address
            backend.slab.data[offset : offset + _PAGE] = bytes([17 + i]) * _PAGE
        l1.finish_write(_KEYS[:2])
        ctx = MagicMock(storage_manager=manager)
        gpu = "lmcache.v1.gpu_connector.gds_peer."
        stack.enter_context(
            patch.object(device, "Stream", return_value=streams.current)
        )
        stack.enter_context(patch(gpu + "torch_dev", device))
        # Keep the two slots within a single GDS registration on CPU.
        stack.enter_context(patch(gpu + "GDS_PEER_SLOT_BYTES", 2 * _PAGE))
        stack.enter_context(patch(gpu + "torch_device_type", "cpu"))
        controller = "lmcache.v1.multiprocess.modules.p2p_controller."
        channel = stack.enter_context(
            patch(controller + "initialize_transfer_channel_context")
        )
        stack.enter_context(patch(controller + "create_periodic_thread"))
        owner = P2PController(ctx, cfg, CoordinatorConfig(), "owner")
        stack.callback(owner.close)
        server = build_grpc_request_server(
            [owner],
            MPServerConfig(host="127.0.0.1", port=unused_tcp_port),
            rpc_client=P2PClient,
        )
        server.start()
        stack.callback(server.close, wait=True)
        source = register.call_args.args[0]
        assert channel.call_args.kwargs["device_id"] == 0
        descriptor = channel.call_args.args[1]
        assert descriptor.ptr == source.data_ptr()
        assert descriptor.size == source.numel()
        yield _Peer(
            f"grpc://127.0.0.1:{unused_tcp_port}", manager, backend.slab, source, owner
        )


@dataclass
class _Borrow:
    """Two leased pages with a simulated GPU destination and transfer channel."""

    first: BorrowedMemoryObj
    second: BorrowedMemoryObj
    dest: torch.Tensor
    transport: MagicMock


def _drain(read: PendingRead, timeout: float = 10) -> bool:
    """Poll as the NIC watcher does, until the destination is safe to reuse."""
    deadline = time.monotonic() + timeout
    while not read.is_finished():
        assert time.monotonic() < deadline
        time.sleep(0.001)
    return read.succeeded()


def _check_slots_free(url: str) -> None:
    """Both export slots can serve subsequent requests."""
    client = P2PClient(url)
    try:
        for ticket in ("left", "right"):
            assert client.p2p_prepare_read(ticket, _KEYS[:1], [_PAGE]).result(5) >= 0
        for ticket in ("left", "right"):
            client.p2p_release_read(ticket).result(5)
    finally:
        client.close()


@pytest.fixture
def borrowed(peer: _Peer) -> Iterator[_Borrow]:
    """Borrow the hits of a sparse lookup without reading the slab."""
    url, manager, source = peer.url, peer.manager, peer.source
    dest = torch.zeros(2 * _PAGE, dtype=torch.uint8)
    channel = MagicMock()
    transport = channel.get_transfer_channel_client.return_value

    def copy(
        local: list[TransferChannelAddress],
        remote: list[TransferChannelAddress],
        local_region: int,
    ) -> int:
        assert local_region == 7
        for dst, src in zip(local, remote, strict=True):
            dest[dst.offset : dst.offset + dst.size].copy_(
                source[src.offset : src.offset + src.size]
            )
        transport.query_status.return_value = TransferChannelTransferResult(
            True, [True] * len(local)
        )
        return 8

    transport.submit_read.side_effect = copy
    config = get_l2_adapter_config_class("p2p_gds").from_dict(
        {
            "peer_mq_server_url": url,
            "peer_transfer_channel_server_url": "localhost:7600",
        }
    )
    assert config.get_wanted_l1_memory_tags() == (
        MemoryTags(MemorySegment.GDS, MemoryResidency.SHADOW),
    )
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "lmcache.v1.distributed.l2_adapters.gdr_peer_l2_adapter."
                "get_transfer_channel_context",
                return_value=channel,
            )
        )
        adapter = create_l2_adapter_from_registry(config)
        stack.callback(adapter.close)
        task = adapter.submit_lookup_and_lock_task(_KEYS, {0: _LAYOUT})
        deadline = time.monotonic() + 10
        while (hits := adapter.query_lookup_and_lock_result(task)) is None:
            assert time.monotonic() < deadline
            time.sleep(0.001)
        assert hits.gather(_KEYS) == _KEYS[:2]
        _, objs = ShadowL1MemoryManager().allocate(_LAYOUT, 2)
        task = adapter.submit_load_task(_KEYS[:2], objs)
        loaded = adapter.query_load_result(task)
        assert loaded is not None and loaded.popcount() == 2
        adapter.submit_unlock(_KEYS[:2])
        a, b = (cast(BorrowedMemoryObj, obj) for obj in objs)
        stack.callback(a.release)
        stack.callback(b.release)
        assert not peer.slab.submitted
        yield _Borrow(a, b, dest, transport)

    deadline = time.monotonic() + 5
    l1 = manager.get_l1_manager_by_tags(_LOCAL)
    while l1.report_status()["read_locked_count"]:
        assert time.monotonic() < deadline
        time.sleep(0.001)


def test_gds_peer_retrieve(peer: _Peer, borrowed: _Borrow) -> None:
    """The owner starts I/O before polling. Both pages land in the requested order."""
    a, b = borrowed.first, borrowed.second
    pending = a.read_many(7, [(a, _PAGE), (b, 0)])
    deadline = time.monotonic() + 2
    while not peer.slab.submitted and time.monotonic() < deadline:
        time.sleep(0.001)
    started_before_poll = bool(peer.slab.submitted)
    assert _drain(pending)
    assert started_before_poll
    assert torch.all(borrowed.dest[:_PAGE] == 18)
    assert torch.all(borrowed.dest[_PAGE:] == 17)


def test_lookup_skips_oversized_group_without_locking_it(peer: _Peer) -> None:
    """A group larger than a slot misses without hiding a fitting neighbor."""
    l1 = peer.manager.get_l1_manager_by_tags(_LOCAL)
    keys = [ObjectKey(b"x", "model", 0, group) for group in (1, 2)]
    layouts = {}
    for key, size in zip(
        keys, (GDS_PEER_SLOT_BYTES + 1, GDS_PEER_SLOT_BYTES), strict=True
    ):
        layout = MemoryLayoutDesc([torch.Size([size])], [torch.uint8])
        layouts[key.object_group_id] = layout
        assert l1.reserve_write([key], [False], layout)[key][1] is not None
        l1.finish_write([key])

    task = peer.owner.p2p_lookup_gds(keys, layouts)
    deadline = time.monotonic() + 5
    while (addresses := peer.owner.p2p_query_lookup_results(task)) is None:
        assert time.monotonic() < deadline
        time.sleep(0.001)
    assert [addr.is_valid() for addr in addresses] == [False, True]
    assert l1.is_key_evictable(keys[0])
    assert not l1.is_key_evictable(keys[1])
    peer.owner.p2p_unlock_objects(keys[1:])


def test_prepare_cannot_unlock_a_new_reader_after_expiry(peer: _Peer) -> None:
    """A reader arriving during a stalled storage read keeps its own lock."""
    l1 = cast(GdsL1Manager, peer.manager.get_l1_manager_by_tags(_LOCAL))
    key = _KEYS[0]
    original = peer.slab.io

    def expire_and_relock(*args: Any) -> Any:
        state = l1.get_object_state(key)
        assert state is not None
        state.read_lock.reset()
        assert l1.reserve_read([key])[key][1] is not None
        return original(*args)

    with patch.object(peer.slab, "io", side_effect=expire_and_relock):
        assert peer.owner.p2p_prepare_read("slow", [key], [_PAGE]) >= 0
    peer.owner.p2p_release_read("slow")
    assert not l1.is_key_evictable(key)
    l1.finish_read([key])
    assert l1.is_key_evictable(key)


def test_slab_reuse_waits_for_the_last_io_pin(peer: _Peer) -> None:
    """Evicting a key during I/O releases its bytes only after both reads stop."""
    l1 = cast(GdsL1Manager, peer.manager.get_l1_manager_by_tags(_LOCAL))
    key = _KEYS[0]
    used, _ = l1.get_memory_usage()
    assert not l1.pin_read([key, _KEYS[2]])
    first = l1.pin_read([key, key])[key]
    second = l1.pin_read([key])[key]
    l1.delete([key])
    assert not first.is_valid()
    assert not first.pin()
    assert first.unpin()
    assert l1.get_memory_usage()[0] == used
    assert second.unpin()
    assert l1.get_memory_usage()[0] == used - _PAGE


def test_read_spans_multiple_slots(borrowed: _Borrow) -> None:
    """One read can require several batches, each starting at its own slot base."""
    a, b = borrowed.first, borrowed.second
    with patch(
        "lmcache.v1.distributed.l2_adapters.gds_peer_l2_adapter.GDS_PEER_SLOT_BYTES",
        _PAGE,
    ):
        assert _drain(a.read_many(7, [(a, _PAGE), (b, 0)]))
    assert borrowed.transport.submit_read.call_count == 2
    assert torch.all(borrowed.dest[:_PAGE] == 18)
    assert torch.all(borrowed.dest[_PAGE:] == 17)


def test_invalid_lease_in_later_batch_refuses_entire_read(
    peer: _Peer, borrowed: _Borrow
) -> None:
    """Like GDR, a batch containing a released handle starts no I/O."""
    a, b = borrowed.first, borrowed.second
    b.release()
    with patch(
        "lmcache.v1.distributed.l2_adapters.gds_peer_l2_adapter.GDS_PEER_SLOT_BYTES",
        _PAGE,
    ):
        assert not _drain(a.read_many(7, [(a, _PAGE), (b, 0)]))
    assert not peer.slab.submitted
    borrowed.transport.submit_read.assert_not_called()


def test_short_read_never_reaches_the_nic(peer: _Peer, borrowed: _Borrow) -> None:
    """A short GDS read refuses the export and returns its slot."""
    peer.slab.short_by = 1
    a = borrowed.first
    assert not _drain(a.read_many(7, [(a, 0)]))
    borrowed.transport.submit_read.assert_not_called()
    peer.slab.short_by = 0
    _check_slots_free(peer.url)


def test_failed_submit_releases_export(peer: _Peer, borrowed: _Borrow) -> None:
    """An address error refused before DMA cannot strand a slot."""
    borrowed.transport.submit_read.side_effect = ValueError("unaligned local address")
    a = borrowed.first
    assert not _drain(a.read_many(7, [(a, 1)]))
    _check_slots_free(peer.url)


def test_cancel_waits_for_transport(peer: _Peer, borrowed: _Borrow) -> None:
    """Keep the export until cancellation is confirmed, even after a poll error."""
    borrowed.transport.query_status.side_effect = RuntimeError("lost poll")
    borrowed.transport.cancel.return_value = False
    a = borrowed.first
    pending = a.read_many(7, [(a, 0)])
    client = P2PClient(peer.url)
    try:
        deadline = time.monotonic() + 5
        while not borrowed.transport.cancel.called:
            assert not pending.is_finished()
            assert time.monotonic() < deadline
            time.sleep(0.001)
        # One slot is still under DMA, so a second reader can take only one.
        assert client.p2p_prepare_read("other", _KEYS[:1], [_PAGE]).result(5) >= 0
        assert client.p2p_prepare_read("extra", _KEYS[:1], [_PAGE]).result(5) == -2
    finally:
        borrowed.transport.cancel.return_value = True
        client.p2p_release_read("other").result(5)
        client.close()
        _drain(pending)
    assert not pending.succeeded()
    _check_slots_free(peer.url)


def test_late_completion_after_poll_failure(peer: _Peer, borrowed: _Borrow) -> None:
    """An uncancellable DMA may finish on its own. Its result stays failed."""
    transport = borrowed.transport
    transport.query_status.side_effect = [
        RuntimeError("lost poll"),
        TransferChannelTransferResult(True, [True]),
    ]
    transport.cancel.return_value = False
    a = borrowed.first
    pending = a.read_many(7, [(a, 0)])
    try:
        assert not _drain(pending, timeout=2)
    finally:
        # Let teardown drain the read even if the implementation never polls again.
        transport.cancel.return_value = True
        _drain(pending)
    _check_slots_free(peer.url)


def test_gds_owner_close_is_idempotent(peer: _Peer) -> None:
    """Teardown can be retried without deregistering the same GPU buffer twice."""
    peer.owner.close()
    peer.owner.close()


@contextmanager
def _prefetched(
    peer: _Peer, channel: TransferChannelContext, owner_url: str
) -> Iterator[tuple[StorageManager, list[BorrowedMemoryObj]]]:
    """Run the borrower's storage manager with its own GDS shadow."""
    storage = parse_args(
        [
            "--eviction-policy",
            "LRU",
            "--l1-size-gb",
            "1",
            "--gds-l1-path",
            "/unused-borrower",
        ]
    )
    with ExitStack() as stack:
        stack.enter_context(
            patch(
                "lmcache.v1.distributed.l2_adapters.gdr_peer_l2_adapter."
                "get_transfer_channel_context",
                return_value=channel,
            )
        )
        # The owner already holds the single real context in this process.
        stack.enter_context(
            patch("lmcache.v1.distributed.l1_manager.gds.initialize_l1_gds_context")
        )
        borrower = StorageManager(with_shadow_l1(storage, MemorySegment.GDS))
        stack.callback(borrower.close)
        borrower.add_l2_adapter(
            get_l2_adapter_config_class("p2p_gds").from_dict(
                {
                    "peer_mq_server_url": peer.url,
                    "peer_transfer_channel_server_url": owner_url,
                }
            )
        )
        handle = borrower.submit_prefetch_task(single_row_spec(_KEYS, _LAYOUT))
        result = wait_for_prefetch_result(borrower, handle)
        assert result is not None
        assert result.l2_hit_cells[0].gather(_KEYS) == _KEYS[:2]
        keys, objs = borrower.unsafe_read(_KEYS[:2], l1_owners=result.l1_owners)
        stack.callback(borrower.finish_read, keys, l1_owners=result.l1_owners)
        assert keys == _KEYS[:2]
        assert all(isinstance(obj, BorrowedMemoryObj) for obj in objs)
        yield borrower, cast(list[BorrowedMemoryObj], objs)


def test_prefetch_into_shadow(peer: _Peer) -> None:
    """A peer hit reaches the GDS shadow without allocating a local slab page."""
    with _prefetched(peer, MagicMock(), "localhost:7600") as (manager, objects):
        assert all(obj.is_valid() for obj in objects)
        assert manager.get_l1_manager_by_tags(_LOCAL).get_memory_usage()[0] == 0
        assert not peer.slab.submitted


_NixlReader = tuple[NixlTransferChannelContext, StorageManager, list[BorrowedMemoryObj]]


@pytest.fixture
def nixl_reader(
    peer: _Peer,
    unused_tcp_port_factory: Callable[[], int],
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[_NixlReader]:
    """Connect the borrower's NIC channel to the owner's registered host buffer."""
    pytest.importorskip("nixl")

    def channel(buffer: torch.Tensor) -> NixlTransferChannelContext:
        url = f"127.0.0.1:{unused_tcp_port_factory()}"
        desc = L1MemoryDesc(buffer.data_ptr(), buffer.numel(), _PAGE)
        context = NixlTransferChannelContext(desc, listen_url=url, advertise_url=url)
        stack.callback(context.close)
        return context

    with ExitStack() as stack:
        scratch = torch.zeros_like(peer.source)
        owner, local = channel(peer.source), channel(scratch)
        monkeypatch.setattr(nic_dma, "get_transfer_channel_context", lambda: local)
        manager, objects = stack.enter_context(
            _prefetched(peer, local, owner.advertise_url)
        )
        yield local, manager, objects


def test_nixl_read_reaches_scatter(
    peer: _Peer, nixl_reader: _NixlReader, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use real NIXL host regions and the NIC watcher, with a CPU scatter."""
    _, manager, objects = nixl_reader
    event = nic.FakeKernelEvent()
    event.complete = True
    monkeypatch.setattr(nic, "CHUNK_BYTES", _PAGE)
    monkeypatch.setattr(nic_dma, "NIC_STAGING_BYTES", 4 * _PAGE)
    monkeypatch.setattr(nic_dma, "torch_dev", StubCPUDevice())
    monkeypatch.setattr(
        nic_dma, "record_completion_event", lambda device, stream: event
    )

    with ExitStack() as stack:
        cache = cast(BaseCacheContext, nic.FakeCacheContext())
        shadow = manager.get_l1_manager_by_tags(
            MemoryTags(MemorySegment.GDS, MemoryResidency.SHADOW)
        )
        build_dma_contexts(cache, {shadow.l1_manager_id: shadow.get_memory_tags()})
        stack.callback(cache.close)
        engine = select_engine(cache, objects[0])
        assert engine is TransferEngine.NIC_DMA

        def retrieve() -> tuple[DMAFlushResult, list[list[bytes]]]:
            log: list[Any] = []
            done: list[DMAFlushResult] = []
            with retrieve_dma_contexts() as contexts:
                run_step(engine, cache, nic.chunk_step(objects[::-1], log))
                contexts.flush(DMAFlushResult.OK, done.append)
            nic.wait_until(lambda: bool(done))
            return done[0], [entry[2] for entry in nic.kernels(log)]

        pages = [bytes([18]) * _PAGE, bytes([17]) * _PAGE]
        assert retrieve() == (DMAFlushResult.OK, [pages])
        peer.slab.short_by = 1
        assert retrieve() == (DMAFlushResult.FAILED, [])
        peer.slab.short_by = 0
        assert retrieve() == (DMAFlushResult.OK, [pages])


def test_nixl_rejects_deregistered_destination(
    peer: _Peer, nixl_reader: _NixlReader
) -> None:
    """A stale region fails before DMA and leaves both export slots usable."""
    local, _, objects = nixl_reader
    destination = torch.empty_like(peer.source)
    region = local.register_memory_region(destination.data_ptr(), destination.numel())
    local.deregister_memory_region(region)
    assert not _drain(objects[0].read_many(region, [(objects[0], 0)]))
    _check_slots_free(peer.url)


def test_export_lifetime(peer: _Peer) -> None:
    """A stale release cannot free a replacement export."""
    url, manager = peer.url, peer.manager
    client = P2PClient(url)
    try:
        assert client.p2p_prepare_read("bad", _KEYS[:1], [1]).result(5) == -1
        assert client.p2p_prepare_read("miss", _KEYS[2:], [_PAGE]).result(5) == -1
        assert (
            manager.get_l1_manager_by_tags(_LOCAL).report_status()["read_locked_count"]
            == 0
        )

        def prepare(ticket: str) -> int:
            return client.p2p_prepare_read(ticket, _KEYS[:1], [_PAGE]).result(5)

        first = prepare("first")
        second = prepare("second")
        assert first >= 0 and second >= 0 and first != second
        assert prepare("busy") == -2
        client.p2p_release_read("first").result(5)
        assert prepare("third") == first
        client.p2p_release_read("first").result(5)
        assert prepare("still-busy") == -2
        for ticket in ("second", "third"):
            client.p2p_release_read(ticket).result(5)
        assert client.p2p_lookup_and_lock(_KEYS, {0: _LAYOUT}).result(5) == -1
        assert not any(
            a.is_valid() for a in client.p2p_reserve_write(_KEYS, _LAYOUT).result(5)
        )
    finally:
        client.close()


def test_gds_is_not_a_load_mode() -> None:
    """GDS is discovered through peer registration."""
    parser = add_p2p_args(argparse.ArgumentParser())
    with pytest.raises(SystemExit):
        parser.parse_args(["--p2p-load-mode", "gds"])
