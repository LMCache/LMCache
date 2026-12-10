# SPDX-License-Identifier: Apache-2.0
"""GDR peer adapter: borrow a peer's DRAM objects as remote handles read at
retrieve time (mocked RPC client and transfer channel)."""

# Standard
from contextlib import contextmanager
from unittest.mock import MagicMock, patch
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
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p_mod
from lmcache.v1.distributed.l2_adapters.gdr_peer_l2_adapter import (
    GdrPeerL2Adapter,
    GdrPeerL2AdapterConfig,
)
from lmcache.v1.distributed.memory_manager import ShadowL1MemoryManager
from lmcache.v1.memory_management import BorrowedMemoryObj
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import (
    p2p_service_pb2 as p2p_pb,
)
from tests.v1.multiprocess.transport_test_utils import (
    lookup_ack,
    lookup_result,
    peer_client_mock,
    request_keys,
)

PAGE = 4096
LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([PAGE])], dtypes=[torch.uint8])
TTL = 300


def _key(i: int) -> ObjectKey:
    return ObjectKey(chunk_hash=f"hash{i}".encode(), model_name="m", kv_rank=0)


class _FakeFuture:
    """A MessagingFuture stand-in that is already complete."""

    def __init__(self, value=None):
        self._value = value

    def result(self, timeout=None):
        return self._value

    def add_done_callback(self, fn):
        fn(self)


class _PendingFuture:
    """A MessagingFuture stand-in the test completes by hand."""

    def __init__(self) -> None:
        self._callbacks: list = []

    def result(self, timeout=None):
        return None

    def add_done_callback(self, fn) -> None:
        self._callbacks.append(fn)

    def complete(self) -> None:
        callbacks, self._callbacks = self._callbacks, []
        for fn in callbacks:
            fn(self)


@contextmanager
def _adapter(
    load_timeout_s: float = 10.0,
    read_ttl_s: float = TTL,
    tc_ctx: MagicMock | None = None,
):
    req_client = peer_client_mock()
    req_client.p2p_lookup_and_lock.return_value = _FakeFuture(lookup_ack(7))
    req_client.p2p_unlock_objects.return_value = _FakeFuture(
        p2p_pb.P2pUnlockObjectsResponse()
    )
    if tc_ctx is None:
        tc_ctx = MagicMock()
        tc_ctx.get_transfer_channel_client.return_value = MagicMock()
    tc_client = tc_ctx.get_transfer_channel_client.return_value
    with (
        patch.object(p2p_mod, "GrpcMultiprocessClient", return_value=req_client),
        patch(
            "lmcache.v1.distributed.l2_adapters.gdr_peer_l2_adapter."
            "get_transfer_channel_context",
            return_value=tc_ctx,
        ),
        patch.object(p2p_mod, "PeriodicEventNotifier") as mock_pen,
    ):
        mock_pen.get.return_value = MagicMock()
        config = GdrPeerL2AdapterConfig(
            peer_mq_server_url="grpc://peer:5555",
            peer_transfer_channel_server_url="peer:7600",
            lookup_timeout_s=10.0,
            load_timeout_s=load_timeout_s,
            read_ttl_s=read_ttl_s,
        )
        adapter = GdrPeerL2Adapter(config)
        try:
            yield adapter, req_client, tc_ctx, tc_client
        finally:
            adapter.close()


def _lookup(adapter, req_client, keys, addresses):
    """Run one lookup to completion and return its task id."""
    # The lookup chains its result query from the ack, so the answer must be
    # in place before the lookup is sent.
    req_client.p2p_query_lookup_results.return_value = _FakeFuture(
        lookup_result(addresses)
    )
    task_id = adapter.submit_lookup_and_lock_task(keys, {0: LAYOUT})
    bitmap = adapter.query_lookup_and_lock_result(task_id)
    if bitmap is None:  # the first poll may only chain the query
        bitmap = adapter.query_lookup_and_lock_result(task_id)
    assert bitmap is not None
    return task_id, bitmap


def _wait_unlocks(req_client, count: int) -> None:
    deadline = time.monotonic() + 5
    while req_client.p2p_unlock_objects.call_count < count:
        assert time.monotonic() < deadline, "unlock RPC was not sent"
        time.sleep(0.005)


def _load(adapter, keys):
    """Run the borrower's load over fresh shadow placeholders; the bound ones."""
    _, objs = ShadowL1MemoryManager().allocate(LAYOUT, len(keys))
    bitmap = adapter.query_load_result(adapter.submit_load_task(keys, objs))
    assert bitmap is not None
    return {
        key: obj
        for i, (key, obj) in enumerate(zip(keys, objs, strict=True))
        if bitmap.test(i)
    }


def _read(obj, region_id: int, offset: int):
    return obj.read_many(region_id, [(obj, offset)])


def _borrow(adapter, req_client):
    """Look up and borrow one key; return it and its handle."""
    key = _key(0)
    _lookup(adapter, req_client, [key], [TransferChannelAddress(offset=0, size=PAGE)])
    return key, _load(adapter, [key])[key]


def test_hits_become_remote_handles_until_released() -> None:
    """A lookup hit is borrowed as a remote handle under a lease; releasing
    the handle unlocks the owner."""
    with _adapter() as (adapter, req_client, _tc_ctx, tc_client):
        keys = [_key(0), _key(1)]
        addresses = [
            TransferChannelAddress(offset=PAGE, size=PAGE),
            TransferChannelAddress(offset=-1, size=0),
        ]
        _, bitmap = _lookup(adapter, req_client, keys, addresses)
        assert bitmap.test(0) and not bitmap.test(1)

        objects = _load(adapter, keys)
        assert list(objects) == [keys[0]]
        obj = objects[keys[0]]
        assert isinstance(obj, BorrowedMemoryObj)
        assert obj.is_valid()
        assert adapter.get_memory_tags() == MemoryTags(
            MemorySegment.DRAM, MemoryResidency.REMOTE
        )
        assert adapter.get_local_borrow_count() == 1

        # The controller returns the keys that became no object: the miss had
        # no reservation, so nothing is sent.
        adapter.submit_unlock([keys[1]])
        req_client.p2p_unlock_objects.assert_not_called()
        obj.release()
        _wait_unlocks(req_client, 1)
        assert _unlocked_batches(req_client) == [[keys[0]]]
        assert not obj.is_valid()
        assert adapter.get_local_borrow_count() == 0


def _borrow_many(adapter, req_client, count: int):
    """Look up and borrow ``count`` keys; return the keys and their handles."""
    keys = [_key(i) for i in range(count)]
    hits = [TransferChannelAddress(offset=i * PAGE, size=PAGE) for i in range(count)]
    _lookup(adapter, req_client, keys, hits)
    objects = _load(adapter, keys)
    return keys, [objects[key] for key in keys]


def _unlocked_batches(req_client) -> list[list[ObjectKey]]:
    return [
        request_keys(call.args[0])
        for call in req_client.p2p_unlock_objects.call_args_list
    ]


def test_leases_ending_during_an_unlock_share_the_next_rpc() -> None:
    """The first ended lease is unlocked at once; the ones that end while
    that RPC is in flight are unlocked together when it is answered."""
    with _adapter() as (adapter, req_client, _tc_ctx, _tc_client):
        keys, objs = _borrow_many(adapter, req_client, 4)
        first, second = _PendingFuture(), _PendingFuture()
        req_client.p2p_unlock_objects.side_effect = [first, second]
        for obj in objs:
            obj.release()
        assert _unlocked_batches(req_client) == [[keys[0]]]
        first.complete()
        assert _unlocked_batches(req_client) == [[keys[0]], keys[1:]]
        # Nothing ended during the second RPC: its answer sends nothing more,
        # and the next lease to end is unlocked at once again.
        second.complete()
        assert req_client.p2p_unlock_objects.call_count == 2
        assert adapter.get_local_borrow_count() == 0
        req_client.p2p_unlock_objects.side_effect = None
        _, obj = _borrow(adapter, req_client)
        obj.release()
        assert _unlocked_batches(req_client)[2:] == [[keys[0]]]


def test_close_sends_the_unlocks_still_queued() -> None:
    """An unlock queued behind an in-flight RPC is not lost when the adapter
    closes before that RPC is answered."""
    with _adapter() as (adapter, req_client, _tc_ctx, _tc_client):
        keys, objs = _borrow_many(adapter, req_client, 2)
        first = _PendingFuture()
        req_client.p2p_unlock_objects.side_effect = [
            first,
            _FakeFuture(p2p_pb.P2pUnlockObjectsResponse()),
        ]
        for obj in objs:
            obj.release()
        adapter.close()
        assert _unlocked_batches(req_client) == [[keys[0]], [keys[1]]]
        # The late answer finds a closed adapter and sends nothing.
        first.complete()
        assert req_client.p2p_unlock_objects.call_count == 2


def test_an_unanswered_unlock_does_not_hold_later_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unlock RPC that is never answered delays the queue only for the RPC
    timeout: the next lease to end after it sends the queue itself."""
    with _adapter() as (adapter, req_client, _tc_ctx, _tc_client):
        keys, objs = _borrow_many(adapter, req_client, 3)
        req_client.p2p_unlock_objects.side_effect = [
            _PendingFuture(),
            _FakeFuture(p2p_pb.P2pUnlockObjectsResponse()),
        ]
        objs[0].release()
        objs[1].release()
        assert _unlocked_batches(req_client) == [[keys[0]]]
        now = time.monotonic()
        monkeypatch.setattr(time, "monotonic", lambda: now + 3.5)
        objs[2].release()
        assert _unlocked_batches(req_client) == [[keys[0]], keys[1:]]


def test_a_failed_unlock_send_does_not_stop_later_unlocks() -> None:
    """A send that raises is left to the owner's TTL and does not reach the
    thread that freed the object; the next lease is unlocked as usual."""
    with _adapter() as (adapter, req_client, _tc_ctx, _tc_client):
        keys, objs = _borrow_many(adapter, req_client, 2)
        req_client.p2p_unlock_objects.side_effect = [
            RuntimeError("channel closed"),
            _FakeFuture(p2p_pb.P2pUnlockObjectsResponse()),
        ]
        objs[0].release()
        objs[1].release()
        assert _unlocked_batches(req_client) == [[keys[0]], [keys[1]]]
        assert adapter.get_local_borrow_count() == 0


def test_a_read_past_its_deadline_fails_once_it_is_confirmed_stopped() -> None:
    """A read past its deadline is cancelled, and stays unfinished until the
    transport confirms it stopped: it could land in a reused staging slot.
    One that finishes after the deadline is not trusted either: the owner's
    lock may lapse before the bytes are used."""
    with _adapter(load_timeout_s=0.01) as (adapter, req_client, _tc_ctx, tc_client):
        key, obj = _borrow(adapter, req_client)
        tc_client.submit_read.return_value = 1
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=False
        )
        tc_client.cancel.return_value = False
        read = _read(obj, 1, 0)
        assert not read.is_finished()
        tc_client.cancel.assert_not_called()
        time.sleep(0.02)
        assert not read.is_finished()
        tc_client.cancel.assert_called_once_with(1)
        # A read in flight keeps the peer's transfer-channel client.
        with pytest.raises(RuntimeError, match="reads in flight"):
            adapter.close()
        tc_client.cancel.return_value = True
        time.sleep(0.02)
        assert read.is_finished() and not read.succeeded()

        tc_client.cancel.return_value = False
        late = _read(obj, 1, 0)
        time.sleep(0.02)
        assert not late.is_finished()
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        assert late.is_finished() and not late.succeeded()
        obj.release()


def test_objects_of_one_peer_are_read_with_one_submit() -> None:
    """The NIC DMA engine reads a wave of a peer's objects in one transfer,
    and not at all once one of their leases has ended."""
    with _adapter() as (adapter, req_client, _tc_ctx, tc_client):
        keys = [_key(0), _key(1)]
        addresses = [
            TransferChannelAddress(offset=PAGE, size=PAGE),
            TransferChannelAddress(offset=3 * PAGE, size=PAGE),
        ]
        _lookup(adapter, req_client, keys, addresses)
        first, second = _load(adapter, keys).values()
        tc_client.submit_read.return_value = 7
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True, True]
        )
        targets = [(first, 0), (second, 4 * PAGE)]
        read = adapter.read_many(5, targets)
        tc_client.submit_read.assert_called_once_with(
            [
                TransferChannelAddress(offset=0, size=PAGE),
                TransferChannelAddress(offset=4 * PAGE, size=PAGE),
            ],
            addresses,
            local_region=5,
        )
        assert read.is_finished() and read.succeeded()
        second.release()
        read = adapter.read_many(5, targets)
        assert read.is_finished() and not read.succeeded()
        tc_client.submit_read.assert_called_once()
        first.release()


def test_a_transport_error_fails_the_read_once_it_is_stopped() -> None:
    """The read is cancelled and no longer counts as in flight, so the peer
    can still be removed."""
    with _adapter() as (adapter, req_client, _tc_ctx, tc_client):
        key, obj = _borrow(adapter, req_client)
        tc_client.submit_read.return_value = 1
        tc_client.query_status.side_effect = RuntimeError("backend error")
        tc_client.cancel.return_value = False
        read = _read(obj, 1, 0)
        assert not read.is_finished()
        tc_client.cancel.return_value = True
        assert read.is_finished() and not read.succeeded()
        obj.release()
        _wait_unlocks(req_client, 1)
        adapter.close()


def test_expired_lease_refuses_to_read_and_skips_the_unlock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hit whose owner TTL may have lapsed is never read, and no unlock is
    sent for it: the owner's own TTL cleanup covers it."""
    with _adapter(read_ttl_s=30) as (adapter, req_client, _tc_ctx, tc_client):
        key, obj = _borrow(adapter, req_client)
        now = time.monotonic()
        monkeypatch.setattr(time, "monotonic", lambda: now + 30.5)
        assert not obj.is_valid()
        read = _read(obj, 1, 0)
        assert read.is_finished() and not read.succeeded()
        tc_client.submit_read.assert_not_called()
        obj.release()
        # The unlock worker sees the same clock: the reservation is past its
        # local expiry, so it leaves the owner's TTL to reclaim it.
        time.sleep(0.05)
        req_client.p2p_unlock_objects.assert_not_called()


def test_an_adopted_lease_outlives_the_placeholder_it_came_with() -> None:
    """The shadow L1 moves a fresh lease onto a resident handle and releases
    the placeholder under the older lease: that returns the older reservation
    only, and the resident handle stays valid and readable under the fresh
    one."""
    with _adapter() as (adapter, req_client, _tc_ctx, tc_client):
        key = _key(0)
        hit = [TransferChannelAddress(offset=0, size=PAGE)]
        _lookup(adapter, req_client, [key], hit)
        resident = _load(adapter, [key])[key]
        _lookup(adapter, req_client, [key], hit)
        placeholder = _load(adapter, [key])[key]
        assert adapter.get_local_borrow_count() == 2
        older = resident.lease
        resident.replace_lease(placeholder.lease)
        placeholder.replace_lease(older)
        placeholder.release()
        _wait_unlocks(req_client, 1)
        assert resident.is_valid()
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        assert _read(resident, 3, 0).is_finished()
        tc_client.submit_read.assert_called_once()
        assert adapter.get_local_borrow_count() == 1
        resident.release()
        resident.release()
        _wait_unlocks(req_client, 2)
        assert adapter.get_local_borrow_count() == 0


def test_close_refuses_while_handles_are_live_then_drains() -> None:
    with _adapter() as (adapter, req_client, tc_ctx, _tc_client):
        key, obj = _borrow(adapter, req_client)
        with pytest.raises(RuntimeError, match="live borrowed objects"):
            adapter.close()
        tc_ctx.remove_transfer_channel_client.assert_not_called()
        obj.release()
        _wait_unlocks(req_client, 1)
        adapter.close()
        tc_ctx.remove_transfer_channel_client.assert_called_once_with("peer:7600")
        assert adapter.report_status()["local_borrows"] == 0


def test_only_the_borrowing_config_needs_a_read_ttl_above_the_load_timeout() -> None:
    """The P2P controller asks the load mode's config class at startup."""
    p2p_mod.P2PL2AdapterConfig.check_timeouts(read_ttl_s=5, load_timeout_s=30)
    GdrPeerL2AdapterConfig.check_timeouts(read_ttl_s=32, load_timeout_s=30)
    with pytest.raises(ValueError, match="l1-read-ttl-seconds"):
        GdrPeerL2AdapterConfig.check_timeouts(read_ttl_s=31, load_timeout_s=30)


def test_unlock_of_a_bound_key_keeps_another_requests_reservation() -> None:
    """The unlock that follows a load returns nothing for a bound key, so a
    reservation another lookup of the key still holds stays borrowable."""
    with _adapter() as (adapter, req_client, _tc_ctx, _tc_client):
        key = _key(0)
        hit = [TransferChannelAddress(offset=0, size=PAGE)]
        _lookup(adapter, req_client, [key], hit)
        _lookup(adapter, req_client, [key], hit)

        first = _load(adapter, [key])[key]
        adapter.submit_unlock([key])
        req_client.p2p_unlock_objects.assert_not_called()

        second = _load(adapter, [key])[key]
        first.release()
        second.release()
        _wait_unlocks(req_client, 2)
        assert adapter.get_local_borrow_count() == 0
