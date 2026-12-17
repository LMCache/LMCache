# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the P2P L2 adapter (mocked P2P client + transfer channel)."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import cast
from unittest.mock import MagicMock, patch
import logging
import os
import queue
import select
import threading
import time

# Third Party
import msgspec
import pytest
import torch
import zmq

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelTransferResult,
)
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.l1_manager import create_l1_manager
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p_mod
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import (
    P2PL2Adapter,
    P2PL2AdapterConfig,
    PeerL2AdapterBase,
)
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.distributed.storage_controllers.prefetch_controller import (
    PrefetchController,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    BufferOnlyPrefetchPolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    L1ManagerDescriptor,
    L2AdapterDescriptor,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform.event_notifier import PipeNotifier
from lmcache.v1.transport.errors import (
    MPRequestError,
    MPServerUnavailableError,
)
from lmcache.v1.transport.futures import MessagingFuture

_LAYOUT = MemoryLayoutDesc(shapes=[], dtypes=[])
_STORE_LAYOUT = MemoryLayoutDesc(shapes=[torch.Size([10])], dtypes=[torch.uint8])
_PEER_BUFFERS = [
    TransferChannelAddress(offset=100, size=10),
    TransferChannelAddress(offset=200, size=10),
]
_NOT_RESERVED = TransferChannelAddress(offset=-1, size=0)


def _key(i: int) -> ObjectKey:
    return ObjectKey(chunk_hash=f"hash{i}".encode(), model_name="m", kv_rank=1)


class _FakeFuture:
    """Minimal MessagingFuture stand-in returning a value or raising."""

    def __init__(self, value=None, exc=None):
        self._value = value
        self._exc = exc

    def result(self, timeout=None):
        if self._exc is not None:
            raise self._exc
        return self._value

    def query(self) -> bool:
        return self._exc is None

    def add_done_callback(self, fn):
        fn(self)


class _PendingFuture:
    """MessagingFuture stand-in that the test completes explicitly."""

    def __init__(self) -> None:
        self._value = None
        self._exc: BaseException | None = None
        self._callbacks: list = []

    def result(self, timeout=None):
        if self._exc is not None:
            raise self._exc
        return self._value

    def add_done_callback(self, fn) -> None:
        self._callbacks.append(fn)

    def resolve(self, value=None, exc: BaseException | None = None) -> None:
        self._value, self._exc = value, exc
        for fn in self._callbacks:
            fn(self)


def _fd_ready(fd: int, timeout_s: float = 0.0) -> bool:
    """Return whether ``fd`` is readable within ``timeout_s``."""
    return bool(select.select([fd], [], [], timeout_s)[0])


def _drain(fd: int) -> None:
    """Consume every pending notification on ``fd``."""
    while _fd_ready(fd):
        os.read(fd, 4096)


def _answered(outcome) -> MessagingFuture:
    """A request future the peer already answered, with a value or a failure."""
    future: MessagingFuture = MessagingFuture()
    if isinstance(outcome, BaseException):
        future.set_exception(outcome)
    else:
        future.set_result(outcome)
    return future


def _store_objects(count: int) -> list[MagicMock]:
    """Local objects of ``_STORE_LAYOUT`` at distinct offsets."""
    objects = []
    for i in range(count):
        obj = MagicMock(shm_offset=1000 * (i + 1), shm_byte_length=10)
        obj.get_shapes.return_value = _STORE_LAYOUT.shapes
        obj.get_dtypes.return_value = _STORE_LAYOUT.dtypes
        objects.append(obj)
    return objects


def _store_fd_signaled(adapter: P2PL2Adapter) -> bool:
    """Whether the store event fd would wake the store loop right now."""
    readable, _, _ = select.select([adapter.get_store_event_fd()], [], [], 0)
    return bool(readable)


def _poll_store_result(adapter: P2PL2Adapter, task_id: int) -> L2StoreResult:
    """Poll the store path until ``task_id`` completes and return its result."""
    deadline = time.perf_counter() + 5
    while time.perf_counter() < deadline:
        completed = adapter.pop_completed_store_tasks()
        if task_id in completed:
            return completed[task_id]
        time.sleep(0.001)
    raise AssertionError("the store task did not complete")


def _lock_on_peer(
    adapter: P2PL2Adapter,
    req_client: MagicMock,
    keys: list[ObjectKey],
    sizes: list[int],
) -> None:
    """Look up and lock ``keys`` on the mocked peer, which holds each of them."""
    addresses = [
        TransferChannelAddress(offset=100 * (i + 1), size=size)
        for i, size in enumerate(sizes)
    ]
    req_client.p2p_lookup_and_lock.return_value = _FakeFuture(value=1)
    req_client.p2p_query_lookup_results.return_value = _FakeFuture(value=addresses)
    task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})
    bitmap = adapter.query_lookup_and_lock_result(task_id)
    assert bitmap is not None and bitmap.popcount() == len(keys)


def _poll_load_result(adapter: P2PL2Adapter, task_id: int) -> Bitmap:
    """Poll through connection setup and DMA until a load returns a bitmap."""
    deadline = time.perf_counter() + 5
    while time.perf_counter() < deadline:
        bitmap = adapter.query_load_result(task_id)
        if bitmap is not None:
            return bitmap
        time.sleep(0.001)
    raise AssertionError("the load task did not complete")


@contextmanager
def _adapter(
    lookup_timeout_s: float = 10.0,
    load_timeout_s: float = 10.0,
    write_enabled: bool = False,
    store_timeout_s: float = 10.0,
):
    req_client = MagicMock(spec=P2PClient)
    tc_ctx = MagicMock()
    tc_client = MagicMock()
    tc_ctx.get_transfer_channel_client.return_value = tc_client
    tc_ctx.get_transfer_channel_address.side_effect = lambda pairs: [
        TransferChannelAddress(offset=o, size=s) for o, s in pairs
    ]
    notifier = MagicMock()

    with (
        patch.object(
            p2p_mod,
            "P2PClient",
            return_value=req_client,
        ),
        patch.object(p2p_mod, "get_transfer_channel_context", return_value=tc_ctx),
        patch.object(p2p_mod, "PeriodicEventNotifier") as mock_pen,
    ):
        mock_pen.get.return_value = notifier
        config = P2PL2AdapterConfig(
            peer_mq_server_url="grpc://peer:9555",
            peer_transfer_channel_server_url="peer:7600",
            lookup_timeout_s=lookup_timeout_s,
            load_timeout_s=load_timeout_s,
            write_enabled=write_enabled,
            store_timeout_s=store_timeout_s,
        )
        adapter = P2PL2Adapter(config)
        try:
            yield adapter, req_client, tc_ctx, tc_client, notifier
        finally:
            adapter.close()


# ---------------------------------------------------------------------------
# Config + factory
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "endpoint", ["grpc://peer:9555", "peer:9555", "grpc+unix:///tmp/peer.sock"]
)
def test_config_from_dict_roundtrip(endpoint: str) -> None:
    config = P2PL2AdapterConfig.from_dict(
        {
            "type": "p2p",
            "peer_mq_server_url": endpoint,
            "peer_transfer_channel_server_url": "peer:7600",
            "lookup_timeout_s": 4,
            "load_timeout_s": 6,
            "write_enabled": True,
            "store_timeout_s": 3,
            "write_l1_usage_threshold": 0.5,
        }
    )
    assert config.peer_mq_server_url == endpoint
    assert config.peer_transfer_channel_server_url == "peer:7600"
    assert config.lookup_timeout_s == 4.0
    assert config.load_timeout_s == 6.0
    assert config.write_enabled is True
    assert config.store_timeout_s == 3.0
    assert config.write_l1_usage_threshold == 0.5


@pytest.mark.parametrize("endpoint", ["tcp://peer:9555", "http://peer:9555"])
def test_config_from_dict_rejects_non_grpc_scheme(endpoint: str) -> None:
    with pytest.raises(ValueError, match="Unsupported gRPC URL scheme"):
        P2PL2AdapterConfig.from_dict(
            {
                "peer_mq_server_url": endpoint,
                "peer_transfer_channel_server_url": "peer:7600",
            }
        )


def test_config_writes_are_off_by_default():
    config = P2PL2AdapterConfig.from_dict(
        {
            "type": "p2p",
            "peer_mq_server_url": "grpc://peer:9555",
            "peer_transfer_channel_server_url": "peer:7600",
        }
    )
    assert config.write_enabled is False


@pytest.mark.parametrize(
    "bad",
    [
        {"type": "p2p", "peer_transfer_channel_server_url": "peer:7600"},
        {"type": "p2p", "peer_mq_server_url": "grpc://peer:9555"},
        {
            "type": "p2p",
            "peer_mq_server_url": "grpc://peer:9555",
            "peer_transfer_channel_server_url": "peer:7600",
            "lookup_timeout_s": -1,
        },
        {
            "type": "p2p",
            "peer_mq_server_url": "grpc://peer:9555",
            "peer_transfer_channel_server_url": "peer:7600",
            "write_enabled": "yes",
        },
        {
            "type": "p2p",
            "peer_mq_server_url": "grpc://peer:9555",
            "peer_transfer_channel_server_url": "peer:7600",
            "store_timeout_s": 0,
        },
        {
            "type": "p2p",
            "peer_mq_server_url": "tcp://peer:5555",
            "peer_transfer_channel_server_url": "peer:7600",
            "write_l1_usage_threshold": 0,
        },
        {
            "type": "p2p",
            "peer_mq_server_url": "tcp://peer:5555",
            "peer_transfer_channel_server_url": "peer:7600",
            "write_l1_usage_threshold": 1.5,
        },
    ],
)
def test_config_from_dict_rejects_invalid(bad):
    with pytest.raises(ValueError):
        P2PL2AdapterConfig.from_dict(bad)


def test_factory_creates_adapter():
    # First Party
    from lmcache.v1.distributed.l2_adapters import create_l2_adapter

    with (
        patch.object(
            p2p_mod,
            "P2PClient",
            return_value=MagicMock(spec=P2PClient),
        ),
        patch.object(p2p_mod, "get_transfer_channel_context", return_value=MagicMock()),
        patch.object(p2p_mod, "PeriodicEventNotifier") as mock_pen,
    ):
        mock_pen.get.return_value = MagicMock()
        config = P2PL2AdapterConfig("grpc://peer:9555", "peer:7600")
        adapter = create_l2_adapter(config)
        assert isinstance(adapter, P2PL2Adapter)
        adapter.close()


def test_configured_peer_connects_when_context_becomes_available() -> None:
    """An adapter built before the context exists can load after it starts."""
    client = MagicMock(spec=P2PClient)
    keys = [_key(0)]
    client.p2p_lookup_and_lock.return_value = _FakeFuture(7)
    client.p2p_query_lookup_results.return_value = _FakeFuture(
        [TransferChannelAddress(offset=100, size=10)]
    )
    context = MagicMock()
    tc_client = context.get_transfer_channel_client.return_value
    tc_client.submit_read.return_value = 1
    with (
        patch.object(p2p_mod, "P2PClient", return_value=client),
        patch.object(p2p_mod, "PeriodicEventNotifier") as periodic,
        patch.object(p2p_mod, "get_transfer_channel_context") as get_context,
    ):
        periodic.get.return_value = MagicMock()
        get_context.side_effect = RuntimeError(
            "Transfer channel context not initialized."
        )
        adapter = P2PL2Adapter(P2PL2AdapterConfig("grpc://peer:9555", "peer:7600"))
        try:
            get_context.side_effect = None
            get_context.return_value = context
            lookup_task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})
            lookup_result = adapter.query_lookup_and_lock_result(lookup_task_id)
            assert lookup_result is not None and lookup_result.test(0)
            tc_client.query_status.return_value = TransferChannelTransferResult(
                finished=True, succeeded_mask=[True]
            )
            load = adapter.submit_load_task(
                keys, [MagicMock(shm_offset=0, shm_byte_length=10)]
            )
            assert _poll_load_result(adapter, load).test(0)
            tc_client.submit_read.assert_called_once()
        finally:
            adapter.close()
        context.remove_transfer_channel_client.assert_called_once_with("peer:7600")


def _load_once(adapter: P2PL2Adapter, client: MagicMock) -> int:
    """Have the peer report a hit for one key and return its load task id."""
    keys = [_key(0)]
    client.p2p_lookup_and_lock.return_value = _FakeFuture(7)
    client.p2p_query_lookup_results.return_value = _FakeFuture(
        [TransferChannelAddress(offset=100, size=10)]
    )
    lookup_task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})
    lookup_result = adapter.query_lookup_and_lock_result(lookup_task_id)
    assert lookup_result is not None and lookup_result.test(0)
    objects = cast(list[MemoryObj], [MagicMock(shm_offset=0, shm_byte_length=10)])
    return adapter.submit_load_task(keys, objects)


def assert_miss(adapter: P2PL2Adapter, task_id: int) -> None:
    """Assert that load task ``task_id`` finished as a miss for every key."""
    bitmap = _poll_load_result(adapter, task_id)
    assert bitmap.popcount() == 0


def test_failed_handshake_backs_off_and_reports_unhealthy() -> None:
    """Only a successful retry restores peer health and returns a load hit."""
    with (
        _adapter() as (adapter, client, context, tc_client, _notifier),
        patch.object(p2p_mod, "time", wraps=time) as peer_clock,
    ):
        peer_clock.monotonic.return_value = 0.0
        context.get_transfer_channel_client.side_effect = [
            TimeoutError("connect timed out"),
            tc_client,
        ]
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        assert adapter.report_status()["is_healthy"] is True
        assert_miss(adapter, _load_once(adapter, client))
        status = adapter.report_status()
        assert status["is_healthy"] is False
        assert status["handshake_failures"] == 1

        assert_miss(adapter, _load_once(adapter, client))
        assert context.get_transfer_channel_client.call_count == 1

        peer_clock.monotonic.return_value = 1.1
        result = _poll_load_result(adapter, _load_once(adapter, client))
        assert result is not None and result.test(0)
        assert adapter.report_status()["is_healthy"] is True


def test_long_handshake_failure_streak_keeps_backing_off() -> None:
    """After 1,025 consecutive failed handshakes the next failure still moves
    the retry deadline, so requests are not retried on every load."""
    clock = {"now": 0.0}

    def fail_handshake(url: str) -> None:
        raise TimeoutError("connect timed out")

    context = MagicMock()
    context.get_transfer_channel_client.side_effect = fail_handshake
    client = MagicMock(spec=P2PClient)

    with (
        patch.object(p2p_mod, "P2PClient", return_value=client),
        patch.object(p2p_mod, "PeriodicEventNotifier") as periodic,
        patch.object(p2p_mod, "get_transfer_channel_context", return_value=context),
        patch.object(p2p_mod.time, "monotonic", side_effect=lambda: clock["now"]),
    ):
        periodic.get.return_value = MagicMock()
        adapter = P2PL2Adapter(P2PL2AdapterConfig("grpc://peer:9555", "peer:7600"))
        try:
            for _ in range(1025):
                # Past the deadline set by the previous failure.
                clock["now"] += 60.0
                assert_miss(adapter, _load_once(adapter, client))
            assert adapter.report_status()["handshake_failures"] == 1025

            clock["now"] += 29.5
            assert_miss(adapter, _load_once(adapter, client))
            assert context.get_transfer_channel_client.call_count == 1025

            clock["now"] += 0.5
            assert_miss(adapter, _load_once(adapter, client))
            assert context.get_transfer_channel_client.call_count == 1026
            assert adapter.report_status()["handshake_failures"] == 1026
        finally:
            adapter.close()


@pytest.mark.parametrize("operation", ["load", "store"])
def test_status_does_not_wait_for_a_stalled_handshake(operation: str) -> None:
    """Report pending work during a handshake and the failure once it ends."""
    stalled = threading.Event()
    release = threading.Event()

    def stall_handshake(url: str) -> None:
        stalled.set()
        release.wait(timeout=30.0)
        raise TimeoutError("connect timed out")

    with (
        _adapter(write_enabled=operation == "store") as (adapter, client, context, *_),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        context.get_transfer_channel_client.side_effect = stall_handshake
        if operation == "store":
            reservation = MessagingFuture[list[TransferChannelAddress]]()
            client.p2p_reserve_write.return_value = reservation
            store_id = adapter.submit_store_task([_key(0)], _store_objects(1))
            callback = pool.submit(reservation.set_result, [_PEER_BUFFERS[0]])
        else:
            load = pool.submit(_load_once, adapter, client)
        try:
            assert stalled.wait(timeout=5.0)
            status = pool.submit(adapter.report_status).result(timeout=2.0)
            assert status["is_healthy"] is True
            assert status["handshake_failures"] == 0
            assert status["in_flight_stores"] == (1 if operation == "store" else 0)
            assert status["in_flight_loads"] == (1 if operation == "load" else 0)
            if operation == "store":
                callback.result(timeout=1)
            else:
                load.result(timeout=1)
        finally:
            release.set()
        if operation == "store":
            assert not _poll_store_result(adapter, store_id).is_successful()
        else:
            assert_miss(adapter, load.result())
        status = adapter.report_status()
        assert status["is_healthy"] is False
        assert status["handshake_failures"] == 1
        assert status["in_flight_stores"] == 0


@pytest.mark.parametrize("first", ["load", "store"])
@pytest.mark.parametrize("succeeds", [True, False], ids=["connected", "failed"])
def test_shared_connect_keeps_rpc_and_controller_threads_free(
    first: str, succeeds: bool
) -> None:
    """Both paths share one attempt without blocking a subsequent lookup."""
    started = threading.Event()
    release = threading.Event()
    with (
        _adapter(write_enabled=True) as (adapter, peer, context, transfer, _),
        ThreadPoolExecutor(max_workers=1) as receiver,
        ThreadPoolExecutor(max_workers=1) as prefetch,
    ):

        def connect(url: str) -> MagicMock:
            started.set()
            release.wait(10)
            if not succeeds:
                raise TimeoutError("shared handshake timed out")
            return transfer

        context.get_transfer_channel_client.side_effect = connect
        transfer.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        peer.p2p_finish_write.return_value = _answered([True])
        reservation = MessagingFuture[list[TransferChannelAddress]]()
        peer.p2p_reserve_write.return_value = reservation
        store = adapter.submit_store_task([_key(1)], _store_objects(1))
        try:
            if first == "load":
                load = prefetch.submit(_load_once, adapter, peer)
                assert started.wait(2)
            callback = receiver.submit(reservation.set_result, [_PEER_BUFFERS[0]])
            if first == "store":
                assert started.wait(2)
                load = prefetch.submit(_load_once, adapter, peer)
            callback.result(timeout=1)
            task = load.result(timeout=1)
            ack = MessagingFuture[int]()
            peer.p2p_lookup_and_lock.return_value = ack
            lookup = adapter.submit_lookup_and_lock_task([_key(2)], {0: _LAYOUT})
            receiver.submit(ack.set_result, 42).result(timeout=1)
            hits = adapter.query_lookup_and_lock_result(lookup)
            assert hits is not None and hits.test(0)
            assert prefetch.submit(adapter.query_load_result, task).result(1) is None
            assert receiver.submit(adapter.pop_completed_store_tasks).result(1) == {}
            context.get_transfer_channel_client.assert_called_once()
            transfer.submit_write.assert_not_called()
            transfer.submit_read.assert_not_called()
        finally:
            release.set()
        if not succeeds:
            assert_miss(adapter, task)
            assert not _poll_store_result(adapter, store).is_successful()
            assert adapter.report_status()["handshake_failures"] == 1
            context.get_transfer_channel_client.assert_called_once()
            peer.p2p_finish_write.assert_called_once_with([_key(1)], [False])
            transfer.submit_write.assert_not_called()
            transfer.submit_read.assert_not_called()
            return
        assert _poll_load_result(adapter, task).test(0)
        assert _poll_store_result(adapter, store).is_successful()
        transfer.submit_write.assert_called_once()
        transfer.submit_read.assert_called_once()
        context.get_transfer_channel_client.assert_called_once()
        # On a warm connection, no poll is needed to start either transfer.
        _load_once(adapter, peer)
        adapter.submit_store_task([_key(3)], _store_objects(1))
        assert transfer.submit_read.call_count == transfer.submit_write.call_count == 2


@pytest.mark.parametrize("closing", [False, True], ids=["timeout", "close"])
def test_unsubmitted_transfers_never_start_after_cleanup(closing: bool) -> None:
    """A late connection cannot resurrect expired or closed tasks."""
    started, release, discarded = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )
    with (
        _adapter(write_enabled=True, load_timeout_s=1, store_timeout_s=1) as (
            adapter,
            peer,
            context,
            transfer,
            _,
        ),
        patch.object(p2p_mod, "time", wraps=time) as clock,
        ThreadPoolExecutor(max_workers=2) as pool,
    ):

        def connect(url: str) -> MagicMock:
            started.set()
            release.wait(10)
            return transfer

        def discard(
            keys: list[ObjectKey], flags: list[bool]
        ) -> MessagingFuture[list[bool]]:
            discarded.set()
            return _answered([False])

        context.get_transfer_channel_client.side_effect = connect
        peer.p2p_reserve_write.return_value = _answered(
            [_PEER_BUFFERS[0], _NOT_RESERVED]
        )
        peer.p2p_finish_write.side_effect = discard
        clock.monotonic.return_value = 0.0
        try:
            submit = pool.submit(
                adapter.submit_store_task, [_key(1), _key(2)], _store_objects(2)
            )
            assert started.wait(2)
            store = submit.result(timeout=1)
            load = pool.submit(_load_once, adapter, peer).result(timeout=1)
            if closing:
                close = pool.submit(adapter.close)
            else:
                clock.monotonic.return_value = 2.0
                assert_miss(adapter, load)
                assert not _poll_store_result(adapter, store).is_successful()
            assert discarded.wait(2)
            assert adapter.report_status()["quarantined_bytes"] == 0
        finally:
            release.set()
        if closing:
            close.result(timeout=2)
        adapter.close()
        context.remove_transfer_channel_client.assert_called_once_with("peer:7600")
        peer.p2p_finish_write.assert_called_once_with([_key(1)], [False])
        transfer.submit_write.assert_not_called()
        transfer.submit_read.assert_not_called()
        assert adapter.report_status()["in_flight_stores"] == 0
        assert adapter.report_status()["in_flight_loads"] == 0


def test_failed_attempt_is_not_replaced_for_an_unpolled_store() -> None:
    """A later successful retry must not write a previous attempt's reservation."""
    with (
        _adapter(write_enabled=True) as (adapter, peer, context, transfer, _),
        patch.object(p2p_mod, "time", wraps=time) as clock,
    ):
        clock.monotonic.return_value = 0.0
        context.get_transfer_channel_client.side_effect = [TimeoutError(), transfer]
        peer.p2p_reserve_write.return_value = _answered([_PEER_BUFFERS[0]])
        store = adapter.submit_store_task([_key(1)], _store_objects(1))
        assert_miss(adapter, _load_once(adapter, peer))
        clock.monotonic.return_value = 2.0
        transfer.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        assert _poll_load_result(adapter, _load_once(adapter, peer)).test(0)
        assert not _poll_store_result(adapter, store).is_successful()
        peer.p2p_finish_write.assert_called_once_with([_key(1)], [False])
        transfer.submit_write.assert_not_called()


def test_reservation_arriving_during_close_is_returned_once() -> None:
    """The RPC client is still usable while close drains the last handshake."""
    started = threading.Event()
    release = threading.Event()
    returning = threading.Event()
    with (
        _adapter(write_enabled=True) as (adapter, peer, context, transfer, _),
        ThreadPoolExecutor(max_workers=1) as pool,
    ):

        def connect(url: str) -> MagicMock:
            started.set()
            release.wait(10)
            return transfer

        context.get_transfer_channel_client.side_effect = connect
        pending = MessagingFuture[list[TransferChannelAddress]]()
        peer.p2p_reserve_write.side_effect = [_answered([_PEER_BUFFERS[0]]), pending]
        peer.p2p_finish_write.side_effect = lambda *_: returning.set()
        try:
            adapter.submit_store_task([_key(1)], _store_objects(1))
            adapter.submit_store_task([_key(2)], _store_objects(1))
            assert started.wait(2)
            close = pool.submit(adapter.close)
            assert returning.wait(2)
            pending.set_result([_PEER_BUFFERS[1]])
        finally:
            release.set()
        close.result(timeout=2)
        assert [c.args for c in peer.p2p_finish_write.call_args_list] == [
            ([_key(1)], [False]),
            ([_key(2)], [False]),
        ]
        transfer.submit_write.assert_not_called()


@pytest.mark.parametrize("operation", ["load", "store"])
def test_transfer_refused_before_dma_is_terminal(operation: str) -> None:
    """A rejected submit is not retried and has no outstanding DMA."""
    with _adapter(write_enabled=True) as (adapter, peer, context, transfer, _):
        if operation == "load":
            transfer.submit_read.side_effect = RuntimeError("read rejected")
            task = _load_once(adapter, peer)
            assert_miss(adapter, task)
            assert adapter.query_load_result(task) is None
            transfer.submit_read.assert_called_once()
            assert adapter.report_status()["quarantined_bytes"] == 0
        else:
            transfer.submit_write.side_effect = RuntimeError("write rejected")
            peer.p2p_reserve_write.return_value = _answered([_PEER_BUFFERS[0]])
            task = adapter.submit_store_task([_key(1)], _store_objects(1))
            assert not _poll_store_result(adapter, task).is_successful()
            assert adapter.pop_completed_store_tasks() == {}
            transfer.submit_write.assert_called_once()
            peer.p2p_finish_write.assert_called_once_with([_key(1)], [False])
        assert adapter.report_status()["handshake_failures"] == 0
        context.get_transfer_channel_client.assert_called_once()


def test_local_startup_failure_returns_buffers_without_peer_backoff() -> None:
    """Missing local context must not poison the first dial after startup."""
    with _adapter(write_enabled=True) as (adapter, peer, context, transfer, _):
        peer.p2p_reserve_write.return_value = _answered([_PEER_BUFFERS[0]])
        with patch.object(
            p2p_mod, "get_transfer_channel_context", side_effect=RuntimeError
        ):
            store = adapter.submit_store_task([_key(1)], _store_objects(1))
            assert not _poll_store_result(adapter, store).is_successful()
        peer.p2p_finish_write.assert_called_once_with([_key(1)], [False])
        assert adapter.report_status()["is_healthy"]
        transfer.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        assert _poll_load_result(adapter, _load_once(adapter, peer)).test(0)
        context.get_transfer_channel_client.assert_called_once()


def test_store_status_error_does_not_retry_or_recycle_a_live_target() -> None:
    """With unknown DMA progress, leave the remote buffer to its write TTL."""
    with _adapter(write_enabled=True) as (adapter, peer, _, transfer, _):
        peer.p2p_reserve_write.return_value = _answered([_PEER_BUFFERS[0]])
        transfer.query_status.side_effect = RuntimeError("unknown engine status")
        task = adapter.submit_store_task([_key(1)], _store_objects(1))
        assert not _poll_store_result(adapter, task).is_successful()
        assert adapter.pop_completed_store_tasks() == {}
        adapter.close()
        transfer.submit_write.assert_called_once()
        transfer.query_status.assert_called_once()
        peer.p2p_finish_write.assert_not_called()


def test_same_endpoint_shares_connect_and_last_close_releases_client() -> None:
    """A configured and a discovered adapter may refer to the same URL."""
    with _adapter() as (one, peer, context, transfer, _):
        two = P2PL2Adapter(P2PL2AdapterConfig("grpc://peer:9555", "peer:7600"))
        try:
            transfer.query_status.return_value = TransferChannelTransferResult(
                finished=True, succeeded_mask=[True]
            )
            first = _load_once(one, peer)
            second = _load_once(two, peer)
            assert _poll_load_result(one, first).test(0)
            one.close()
            context.remove_transfer_channel_client.assert_not_called()
            assert _poll_load_result(two, second).test(0)
            context.get_transfer_channel_client.assert_called_once()
        finally:
            two.close()
        context.remove_transfer_channel_client.assert_called_once_with("peer:7600")


def test_peer_replacement_refreshes_shared_client_after_live_read() -> None:
    """A restarted peer must not inherit stale remote registration or cancel DMA."""
    with _adapter() as (configured, peer, context, old, _):
        config = P2PL2AdapterConfig("grpc://peer:9555", "peer:7600")
        discovered = P2PL2Adapter(config)
        done = TransferChannelTransferResult(finished=True, succeeded_mask=[True])
        old.query_status.return_value = done
        try:
            assert _poll_load_result(configured, _load_once(configured, peer)).test(0)
            active = _load_once(configured, peer)
        finally:
            discovered.close()
        replacement = P2PL2Adapter(config)
        try:
            fresh = MagicMock()
            fresh.query_status.return_value = done
            context.get_transfer_channel_client.return_value = fresh
            assert_miss(replacement, _load_once(replacement, peer))
            context.remove_transfer_channel_client.assert_not_called()
            assert _poll_load_result(configured, active).test(0)
            assert _poll_load_result(replacement, _load_once(replacement, peer)).test(0)
            context.remove_transfer_channel_client.assert_called_once_with("peer:7600")
            fresh.submit_read.assert_called_once()
            assert old.submit_read.call_count == 2
        finally:
            replacement.close()


def test_failed_transport_can_reconnect_without_rebuilding_adapter() -> None:
    """A terminal transport failure must not cache a dead registration forever."""
    with _adapter() as (adapter, peer, context, old, _):
        old.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[False]
        )
        assert_miss(adapter, _load_once(adapter, peer))
        fresh = MagicMock()
        fresh.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        context.get_transfer_channel_client.return_value = fresh
        assert _poll_load_result(adapter, _load_once(adapter, peer)).test(0)
        context.remove_transfer_channel_client.assert_called_once_with("peer:7600")
        fresh.submit_read.assert_called_once()


def test_reconnect_retries_failed_removal_before_dialing() -> None:
    """Refused teardown must not hand the stale client to a new task."""
    with (
        _adapter() as (adapter, peer, context, old, _),
        patch.object(p2p_mod, "time", wraps=time) as clock,
    ):
        clock.monotonic.return_value = 0.0
        old.query_status.side_effect = RuntimeError("unknown DMA status")
        assert_miss(adapter, _load_once(adapter, peer))
        context.remove_transfer_channel_client.side_effect = [
            RuntimeError("still running"),
            None,
            None,
        ]
        assert_miss(adapter, _load_once(adapter, peer))
        assert_miss(adapter, _load_once(adapter, peer))
        context.remove_transfer_channel_client.assert_called_once()
        context.get_transfer_channel_client.assert_called_once()
        clock.monotonic.return_value = 2.0
        fresh = MagicMock(remote_registration_id="new")
        fresh.query_status.return_value = TransferChannelTransferResult(True, [True])
        context.get_transfer_channel_client.return_value = fresh
        assert _poll_load_result(adapter, _load_once(adapter, peer)).test(0)
        assert context.remove_transfer_channel_client.call_count == 2
        fresh.submit_read.assert_called_once()


def test_failed_last_close_cannot_lend_a_partially_closed_client() -> None:
    """A new owner must retry cleanup instead of submitting to a damaged client."""
    with _adapter() as (adapter, peer, context, old, _):
        old.query_status.return_value = TransferChannelTransferResult(True, [True])
        assert _poll_load_result(adapter, _load_once(adapter, peer)).test(0)
        context.remove_transfer_channel_client.side_effect = RuntimeError("busy")
        with pytest.raises(RuntimeError, match="busy"):
            adapter.close()
        replacement = P2PL2Adapter(P2PL2AdapterConfig("grpc://peer:9555", "peer:7600"))
        try:
            assert_miss(replacement, _load_once(replacement, peer))
            old.submit_read.assert_called_once()
        finally:
            context.remove_transfer_channel_client.side_effect = None
            replacement.close()
        adapter.close()


@pytest.mark.parametrize("cleanup", ["close", "late", "commit"])
def test_write_completion_targets_granting_registration(cleanup: str) -> None:
    """Even when no DMA is polled, a discard must identify the original grant."""
    keys = [_key(0)]
    grant = TransferChannelAddress(100, 10, registration_id="original")
    with (
        _adapter(write_enabled=True) as (adapter, peer, context, transfer, _),
        patch.object(p2p_mod, "time", wraps=time) as clock,
    ):
        clock.monotonic.return_value = 0.0
        reserve: MessagingFuture = MessagingFuture()
        peer.p2p_reserve_write.return_value = reserve
        peer.p2p_finish_write.return_value = _answered([True])
        transfer.remote_registration_id = "original"
        transfer.query_status.return_value = TransferChannelTransferResult(True, [True])
        task = adapter.submit_store_task(keys, _store_objects(1))
        if cleanup == "late":
            clock.monotonic.return_value = 1000.0
            assert not _poll_store_result(adapter, task).is_successful()
            reserve.set_result([grant])
        elif cleanup == "close":
            dial = threading.Event()
            context.get_transfer_channel_client.side_effect = lambda url: (
                dial.wait(2) and transfer
            )
            try:
                reserve.set_result([grant])
            finally:
                dial.set()
            adapter.close()
        else:
            reserve.set_result([grant])
            assert _poll_store_result(adapter, task).is_successful()
        peer.p2p_finish_write.assert_called_once_with(
            keys, [cleanup == "commit"], "original"
        )


@pytest.mark.parametrize("operation", ["load", "store"])
def test_restart_between_grant_and_handshake_rejects_stale_offsets(
    operation: str,
) -> None:
    """An offset granted by the old process cannot address the new process."""
    keys = [_key(1)]
    old = TransferChannelAddress(100, 10, registration_id="old")
    with _adapter(write_enabled=True) as (adapter, peer, _, transfer, _):
        transfer.remote_registration_id = "new"
        transfer.query_status.return_value = TransferChannelTransferResult(True, [True])
        if operation == "load":
            peer.p2p_lookup_and_lock.return_value = _answered(1)
            peer.p2p_query_lookup_results.return_value = _answered([old])
            lookup = adapter.submit_lookup_and_lock_task(keys, {0: _STORE_LAYOUT})
            result = adapter.query_lookup_and_lock_result(lookup)
            assert result is not None and result.test(0)
            assert_miss(adapter, adapter.submit_load_task(keys, _store_objects(1)))
        else:
            peer.p2p_reserve_write.return_value = _answered([old])
            peer.p2p_finish_write.return_value = _answered([True])
            store = adapter.submit_store_task(keys, _store_objects(1))
            assert not _poll_store_result(adapter, store).is_successful()
        transfer.submit_read.assert_not_called()
        transfer.submit_write.assert_not_called()
        peer.p2p_finish_write.assert_not_called()
        assert adapter.report_status()["quarantined_bytes"] == 0


@pytest.mark.parametrize(
    "handshake_error",
    [TimeoutError("connect timed out"), OSError("connection refused")],
    ids=["timeout", "oserror"],
)
def test_failed_handshake_is_a_miss_not_an_error(handshake_error: Exception) -> None:
    """A load whose handshake fails finishes as a miss instead of raising."""
    context = MagicMock()
    context.get_transfer_channel_client.side_effect = handshake_error
    client = MagicMock(spec=P2PClient)

    with (
        patch.object(p2p_mod, "P2PClient", return_value=client),
        patch.object(p2p_mod, "PeriodicEventNotifier") as periodic,
        patch.object(p2p_mod, "get_transfer_channel_context", return_value=context),
    ):
        periodic.get.return_value = MagicMock()
        adapter = P2PL2Adapter(P2PL2AdapterConfig("grpc://peer:9555", "peer:7600"))
        try:
            assert_miss(adapter, _load_once(adapter, client))
            # The lookup hit, so the key stays locked until the load result
            # is read; the read itself is never submitted.
            client.p2p_query_lookup_results.assert_called_once()
        finally:
            adapter.close()


@pytest.mark.parametrize(
    "error_type", [TimeoutError, RuntimeError, msgspec.ValidationError]
)
def test_handshake_failure_and_backoff_preserve_l1_and_healthy_peer_hits(
    error_type: type[Exception],
) -> None:
    """Keep the L1 and healthy peer prefix and release the failed peer's lock
    on both the first handshake failure and a subsequent backed-off load."""
    local, healthy, down = _key(0), _key(1), _key(2)
    keys = [local, healthy, down]
    hit = TransferChannelAddress(offset=100, size=204_800)
    miss = TransferChannelAddress(offset=-1, size=0)
    down_peer = MagicMock(spec=P2PClient)
    down_peer.p2p_lookup_and_lock.return_value = _FakeFuture(7)
    down_peer.p2p_query_lookup_results.return_value = _FakeFuture([miss, miss, hit])
    healthy_peer = MagicMock(spec=P2PClient)
    healthy_peer.p2p_lookup_and_lock.return_value = _FakeFuture(8)
    healthy_peer.p2p_query_lookup_results.return_value = _FakeFuture([miss, hit, miss])

    context = MagicMock()
    healthy_tc_client = MagicMock()
    healthy_tc_client.submit_read.return_value = 55
    healthy_tc_client.query_status.return_value = TransferChannelTransferResult(
        finished=True, succeeded_mask=[True]
    )

    def handshake(url: str) -> MagicMock:
        if url == "healthy:7600":
            return healthy_tc_client
        raise error_type("peer handshake failed")

    context.get_transfer_channel_client.side_effect = handshake
    l1_config = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(size_in_bytes=1 << 20, use_lazy=False)
    )
    l1_manager = create_l1_manager(l1_config)

    # The real periodic notifier is left in place: its wakeups are what make
    # the prefetch loop poll the adapters.
    with (
        patch.object(p2p_mod, "P2PClient", side_effect=[down_peer, healthy_peer]),
        patch.object(p2p_mod, "get_transfer_channel_context", return_value=context),
        patch.object(p2p_mod, "time", wraps=time) as peer_clock,
    ):
        # Keep both loads inside the same backoff window without freezing
        # the controller's own clock or its wait timeout.
        peer_clock.monotonic.return_value = 100.0
        # The failing peer is the first adapter, so its failure precedes the
        # healthy peer's load in the prefetch loop.
        adapter_configs = [
            P2PL2AdapterConfig(f"grpc://{name}:9555", f"{name}:7600")
            for name in ["down", "healthy"]
        ]
        adapters: list[L2AdapterInterface] = [
            P2PL2Adapter(config) for config in adapter_configs
        ]
        ctrl = PrefetchController(
            l1_managers=[l1_manager],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=l1_config)],
            l2_adapters=adapters,
            adapter_descriptors=[
                L2AdapterDescriptor(index=index, config=config)
                for index, config in enumerate(adapter_configs)
            ],
            policy=BufferOnlyPrefetchPolicy(),
        )
        try:
            ctrl.start()
            layout = MemoryLayoutDesc(
                shapes=[torch.Size([100, 2, 512])], dtypes=[torch.bfloat16]
            )
            written = l1_manager.reserve_write(
                [local], is_temporary=[False], layout_desc=layout
            )
            assert written[local][0] == L1Error.SUCCESS
            l1_manager.finish_write([local])
            for attempt in (1, 2):
                request_id = ctrl.submit_prefetch_request(
                    PrefetchTaskSpec(
                        key_groups=[
                            GroupedObjectKeys(
                                keys=keys, object_group_id=0, layout_desc=layout
                            )
                        ],
                    )
                )
                assert ctrl.wait_prefetch_result(request_id, timeout=5.0)
                result = ctrl.query_prefetch_result(request_id)
                assert result is not None
                assert result.found_cells is not None
                assert result.found_cells[0].get_indices_list() == [0, 1, 2]
                assert result.hit_cells[0].get_indices_list() == [0, 1]
                assert result.l1_hit_cells[0].get_indices_list() == [0]
                assert result.l2_hit_cells[0].get_indices_list() == [1]
                assert down_peer.p2p_unlock_objects.call_count == attempt
                down_peer.p2p_unlock_objects.assert_called_with([down])
                assert l1_manager.get_staging_memory_usage() == 0
                # Buffer-only retention makes the next request read the
                # healthy key from the peer again, not from the first load.
                l1_manager.finish_read([local, healthy])

            # The failing peer is attempted once only: the second request was
            # backed off. The healthy peer's client is reused.
            handshakes = context.get_transfer_channel_client.call_args_list
            assert sorted(c.args[0] for c in handshakes) == [
                "down:7600",
                "healthy:7600",
            ]
            assert healthy_tc_client.submit_read.call_count == 2
            # The failing peer is still looked up during the backoff window.
            assert down_peer.p2p_lookup_and_lock.call_count == 2
        finally:
            ctrl.stop()
            for adapter in adapters:
                adapter.close()
            l1_manager.close()


def test_slow_peer_does_not_stall_another_peer_or_quarantine_a_hit() -> None:
    """A stalled second handshake must not strand the first peer's DMA."""
    local, healthy, down = [_key(i) for i in range(3)]
    layout = MemoryLayoutDesc(shapes=[torch.Size([256])], dtypes=[torch.uint8])
    l1 = _make_cpu_l1_manager(total_bytes=4096)
    l1.reserve_write([local], [False], layout)
    l1.finish_write([local])
    hit = TransferChannelAddress(offset=256, size=256)
    peers = [MagicMock(spec=P2PClient), MagicMock(spec=P2PClient)]
    for i, peer in enumerate(peers):
        peer.p2p_lookup_and_lock.return_value = _answered(i)
        addresses = [_NOT_RESERVED] * 3
        addresses[i + 1] = hit
        peer.p2p_query_lookup_results.return_value = _answered(addresses)

    stalled = threading.Event()
    release = threading.Event()
    polled = threading.Event()
    transfer = MagicMock()

    def status(task_id: int) -> TransferChannelTransferResult:
        polled.set()
        return TransferChannelTransferResult(finished=True, succeeded_mask=[True])

    def connect(url: str) -> MagicMock:
        if url == "healthy:7600":
            return transfer
        stalled.set()
        release.wait(10)
        raise TimeoutError("down")

    transfer.submit_read.return_value = 1
    transfer.query_status.side_effect = status
    context = MagicMock()
    context.get_transfer_channel_client.side_effect = connect
    configs = [
        P2PL2AdapterConfig(f"grpc://{name}:9555", f"{name}:7600", load_timeout_s=1)
        for name in ("healthy", "down")
    ]
    with (
        patch.object(p2p_mod, "P2PClient", side_effect=peers),
        patch.object(p2p_mod, "get_transfer_channel_context", return_value=context),
        patch.object(p2p_mod, "time", wraps=time) as clock,
    ):
        clock.monotonic.return_value = 0.0
        adapters: list[L2AdapterInterface] = [P2PL2Adapter(c) for c in configs]
        ctrl = PrefetchController(
            l1_managers=[l1],
            l1_manager_descriptors=[L1ManagerDescriptor(index=0, config=l1.config)],
            l2_adapters=adapters,
            adapter_descriptors=[
                L2AdapterDescriptor(index=i, config=c) for i, c in enumerate(configs)
            ],
            policy=BufferOnlyPrefetchPolicy(),
        )
        ctrl.start()
        try:
            rid = ctrl.submit_prefetch_request(
                PrefetchTaskSpec(
                    key_groups=[
                        GroupedObjectKeys(
                            keys=[local, healthy, down],
                            object_group_id=0,
                            layout_desc=layout,
                        )
                    ]
                )
            )
            assert stalled.wait(2)
            assert polled.wait(2), "the healthy peer must be polled during connect"
            # A different request must finish on the same loop before the
            # stalled peer's deadline advances, not just make partial progress.
            other = _key(3)
            peers[0].p2p_query_lookup_results.return_value = _answered([hit])
            peers[1].p2p_query_lookup_results.return_value = _answered([_NOT_RESERVED])
            independent = ctrl.submit_prefetch_request(
                PrefetchTaskSpec(
                    key_groups=[
                        GroupedObjectKeys(
                            keys=[other], object_group_id=0, layout_desc=layout
                        )
                    ]
                )
            )
            assert ctrl.wait_prefetch_result(independent, timeout=2)
            other_result = ctrl.query_prefetch_result(independent)
            assert other_result is not None
            assert other_result.l2_hit_cells[0].get_indices_list() == [0]
            l1.finish_read([other])
            clock.monotonic.return_value = 2.0
            assert ctrl.wait_prefetch_result(rid, timeout=2)
            result = ctrl.query_prefetch_result(rid)
            assert result is not None
            assert result.l1_hit_cells[0].get_indices_list() == [0]
            assert result.l2_hit_cells[0].get_indices_list() == [1]
            peers[1].p2p_unlock_objects.assert_called_once_with([down])
            assert l1.get_staging_memory_usage() == 0
            assert l1.get_quarantined_memory_usage() == 0
            l1.finish_read([local, healthy])
        finally:
            release.set()
            ctrl.stop()
            for adapter in adapters:
                adapter.close()
            l1.close()


def test_missing_periodic_notifier_unwinds_before_the_region_hook() -> None:
    """If the notifier singleton is unavailable, construction fails before the
    region hook runs and releases the RPC client and fds."""
    client = MagicMock(spec=P2PClient)
    events = [MagicMock() for _ in range(3)]
    context = MagicMock()
    with (
        patch.object(p2p_mod, "P2PClient", return_value=client),
        patch.object(p2p_mod, "create_event_notifier", side_effect=events),
        patch.object(p2p_mod, "PeriodicEventNotifier") as periodic,
        patch.object(p2p_mod, "get_transfer_channel_context", return_value=context),
    ):
        periodic.get.return_value = None
        with pytest.raises(RuntimeError, match="PeriodicEventNotifier"):
            P2PL2Adapter(P2PL2AdapterConfig("grpc://peer:9555", "peer:7600"))
    client.close.assert_called_once()
    for event in events:
        event.close.assert_called_once()
    context.get_transfer_channel_client.assert_not_called()


def test_close_after_notifier_shutdown_skips_the_stale_notifier() -> None:
    """Once the notifier is shut down, close does not use the handle saved at
    registration, which would point at freed native memory."""
    stale = MagicMock()
    with (
        patch.object(p2p_mod, "P2PClient", return_value=MagicMock(spec=P2PClient)),
        patch.object(p2p_mod, "get_transfer_channel_context", return_value=MagicMock()),
        patch.object(p2p_mod, "PeriodicEventNotifier") as periodic,
    ):
        periodic.get.return_value = stale
        adapter = P2PL2Adapter(P2PL2AdapterConfig("grpc://peer:9555", "peer:7600"))
        assert stale.register_fd.called
        periodic.get.return_value = None

        adapter.close()

    stale.unregister_fd.assert_not_called()


# ---------------------------------------------------------------------------
# Base-class contract through a minimal subclass
# ---------------------------------------------------------------------------


class _RecordingPeerAdapter(PeerL2AdapterBase):
    """The smallest lender-shaped subclass: records the hook calls."""

    def __init__(self, config: P2PL2AdapterConfig, log: list[str]) -> None:
        self.log = log
        super().__init__(config)

    def _register_peer_region(self) -> None:
        # The RPC client and the base's own state exist before the hook runs.
        self.log.append(f"register:{self._req_client is not None}")
        self.log.append(f"open:{not self._closed}")

    def _unregister_peer_region(self) -> None:
        self.log.append("unregister")

    def submit_load_task(self, keys, objects):
        raise NotImplementedError

    def query_load_result(self, task_id):
        raise NotImplementedError

    def get_memory_tags(self) -> MemoryTags:
        return MemoryTags(MemorySegment.DRAM, MemoryResidency.REMOTE)

    def _process_lookup_result(self, keys, addresses, started_at) -> Bitmap:
        self.log.append(f"lookup:{len(keys)}")
        bitmap = Bitmap(len(keys))
        for i, address in enumerate(addresses):
            if address.is_valid():
                bitmap.set(i)
        return bitmap


def test_base_contract_hook_order_and_one_lookup_result_per_lookup() -> None:
    """The base constructs RPC resources, runs the region hook once, hands each
    completed lookup to _process_lookup_result exactly once, reports the
    status keys the L2 interface requires, and unregisters the region before
    closing the RPC client."""
    log: list[str] = []
    req_client = MagicMock(spec=P2PClient)
    req_client.close.side_effect = lambda: log.append("rpc-closed")
    req_client.p2p_lookup_and_lock.return_value = _FakeFuture(9)
    with (
        patch.object(p2p_mod, "P2PClient", return_value=req_client),
        patch.object(p2p_mod, "PeriodicEventNotifier") as periodic,
    ):
        periodic.get.return_value = MagicMock()
        adapter = _RecordingPeerAdapter(
            P2PL2AdapterConfig("grpc://peer:9555", "peer:7600", lookup_timeout_s=10.0),
            log,
        )
        assert log == ["register:True", "open:True"]
        assert adapter.report_status()["is_healthy"] is True

        keys = [_key(0), _key(1)]
        # The query chained from the lookup acknowledgement finds no result yet.
        req_client.p2p_query_lookup_results.return_value = _FakeFuture(None)
        task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})
        assert adapter.query_lookup_and_lock_result(task_id) is None
        req_client.p2p_query_lookup_results.return_value = _FakeFuture(
            [TransferChannelAddress(0, 8), TransferChannelAddress(-1, 0)]
        )
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None and bitmap.test(0) and not bitmap.test(1)
        # The task is forgotten: a second query of the same id is not a result.
        assert adapter.query_lookup_and_lock_result(task_id) is None
        assert log == ["register:True", "open:True", "lookup:2"]

        adapter.close()
        adapter.close()
        assert log[2:] == ["lookup:2", "unregister", "rpc-closed"]


# ---------------------------------------------------------------------------
# Event fds + notifier registration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("write_enabled", [False, True])
def test_event_fds_are_distinct_and_registered(write_enabled: bool) -> None:
    """The poller reads the pipe while the periodic notifier writes to it."""
    events = [PipeNotifier() for _ in range(3)]
    with (
        patch.object(p2p_mod, "create_event_notifier", side_effect=events),
        _adapter(write_enabled=write_enabled) as (adapter, _mq, _tc_ctx, _tc, notifier),
    ):
        store_fd = adapter.get_store_event_fd()
        fds = {
            store_fd,
            adapter.get_lookup_and_lock_event_fd(),
            adapter.get_load_event_fd(),
        }
        assert fds == {event.fileno() for event in events}
        expected = {
            event.notify_fileno()
            for event in events
            if write_enabled or event.fileno() != store_fd
        }
        registered = {c.args[0] for c in notifier.register_fd.call_args_list}
        assert registered == expected

        adapter.close()
        unregistered = {c.args[0] for c in notifier.unregister_fd.call_args_list}
        assert unregistered == expected


def test_memory_tags_are_remote_dram():
    with _adapter() as (adapter, _mq, _tc_ctx, _tc, _notifier):
        assert adapter.get_memory_tags() == MemoryTags(
            MemorySegment.DRAM, MemoryResidency.REMOTE
        )


# ---------------------------------------------------------------------------
# Lookup
# ---------------------------------------------------------------------------


def test_lookup_forwards_group_layout_descs_and_returns_addresses():
    keys = [_key(0), _key(1), _key(2)]
    addresses = [
        TransferChannelAddress(offset=100, size=10),
        TransferChannelAddress(offset=200, size=20),
        TransferChannelAddress(offset=-1, size=0),  # not found on peer
    ]
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        req_client.p2p_lookup_and_lock.return_value = _FakeFuture(value=42)
        req_client.p2p_query_lookup_results.return_value = _FakeFuture(value=addresses)

        group_layout_descs = {0: _LAYOUT}
        task_id = adapter.submit_lookup_and_lock_task(keys, group_layout_descs)

        # The real group_layout_descs dict is forwarded into the lookup
        # payload.
        req_client.p2p_lookup_and_lock.assert_called_once_with(keys, group_layout_descs)
        assert req_client.p2p_lookup_and_lock.call_args.args[1] is group_layout_descs

        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None
        assert bitmap.test(0) is True
        assert bitmap.test(1) is True
        assert bitmap.test(2) is False

        # Valid addresses are stashed by key for the load phase.
        assert adapter._remote_addresses[keys[0]] == addresses[0]
        assert adapter._remote_addresses[keys[1]] == addresses[1]
        assert keys[2] not in adapter._remote_addresses


def test_lookup_query_not_ready_then_ready():
    keys = [_key(0)]
    addresses = [TransferChannelAddress(offset=100, size=10)]
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        responses = iter(
            [
                _FakeFuture(value=None),  # chained from the lookup ack
                _FakeFuture(value=None),  # first pulse
                _FakeFuture(value=addresses),  # second pulse
            ]
        )
        req_client.p2p_lookup_and_lock.return_value = _FakeFuture(value=7)
        req_client.p2p_query_lookup_results.side_effect = lambda _task_id: next(
            responses
        )
        task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})

        # First pulse: peer not ready yet.
        assert adapter.query_lookup_and_lock_result(task_id) is None
        # Second pulse: ready.
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None and bitmap.test(0) is True


def test_lookup_submit_timeout_yields_miss():
    keys = [_key(0), _key(1)]
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        req_client.p2p_lookup_and_lock.return_value = _FakeFuture(exc=TimeoutError())
        task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})

        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None
        assert bitmap.popcount() == 0
        # No P2P_QUERY_LOOKUP_RESULTS was issued for a failed lookup.
        req_client.p2p_query_lookup_results.assert_not_called()


def test_lookup_deadline_expired_yields_miss():
    keys = [_key(0)]
    with _adapter(lookup_timeout_s=0.01) as (
        adapter,
        req_client,
        _tc_ctx,
        _tc,
        _notifier,
    ):
        # Lookup id resolves, but the query is never ready before the deadline.
        req_client.p2p_lookup_and_lock.return_value = _FakeFuture(value=7)
        task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})
        time.sleep(0.02)
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None
        assert bitmap.popcount() == 0


def test_lookup_result_signals_the_lookup_fd_without_polling():
    """The lookup ack chains the result query, and the result signals the
    lookup event fd, so no periodic poll is needed to complete a lookup."""
    keys = [_key(0)]
    addresses = [TransferChannelAddress(offset=100, size=10)]
    ack, result = _PendingFuture(), _PendingFuture()
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        req_client.p2p_lookup_and_lock.return_value = ack
        req_client.p2p_query_lookup_results.return_value = result
        task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})
        lookup_fd = adapter.get_lookup_and_lock_event_fd()
        req_client.p2p_query_lookup_results.assert_not_called()

        ack.resolve(value=7)
        req_client.p2p_query_lookup_results.assert_called_once_with(7)
        assert not _fd_ready(lookup_fd)

        result.resolve(value=addresses)
        assert _fd_ready(lookup_fd, timeout_s=1.0)
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None and bitmap.test(0) is True


def test_lookup_submit_does_not_wait_for_the_peer():
    """Submitting a lookup returns at once even if the peer never answers."""
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        req_client.p2p_lookup_and_lock.return_value = _PendingFuture()
        start = time.monotonic()
        task_id = adapter.submit_lookup_and_lock_task([_key(0)], {0: _LAYOUT})
        assert time.monotonic() - start < 0.5
        assert adapter.query_lookup_and_lock_result(task_id) is None


def test_unanswered_lookup_yields_miss_after_deadline():
    """A lookup whose ack never arrives becomes a miss at the lookup deadline."""
    keys = [_key(0), _key(1)]
    with _adapter(lookup_timeout_s=0.01) as (
        adapter,
        req_client,
        _tc_ctx,
        _tc,
        _notifier,
    ):
        req_client.p2p_lookup_and_lock.return_value = _PendingFuture()
        task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})
        time.sleep(0.02)
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None
        assert bitmap.popcount() == 0


def test_failed_lookup_ack_yields_miss_and_signals():
    """A lookup ack that fails is a miss, signalled without a result query."""
    keys = [_key(0)]
    ack = _PendingFuture()
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        req_client.p2p_lookup_and_lock.return_value = ack
        task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})
        ack.resolve(exc=RuntimeError("peer rejected the RPC"))
        assert _fd_ready(adapter.get_lookup_and_lock_event_fd(), timeout_s=1.0)
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None and bitmap.popcount() == 0
        req_client.p2p_query_lookup_results.assert_not_called()


def test_lookup_completions_after_close_are_ignored():
    """RPC completions that land after close neither raise nor signal."""
    ack = _PendingFuture()
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        req_client.p2p_lookup_and_lock.return_value = ack
        adapter.submit_lookup_and_lock_task([_key(0)], {0: _LAYOUT})
        adapter.close()
        ack.resolve(value=7)
        req_client.p2p_query_lookup_results.assert_not_called()


def test_unanswered_query_is_a_miss_at_the_lookup_deadline():
    """A result query whose reply never arrives is not sent again; the lookup
    deadline turns it into a miss."""
    with _adapter(lookup_timeout_s=0.05) as (adapter, req_client, *_):
        req_client.p2p_lookup_and_lock.return_value = _FakeFuture(value=7)
        req_client.p2p_query_lookup_results.return_value = _PendingFuture()
        task_id = adapter.submit_lookup_and_lock_task([_key(0)], {0: _LAYOUT})
        assert adapter.query_lookup_and_lock_result(task_id) is None
        time.sleep(0.1)
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None and bitmap.popcount() == 0
        assert req_client.p2p_query_lookup_results.call_count == 1


def test_unacknowledged_lookup_is_a_miss_at_the_rpc_timeout():
    """A peer that never acknowledges costs the RPC timeout, not the much
    longer lookup deadline."""
    with (
        patch.object(p2p_mod, "LOOKUP_RPC_TIMEOUT_S", 0.05),
        _adapter(lookup_timeout_s=30.0) as (adapter, req_client, *_),
    ):
        req_client.p2p_lookup_and_lock.return_value = _PendingFuture()
        task_id = adapter.submit_lookup_and_lock_task([_key(0)], {0: _LAYOUT})
        assert adapter.query_lookup_and_lock_result(task_id) is None
        time.sleep(0.1)
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None and bitmap.popcount() == 0
        req_client.p2p_query_lookup_results.assert_not_called()


def test_result_that_landed_before_the_deadline_poll_is_used():
    """A result already stored when the deadline passes is a hit, not a miss:
    the peer holds read locks for it that only the load/unlock path frees."""
    keys = [_key(0)]
    addresses = [TransferChannelAddress(offset=100, size=10)]
    with _adapter(lookup_timeout_s=0.05) as (adapter, req_client, *_):
        req_client.p2p_lookup_and_lock.return_value = _FakeFuture(value=7)
        req_client.p2p_query_lookup_results.return_value = _FakeFuture(value=addresses)
        task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})
        time.sleep(0.1)
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None and bitmap.test(0) is True


def test_result_after_the_deadline_miss_is_dropped():
    """A query reply that lands after the lookup already expired as a miss is
    ignored: no error, and the finished task stays finished."""
    query = _PendingFuture()
    with _adapter(lookup_timeout_s=0.05) as (adapter, req_client, *_):
        req_client.p2p_lookup_and_lock.return_value = _FakeFuture(value=7)
        req_client.p2p_query_lookup_results.return_value = query
        task_id = adapter.submit_lookup_and_lock_task([_key(0)], {0: _LAYOUT})
        time.sleep(0.1)
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None and bitmap.popcount() == 0
        query.resolve(value=[TransferChannelAddress(offset=100, size=10)])
        assert adapter.query_lookup_and_lock_result(task_id) is None


def test_second_failed_query_yields_miss():
    """One failed result query is retried; a second failure is a miss."""
    keys = [_key(0)]
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        req_client.p2p_lookup_and_lock.return_value = _FakeFuture(value=7)
        req_client.p2p_query_lookup_results.return_value = _FakeFuture(
            exc=RuntimeError("peer rejected the RPC")
        )
        task_id = adapter.submit_lookup_and_lock_task(keys, {0: _LAYOUT})
        # The chained query failed once; the first poll retries and fails again.
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None and bitmap.popcount() == 0
        assert req_client.p2p_query_lookup_results.call_count == 2


def test_query_unknown_task_returns_none():
    with _adapter() as (adapter, _mq, _tc_ctx, _tc, _notifier):
        assert adapter.query_lookup_and_lock_result(999) is None


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def test_load_reads_into_local_objects() -> None:
    keys = [_key(0), _key(1)]
    with _adapter() as (adapter, _mq, _tc_ctx, tc_client, _notifier):
        adapter._remote_addresses[keys[0]] = TransferChannelAddress(offset=100, size=10)
        adapter._remote_addresses[keys[1]] = TransferChannelAddress(offset=200, size=20)
        tc_client.submit_read.return_value = 55
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True, False]
        )

        objects = [
            MagicMock(shm_offset=1000, shm_byte_length=10),
            MagicMock(shm_offset=2000, shm_byte_length=20),
        ]
        task_id = adapter.submit_load_task(keys, objects)

        bitmap = _poll_load_result(adapter, task_id)
        local, remote = tc_client.submit_read.call_args.args
        assert local == [
            TransferChannelAddress(offset=1000, size=10),
            TransferChannelAddress(offset=2000, size=20),
        ]
        assert remote == [
            adapter._remote_addresses[keys[0]],
            adapter._remote_addresses[keys[1]],
        ]

        assert bitmap.test(0) is True
        assert bitmap.test(1) is False


def test_status_counts_only_the_objects_read() -> None:
    keys = [_key(0), _key(1)]
    with _adapter() as (adapter, req_client, _tc_ctx, tc_client, _notifier):
        assert adapter.report_status()["loaded_objects"] == 0
        assert adapter.report_status()["loaded_bytes"] == 0
        _lock_on_peer(adapter, req_client, keys, [10, 20])
        objects = [
            MagicMock(shm_offset=1000, shm_byte_length=10),
            MagicMock(shm_offset=2000, shm_byte_length=20),
        ]
        task_id = adapter.submit_load_task(keys, objects)
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=False, succeeded_mask=[False, False]
        )
        assert adapter.query_load_result(task_id) is None
        assert adapter.report_status()["loaded_objects"] == 0
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[False, True]
        )
        _poll_load_result(adapter, task_id)
        assert adapter.report_status()["loaded_bytes"] == 20

        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True, True]
        )
        _poll_load_result(adapter, adapter.submit_load_task(keys, objects))

        status = adapter.report_status()
        assert status["loaded_objects"] == 3
        assert status["loaded_bytes"] == 50
        assert adapter.query_load_result(task_id) is None
        assert adapter.report_status()["loaded_objects"] == 3
        assert adapter.report_status()["loaded_bytes"] == 50


def test_status_does_not_count_a_timed_out_load() -> None:
    keys = [_key(0)]
    with _adapter(load_timeout_s=0.0) as (adapter, req_client, _tc_ctx, tc_client, _n):
        _lock_on_peer(adapter, req_client, keys, [10])
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        objects = [MagicMock(shm_offset=1000, shm_byte_length=10)]
        task_id = adapter.submit_load_task(keys, objects)
        time.sleep(0.01)

        assert adapter.query_load_result(task_id).test(0) is False
        assert adapter.report_status()["loaded_objects"] == 0
        assert adapter.report_status()["loaded_bytes"] == 0


@pytest.mark.parametrize("failure", ["deadline", "poll_error"])
def test_submitted_load_with_unknown_dma_state_quarantines_once(failure: str) -> None:
    """Only a submitted read needs quarantine when completion is unknown."""
    with (
        _adapter(load_timeout_s=1) as (adapter, peer, _, transfer, _),
        patch.object(p2p_mod, "time", wraps=time) as clock,
    ):
        clock.monotonic.return_value = 0.0
        transfer.submit_read.return_value = 1
        transfer.query_status.return_value = TransferChannelTransferResult(
            finished=False
        )
        task_id = _load_once(adapter, peer)
        deadline = time.perf_counter() + 2
        while not transfer.query_status.called:
            assert time.perf_counter() < deadline
            assert adapter.query_load_result(task_id) is None
            time.sleep(0.001)
        if failure == "deadline":
            clock.monotonic.return_value = 1.0
        else:
            transfer.query_status.side_effect = RuntimeError("unknown engine status")
        assert_miss(adapter, task_id)
        assert adapter.query_load_result(task_id) is None
        assert adapter.report_status()["quarantined_bytes"] == 10


# ---------------------------------------------------------------------------
# Unlock + store no-ops + lifecycle
# ---------------------------------------------------------------------------


def test_unlock_sends_rpc_and_clears_addresses():
    keys = [_key(0), _key(1)]
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        adapter._remote_addresses[keys[0]] = TransferChannelAddress(offset=1, size=1)
        adapter.submit_unlock(keys)
        req_client.p2p_unlock_objects.assert_called_once_with(keys)
        assert keys[0] not in adapter._remote_addresses


def test_unlock_empty_is_noop():
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        adapter.submit_unlock([])
        req_client.p2p_unlock_objects.assert_not_called()


def test_store_completes_immediately_without_leaking():
    with _adapter() as (adapter, req_client, _tc_ctx, _tc, _notifier):
        task_id = adapter.submit_store_task([_key(0)], [MagicMock()])
        completed = adapter.pop_completed_store_tasks()
        assert set(completed) == {task_id}
        assert completed[task_id].is_successful() is True
        assert completed[task_id].bytes_transferred() == 0
        # Draining clears the completed set.
        assert adapter.pop_completed_store_tasks() == {}
        # With writes disabled the peer is never asked for anything.
        req_client.p2p_reserve_write.assert_not_called()


# Store with writes enabled
# ---------------------------------------------------------------------------


def test_store_writes_to_peer_and_succeeds_only_after_commit() -> None:
    keys = [_key(0), _key(1)]
    with _adapter(write_enabled=True) as (
        adapter,
        req_client,
        _tc_ctx,
        tc_client,
        _notifier,
    ):
        # A connected peer submits a write directly in the reservation callback.
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        assert _poll_load_result(adapter, _load_once(adapter, req_client)).test(0)
        adapter.submit_unlock([_key(0)])
        reservation = MessagingFuture[list[TransferChannelAddress]]()
        commit = MessagingFuture[list[bool]]()
        req_client.p2p_reserve_write.return_value = reservation
        req_client.p2p_finish_write.return_value = commit
        tc_client.submit_write.return_value = 7
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=False
        )

        task_id = adapter.submit_store_task(keys, _store_objects(2))
        req_client.p2p_reserve_write.assert_called_once_with(keys, _STORE_LAYOUT)
        assert adapter.report_status()["in_flight_stores"] == 1

        # The peer has not answered: polling returns at once, with nothing.
        assert adapter.pop_completed_store_tasks() == {}
        tc_client.submit_write.assert_not_called()

        # Reserved: the answer itself starts the transfer into the buffers the
        # peer returned, without waiting for the store loop to poll.
        reservation.set_result(_PEER_BUFFERS)
        local, remote = tc_client.submit_write.call_args.args
        assert local == [
            TransferChannelAddress(offset=1000, size=10),
            TransferChannelAddress(offset=2000, size=10),
        ]
        assert remote == _PEER_BUFFERS

        # Transfer still running: nothing is committed yet.
        assert adapter.pop_completed_store_tasks() == {}
        req_client.p2p_finish_write.assert_not_called()

        # Transfer done: the peer is asked to commit, the task stays open.
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True, True]
        )
        assert adapter.pop_completed_store_tasks() == {}
        tc_client.query_status.assert_called_with(7)
        req_client.p2p_finish_write.assert_called_once_with(keys, [True, True])
        assert _store_fd_signaled(adapter) is False

        # Committed: the answer wakes the store loop, and the task succeeds
        # with the bytes written.
        commit.set_result([True, True])
        assert _store_fd_signaled(adapter) is True
        completed = adapter.pop_completed_store_tasks()
        assert set(completed) == {task_id}
        assert completed[task_id].is_successful() is True
        assert completed[task_id].bytes_transferred() == 20
        assert adapter.pop_completed_store_tasks() == {}
        assert adapter.report_status()["in_flight_stores"] == 0


@pytest.mark.parametrize(
    ("reservation", "write_mask", "commit", "finish_call"),
    [
        pytest.param(
            [_NOT_RESERVED, _NOT_RESERVED], None, None, None, id="nothing-reserved"
        ),
        pytest.param(
            [_PEER_BUFFERS[0], _NOT_RESERVED],
            [True],
            None,
            ([0], [True]),
            id="partial-reservation",
        ),
        pytest.param(
            _PEER_BUFFERS,
            [True, False],
            None,
            ([0, 1], [True, False]),
            id="write-failed-for-a-key",
        ),
        pytest.param(
            _PEER_BUFFERS,
            [True, True],
            [True, False],
            ([0, 1], [True, True]),
            id="peer-did-not-commit-a-key",
        ),
        pytest.param(
            _PEER_BUFFERS,
            [True, True],
            MPRequestError("INTERNAL", "boom"),
            ([0, 1], [True, True]),
            id="commit-request-rejected",
        ),
        pytest.param(
            TimeoutError("no answer"), None, None, None, id="reserve-request-lost"
        ),
        pytest.param(
            MPRequestError("UNIMPLEMENTED", "old peer"),
            None,
            None,
            None,
            id="reserve-request-rejected",
        ),
    ],
)
def test_store_fails_unless_every_key_reaches_the_peer(
    reservation, write_mask, commit, finish_call
):
    keys = [_key(0), _key(1)]
    with _adapter(write_enabled=True) as (
        adapter,
        req_client,
        _tc_ctx,
        tc_client,
        _notifier,
    ):
        req_client.p2p_reserve_write.return_value = _answered(reservation)
        req_client.p2p_finish_write.return_value = _answered(commit)
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=write_mask or []
        )

        task_id = adapter.submit_store_task(keys, _store_objects(2))
        # A store that fails on the reservation's answer wakes the store loop.
        assert _store_fd_signaled(adapter) is (write_mask is None)
        result = _poll_store_result(adapter, task_id)

        assert result.is_successful() is False
        assert result.bytes_transferred() == 0
        if write_mask is None:
            tc_client.submit_write.assert_not_called()
        else:
            # Only the buffers the peer reserved are written.
            _local, remote = tc_client.submit_write.call_args.args
            assert remote == [a for a in reservation if a.is_valid()]
        if finish_call is None:
            req_client.p2p_finish_write.assert_not_called()
        else:
            key_indices, mask = finish_call
            req_client.p2p_finish_write.assert_called_once_with(
                [keys[i] for i in key_indices], mask
            )


@pytest.mark.parametrize("stuck_step", ["reservation", "transfer", "commit"])
def test_store_past_its_deadline_fails(stuck_step: str) -> None:
    keys = [_key(0), _key(1)]
    with _adapter(write_enabled=True, store_timeout_s=0.01) as (
        adapter,
        req_client,
        _tc_ctx,
        tc_client,
        _notifier,
    ):
        # Keep the transfer and commit cases past the handshake before expiry.
        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        assert _poll_load_result(adapter, _load_once(adapter, req_client)).test(0)
        adapter.submit_unlock([_key(0)])
        req_client.p2p_reserve_write.return_value = (
            MessagingFuture()
            if stuck_step == "reservation"
            else _answered(_PEER_BUFFERS)
        )
        # The commit request is never answered.
        req_client.p2p_finish_write.return_value = MessagingFuture()
        tc_client.cancel.return_value = True
        tc_client.query_status.return_value = (
            TransferChannelTransferResult(finished=False)
            if stuck_step == "transfer"
            else TransferChannelTransferResult(
                finished=True, succeeded_mask=[True, True]
            )
        )

        task_id = adapter.submit_store_task(keys, _store_objects(2))
        time.sleep(0.02)
        result = _poll_store_result(adapter, task_id)

        assert result.is_successful() is False
        if stuck_step == "reservation":
            req_client.p2p_finish_write.assert_not_called()
        elif stuck_step == "transfer":
            # Only a confirmed cancellation makes the target reusable.
            tc_client.cancel.assert_called_once()
            req_client.p2p_finish_write.assert_called_once_with(keys, [False, False])
        else:
            req_client.p2p_finish_write.assert_called_once_with(keys, [True, True])


@pytest.mark.parametrize(
    "handshake_error",
    [
        TimeoutError("connect timed out"),
        OSError("connection refused"),
        RuntimeError("peer handshake failed"),
        zmq.ZMQError(zmq.EINVAL),
        msgspec.DecodeError("bad handshake"),
    ],
    ids=["timeout", "oserror", "runtime", "zmq", "decode"],
)
def test_store_whose_handshake_fails_releases_the_reservation(
    handshake_error: Exception,
) -> None:
    """Release reserved buffers on both handshake failure and backoff."""
    keys = [_key(0), _key(1)]
    with _adapter(write_enabled=True) as (
        adapter,
        req_client,
        tc_ctx,
        tc_client,
        _notifier,
    ):
        req_client.p2p_reserve_write.return_value = _answered(
            [_PEER_BUFFERS[0], _NOT_RESERVED]
        )
        req_client.p2p_finish_write.return_value = _answered(True)
        tc_ctx.get_transfer_channel_client.side_effect = handshake_error

        for attempt in range(2):
            task_id = adapter.submit_store_task(keys, _store_objects(2))
            if attempt:
                # Backoff is known synchronously; a cold connect is polled.
                assert _store_fd_signaled(adapter)
            result = _poll_store_result(adapter, task_id)
            assert result.is_successful() is False
            assert result.bytes_transferred() == 0

        # The second store was backed off, so the peer was tried once.
        tc_ctx.get_transfer_channel_client.assert_called_once()
        tc_client.submit_write.assert_not_called()
        handed_back = req_client.p2p_finish_write.call_args_list
        assert [c.args for c in handed_back] == [([keys[0]], [False])] * 2


def test_store_expiring_during_handshake_does_not_start_a_write() -> None:
    """A successful but late handshake must not write to an expired reservation."""
    with (
        _adapter(write_enabled=True, store_timeout_s=1.0) as (
            adapter,
            client,
            context,
            transfer,
            _notifier,
        ),
        patch.object(p2p_mod, "time", wraps=time) as clock,
    ):
        clock.monotonic.return_value = 0.0

        def connect(url: str) -> MagicMock:
            clock.monotonic.return_value = 2.0
            return transfer

        context.get_transfer_channel_client.side_effect = connect
        client.p2p_reserve_write.return_value = _answered(
            [_PEER_BUFFERS[0], _NOT_RESERVED]
        )
        task_id = adapter.submit_store_task([_key(0), _key(1)], _store_objects(2))

        assert not _poll_store_result(adapter, task_id).is_successful()
        transfer.submit_write.assert_not_called()
        client.p2p_finish_write.assert_called_once_with([_key(0)], [False])
        assert adapter.report_status()["is_healthy"] is True
        assert adapter.report_status()["in_flight_stores"] == 0


@pytest.mark.parametrize("polled", [False, True])
def test_reservation_answered_after_the_deadline_is_handed_back(polled: bool) -> None:
    with _adapter(write_enabled=True, store_timeout_s=0.01) as (
        adapter,
        req_client,
        context,
        tc_client,
        _notifier,
    ):
        reservation = MessagingFuture[list[TransferChannelAddress]]()
        req_client.p2p_reserve_write.return_value = reservation
        task_id = adapter.submit_store_task([_key(0), _key(1)], _store_objects(2))
        time.sleep(0.02)
        if polled:
            assert not _poll_store_result(adapter, task_id).is_successful()

        # The deadline applies even if the controller has not polled yet.
        req_client.p2p_finish_write.assert_not_called()
        reservation.set_result([_PEER_BUFFERS[0], _NOT_RESERVED])
        if not polled:
            assert not _poll_store_result(adapter, task_id).is_successful()
        context.get_transfer_channel_client.assert_not_called()
        tc_client.submit_write.assert_not_called()
        req_client.p2p_finish_write.assert_called_once_with([_key(0)], [False])
        assert adapter.pop_completed_store_tasks() == {}


def test_store_after_close_fails_without_asking_the_peer():
    with _adapter(write_enabled=True) as (
        adapter,
        req_client,
        _tc_ctx,
        _tc,
        _notifier,
    ):
        adapter.close()
        task_id = adapter.submit_store_task([_key(0)], _store_objects(1))
        completed = adapter.pop_completed_store_tasks()
        assert completed[task_id].is_successful() is False
        req_client.p2p_reserve_write.assert_not_called()


def test_load_missing_address_is_failure_not_raise():
    keys = [_key(0)]
    with _adapter() as (adapter, _mq, _tc_ctx, tc_client, _notifier):
        # No lookup ran, so no remote address is stashed for this key.
        task_id = adapter.submit_load_task(
            keys, [MagicMock(shm_offset=0, shm_byte_length=10)]
        )
        tc_client.submit_read.assert_not_called()
        bitmap = adapter.query_load_result(task_id)
        assert bitmap is not None
        assert bitmap.popcount() == 0


def test_load_invalid_address_is_failure_not_raise():
    keys = [_key(0)]
    with _adapter() as (adapter, _mq, _tc_ctx, tc_client, _notifier):
        # An invalid stashed address must be rejected, not read.
        adapter._remote_addresses[keys[0]] = TransferChannelAddress(offset=-1, size=0)
        task_id = adapter.submit_load_task(
            keys, [MagicMock(shm_offset=0, shm_byte_length=10)]
        )
        tc_client.submit_read.assert_not_called()
        bitmap = adapter.query_load_result(task_id)
        assert bitmap is not None
        assert bitmap.popcount() == 0


def test_report_status():
    with _adapter() as (adapter, _mq, _tc_ctx, _tc, _notifier):
        status = adapter.report_status()
        assert status["is_healthy"] is True
        assert status["peer_mq_server_url"] == "grpc://peer:9555"
        assert status["peer_transfer_channel_server_url"] == "peer:7600"
        assert status["in_flight_lookups"] == 0
        assert status["in_flight_loads"] == 0
        assert status["write_enabled"] is False
        assert status["in_flight_stores"] == 0


def test_close_unregisters_fds_and_closes_client() -> None:
    with _adapter() as (adapter, req_client, tc_ctx, _tc, notifier):
        registered = {c.args[0] for c in notifier.register_fd.call_args_list}
        adapter.close()
        unregistered = {c.args[0] for c in notifier.unregister_fd.call_args_list}
        assert len(registered) == 2
        assert unregistered == registered
        req_client.close.assert_called()
        # The peer may already have connected in the opposite direction.
        tc_ctx.get_transfer_channel_client.assert_not_called()
        tc_ctx.remove_transfer_channel_client.assert_called_once_with("peer:7600")


def test_close_releases_resolved_transfer_channel_once() -> None:
    """Closing twice drops a previously resolved peer client only once."""
    with _adapter() as (adapter, req_client, tc_ctx, tc_client, _notifier):
        tc_client.submit_read.return_value = 1
        _load_once(adapter, req_client)
        adapter.close()
        adapter.close()
        tc_ctx.remove_transfer_channel_client.assert_called_once_with("peer:7600")
        req_client.close.assert_called_once()


def test_close_without_local_context_is_idempotent() -> None:
    """Closing an unused adapter before context initialization never dials."""
    with (
        _adapter() as (adapter, req_client, tc_ctx, _tc, _notifier),
        patch.object(p2p_mod, "get_transfer_channel_context", side_effect=RuntimeError),
    ):
        adapter.close()
        adapter.close()
        # The second close is a no-op: no duplicate teardown of shared resources.
        req_client.close.assert_called_once()
        tc_ctx.remove_transfer_channel_client.assert_not_called()


def test_region_teardown_failure_keeps_rpc_open_for_retry() -> None:
    """A failed region teardown leaves the adapter open so close can retry."""
    with _adapter() as (adapter, client, context, _tc, notifier):
        _load_once(adapter, client)
        context.remove_transfer_channel_client.side_effect = [
            RuntimeError("busy"),
            None,
        ]
        with pytest.raises(RuntimeError, match="busy"):
            adapter.close()
        client.close.assert_not_called()
        notifier.unregister_fd.assert_not_called()
        adapter.close()
        client.close.assert_called_once()


def test_second_failed_query_signals_the_lookup_fd():
    """The miss from a second failed query is signalled, not left to a pulse."""
    first, second = _PendingFuture(), _PendingFuture()
    failure = RuntimeError("peer rejected the RPC")
    with _adapter() as (adapter, req_client, *_):
        req_client.p2p_lookup_and_lock.return_value = _FakeFuture(value=7)
        req_client.p2p_query_lookup_results.side_effect = [first, second]
        task_id = adapter.submit_lookup_and_lock_task([_key(0)], {0: _LAYOUT})
        lookup_fd = adapter.get_lookup_and_lock_event_fd()
        first.resolve(exc=failure)
        assert adapter.query_lookup_and_lock_result(task_id) is None
        assert not _fd_ready(lookup_fd)
        second.resolve(exc=failure)
        assert _fd_ready(lookup_fd, timeout_s=1.0)
        bitmap = adapter.query_lookup_and_lock_result(task_id)
        assert bitmap is not None and bitmap.popcount() == 0


def test_replies_from_another_thread_resolve_each_lookup_once():
    """Replies land on a transport thread while the prefetch thread polls."""
    addresses = [TransferChannelAddress(offset=100, size=10)]
    replies: queue.SimpleQueue = queue.SimpleQueue()

    def rpc(value):
        def call(*_args):
            future: MessagingFuture = MessagingFuture()
            replies.put((future, value))
            return future

        return call

    def transport() -> None:
        while (reply := replies.get()) is not None:
            reply[0].set_result(reply[1])

    with _adapter() as (adapter, req_client, *_):
        req_client.p2p_lookup_and_lock.side_effect = rpc(7)
        req_client.p2p_query_lookup_results.side_effect = rpc(addresses)
        thread = threading.Thread(target=transport)
        thread.start()
        try:
            task_ids = [
                adapter.submit_lookup_and_lock_task([_key(0)], {0: _LAYOUT})
                for _ in range(200)
            ]
            pending = set(task_ids)
            deadline = time.monotonic() + 5.0
            while pending and time.monotonic() < deadline:
                for task_id in list(pending):
                    bitmap = adapter.query_lookup_and_lock_result(task_id)
                    if bitmap is not None:
                        assert bitmap.test(0) is True
                        pending.discard(task_id)
        finally:
            replies.put(None)
            thread.join()
        assert not pending
        assert all(adapter.query_lookup_and_lock_result(t) is None for t in task_ids)
        assert adapter.report_status()["in_flight_lookups"] == 0


# ---------------------------------------------------------------------------
# Regression: Mooncake -2 undrained DMA buffer quarantine
# ---------------------------------------------------------------------------


def _make_cpu_l1_manager(total_bytes: int = 1024, align_bytes: int = 256):
    """Build a real BaseL1Manager backed by a CPU TensorMemoryAllocator."""
    # First Party
    from lmcache.v1.distributed.api import L1BackendType
    from lmcache.v1.distributed.config import L1ManagerConfig, L1MemoryManagerConfig
    from lmcache.v1.distributed.error import L1Error
    from lmcache.v1.distributed.internal_api import L1MemoryDesc
    from lmcache.v1.distributed.l1_manager.base import BaseL1Manager
    from lmcache.v1.memory_management import MemoryFormat
    from lmcache.v1.server_common.memory.allocators.tensor_memory_allocator import (
        TensorMemoryAllocator,
    )

    class _CpuPoolMemoryManager:
        def __init__(self) -> None:
            self._pool = torch.empty(total_bytes, dtype=torch.uint8)
            self._alloc = TensorMemoryAllocator(self._pool, align_bytes=align_bytes)
            self._desc = L1MemoryDesc(
                ptr=self._pool.data_ptr(), size=total_bytes, align_bytes=align_bytes
            )

        def allocate(self, layout_desc: MemoryLayoutDesc, count: int):
            objs = self._alloc.batched_allocate(
                layout_desc.shapes,
                layout_desc.dtypes,
                count,
                fmt=MemoryFormat.KV_2LTD,
            )
            if objs is None:
                return L1Error.OUT_OF_MEMORY, []
            return L1Error.SUCCESS, objs

        def free(self, mem_objs) -> L1Error:
            self._alloc.batched_free(mem_objs)
            return L1Error.SUCCESS

        def get_memory_usage(self) -> tuple[int, int]:
            free = self._alloc.address_manager.get_free_size()
            total = self._alloc.address_manager.get_heap_size()
            return total - free, total

        def get_l1_memory_desc(self) -> L1MemoryDesc:
            return self._desc

        def close(self) -> None:
            pass

        def memcheck(self) -> bool:
            return self._alloc.memcheck()

    class _CpuL1Manager(BaseL1Manager):
        @property
        def backend_type(self) -> L1BackendType:
            return L1BackendType.DRAM

        def get_memory_tags(self) -> MemoryTags:
            return MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)

    l1_cfg = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=total_bytes,
            use_lazy=False,
            align_bytes=align_bytes,
        ),
    )
    return _CpuL1Manager(l1_cfg, _CpuPoolMemoryManager())


@pytest.mark.parametrize(
    ("failure", "removal"),
    [("timeout", "delete"), ("status", "temporary"), ("undrained", "clear")],
)
def test_live_write_never_recycles_either_end(failure: str, removal: str) -> None:
    """An unknown write protects its real L1 source, even after eviction."""
    l1 = _make_cpu_l1_manager(512, 256)
    keys = [_key(0), _key(1)]
    layout = MemoryLayoutDesc(shapes=[torch.Size([256])], dtypes=[torch.uint8])
    l1.reserve_write(keys, [removal == "temporary"] * 2, layout)
    sources = l1.finish_write_and_reserve_read(keys)
    objects = [sources[key][1] for key in keys]
    try:
        with (
            _adapter(write_enabled=True, store_timeout_s=1) as (
                adapter,
                peer,
                _,
                transfer,
                _,
            ),
            patch.object(p2p_mod, "time", wraps=time) as clock,
        ):
            clock.monotonic.return_value = 0.0
            peer.p2p_reserve_write.return_value = _answered(_PEER_BUFFERS)
            transfer.cancel.return_value = False
            transfer.query_status.return_value = TransferChannelTransferResult(False)
            task = adapter.submit_store_task(keys, objects)
            deadline = time.perf_counter() + 2
            while not transfer.query_status.called:
                assert time.perf_counter() < deadline
                assert adapter.pop_completed_store_tasks() == {}
                time.sleep(0.001)
            if failure == "timeout":
                clock.monotonic.return_value = 2.0
            elif failure == "status":
                transfer.query_status.side_effect = RuntimeError("unknown state")
            else:
                transfer.query_status.return_value = TransferChannelTransferResult(
                    finished=True,
                    succeeded_mask=[True, False],
                    undrained_mask=[False, True],
                )
            assert not _poll_store_result(adapter, task).is_successful()
            assert adapter.pop_completed_store_tasks() == {}
            if failure == "undrained":
                peer.p2p_finish_write.assert_called_once_with([keys[0]], [True])
            else:
                peer.p2p_finish_write.assert_not_called()
        l1.finish_read(keys)
        if removal == "delete":
            l1.delete(keys)
        elif removal == "clear":
            l1.clear()
        assert l1.get_quarantined_memory_usage() == (
            256 if failure == "undrained" else 512
        )
        assert objects[1].is_valid()
        if failure == "undrained":
            assert not objects[0].is_valid()
    finally:
        l1.close()
    assert not objects[1].is_valid()


def test_load_undrained_minus_two_keeps_buffers_out_of_allocator() -> None:
    """Mooncake status -2 (1 failed + 1 in flight) must quarantine L1 buffers."""
    # First Party
    from lmcache.v1.distributed.error import L1Error
    from lmcache.v1.distributed.transfer_channel.impl.mooncake_te_impl import (
        MooncakeTeTransferChannelClient,
    )

    class _FakeMooncakeOneFailedOneInFlight:
        def __init__(self) -> None:
            self.freed_batches: list[int] = []
            self.check_calls: list[int] = []

        def batch_transfer_check_status(self, batch_ids: list[int]) -> list[int]:
            raise AssertionError("query_status must poll via transfer_check_status")

        def batch_transfer_async_read(
            self, _peer: str, _local: list[int], _remote: list[int], _lens: list[int]
        ) -> int:
            return 701

        def transfer_check_status(self, batch_id: int) -> int:
            self.check_calls.append(batch_id)
            assert batch_id not in self.freed_batches
            self.freed_batches.append(batch_id)
            # Models real Mooncake when one task failed (-1) and one is in flight (0).
            return -2

    l1_mgr = _make_cpu_l1_manager(1024, 256)
    layout = MemoryLayoutDesc(shapes=[torch.Size([256])], dtypes=[torch.uint8])
    keys = [_key(0), _key(1)]
    res = l1_mgr.reserve_write(keys, [False, False], layout, tag="prefetch-1")
    reserved_objs = [res[k][1] for k in keys]
    assert all(obj is not None for obj in reserved_objs)
    non_null_objs = [obj for obj in reserved_objs if obj is not None]
    quarantined_offsets = {obj.shm_offset for obj in non_null_objs}

    engine = _FakeMooncakeOneFailedOneInFlight()
    tc_ctx_for_client = MagicMock()
    tc_ctx_for_client.l1_memory_desc = l1_mgr.get_l1_memory_desc()
    tc_ctx_for_client.mooncake_te_engine = engine
    real_tc_client = MooncakeTeTransferChannelClient(
        context=tc_ctx_for_client,
        remote_session_id="peer:7600",
        remote_buffer_ptr=0x2000_0000,
    )

    try:
        with _adapter() as (adapter, _mq, _tc_ctx, tc_mock, _notifier):
            tc_mock.submit_read.side_effect = real_tc_client.submit_read
            tc_mock.query_status.side_effect = real_tc_client.query_status
            adapter._remote_addresses[keys[0]] = TransferChannelAddress(
                offset=100, size=256
            )
            adapter._remote_addresses[keys[1]] = TransferChannelAddress(
                offset=400, size=256
            )

            task_id = adapter.submit_load_task(keys, non_null_objs)
            bitmap = _poll_load_result(adapter, task_id)
            assert bitmap is not None
            assert bitmap.popcount() == 0
            assert engine.check_calls == [701]
            assert all(obj.is_pinned for obj in non_null_objs)

            del_res = l1_mgr.finish_write_and_delete(keys, tag="prefetch-1")
            assert del_res == {keys[0]: L1Error.SUCCESS, keys[1]: L1Error.SUCCESS}
            assert l1_mgr.get_staging_memory_usage() == 0
            assert l1_mgr.memcheck() is True

            # Quarantine: destination slots must stay out of the allocator.
            used_bytes, total_bytes = l1_mgr.get_memory_usage()
            assert used_bytes == 512
            assert total_bytes == 1024

            next_keys = [_key(2), _key(3)]
            next_res = l1_mgr.reserve_write(
                next_keys, [False, False], layout, tag="prefetch-2"
            )
            next_offsets = {next_res[k][1].shm_offset for k in next_keys}  # type: ignore[union-attr]
            assert next_offsets.isdisjoint(quarantined_offsets)
            # Subsequent clean drained allocation can still be freed normally.
            l1_mgr.finish_write_and_delete(next_keys, tag="prefetch-2")
            assert l1_mgr.get_memory_usage() == (512, 1024)
            assert l1_mgr.memcheck() is True
    finally:
        l1_mgr.close()


def test_load_drained_minus_one_returns_buffers_to_allocator() -> None:
    """Clean drained -1 failure releases destination buffers back to L1."""
    l1_mgr = _make_cpu_l1_manager(1024, 256)
    layout = MemoryLayoutDesc(shapes=[torch.Size([256])], dtypes=[torch.uint8])
    keys = [_key(0), _key(1)]
    res = l1_mgr.reserve_write(keys, [False, False], layout, tag="prefetch-clean")
    reserved_objs = [res[k][1] for k in keys]
    assert all(obj is not None for obj in reserved_objs)
    non_null_objs = [obj for obj in reserved_objs if obj is not None]

    try:
        with _adapter() as (adapter, _mq, _tc_ctx, tc_client, _notifier):
            tc_client.submit_read.return_value = 9
            tc_client.query_status.return_value = TransferChannelTransferResult(
                finished=True,
                succeeded_mask=[False, False],
                undrained_mask=[False, False],
            )
            adapter._remote_addresses[keys[0]] = TransferChannelAddress(
                offset=100, size=256
            )
            adapter._remote_addresses[keys[1]] = TransferChannelAddress(
                offset=400, size=256
            )

            task_id = adapter.submit_load_task(keys, non_null_objs)
            bitmap = _poll_load_result(adapter, task_id)
            assert bitmap is not None
            assert bitmap.popcount() == 0
            assert not any(obj.is_pinned for obj in non_null_objs)

            l1_mgr.finish_write_and_delete(keys, tag="prefetch-clean")
            assert l1_mgr.get_memory_usage() == (0, 1024)
            assert l1_mgr.memcheck() is True
    finally:
        l1_mgr.close()


def test_load_result_tolerates_mock_without_undrained_mask() -> None:
    """Mocks returning MagicMock without undrained_mask must not break loads."""
    l1_mgr = _make_cpu_l1_manager(1024, 256)
    layout = MemoryLayoutDesc(shapes=[torch.Size([256])], dtypes=[torch.uint8])
    keys = [_key(0), _key(1)]
    res = l1_mgr.reserve_write(keys, [False, False], layout, tag="prefetch-mock")
    reserved_objs = [res[k][1] for k in keys]
    assert all(obj is not None for obj in reserved_objs)
    non_null_objs = [obj for obj in reserved_objs if obj is not None]

    try:
        with _adapter() as (adapter, _mq, _tc_ctx, tc_client, _notifier):
            tc_client.submit_read.return_value = 10
            tc_client.query_status.return_value = MagicMock(
                is_finished=MagicMock(return_value=True),
                succeeded_mask=[True, True],
            )
            adapter._remote_addresses[keys[0]] = TransferChannelAddress(
                offset=100, size=256
            )
            adapter._remote_addresses[keys[1]] = TransferChannelAddress(
                offset=400, size=256
            )

            task_id = adapter.submit_load_task(keys, non_null_objs)
            bitmap = _poll_load_result(adapter, task_id)
            assert bitmap is not None
            assert bitmap.popcount() == 2
            assert adapter._quarantined_objects == []
            assert not any(obj.is_pinned for obj in non_null_objs)

            l1_mgr.finish_write_and_delete(keys, tag="prefetch-mock")
            assert l1_mgr.get_memory_usage() == (0, 1024)
            assert l1_mgr.memcheck() is True
    finally:
        l1_mgr.close()


def test_discard_or_quarantine_staging_tolerates_not_implemented_is_pinned() -> None:
    """Objects whose is_pinned raises NotImplementedError (e.g. GDS) are discarded."""
    l1_mgr = _make_cpu_l1_manager(1024, 256)

    class _NoIsPinnedObj:
        @property
        def is_pinned(self) -> bool:
            raise NotImplementedError("not supported")

    fake_obj = _NoIsPinnedObj()
    discarded: list = []
    try:
        l1_mgr._discard_or_quarantine_staging(_key(0), "tag", fake_obj, discarded)  # type: ignore[arg-type]
        assert discarded == [fake_obj]
        assert l1_mgr._quarantined_objects == []
    finally:
        l1_mgr.close()


def test_quarantined_bytes_logging_status_and_gauge() -> None:
    """Quarantined bytes are logged, reported in status, and exposed via OTel gauge."""
    # Standard
    import logging

    # First Party
    from lmcache.v1.distributed.l1_manager import base as l1_base

    class _CaptureHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.records: list[logging.LogRecord] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.records.append(record)

    registered_gauges: dict[str, object] = {}

    def _fake_register_gauge(_meter, name, _desc, func) -> None:
        registered_gauges[name] = func

    p2p_handler = _CaptureHandler()
    l1_handler = _CaptureHandler()
    p2p_logger = logging.getLogger(p2p_mod.__name__)
    l1_logger = logging.getLogger(l1_base.__name__)
    p2p_logger.addHandler(p2p_handler)
    l1_logger.addHandler(l1_handler)

    prev_registered = l1_base.BaseL1Manager._gauge_registered
    l1_base.BaseL1Manager._gauge_registered = False
    try:
        with patch.object(l1_base, "register_gauge", side_effect=_fake_register_gauge):
            l1_mgr = _make_cpu_l1_manager(1024, 256)
    finally:
        l1_base.BaseL1Manager._gauge_registered = prev_registered

    assert "lmcache_mp.l1_quarantined_bytes" in registered_gauges
    gauge_cb = registered_gauges["lmcache_mp.l1_quarantined_bytes"]
    assert callable(gauge_cb)

    def _quarantined_gauge_value() -> int | None:
        for val, attrs in gauge_cb():
            if attrs == {
                "l1_tag": l1_mgr.config.tag,
                "backend": l1_mgr.backend_type.value,
            }:
                return val
        return None

    layout = MemoryLayoutDesc(shapes=[torch.Size([256])], dtypes=[torch.uint8])
    try:
        assert l1_mgr.get_quarantined_memory_usage() == 0
        assert l1_mgr.report_status()["quarantined_object_count"] == 0
        assert l1_mgr.report_status()["quarantined_bytes"] == 0
        assert _quarantined_gauge_value() == 0

        keys_undrained = [_key(0), _key(1)]
        res1 = l1_mgr.reserve_write(
            keys_undrained, [False, False], layout, tag="prefetch-undrained"
        )
        objs1 = [res1[k][1] for k in keys_undrained]
        assert all(obj is not None for obj in objs1)
        non_null_1 = [obj for obj in objs1 if obj is not None]

        key_timeout = [_key(2)]
        res2 = l1_mgr.reserve_write(
            key_timeout, [False], layout, tag="prefetch-timeout"
        )
        obj2 = res2[key_timeout[0]][1]
        assert obj2 is not None

        with _adapter(load_timeout_s=0.01) as (adapter, _mq, _tc_ctx, tc_mock, _notif):
            assert adapter.report_status()["quarantined_object_count"] == 0
            assert adapter.report_status()["quarantined_bytes"] == 0

            # 1) Undrained -2 path quarantines 2 * 256 = 512 bytes.
            tc_mock.submit_read.return_value = 11
            tc_mock.query_status.return_value = TransferChannelTransferResult(
                finished=True,
                succeeded_mask=[False, False],
                undrained_mask=[True, True],
            )
            adapter._remote_addresses[keys_undrained[0]] = TransferChannelAddress(
                offset=100, size=256
            )
            adapter._remote_addresses[keys_undrained[1]] = TransferChannelAddress(
                offset=400, size=256
            )
            task1 = adapter.submit_load_task(keys_undrained, non_null_1)
            bitmap1 = _poll_load_result(adapter, task1)
            assert bitmap1 is not None and bitmap1.popcount() == 0
            assert adapter.report_status()["quarantined_object_count"] == 2
            assert adapter.report_status()["quarantined_bytes"] == 512

            l1_mgr.finish_write_and_delete(keys_undrained, tag="prefetch-undrained")
            assert l1_mgr.get_quarantined_memory_usage() == 512
            assert l1_mgr.report_status()["quarantined_object_count"] == 2
            assert l1_mgr.report_status()["quarantined_bytes"] == 512
            assert _quarantined_gauge_value() == 512

            # 2) Timeout path quarantines an additional 256 bytes (768 cumulative).
            tc_mock.submit_read.return_value = 12
            tc_mock.query_status.return_value = TransferChannelTransferResult(False)
            adapter._remote_addresses[key_timeout[0]] = TransferChannelAddress(
                offset=700, size=256
            )
            task2 = adapter.submit_load_task(key_timeout, [obj2])
            while tc_mock.submit_read.call_count < 2:
                assert adapter.query_load_result(task2) is None
                time.sleep(0.001)
            time.sleep(0.02)
            bitmap2 = adapter.query_load_result(task2)
            assert bitmap2 is not None and bitmap2.popcount() == 0
            assert adapter.report_status()["quarantined_object_count"] == 3
            assert adapter.report_status()["quarantined_bytes"] == 768

            l1_mgr.finish_write_and_delete(key_timeout, tag="prefetch-timeout")
            assert l1_mgr.get_quarantined_memory_usage() == 768
            assert l1_mgr.report_status()["quarantined_object_count"] == 3
            assert l1_mgr.report_status()["quarantined_bytes"] == 768
            assert _quarantined_gauge_value() == 768

        p2p_error_msgs = [
            r.getMessage() for r in p2p_handler.records if r.levelno == logging.ERROR
        ]
        assert any(
            "left DMA undrained" in m
            and "512 bytes" in m
            and "total quarantined: 2 buffer(s), 512 bytes" in m
            for m in p2p_error_msgs
        ), p2p_error_msgs
        assert any(
            "timed out" in m
            and "256 bytes" in m
            and "total quarantined: 3 buffer(s), 768 bytes" in m
            for m in p2p_error_msgs
        ), p2p_error_msgs

        l1_error_msgs = [
            r.getMessage() for r in l1_handler.records if r.levelno == logging.ERROR
        ]
        assert any(
            "256 bytes" in m and "total quarantined: 3 object(s), 768 bytes" in m
            for m in l1_error_msgs
        ), l1_error_msgs
    finally:
        l1_mgr.close()
        p2p_logger.removeHandler(p2p_handler)
        l1_logger.removeHandler(l1_handler)

    assert l1_mgr.get_quarantined_memory_usage() == 0
    assert _quarantined_gauge_value() is None
    l1_info_msgs = [
        r.getMessage() for r in l1_handler.records if r.levelno == logging.INFO
    ]
    assert any(
        "releasing 3 quarantined object(s) (768 bytes) on close" in m
        for m in l1_info_msgs
    ), l1_info_msgs


def test_unlock_keeps_the_address_another_lookup_of_the_key_loads_from() -> None:
    """Two lookups hit one key; after the first unlock the second still loads."""
    key = _key(0)
    address = TransferChannelAddress(offset=100, size=10)
    with _adapter() as (adapter, req_client, _tc_ctx, tc_client, _notifier):
        req_client.p2p_lookup_and_lock.return_value = _FakeFuture(value=7)
        req_client.p2p_query_lookup_results.return_value = _FakeFuture(value=[address])
        for _ in range(2):
            task_id = adapter.submit_lookup_and_lock_task([key], {0: _LAYOUT})
            assert adapter.query_lookup_and_lock_result(task_id) is not None
        adapter.submit_unlock([key])

        tc_client.query_status.return_value = TransferChannelTransferResult(
            finished=True, succeeded_mask=[True]
        )
        task = adapter.submit_load_task(
            [key], [MagicMock(shm_offset=0, shm_byte_length=10)]
        )
        assert _poll_load_result(adapter, task).test(0)
        tc_client.submit_read.assert_called_once()
        assert tc_client.submit_read.call_args.args[1] == [address]


@pytest.mark.parametrize(
    "ack_error",
    [
        MPServerUnavailableError("UNAVAILABLE", "peer down"),
        MPRequestError("DEADLINE_EXCEEDED", "peer frozen"),
    ],
    ids=["down", "frozen"],
)
def test_unacknowledged_peer_is_skipped_until_a_probe_is_answered(ack_error):
    """After a lookup is not acknowledged, every lookup to the peer is a
    signalled miss at once with no RPC, and the adapter reports itself
    unhealthy. The first of them sends a probe that no request waits on, one
    at a time; a failed probe keeps the peer skipped and the next lookup
    probes again; an answered probe ends it."""
    addresses = [TransferChannelAddress(offset=100, size=10)]
    first_ack, straggler_ack = _PendingFuture(), _PendingFuture()
    probes = [_PendingFuture() for _ in range(2)]
    with _adapter(lookup_timeout_s=30.0) as (adapter, req_client, *_):
        req_client.p2p_lookup_and_lock.side_effect = [
            first_ack,
            straggler_ack,
            _FakeFuture(value=7),
        ]
        req_client.p2p_query_lookup_results.return_value = _FakeFuture(value=addresses)
        req_client.probe.side_effect = probes
        lookup_fd = adapter.get_lookup_and_lock_event_fd()

        def submit() -> int:
            return adapter.submit_lookup_and_lock_task([_key(9)], {0: _LAYOUT})

        def assert_skipped() -> None:
            _drain(lookup_fd)
            task_id = submit()
            assert _fd_ready(lookup_fd)
            assert adapter.query_lookup_and_lock_result(task_id).popcount() == 0
            assert req_client.p2p_lookup_and_lock.call_count == 2
            assert adapter.report_status()["is_healthy"] is False

        first = submit()
        submit()
        assert adapter.report_status()["is_healthy"] is True
        first_ack.resolve(exc=ack_error)
        assert adapter.query_lookup_and_lock_result(first).popcount() == 0

        # The first lookup after the failure probes at once, even with
        # another lookup from before the failure still unacknowledged.
        assert_skipped()
        assert req_client.probe.call_count == 1
        straggler_ack.resolve(exc=ack_error)
        assert_skipped()  # the probe is still pending: no second one
        assert req_client.probe.call_count == 1
        probes[0].resolve(exc=ack_error)  # the peer is still out
        assert_skipped()
        assert req_client.probe.call_count == 2

        probes[1].resolve()  # answered: the peer is back
        assert adapter.report_status()["is_healthy"] is True
        assert adapter.query_lookup_and_lock_result(submit()).popcount() == 1
        assert req_client.p2p_lookup_and_lock.call_count == 3
        assert req_client.probe.call_count == 2


def test_a_peer_error_on_an_ack_does_not_skip_the_peer():
    """An ack the peer answered with an error is a miss for that lookup only:
    the next lookup is still sent and no probe goes out."""
    with _adapter() as (adapter, req_client, *_):
        req_client.p2p_lookup_and_lock.side_effect = [
            _FakeFuture(exc=MPRequestError("INTERNAL", "boom")),
            _PendingFuture(),
        ]
        task_id = adapter.submit_lookup_and_lock_task([_key(0)], {0: _LAYOUT})
        assert adapter.query_lookup_and_lock_result(task_id).popcount() == 0
        adapter.submit_lookup_and_lock_task([_key(1)], {0: _LAYOUT})
        assert req_client.p2p_lookup_and_lock.call_count == 2
        req_client.probe.assert_not_called()


@pytest.mark.parametrize(
    "ack_error",
    [
        MPServerUnavailableError("UNAVAILABLE", "peer down"),
        MPRequestError("DEADLINE_EXCEEDED", "peer frozen"),
    ],
    ids=["down", "frozen"],
)
def test_one_error_log_per_outage(ack_error, caplog, monkeypatch):
    """A run of failed acks to an unreachable peer logs one error for the
    outage, a probe that fails adds none, and the next outage after the peer
    recovers logs one again."""
    acks: list[_PendingFuture] = []
    probes: list[_PendingFuture] = []

    def send_lookup(*_args) -> _PendingFuture:
        acks.append(_PendingFuture())
        return acks[-1]

    def send_probe() -> _PendingFuture:
        probes.append(_PendingFuture())
        return probes[-1]

    with _adapter() as (adapter, req_client, *_):
        req_client.p2p_lookup_and_lock.side_effect = send_lookup
        req_client.p2p_query_lookup_results.return_value = _FakeFuture(
            value=[TransferChannelAddress(offset=100, size=10)]
        )
        req_client.probe.side_effect = send_probe
        # The lmcache logger does not propagate, so caplog would see nothing.
        monkeypatch.setattr(p2p_mod.logger, "handlers", [caplog.handler])

        def submit() -> int:
            return adapter.submit_lookup_and_lock_task([_key(0)], {0: _LAYOUT})

        def errors() -> int:
            return sum(r.levelno >= logging.ERROR for r in caplog.records)

        for outage in (1, 2):
            run = [submit() for _ in range(5)]
            for ack in acks[-5:]:
                ack.resolve(exc=ack_error)
            assert all(
                adapter.query_lookup_and_lock_result(t).popcount() == 0 for t in run
            )
            assert errors() == outage

            submit()  # skipped; sends a probe
            probes[-1].resolve(exc=ack_error)  # the peer is still out
            assert errors() == outage

            submit()  # probe again
            probes[-1].resolve()  # the peer is back
            task_id = submit()
            acks[-1].resolve(value=7)
            assert adapter.query_lookup_and_lock_result(task_id).popcount() == 1
            assert errors() == outage


def test_closing_with_a_lookup_in_flight_logs_no_error(caplog, monkeypatch):
    """Closing the adapter cancels its calls; the cancelled ack of a lookup
    in flight neither logs an error nor marks the peer."""
    ack = _PendingFuture()
    with _adapter() as (adapter, req_client, *_):
        req_client.p2p_lookup_and_lock.return_value = ack
        monkeypatch.setattr(p2p_mod.logger, "handlers", [caplog.handler])
        adapter.submit_lookup_and_lock_task([_key(0)], {0: _LAYOUT})
        adapter.close()
        ack.resolve(exc=MPServerUnavailableError("CANCELLED", "channel closed"))
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert adapter.report_status()["is_healthy"] is True
