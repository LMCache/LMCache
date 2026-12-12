# SPDX-License-Identifier: Apache-2.0
"""HIXL Python contracts with native/ACL doubles, not data-transfer validation."""

# Standard
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass
from enum import IntEnum
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
import itertools
import socket
import sys

# Third Party
import msgspec
import pytest
import zmq

# First Party
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.transfer_channel import (
    delete_transfer_channel_context,
    get_transfer_channel_context,
    initialize_transfer_channel_context,
)
from lmcache.v1.distributed.transfer_channel.impl import hixl_impl
from lmcache.v1.distributed.transfer_channel.impl.hixl_impl import (
    HixlChannelMetadata,
    HixlTransferChannelClient,
    HixlTransferChannelContext,
)
from lmcache.v1.platform.devices.npu import acl_runtime


class _Operation(IntEnum):
    READ = 0
    WRITE = 1


class _Status(IntEnum):
    WAITING = 0
    COMPLETED = 1
    TIMEOUT = 2
    FAILED = 3


@dataclass
class _MemDesc:
    addr: int
    len: int


@dataclass
class _Descriptor:
    local_addr: int
    remote_addr: int
    len: int


_PEER = HixlChannelMetadata(
    advertise_url="127.0.0.1:19001",
    engine_id="127.0.0.1:19101",
    buffer_base_ptr=0x20000,
    buffer_size=4096,
    instance_id="peer-instance",
)
_LOCAL = [TransferChannelAddress(64, 128), TransferChannelAddress(512, 64)]
_REMOTE = [TransferChannelAddress(256, 128), TransferChannelAddress(768, 64)]


@pytest.fixture
def native_sdk(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Replace native/ACL boundaries; keep Channel and ZMQ code real."""
    engine = Mock(
        spec=[
            "initialize",
            "register_mem",
            "connect",
            "transfer_async",
            "get_transfer_status",
            "disconnect",
            "deregister_mem",
            "finalize",
        ]
    )
    engine.initialize.return_value = 0
    engine.register_mem.return_value = (0, 7)
    engine.connect.return_value = 0
    engine.disconnect.return_value = 0
    engine.deregister_mem.return_value = 0
    engine.finalize.return_value = None
    requests = itertools.count(100)
    engine.transfer_async.side_effect = lambda *args: (0, next(requests))
    engine.get_transfer_status.return_value = (0, _Status.COMPLETED)
    runtime = SimpleNamespace(
        prepare_acl_context=Mock(return_value=1),
        use_acl_context=Mock(side_effect=lambda context: nullcontext()),
    )
    monkeypatch.setitem(sys.modules, "lmcache_ascend", None)
    monkeypatch.setitem(
        sys.modules,
        "hixl",
        SimpleNamespace(
            Hixl=Mock(return_value=engine),
            SUCCESS=0,
            NOT_CONNECTED=103902,
            OPTION_LOCAL_COMM_RES="LocalCommRes",
            OPTION_BUFFER_POOL="BufferPool",
            OPTION_AUTO_CONNECT="AutoConnect",
            OPTION_GLOBAL_RESOURCE_CONFIG="GlobalResourceConfig",
            MEM_HOST=1,
            MemDesc=_MemDesc,
            TransferOp=_Operation,
            TransferStatus=_Status,
            TransferOpDesc=_Descriptor,
        ),
    )
    monkeypatch.setattr(acl_runtime, "prepare_acl_context", runtime.prepare_acl_context)
    monkeypatch.setattr(acl_runtime, "use_acl_context", runtime.use_acl_context)
    monkeypatch.setenv("LMCACHE_HIXL_ENGINE_ID", "127.0.0.1:19100")
    for suffix in ("DEVICE_ID", "CONNECT_TIMEOUT_MS", "COMM_LISTEN_PORT"):
        monkeypatch.delenv("LMCACHE_HIXL_" + suffix, raising=False)
    return SimpleNamespace(engine=engine, runtime=runtime)


@pytest.fixture
def channel_url() -> str:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{listener.getsockname()[1]}"


@pytest.fixture
def context(
    native_sdk: SimpleNamespace, channel_url: str
) -> Iterator[HixlTransferChannelContext]:
    ctx = initialize_transfer_channel_context(
        "hixl",
        L1MemoryDesc(ptr=0x10000, size=4096, align_bytes=256),
        channel_url,
        channel_url,
    )
    try:
        assert isinstance(ctx, HixlTransferChannelContext)
        yield ctx
    finally:
        delete_transfer_channel_context()


@pytest.fixture
def client(context: HixlTransferChannelContext) -> HixlTransferChannelClient:
    return context.admit_peer(_PEER)


def test_factory_registers_and_releases_l1(
    context: HixlTransferChannelContext,
    native_sdk: SimpleNamespace,
) -> None:
    """Selecting hixl must reach its factory and clean up its registration."""
    assert get_transfer_channel_context() is context
    native_sdk.engine.register_mem.assert_called_once_with(_MemDesc(0x10000, 4096), 1)
    assert context.metadata.buffer_base_ptr == 0x10000
    assert context.metadata.buffer_size == 4096
    assert context.get_transfer_channel_address([(64, 128)], region=None) == _LOCAL[:1]
    delete_transfer_channel_context()
    native_sdk.engine.deregister_mem.assert_called_once_with(7)
    native_sdk.engine.finalize.assert_called_once()


@pytest.mark.parametrize("operation", ["read", "write"])
def test_submission_translates_offsets_without_swapping_addresses(
    client: HixlTransferChannelClient,
    native_sdk: SimpleNamespace,
    operation: str,
) -> None:
    if operation == "read":
        task = client.submit_read(_LOCAL, _REMOTE, local_region=None)
    else:
        task = client.submit_write(_LOCAL, _REMOTE)
    native_sdk.engine.transfer_async.assert_called_once_with(
        "127.0.0.1:19101",
        _Operation[operation.upper()],
        [_Descriptor(0x10040, 0x20100, 128), _Descriptor(0x10200, 0x20300, 64)],
    )
    assert client.query_status(task).succeeded_mask == [True, True]


@pytest.mark.parametrize("region", [0, 1])
def test_non_l1_regions_are_rejected(
    context: HixlTransferChannelContext,
    client: HixlTransferChannelClient,
    native_sdk: SimpleNamespace,
    region: int,
) -> None:
    with pytest.raises(ValueError, match="L1"):
        client.submit_read(_LOCAL, _REMOTE, local_region=region)
    with pytest.raises(ValueError, match="L1"):
        context.get_transfer_channel_address([(64, 128)], region=region)
    native_sdk.engine.transfer_async.assert_not_called()


@pytest.mark.parametrize(
    "terminal,mask",
    [(_Status.COMPLETED, [True, True]), (_Status.FAILED, [False, False])],
)
def test_waiting_preserves_task_and_terminal_status_consumes_it(
    client: HixlTransferChannelClient,
    native_sdk: SimpleNamespace,
    terminal: _Status,
    mask: list[bool],
) -> None:
    native_sdk.engine.get_transfer_status.side_effect = [
        (0, _Status.WAITING),
        (0, terminal),
    ]
    task = client.submit_read(_LOCAL, _REMOTE)
    waiting = client.query_status(task)
    assert not waiting.is_finished()
    assert waiting.succeeded_mask == []
    result = client.query_status(task)
    assert result.is_finished()
    assert result.succeeded_mask == mask
    with pytest.raises(KeyError):
        client.query_status(task)


@pytest.mark.parametrize(
    "native_failure", [True, False], ids=["native-query", "acl-preparation"]
)
def test_query_failure_consumption_and_other_task_isolation(
    client: HixlTransferChannelClient,
    native_sdk: SimpleNamespace,
    native_failure: bool,
) -> None:
    first = client.submit_read(_LOCAL, _REMOTE)
    other = client.submit_write(_LOCAL, _REMOTE)
    assert first != other
    error_type: type[RuntimeError]
    if native_failure:
        native_sdk.engine.get_transfer_status.return_value = (503900, _Status.FAILED)
        error_type = hixl_impl.HixlError
    else:
        native_sdk.runtime.use_acl_context.side_effect = RuntimeError("ACL unavailable")
        error_type = RuntimeError
    with pytest.raises(error_type) as caught:
        client.query_status(first)
    if native_failure:
        assert isinstance(caught.value, hixl_impl.HixlError)
        assert caught.value.code == 503900
        assert caught.value.operation == "GetTransferStatus"
    else:
        native_sdk.engine.get_transfer_status.assert_not_called()
    native_sdk.engine.get_transfer_status.return_value = (0, _Status.COMPLETED)
    native_sdk.runtime.use_acl_context.side_effect = lambda context: nullcontext()
    if native_failure:
        with pytest.raises(KeyError):
            client.query_status(first)
    else:
        assert client.query_status(first).is_finished()
    assert client.query_status(other).succeeded_mask == [True, True]


@pytest.mark.parametrize(
    "local,remote",
    [
        ([TransferChannelAddress(4090, 128)], _REMOTE[:1]),
        (_LOCAL, _REMOTE[:1]),
        (_LOCAL[:1], [TransferChannelAddress(256, 64)]),
    ],
    ids=["outside-pool", "count-mismatch", "size-mismatch"],
)
def test_invalid_batch_is_rejected_before_native_submission(
    client: HixlTransferChannelClient,
    native_sdk: SimpleNamespace,
    local: list[TransferChannelAddress],
    remote: list[TransferChannelAddress],
) -> None:
    with pytest.raises(ValueError):
        client.submit_read(local, remote)
    native_sdk.engine.transfer_async.assert_not_called()


def test_duplicate_admission_reuses_the_registered_client(
    context: HixlTransferChannelContext,
    client: HixlTransferChannelClient,
    native_sdk: SimpleNamespace,
) -> None:
    assert context.admit_peer(_PEER) is client
    assert context.get_transfer_channel_client(_PEER.advertise_url) is client
    native_sdk.engine.connect.assert_called_once_with(
        _PEER.engine_id, timeout_in_millis=10000
    )
    native_sdk.engine.disconnect.assert_not_called()


def test_removed_peer_can_rejoin_at_the_same_address(
    context: HixlTransferChannelContext,
    client: HixlTransferChannelClient,
    native_sdk: SimpleNamespace,
) -> None:
    """A restarted peer's handshake must register its new memory range."""
    context.remove_transfer_channel_client(_PEER.advertise_url)
    restarted = msgspec.structs.replace(
        _PEER, instance_id="restarted-peer", buffer_base_ptr=0x30000
    )
    with context.zmq_context.socket(zmq.REQ) as request:
        request.setsockopt(zmq.LINGER, 0)
        request.setsockopt(zmq.RCVTIMEO, 2000)
        request.connect(f"tcp://{context.metadata.advertise_url}")
        request.send(msgspec.msgpack.encode(hixl_impl.InitReq(restarted)))
        response = msgspec.msgpack.decode(request.recv(), type=hixl_impl.InitResp)
    assert response.metadata == context.metadata
    native_sdk.engine.disconnect.assert_called_once_with(
        _PEER.engine_id, timeout_in_millis=1000
    )
    assert native_sdk.engine.connect.call_count == 2

    replacement = context.get_transfer_channel_client(restarted.advertise_url)
    assert replacement is not client
    with pytest.raises(RuntimeError):
        client.submit_read(_LOCAL[:1], _REMOTE[:1])
    task = replacement.submit_read(_LOCAL[:1], _REMOTE[:1])
    assert replacement.query_status(task).succeeded_mask == [True]
    native_sdk.engine.transfer_async.assert_called_once_with(
        _PEER.engine_id, _Operation.READ, [_Descriptor(0x10040, 0x30100, 128)]
    )


@pytest.mark.parametrize(
    "disconnected_code", [0, 103902], ids=["closed", "already-gone"]
)
def test_peer_removal_retries_a_failed_disconnect(
    context: HixlTransferChannelContext,
    client: HixlTransferChannelClient,
    native_sdk: SimpleNamespace,
    disconnected_code: int,
) -> None:
    """An uncertain disconnect must keep enough state for explicit cleanup."""
    native_sdk.engine.disconnect.side_effect = [503900, disconnected_code]
    with pytest.raises(hixl_impl.HixlError) as error:
        context.remove_transfer_channel_client(_PEER.advertise_url)
    assert error.value.operation == "Disconnect"
    with pytest.raises(RuntimeError):
        client.submit_read(_LOCAL, _REMOTE)
    with pytest.raises(RuntimeError, match="peer cleanup is pending"):
        context.admit_peer(_PEER)

    context.remove_transfer_channel_client(_PEER.advertise_url)
    assert native_sdk.engine.disconnect.call_count == 2
    assert context.get_num_connected_clients() == 0


def test_close_waits_for_query_and_rejects_late_admission(
    context: HixlTransferChannelContext,
    client: HixlTransferChannelClient,
    native_sdk: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finalize must not race a native call held by a registered Client."""
    task = client.submit_read(_LOCAL, _REMOTE)
    querying, closing, release = Event(), Event(), Event()
    original_close = client.close

    def blocked_query(req: int) -> tuple[int, _Status]:
        querying.set()
        assert release.wait(10), "test did not release native query"
        return 0, _Status.COMPLETED

    def observed_close() -> None:
        closing.set()
        original_close()

    native_sdk.engine.get_transfer_status.side_effect = blocked_query
    monkeypatch.setattr(client, "close", observed_close)
    with ThreadPoolExecutor(max_workers=2) as executor:
        query = executor.submit(client.query_status, task)
        try:
            assert querying.wait(5)
            shutdown = executor.submit(context.close)
            assert closing.wait(5)
            with pytest.raises(RuntimeError):
                context.admit_peer(_PEER)
            # Give shutdown time to progress while the native query stays blocked.
            with pytest.raises(TimeoutError):
                shutdown.result(timeout=0.2)
            native_sdk.engine.finalize.assert_not_called()
        finally:
            release.set()
        assert query.result(timeout=5).is_finished()
        shutdown.result(timeout=5)
    native_sdk.engine.finalize.assert_called_once()
    assert context.get_num_connected_clients() == 0


@pytest.mark.parametrize("operation", ["Initialize", "RegisterMem"])
def test_initialization_failure_does_not_publish_context(
    native_sdk: SimpleNamespace,
    channel_url: str,
    operation: str,
) -> None:
    if operation == "Initialize":
        native_sdk.engine.initialize.return_value = 503900
    else:
        native_sdk.engine.register_mem.return_value = (503900, 0)
    try:
        with pytest.raises(RuntimeError) as caught:
            initialize_transfer_channel_context(
                "hixl",
                L1MemoryDesc(ptr=0x10000, size=4096, align_bytes=256),
                channel_url,
                channel_url,
            )
        assert isinstance(caught.value, hixl_impl.HixlError)
        assert caught.value.code == 503900
        assert caught.value.operation == operation
        if operation == "RegisterMem":
            native_sdk.engine.finalize.assert_called_once()
        else:
            native_sdk.engine.register_mem.assert_not_called()
        native_sdk.engine.deregister_mem.assert_not_called()
        with pytest.raises(RuntimeError):
            get_transfer_channel_context()
    finally:
        delete_transfer_channel_context()


def test_failed_connect_does_not_cache_connection(
    context: HixlTransferChannelContext, native_sdk: SimpleNamespace
) -> None:
    native_sdk.engine.connect.return_value = 103901
    with pytest.raises(hixl_impl.HixlError) as caught:
        context.admit_peer(_PEER)
    assert caught.value.code == 103901
    assert caught.value.operation == "Connect"
    assert context.get_num_connected_clients() == 0
    native_sdk.engine.connect.return_value = 0
    client = context.admit_peer(_PEER)
    assert native_sdk.engine.connect.call_count == 2
    assert client.query_status(client.submit_read(_LOCAL, _REMOTE)).is_finished()


def test_handshake_reports_connect_failure_and_allows_retry(
    context: HixlTransferChannelContext,
    native_sdk: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed reverse Connect must reply and leave the listener usable."""
    monkeypatch.setattr(hixl_impl, "_HANDSHAKE_TIMEOUT_MS", 2000)
    monkeypatch.setenv("LMCACHE_HIXL_ENGINE_ID", _PEER.engine_id)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        peer_url = f"127.0.0.1:{listener.getsockname()[1]}"
    peer = HixlTransferChannelContext(
        L1MemoryDesc(ptr=0x20000, size=4096, align_bytes=256), peer_url, peer_url
    )
    try:
        native_sdk.engine.connect.side_effect = [103901, 0, 0]
        server_url = context.metadata.advertise_url
        with pytest.raises(RuntimeError, match="HIXL Connect failed") as error:
            peer.get_transfer_channel_client(server_url)
        assert server_url in str(error.value)
        assert context.get_num_connected_clients() == 0
        assert peer.get_num_connected_clients() == 0

        client = peer.get_transfer_channel_client(server_url)
        assert context.get_num_connected_clients() == 1
        assert peer.get_num_connected_clients() == 1
        task = client.submit_read(_LOCAL, _REMOTE)
        assert client.query_status(task).succeeded_mask == [True, True]
    finally:
        peer.close()


def test_failed_submission_allows_later_submission_and_query(
    client: HixlTransferChannelClient, native_sdk: SimpleNamespace
) -> None:
    native_sdk.engine.transfer_async.side_effect = None
    native_sdk.engine.transfer_async.return_value = (503900, 0)
    with pytest.raises(hixl_impl.HixlError) as caught:
        client.submit_read(_LOCAL, _REMOTE)
    assert caught.value.code == 503900
    assert caught.value.operation == "TransferAsync"
    native_sdk.engine.transfer_async.return_value = (0, 101)
    task = client.submit_read(_LOCAL, _REMOTE)
    assert client.query_status(task).succeeded_mask == [True, True]


def test_delete_retries_finalize_after_acl_entry_failure(
    context: HixlTransferChannelContext, native_sdk: SimpleNamespace
) -> None:
    """Preserve the context when ACL entry fails before finalization."""
    native_sdk.runtime.use_acl_context.side_effect = [
        nullcontext(),
        RuntimeError("ACL unavailable"),
        nullcontext(),
    ]

    with pytest.raises(RuntimeError, match="ACL unavailable"):
        delete_transfer_channel_context()
    assert get_transfer_channel_context() is context
    native_sdk.engine.finalize.assert_not_called()

    delete_transfer_channel_context()
    native_sdk.engine.deregister_mem.assert_called_once_with(7)
    native_sdk.engine.finalize.assert_called_once()


@pytest.mark.parametrize("operation", ["disconnect", "deregister_mem"])
def test_cleanup_status_error_is_logged_and_finalize_still_runs(
    context: HixlTransferChannelContext,
    client: HixlTransferChannelClient,
    native_sdk: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    operation: str,
) -> None:
    monkeypatch.setattr(
        hixl_impl.logger, "handlers", [*hixl_impl.logger.handlers, caplog.handler]
    )
    getattr(native_sdk.engine, operation).return_value = 503900
    context.close()
    native_sdk.engine.finalize.assert_called_once()
    native_sdk.engine.disconnect.assert_called_once_with(
        _PEER.engine_id, timeout_in_millis=1000
    )
    errors = [r.exc_info[1] for r in caplog.records if r.exc_info]
    assert len(errors) == 1
    assert isinstance(errors[0], hixl_impl.HixlError)
    assert errors[0].code == 503900
    assert errors[0].operation == (
        "Disconnect" if operation == "disconnect" else "DeregisterMem"
    )
