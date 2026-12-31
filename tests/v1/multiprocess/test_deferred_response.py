# SPDX-License-Identifier: Apache-2.0
"""A handler that returns a Deferred is answered when the Deferred
completes, on every request server, and its worker is free meanwhile."""

# Standard
from typing import Any
import importlib.util
import socket
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.common.custom_types import KVEventBatch
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.deferred import Deferred
from lmcache.v1.multiprocess.request_handler import (
    HandlerType,
    iter_request_handlers,
    request_handler,
)
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.transport.errors import (
    InvalidRequestError,
    MPRequestError,
    MPServerUnavailableError,
)
from lmcache.v1.transport.futures import MessagingStream
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2 as management_pb,
)
from lmcache.v1.transport.grpc.client import GrpcMultiprocessClient

_NATIVE = pytest.param(
    "native",
    marks=pytest.mark.skipif(
        importlib.util.find_spec("pygrpc_native") is None,
        reason="pygrpc-native is not installed",
    ),
)


class _Module:
    """ping answers instance 1 when pending completes, others at once."""

    def __init__(self) -> None:
        self.pending: Deferred[management_pb.PingResponse] = Deferred()
        self.entered = threading.Event()

    @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
    def ping(
        self, request: management_pb.PingRequest
    ) -> Deferred[management_pb.PingResponse]:
        if request.instance_id != 1:
            return Deferred.completed(management_pb.PingResponse(ok=True))
        self.entered.set()
        return self.pending


def _ping(instance_id: int) -> management_pb.PingRequest:
    return management_pb.PingRequest(instance_id=instance_id)


@pytest.fixture(params=["sync", "aio", _NATIVE])
def served(request: pytest.FixtureRequest) -> Any:
    module = _Module()
    modules: list[Any] = [module]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = create_request_server(
        modules,
        MPServerConfig(
            transport="grpc",
            host="127.0.0.1",
            port=port,
            max_cpu_workers=2,
            max_gpu_workers=1,
            grpc_server_mode=request.param,
        ),
    )
    server.start()
    url = f"grpc://127.0.0.1:{port}"
    clients = [GrpcMultiprocessClient(url) for _ in range(2)]
    yield module, *clients, server
    for client in clients:
        client.close()
    server.close()


def test_the_reply_waits_for_the_deferred_and_the_worker_does_not(served) -> None:
    """The one affinity worker serves another client meanwhile; the same
    client's next request waits, so its handlers never overlap."""
    module, client, other, _server = served
    first = client.ping(_ping(1))
    assert module.entered.wait(5)
    second = client.ping(_ping(2))
    assert other.ping(_ping(2)).result(5).ok
    assert not first.query()
    assert not second.query()
    module.pending.set_result(management_pb.PingResponse(ok=True))
    assert first.result(5).ok
    assert second.result(5).ok


def test_a_deferred_that_allows_overlap_lets_the_same_client_go_on(served) -> None:
    """The client's next request is answered first; the pending one is
    answered when its Deferred completes, on whichever thread does it."""
    module, client, _other, _server = served
    module.pending.allow_overlap()
    first = client.ping(_ping(1))
    assert module.entered.wait(5)
    assert client.ping(_ping(2)).result(5).ok
    assert not first.query()
    module.pending.set_result(management_pb.PingResponse(ok=True))
    assert first.result(5).ok


@pytest.mark.parametrize(
    "error, code",
    [
        (RuntimeError("late failure"), "UNKNOWN"),
        (InvalidRequestError("late failure"), "INVALID_ARGUMENT"),
        (NotImplementedError("late failure"), "UNIMPLEMENTED"),
    ],
)
def test_a_deferred_failure_fails_the_request(served, error, code) -> None:
    """With the status code a handler that raised would get."""
    module, client, _other, _server = served
    first = client.ping(_ping(1))
    assert module.entered.wait(5)
    module.pending.set_exception(error)
    with pytest.raises(MPRequestError, match="late failure") as failure:
        first.result(5)
    assert failure.value.code == code


def test_a_handler_without_client_affinity_may_not_return_a_deferred() -> None:
    """Its reply would be sent while the pool counts the handler as done."""

    class _Serialized:
        @request_handler(HandlerType.SERIALIZED)
        def ping(
            self, request: management_pb.PingRequest
        ) -> Deferred[management_pb.PingResponse]:
            return Deferred.completed(management_pb.PingResponse(ok=True))

    with pytest.raises(TypeError, match="client affinity"):
        iter_request_handlers(_Serialized())


def test_a_streaming_handler_may_not_return_a_deferred() -> None:
    """Only unary replies may come later."""

    class _Streaming:
        @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
        def subscribe_kv_events(
            self, instance_id: int, model_name: str, world_size: int, worker_id: int
        ) -> Deferred[MessagingStream[KVEventBatch]]:
            return Deferred()

    with pytest.raises(TypeError, match="stream"):
        iter_request_handlers(_Streaming())


def test_closing_the_server_fails_a_pending_call(served) -> None:
    """It fails as its connection does instead of waiting for ever. The
    pool test covers the calls waiting behind it."""
    module, client, _other, server = served
    first = client.ping(_ping(1))
    assert module.entered.wait(5)
    server.close()
    with pytest.raises((MPRequestError, MPServerUnavailableError)):
        first.result(5)
