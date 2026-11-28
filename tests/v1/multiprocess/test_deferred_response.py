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
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.client.transport.grpc_impl.client import GrpcMultiprocessClient
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.request_handler import (
    HandlerType,
    iter_request_handlers,
    request_handler,
)
from lmcache.v1.multiprocess.transport.base import RequestServer
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.transport.errors import MPRequestError
from lmcache.v1.transport.futures import Deferred, unwrap_deferred_type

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
        self.pending: Deferred[bool] = Deferred()
        self.entered = threading.Event()

    @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
    def ping(self, instance_id: int | None) -> Deferred[bool]:
        if instance_id != 1:
            return Deferred.completed(True)
        self.entered.set()
        return self.pending


@pytest.fixture(params=["zmq", "sync", "aio", _NATIVE])
def served(request: pytest.FixtureRequest) -> Any:
    module = _Module()
    modules: list[Any] = [module]
    clients: list[Any]
    server: RequestServer
    if request.param == "zmq":
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = create_request_server(
            modules,
            MPServerConfig(
                transport="zmq",
                host="127.0.0.1",
                port=port,
                max_cpu_workers=2,
                max_gpu_workers=1,
            ),
        )
        server.start()
        clients = [
            RequestClientFactory.create(f"tcp://127.0.0.1:{port}") for _ in range(2)
        ]
    else:
        grpc_server = build_grpc_request_server(
            modules,
            MPServerConfig(
                transport="grpc",
                host="127.0.0.1",
                port=0,
                max_cpu_workers=2,
                max_gpu_workers=1,
                grpc_server_mode=request.param,
            ),
        )
        grpc_server.start()
        clients = [
            GrpcMultiprocessClient(  # type: ignore[abstract]
                f"grpc://127.0.0.1:{grpc_server.bound_port}"
            )
            for _ in range(2)
        ]
        server = grpc_server
    yield module, *clients
    for client in clients:
        client.close()
    server.close()


def test_the_reply_waits_for_the_deferred_and_the_worker_does_not(served) -> None:
    """The one affinity worker serves another client meanwhile; the same
    client's next request waits, so its handlers never overlap."""
    module, client, other = served
    first = client.ping(1)
    assert module.entered.wait(5)
    second = client.ping(2)
    assert other.ping(2).result(5) is True
    assert not first.query()
    assert not second.query()
    module.pending.set_result(True)
    assert first.result(5) is True
    assert second.result(5) is True


def test_a_deferred_failure_fails_the_request(served) -> None:
    module, client, _other = served
    first = client.ping(1)
    assert module.entered.wait(5)
    module.pending.set_exception(RuntimeError("late failure"))
    with pytest.raises(MPRequestError, match="late failure"):
        first.result(5)


def test_the_wire_type_of_a_deferred_annotation_is_its_argument() -> None:
    assert unwrap_deferred_type(Deferred[tuple[bytes, bool]]) == tuple[bytes, bool]
    assert unwrap_deferred_type(tuple[bytes, bool]) == tuple[bytes, bool]
    assert unwrap_deferred_type(bool) is bool


def test_a_handler_without_client_affinity_may_not_return_a_deferred() -> None:
    """Its reply would be sent while the pool counts the handler as done."""

    class _Serialized:
        @request_handler(HandlerType.SERIALIZED)
        def ping(self, instance_id: int | None) -> Deferred[bool]:
            return Deferred.completed(True)

    with pytest.raises(TypeError, match="client affinity"):
        iter_request_handlers(_Serialized())
