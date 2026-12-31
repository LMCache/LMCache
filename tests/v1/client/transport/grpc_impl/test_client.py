# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock
import ast
import threading

# Third Party
import grpc
import pytest

# First Party
from lmcache.v1.client.transport.grpc_impl.client import (
    GrpcMultiprocessClient,
)
from lmcache.v1.transport.errors import (
    REQUEST_FAILURES,
    MPRequestError,
    MPServerUnavailableError,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2,
    management_service_pb2_grpc,
)
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    iter_methods,
)
from lmcache.v1.transport.request_client import RequestClient
from lmcache.v1.transport.rpc import get_rpc_specs
from tests.import_utils import repo_path


class _HoldingManagementServicer(management_service_pb2_grpc.ManagementServiceServicer):
    """Hold Ping RPCs open until the test releases them."""

    def __init__(self, arrived: threading.Event, release: threading.Event) -> None:
        self._arrived = arrived
        self._release = release

    def Ping(
        self,
        request: management_service_pb2.PingRequest,
        context: grpc.ServicerContext,
    ) -> management_service_pb2.PingResponse:
        self._arrived.set()
        self._release.wait(timeout=5)
        return management_service_pb2.PingResponse(ok=True)


def test_all_rpc_contracts_have_explicit_named_methods() -> None:
    contract_names = {
        name for name, value in RequestClient.__dict__.items() if callable(value)
    }
    expected_names = set(get_rpc_specs())

    assert expected_names <= contract_names

    grpc_client = GrpcMultiprocessClient(  # type: ignore[abstract]
        "grpc://127.0.0.1:1"
    )
    try:
        generated_names = {
            client_method_name(method.name) for _, method in iter_methods()
        }
        assert generated_names <= set(dir(grpc_client))
        assert all(callable(getattr(grpc_client, name)) for name in generated_names)
        assert generated_names <= GrpcMultiprocessClient.__dict__.keys()
        assert "submit_request" not in GrpcMultiprocessClient.__dict__
    finally:
        grpc_client.close()


# test-import: allow -- AST contract check intentionally scans checkout sources.
def test_no_product_code_submits_raw_request_envelopes() -> None:
    """Business callers must use named methods instead of raw request envelopes."""
    repo_root = repo_path()
    violations: list[str] = []
    for path in (repo_root / "lmcache").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr == "submit_request":
                violations.append(f"{path.relative_to(repo_root)}:{node.lineno}")

    assert violations == []


def test_close_wakes_inflight_waiters_on_dead_port() -> None:
    """Closing the channel wakes waiters blocked on an unreachable server."""
    client = GrpcMultiprocessClient("grpc://127.0.0.1:1")  # type: ignore[abstract]
    first = client.ping(1)
    second = client.ping(2)
    waiting = threading.Event()

    def wait_for_reply() -> bool:
        waiting.set()
        return first.wait(timeout=10)

    with ThreadPoolExecutor(max_workers=1) as pool:
        waiter = pool.submit(wait_for_reply)
        assert waiting.wait(5)
        assert not first.query()
        client.close()
        assert waiter.result(timeout=2)

    for future in (first, second):
        with pytest.raises(MPServerUnavailableError) as exc:
            future.result(timeout=0)
        assert exc.value.code == "CANCELLED"
        assert exc.value.details == "Channel closed!"
        assert isinstance(exc.value, REQUEST_FAILURES)


def test_close_wakes_inflight_waiter_on_holding_server() -> None:
    """Closing the channel wakes waiters blocked on a live server handler."""
    arrived = threading.Event()
    release = threading.Event()
    server = grpc.server(ThreadPoolExecutor(max_workers=2))
    management_service_pb2_grpc.add_ManagementServiceServicer_to_server(
        _HoldingManagementServicer(arrived, release), server
    )
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    client = GrpcMultiprocessClient(f"grpc://127.0.0.1:{port}")  # type: ignore[abstract]
    try:
        future = client.ping(1)
        assert arrived.wait(timeout=5)
        waiting = threading.Event()

        def wait_for_reply() -> bool:
            waiting.set()
            return future.wait(timeout=10)

        with ThreadPoolExecutor(max_workers=1) as pool:
            waiter = pool.submit(wait_for_reply)
            assert waiting.wait(5)
            assert not future.query()
            client.close()
            assert waiter.result(timeout=2)

        with pytest.raises(MPServerUnavailableError) as exc:
            future.result(timeout=0)
        assert exc.value.code == "CANCELLED"
        assert exc.value.details == "Channel closed!"
        assert isinstance(exc.value, REQUEST_FAILURES)
    finally:
        release.set()
        client.close()
        server.stop(grace=0).wait(timeout=5)


def test_close_is_idempotent_and_rejects_new_calls() -> None:
    """Both unary and streaming calls raise CLIENT_CLOSED after shutdown."""
    client = GrpcMultiprocessClient("grpc://127.0.0.1:1")  # type: ignore[abstract]
    client.close()
    client.close()

    for call in (
        lambda: client.ping(1),
        lambda: client.subscribe_kv_events(1, "model", 0, 1),
    ):
        with pytest.raises(MPRequestError, match="client is closed") as exc:
            call()
        assert exc.value.code == "CLIENT_CLOSED"
        assert isinstance(exc.value, REQUEST_FAILURES)


@pytest.fixture
def channel(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Let tests inject channel invocation errors deterministically."""
    channel = Mock(spec=grpc.Channel)
    monkeypatch.setattr(grpc, "insecure_channel", Mock(return_value=channel))
    return channel


@pytest.mark.parametrize("streaming", [False, True])
def test_concurrent_close_maps_channel_closed_value_error(
    channel: Mock,
    streaming: bool,
) -> None:
    """A ValueError from a concurrent close maps to CLIENT_CLOSED."""
    if streaming:
        stub_method = Mock(spec=grpc.UnaryStreamMultiCallable)
        channel.unary_stream.return_value = stub_method

    client = GrpcMultiprocessClient("grpc://127.0.0.1:1")  # type: ignore[abstract]

    def fail_on_closed_channel(*args: object, **kwargs: object) -> object:
        client.close()
        raise ValueError("Cannot invoke RPC: Channel closed!")

    if streaming:
        stub_method.side_effect = fail_on_closed_channel
    else:
        channel.unary_unary.return_value.future.side_effect = fail_on_closed_channel

    with pytest.raises(MPRequestError, match="client is closed") as exc:
        if streaming:
            client.subscribe_kv_events(1, "model", 0, 1)
        else:
            client.ping(1)
    assert exc.value.code == "CLIENT_CLOSED"
    assert isinstance(exc.value.__cause__, ValueError)
    assert isinstance(exc.value, REQUEST_FAILURES)


@pytest.mark.parametrize("streaming", [False, True])
def test_unrelated_value_error_propagates_while_open(
    channel: Mock,
    streaming: bool,
) -> None:
    """An unrelated ValueError while the client is open is not rewritten."""
    if streaming:
        stub_method = Mock(
            spec=grpc.UnaryStreamMultiCallable,
            side_effect=ValueError("invalid argument"),
        )
        channel.unary_stream.return_value = stub_method
    else:
        channel.unary_unary.return_value.future.side_effect = ValueError(
            "invalid argument"
        )

    client = GrpcMultiprocessClient("grpc://127.0.0.1:1")  # type: ignore[abstract]
    with pytest.raises(ValueError, match="invalid argument"):
        if streaming:
            client.subscribe_kv_events(1, "model", 0, 1)
        else:
            client.ping(1)
