# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent.futures import Future, ThreadPoolExecutor
from unittest.mock import Mock
import ast
import gc
import threading
import weakref

# Third Party
import grpc
import pytest

# First Party
from lmcache.v1.client.transport.grpc_impl.client import (
    GrpcMultiprocessClient,
)
from lmcache.v1.transport.errors import MPRequestError
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2,
)
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    iter_methods,
)
from lmcache.v1.transport.request_client import RequestClient
from lmcache.v1.transport.rpc import get_rpc_specs
from tests.import_utils import repo_path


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


def test_close_wakes_waiter_and_fails_all_pending_requests() -> None:
    """A local close wakes waiters even while gRPC is waiting for a server."""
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
        with pytest.raises(MPRequestError, match="client is closed") as exc:
            future.result(timeout=0)
        assert exc.value.code == "CLIENT_CLOSED"


def test_close_is_idempotent_and_rejects_new_calls() -> None:
    """Both unary and streaming calls fail immediately after shutdown."""
    client = GrpcMultiprocessClient("grpc://127.0.0.1:1")  # type: ignore[abstract]
    client.close()
    client.close()
    with pytest.raises(MPRequestError, match="client is closed"):
        client.ping(1)
    with pytest.raises(MPRequestError, match="client is closed"):
        client.subscribe_kv_events(1, "model", 0, 1)


@pytest.fixture
def channel(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Let tests control when gRPC delivers a reply or cancellation."""
    channel = Mock(spec=grpc.Channel)
    monkeypatch.setattr(grpc, "insecure_channel", Mock(return_value=channel))
    return channel


def test_close_ignores_late_rpc_failure(channel: Mock) -> None:
    """A done callback can reenter close, and late errors cannot replace it."""
    call: Future[management_service_pb2.PingResponse] = Future()
    channel.unary_unary.return_value.future.return_value = call
    client = GrpcMultiprocessClient("grpc://127.0.0.1:1")  # type: ignore[abstract]
    future = client.ping(1)
    future.add_done_callback(lambda _: client.close())

    closer = threading.Thread(target=client.close, daemon=True)
    closer.start()
    closer.join(timeout=5)
    assert not closer.is_alive()
    assert future.query()
    call.set_exception(RuntimeError("late RPC failure"))
    with pytest.raises(MPRequestError, match="client is closed"):
        future.result(timeout=0)
    channel.close.assert_called_once()


def test_completed_calls_are_released_before_close(
    channel: Mock,
) -> None:
    """Inline gRPC completions stay successful and are collectible while open."""
    call: Future[management_service_pb2.PingResponse] = Future()
    call.set_result(management_service_pb2.PingResponse(ok=True))
    channel.unary_unary.return_value.future.return_value = call
    client = GrpcMultiprocessClient("grpc://127.0.0.1:1")  # type: ignore[abstract]
    completed = client.ping(1)
    assert completed.result(timeout=0)
    ref = weakref.ref(completed)
    del completed
    gc.collect()
    assert ref() is None

    reply = client.ping(2)
    client.close()
    assert reply.result(timeout=0)
