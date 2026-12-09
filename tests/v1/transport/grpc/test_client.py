# SPDX-License-Identifier: Apache-2.0
# Standard
from concurrent import futures
from types import ModuleType
from typing import Any
import ast

# Third Party
import grpc
import pytest

# First Party
from lmcache.v1.transport.futures import MessagingFuture, MessagingStream
from lmcache.v1.transport.grpc._proto_gen.cache_server import p2p as p2p_services
from lmcache.v1.transport.grpc._proto_gen.cache_server import client as client_services
from lmcache.v1.transport.grpc.client import (
    GrpcMultiprocessClient,
)
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    iter_methods,
    message_class,
)
from tests.import_utils import repo_path


@pytest.mark.parametrize(
    "service_package", [client_services, p2p_services], ids=["worker", "peer"]
)
def test_every_generated_method_is_callable_by_name(
    service_package: ModuleType,
) -> None:
    received: list[str] = []
    handlers = []
    for binding, method in iter_methods(service_package=service_package):
        reply_type = message_class(method.output_type)

        def handle(request: Any, _context: Any, reply_type: Any = reply_type) -> Any:
            received.append(request.DESCRIPTOR.full_name)
            return reply_type()

        kwargs = {
            "request_deserializer": message_class(method.input_type).FromString,
            "response_serializer": reply_type.SerializeToString,
        }
        handler = (
            grpc.unary_stream_rpc_method_handler(
                lambda request, context, handle=handle: iter(
                    [handle(request, context)]
                ),
                **kwargs,
            )
            if method.server_streaming
            else grpc.unary_unary_rpc_method_handler(handle, **kwargs)
        )
        handlers.append(
            grpc.method_handlers_generic_handler(
                binding.descriptor.full_name, {method.name: handler}
            )
        )
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    server.add_generic_rpc_handlers(handlers)
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    client = GrpcMultiprocessClient(
        f"grpc://127.0.0.1:{port}", service_package=service_package
    )
    try:
        methods = iter_methods(service_package=service_package)
        for _, method in methods:
            call = getattr(client, client_method_name(method.name))
            result = call(message_class(method.input_type)())
            if method.server_streaming:
                assert isinstance(result, MessagingStream)
                reply = next(result)
                result.close()
            else:
                assert isinstance(result, MessagingFuture)
                reply = result.result(5)
            assert reply.DESCRIPTOR is method.output_type
        assert received == [method.input_type.full_name for _, method in methods]
        with pytest.raises(AttributeError):
            client.not_a_generated_method  # noqa: B018
    finally:
        client.close()
        server.stop(None)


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
