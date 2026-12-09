# SPDX-License-Identifier: Apache-2.0
"""The gRPC handler binding tags STORE / RETRIEVE event waits."""

# Standard
from typing import Any

# Third Party
import pytest

# First Party
from lmcache.v1.multiprocess.request_handler import (
    BoundRequestHandler,
    HandlerType,
    RequestHandlerOptions,
)
from lmcache.v1.multiprocess.transport.grpc_impl import server_handlers
from lmcache.v1.multiprocess.transport.grpc_impl.server_handlers import (
    build_service_handlers,
)
from lmcache.v1.transport.grpc.descriptors import get_service_bindings
from lmcache.v1.transport.grpc.method_registry import get_method_codec_registry
import lmcache.v1.platform.base.host_event_wait as host_event_wait


def _seen_operation_handler(seen: list[Any]):
    def handler(*args: Any, **kwargs: Any) -> str:
        seen.append(host_event_wait._operation.get())
        return "result"

    return handler


def test_store_and_retrieve_handlers_tag_their_event_waits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every bound gRPC method sees its own tag, or none, while it runs."""
    monkeypatch.setattr(
        server_handlers, "validate_method_handler", lambda *args, **kwargs: None
    )
    operations = {
        codec.operation for codec in get_method_codec_registry().by_full_name.values()
    }
    tagged = {"store", "retrieve"}
    assert tagged <= operations

    seen: dict[str, list[Any]] = {operation: [] for operation in operations}
    options = RequestHandlerOptions(
        operation=None,
        handler_type=HandlerType.BLOCKING,
        requires_client_affinity=False,
    )
    bound = {
        operation: BoundRequestHandler(
            operation=operation,
            handler=_seen_operation_handler(seen[operation]),
            options=options,
        )
        for operation in operations
    }

    called = set()
    for binding in get_service_bindings().values():
        for grpc_handler in build_service_handlers(binding, bound).values():
            assert grpc_handler.handler is not None
            assert grpc_handler.handler("payload") == "result"
            called.add(grpc_handler.operation)

    assert called == operations
    for operation in operations:
        expected = operation if operation in tagged else None
        assert seen[operation] == [expected]
    assert host_event_wait._operation.get() is None


def test_untagged_handlers_are_bound_unchanged() -> None:
    def handler() -> None:
        return None

    assert server_handlers._tag_host_event_wait_operation("lookup", handler) is handler
    assert (
        server_handlers._tag_host_event_wait_operation("store", handler) is not handler
    )
