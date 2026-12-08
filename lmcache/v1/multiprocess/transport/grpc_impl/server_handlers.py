# SPDX-License-Identifier: Apache-2.0
"""Handler binding shared by the sync and aio gRPC request servers."""

# Standard
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Callable

# Third Party
import grpc

# First Party
from lmcache.v1.multiprocess.request_handler import (
    BoundRequestHandler,
    HandlerType,
    iter_request_handlers,
)
from lmcache.v1.multiprocess.transport.grpc_impl.method_adapters import (
    METHOD_ADAPTERS,
    MethodAdapter,
)
from lmcache.v1.transport.grpc.descriptors import ServiceBinding, client_method_name
from lmcache.v1.transport.grpc.endpoint import CLIENT_ID_METADATA_KEY

GRPC_SERVER_OPTIONS = (
    ("grpc.max_send_message_length", -1),
    ("grpc.max_receive_message_length", -1),
    # gRPC binds with SO_REUSEPORT by default, so a second server on the same
    # port would start and split the clients instead of failing.
    ("grpc.so_reuseport", 0),
)


@dataclass
class GrpcRequestHandler:
    """A module handler bound to one generated gRPC method."""

    operation: str
    handler: Callable[..., Any] | None
    handler_type: HandlerType
    requires_client_affinity: bool
    adapter: MethodAdapter


def bind_module_handlers(
    modules: Sequence[object],
) -> dict[str, BoundRequestHandler]:
    """Collect the decorated handlers of server modules by operation.

    Args:
        modules: Ordered business modules. A later module overrides an
            earlier handler for the same operation.

    Returns:
        The bound handlers, keyed by operation name.
    """
    handlers_by_operation: dict[str, BoundRequestHandler] = {}
    for module in modules:
        for registered in iter_request_handlers(module):
            handlers_by_operation[registered.operation] = registered
    return handlers_by_operation


def build_service_handlers(
    binding: ServiceBinding,
    handlers_by_operation: dict[str, BoundRequestHandler],
) -> dict[str, GrpcRequestHandler]:
    """Match every method of a generated service with its module handler.

    Methods without a module handler are kept with ``handler=None`` so the
    server can answer them with ``UNIMPLEMENTED``.

    Args:
        binding: The generated service to serve.
        handlers_by_operation: Handlers from ``bind_module_handlers``.

    Returns:
        The handler for every method, keyed by the method's full name.

    Raises:
        KeyError: If a generated method has no protobuf adapter.
    """
    service_handlers: dict[str, GrpcRequestHandler] = {}
    for method in binding.descriptor.methods:
        operation = client_method_name(method.name)
        bound_handler = handlers_by_operation.get(operation)
        service_handlers[method.full_name] = GrpcRequestHandler(
            operation=operation,
            handler=(bound_handler.handler if bound_handler is not None else None),
            handler_type=(
                bound_handler.options.handler_type
                if bound_handler is not None
                else HandlerType.SERIALIZED
            ),
            requires_client_affinity=(
                bound_handler.options.requires_client_affinity
                if bound_handler is not None
                else False
            ),
            adapter=METHOD_ADAPTERS[operation],
        )
    return service_handlers


def client_affinity_key(
    context: grpc.ServicerContext | grpc.aio.ServicerContext,
) -> int:
    """Return the key that keeps one client's affinity handlers on one worker.

    Clients send a random ID in their metadata; callers without one fall back
    to their peer address.

    Args:
        context: The call's servicer context, sync or aio.

    Returns:
        A hash identifying the calling client.
    """
    for key, value in context.invocation_metadata() or ():
        if key == CLIENT_ID_METADATA_KEY:
            return hash(value)
    return hash(context.peer())
