# SPDX-License-Identifier: Apache-2.0
"""Registration and scheduling metadata for MP gRPC handlers."""

# Standard
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, TypeVar, get_origin, get_type_hints
import inspect

# First Party
from lmcache.v1.multiprocess.deferred import unwrap_deferred_type
from lmcache.v1.transport.futures import MessagingStream

F = TypeVar("F", bound=Callable[..., Any])

_HANDLER_OPTIONS_ATTR = "__lmcache_request_handler_options__"


class HandlerType(Enum):
    """Select how a request handler is executed."""

    SERIALIZED = auto()
    BLOCKING = auto()
    NON_BLOCKING = auto()


@dataclass(frozen=True)
class RequestHandlerOptions:
    """Scheduling metadata for a decorated request handler."""

    operation: str | None
    handler_type: HandlerType
    requires_client_affinity: bool


@dataclass(frozen=True)
class BoundRequestHandler:
    """A bound module method plus its resolved operation metadata."""

    operation: str
    handler: Callable[..., Any]
    options: RequestHandlerOptions


def request_handler(
    handler_type: HandlerType = HandlerType.SERIALIZED,
    *,
    operation: str | None = None,
    requires_client_affinity: bool = False,
) -> Callable[[F], F]:
    """Schedule a handler for one protobuf request and its response or stream.

    The operation defaults to the Python method name.
    """
    if requires_client_affinity and handler_type is not HandlerType.BLOCKING:
        raise ValueError("Client affinity requires HandlerType.BLOCKING")

    options = RequestHandlerOptions(
        operation=operation,
        handler_type=handler_type,
        requires_client_affinity=requires_client_affinity,
    )

    def decorate(func: F) -> F:
        setattr(func, _HANDLER_OPTIONS_ATTR, options)
        return func

    return decorate


def get_request_handler_options(
    handler: Callable[..., Any],
) -> RequestHandlerOptions | None:
    """Return handler metadata, if the callable is decorated."""
    source = getattr(handler, "__func__", handler)
    return getattr(source, _HANDLER_OPTIONS_ATTR, None)


def get_handler_response_type(handler: Callable[..., Any]) -> Any:
    """Return the type a handler puts on the wire: its return annotation,
    with Deferred[T] read as T.

    Raises:
        TypeError: If a handler without client affinity, or a streaming
            handler, returns a Deferred.
    """
    return_annotation = get_type_hints(handler).get(
        "return", inspect.signature(handler).return_annotation
    )
    response_type = unwrap_deferred_type(return_annotation)
    if response_type is not return_annotation:
        options = get_request_handler_options(handler)
        if options is None or not options.requires_client_affinity:
            raise TypeError(
                f"Handler {handler.__qualname__} returns a Deferred, which "
                "requires client affinity"
            )
        if get_origin(response_type) is MessagingStream:
            raise TypeError(
                f"Handler {handler.__qualname__} returns a Deferred stream, "
                "which is not supported"
            )
    return response_type


def iter_request_handlers(
    module: object,
) -> tuple[BoundRequestHandler, ...]:
    """Discover decorated module handlers and reject duplicate operation names."""
    handlers: list[BoundRequestHandler] = []
    seen: set[str] = set()
    module_type = module if inspect.isclass(module) else type(module)
    for name, source in inspect.getmembers(module_type, predicate=callable):
        options = get_request_handler_options(source)
        if options is None:
            continue
        operation = options.operation or name
        handler = getattr(module, name)
        if operation in seen:
            raise ValueError(
                f"{module_type.__name__} has multiple handlers for {operation!r}"
            )
        get_handler_response_type(handler)
        seen.add(operation)
        handlers.append(
            BoundRequestHandler(
                operation=operation,
                handler=handler,
                options=options,
            )
        )
    return tuple(handlers)
