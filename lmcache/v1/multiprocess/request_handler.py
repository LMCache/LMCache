# SPDX-License-Identifier: Apache-2.0
"""Transport-neutral request handler metadata and discovery."""

# Standard
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, TypeVar, get_type_hints
import inspect

# First Party
from lmcache.v1.transport.rpc import RpcOperation, get_rpc_spec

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

    operation: RpcOperation | None
    handler_type: HandlerType
    requires_client_affinity: bool
    affinity_lane: str | None = None


@dataclass(frozen=True)
class BoundRequestHandler:
    """A bound module method plus its resolved operation metadata."""

    operation: RpcOperation
    handler: Callable[..., Any]
    options: RequestHandlerOptions


def request_handler(
    handler_type: HandlerType = HandlerType.SERIALIZED,
    *,
    operation: RpcOperation | None = None,
    requires_client_affinity: bool = False,
    affinity_lane: str | None = None,
) -> Callable[[F], F]:
    """Attach scheduling metadata; operation defaults to the method name.

    Args:
        handler_type: Scheduling policy for the handler.
        operation: Explicit RPC operation name; defaults to method name.
        requires_client_affinity: Route calls for the same client to one
            affinity worker thread.
        affinity_lane: Optional sub-lane within a client's affinity routing
            (for example, ``"retrieve"`` to decouple H2D retrieve dispatch
            from D2H store dispatch while keeping same-lane FIFO order).
            Requires ``requires_client_affinity=True``.

    Raises:
        ValueError: If ``requires_client_affinity`` is used with a non-BLOCKING
            handler type, or ``affinity_lane`` is set without client affinity.
    """
    if requires_client_affinity and handler_type is not HandlerType.BLOCKING:
        raise ValueError("Client affinity requires HandlerType.BLOCKING")
    if affinity_lane is not None and not requires_client_affinity:
        raise ValueError("affinity_lane requires requires_client_affinity=True")

    options = RequestHandlerOptions(
        operation=operation,
        handler_type=handler_type,
        requires_client_affinity=requires_client_affinity,
        affinity_lane=affinity_lane,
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


def _normalize_none_type(value: Any) -> Any:
    return type(None) if value is None else value


def validate_handler(
    operation: RpcOperation,
    handler: Callable[..., Any],
    rpc_client: type | None = None,
) -> None:
    """Check handler against operation's RPC types; raise TypeError on mismatch."""
    spec = get_rpc_spec(operation, rpc_client)
    handler_signature = inspect.signature(handler)
    hints = get_type_hints(handler)
    parameters = tuple(handler_signature.parameters.values())
    if parameters and parameters[0].name in {"self", "cls"}:
        parameters = parameters[1:]
    payload_types = tuple(
        hints.get(parameter.name, parameter.annotation) for parameter in parameters
    )
    response_type = hints.get("return", handler_signature.return_annotation)
    if payload_types != spec.payload_types:
        raise TypeError(
            f"Handler {handler.__qualname__} payload annotations "
            f"{payload_types!r} do not match RPC {operation!r} types "
            f"{spec.payload_types!r}"
        )
    if _normalize_none_type(response_type) != _normalize_none_type(
        spec.handler_response_type
    ):
        raise TypeError(
            f"Handler {handler.__qualname__} return annotation "
            f"{response_type!r} does not match RPC {operation!r} type "
            f"{spec.response_type!r}"
        )


def iter_request_handlers(
    module: object, rpc_client: type | None = None
) -> tuple[BoundRequestHandler, ...]:
    """Discover decorated module handlers and validate them against RPC specs."""
    handlers: list[BoundRequestHandler] = []
    seen: set[RpcOperation] = set()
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
        validate_handler(operation, handler, rpc_client)
        seen.add(operation)
        handlers.append(
            BoundRequestHandler(
                operation=operation,
                handler=handler,
                options=options,
            )
        )
    return tuple(handlers)
