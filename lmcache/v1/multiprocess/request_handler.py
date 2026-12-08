# SPDX-License-Identifier: Apache-2.0
"""Registration and scheduling metadata for MP gRPC handlers."""

# Standard
from dataclasses import dataclass
from enum import Enum, auto
from typing import Any, Callable, TypeVar
import inspect

# Third Party
import msgspec

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.transport.grpc._proto_gen import common_pb2 as common_pb


def cache_key_from_proto(value: common_pb.IpcCacheServerKey) -> IPCCacheServerKey:
    """Convert the cache key from protobuf."""
    return IPCCacheServerKey(
        model_name=value.model_name,
        world_size=value.world_size,
        worker_id=value.worker_id if value.HasField("worker_id") else None,
        token_bytes=value.token_bytes,
        start=value.start,
        end=value.end,
        request_id=value.request_id,
        cache_salt=value.cache_salt,
        request_configs=(
            msgspec.msgpack.decode(value.encoded_request_configs, type=dict)
            if value.encoded_request_configs
            else {}
        )
        if value.HasField("encoded_request_configs")
        else None,
        chunk_hashes=value.chunk_hashes,
    )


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
        seen.add(operation)
        handlers.append(
            BoundRequestHandler(
                operation=operation,
                handler=handler,
                options=options,
            )
        )
    return tuple(handlers)
