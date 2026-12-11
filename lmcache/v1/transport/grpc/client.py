# SPDX-License-Identifier: Apache-2.0
"""Client for the generated gRPC services of one package."""

# Future
from __future__ import annotations

# Standard
from types import ModuleType
from typing import Any, Callable
import threading
import uuid

# Third Party
from google.protobuf.message import Message
import grpc

# First Party
from lmcache.v1.transport.auth import load_request_client_api_key
from lmcache.v1.transport.futures import MessagingFuture, MessagingStream
from lmcache.v1.transport.grpc._proto_gen.cache_server import client as client_services
from lmcache.v1.transport.grpc.auth import GrpcClientAuthenticationInterceptor
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    iter_package_methods,
)
from lmcache.v1.transport.grpc.endpoint import CLIENT_ID_METADATA_KEY, parse_grpc_target
from lmcache.v1.transport.grpc.utils import GRPC_CHANNEL_OPTIONS, request_error

RpcCall = Callable[..., Any]


class GrpcMultiprocessClient:
    """Call the RPCs of a generated service package with its messages.

    Each RPC is an attribute named after the method in snake case, so
    ``LookupService.Lookup`` is ``client.lookup(request)``. A unary call
    returns a ``MessagingFuture`` of the reply and a server-streaming call a
    ``MessagingStream`` of replies. Both take optional ``timeout`` and
    ``wait_for_ready`` keyword arguments for the gRPC call.

    Args:
        server_url: ``grpc://host:port``, ``grpc+unix:///path`` or a bare
            ``host:port``. ``tcp://`` is read as ``grpc://``.
        api_key: Credential to send. The shared environment sources are used
            when omitted.
        service_package: Generated package whose services this client calls.
    """

    def __init__(
        self,
        server_url: str,
        api_key: str | None = None,
        *,
        service_package: ModuleType = client_services,
    ) -> None:
        server_url = server_url.strip()
        scheme, sep, target = server_url.partition("://")
        if sep and scheme.lower() == "tcp":
            server_url = f"grpc://{target}"
        api_key = load_request_client_api_key(api_key)
        channel: grpc.Channel = grpc.insecure_channel(
            parse_grpc_target(server_url), options=GRPC_CHANNEL_OPTIONS
        )
        if api_key is not None:
            channel = grpc.intercept_channel(
                channel, GrpcClientAuthenticationInterceptor(api_key)
            )
        self._channel = channel
        self._metadata = ((CLIENT_ID_METADATA_KEY, uuid.uuid4().bytes),)
        stubs: dict[str, Any] = {}
        self._methods: dict[str, Any] = {}
        for binding, method in iter_package_methods(service_package):
            service = binding.descriptor.name
            if service not in stubs:
                stubs[service] = getattr(binding.grpc_module, f"{service}Stub")(channel)
            name = client_method_name(method.name)
            if name in self._methods:
                raise RuntimeError(f"Duplicate gRPC client method: {name}")
            self._methods[name] = getattr(stubs[service], method.name)

    def __getattr__(self, name: str) -> RpcCall:
        method = self.__dict__.get("_methods", {}).get(name)
        if method is None:
            raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")
        if isinstance(method, grpc.UnaryStreamMultiCallable):
            return lambda request, **options: self._stream(method, request, **options)
        return lambda request, **options: self._unary(method, request, **options)

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(self._methods))

    def close(self) -> None:
        """Close the underlying gRPC channel."""
        self._channel.close()

    def _unary(
        self,
        method: grpc.UnaryUnaryMultiCallable,
        request: Message,
        timeout: float | None = None,
        wait_for_ready: bool = True,
    ) -> MessagingFuture[Any]:
        future: MessagingFuture[Any] = MessagingFuture()
        call = method.future(
            request,
            timeout=timeout,
            metadata=self._metadata,
            wait_for_ready=wait_for_ready,
        )

        def on_done(grpc_future: grpc.Future[Any]) -> None:
            try:
                reply = grpc_future.result()
            except grpc.RpcError as exc:
                error = request_error(exc)
                error.__cause__ = exc
                future.set_exception(error)
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(reply)

        call.add_done_callback(on_done)
        return future

    def _stream(
        self,
        method: grpc.UnaryStreamMultiCallable,
        request: Message,
        timeout: float | None = None,
        wait_for_ready: bool = True,
    ) -> MessagingStream[Any]:
        call = method(
            request,
            timeout=timeout,
            metadata=self._metadata,
            wait_for_ready=wait_for_ready,
        )

        def read(_closed: threading.Event) -> Any:
            try:
                return next(call)
            except grpc.RpcError as exc:
                raise request_error(exc) from exc

        return MessagingStream(read, call.cancel)
