# SPDX-License-Identifier: Apache-2.0
"""Client for the generated gRPC services of one listener."""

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
from lmcache.v1.transport.futures import MessagingFuture, MessagingStream
from lmcache.v1.transport.grpc._proto_gen.cache_server import client
from lmcache.v1.transport.grpc.auth import GrpcClientAuthenticationInterceptor
from lmcache.v1.transport.grpc.descriptors import client_method_name, iter_methods
from lmcache.v1.transport.grpc.endpoint import CLIENT_ID_METADATA_KEY, parse_grpc_target
from lmcache.v1.transport.grpc.utils import GRPC_CHANNEL_OPTIONS, request_error

RpcCall = Callable[[Message], Any]


class GrpcMultiprocessClient:
    """Call a listener's RPCs with the generated request and reply messages.

    Each RPC is an attribute named after the method in snake case, so
    ``LookupService.Lookup`` is ``client.lookup(request)``. A unary call
    returns a ``MessagingFuture`` of the reply and a server-streaming call a
    ``MessagingStream`` of replies.
    """

    def __init__(
        self,
        server_url: str,
        api_key: str | None = None,
        *,
        service_package: ModuleType = client,
    ) -> None:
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
        for binding, method in iter_methods(service_package=service_package):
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
            return lambda request: self._stream(method, request)
        return lambda request: self._unary(method, request)

    def __dir__(self) -> list[str]:
        return sorted(set(super().__dir__()) | set(self._methods))

    def close(self) -> None:
        """Close the underlying gRPC channel."""
        self._channel.close()

    def _unary(
        self, method: grpc.UnaryUnaryMultiCallable, request: Message
    ) -> MessagingFuture[Any]:
        future: MessagingFuture[Any] = MessagingFuture()
        call = method.future(request, metadata=self._metadata, wait_for_ready=True)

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
        self, method: grpc.UnaryStreamMultiCallable, request: Message
    ) -> MessagingStream[Any]:
        call = method(request, metadata=self._metadata, wait_for_ready=True)

        def read(_closed: threading.Event) -> Any:
            try:
                return next(call)
            except grpc.RpcError as exc:
                raise request_error(exc) from exc

        return MessagingStream(read, call.cancel)
