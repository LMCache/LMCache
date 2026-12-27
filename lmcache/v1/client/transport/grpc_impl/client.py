# SPDX-License-Identifier: Apache-2.0
"""Method-oriented client built directly from generated gRPC descriptors."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import Any, Callable
import threading
import uuid

# Third Party
import grpc

# First Party
from lmcache.v1.transport.errors import MPRequestError
from lmcache.v1.transport.futures import MessagingFuture, MessagingStream
from lmcache.v1.transport.grpc.auth import (
    GrpcClientAuthenticationInterceptor,
)
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    iter_methods,
)
from lmcache.v1.transport.grpc.endpoint import (
    CLIENT_ID_METADATA_KEY,
    parse_grpc_target,
)
from lmcache.v1.transport.grpc.method_registry import (
    GrpcMethodCodec,
    get_method_codec_registry,
)
from lmcache.v1.transport.grpc.utils import GRPC_CHANNEL_OPTIONS, request_error
from lmcache.v1.transport.request_client import RequestClient


def _client_closed_error() -> MPRequestError:
    """Give each failed request its own exception and traceback."""
    return MPRequestError("CLIENT_CLOSED", "gRPC client is closed")


@dataclass(frozen=True)
class _ClientRpc:
    stub_method: Any
    codec: GrpcMethodCodec


ClientRpcCallable = Callable[..., MessagingFuture[Any] | MessagingStream[Any]]


class GrpcMultiprocessClient(RequestClient):
    """Expose generated unary and server-streaming RPCs as client methods."""

    def __init__(self, server_url: str, api_key: str | None = None) -> None:
        target = parse_grpc_target(server_url)
        channel: grpc.Channel = grpc.insecure_channel(
            target, options=GRPC_CHANNEL_OPTIONS
        )
        if api_key is not None:
            channel = grpc.intercept_channel(
                channel, GrpcClientAuthenticationInterceptor(api_key)
            )
        self._channel = channel
        self._closed = False
        stubs: dict[str, Any] = {}
        self._rpc_methods: dict[str, _ClientRpc] = {}
        codec_registry = get_method_codec_registry()
        for binding, method in iter_methods():
            service_name = binding.descriptor.name
            stub = stubs.get(service_name)
            if stub is None:
                stub_class = getattr(binding.grpc_module, f"{service_name}Stub")
                stub = stub_class(self._channel)
                stubs[service_name] = stub
            name = client_method_name(method.name)
            if name in self._rpc_methods:
                raise RuntimeError(f"Duplicate gRPC client method: {name}")
            self._rpc_methods[name] = _ClientRpc(
                stub_method=getattr(stub, method.name),
                codec=codec_registry.by_full_name[method.full_name],
            )
        self._metadata = ((CLIENT_ID_METADATA_KEY, uuid.uuid4().bytes),)

    def __getattr__(self, name: str) -> ClientRpcCallable:
        """Resolve a generated RPC as a method-oriented client call."""
        rpc = self._rpc_methods.get(name)
        if rpc is None:
            raise AttributeError(
                f"{self.__class__.__name__!r} has no attribute {name!r}"
            )

        def invoke(
            *args: Any, **kwargs: Any
        ) -> MessagingFuture[Any] | MessagingStream[Any]:
            return self._call(rpc, args, kwargs)

        return invoke

    def __dir__(self) -> list[str]:
        """Include descriptor-derived RPC methods in introspection output."""
        return sorted(set(super().__dir__()) | set(self._rpc_methods))

    def cb_register_rope_v3(self, *args: Any, **kwargs: Any) -> MessagingFuture[Any]:
        """Call the compatibility alias for ``CbRegisterRope``."""
        return self.cb_register_rope(*args, **kwargs)

    def cb_unregister_rope_v3(self, *args: Any, **kwargs: Any) -> MessagingFuture[Any]:
        """Call the compatibility alias for ``CbUnregisterRope``."""
        return self.cb_unregister_rope(*args, **kwargs)

    def cb_retrieve_pre_computed_v3(
        self, *args: Any, **kwargs: Any
    ) -> MessagingFuture[Any]:
        """Call the compatibility alias for ``CbRetrievePreComputed``."""
        return self.cb_retrieve_pre_computed(*args, **kwargs)

    def close(self) -> None:
        """Close the underlying gRPC channel and reject subsequent calls."""
        self._closed = True
        self._channel.close()

    def _call(
        self,
        rpc: _ClientRpc,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> MessagingFuture[Any] | MessagingStream[Any]:
        if self._closed:
            raise _client_closed_error()
        request = rpc.codec.request_encoder(args, kwargs)
        if isinstance(rpc.stub_method, grpc.UnaryStreamMultiCallable):
            try:
                call = rpc.stub_method(
                    request, metadata=self._metadata, wait_for_ready=True
                )
            except ValueError as exc:
                if self._closed:
                    raise _client_closed_error() from exc
                raise

            def read(closed: threading.Event) -> Any:
                try:
                    return rpc.codec.response_decoder(next(call))
                except grpc.RpcError as exc:
                    raise request_error(exc) from exc

            return MessagingStream(read, call.cancel)

        future: MessagingFuture[Any] = MessagingFuture()
        try:
            call = rpc.stub_method.future(
                request,
                metadata=self._metadata,
                wait_for_ready=True,
            )
        except ValueError as exc:
            if self._closed:
                raise _client_closed_error() from exc
            raise

        def on_done(grpc_future: grpc.Future[Any]) -> None:
            try:
                result = rpc.codec.response_decoder(grpc_future.result())
            except grpc.RpcError as exc:
                error = request_error(exc)
                error.__cause__ = exc
                future.set_exception(error)
            except BaseException as exc:
                future.set_exception(exc)
            else:
                future.set_result(result)

        call.add_done_callback(on_done)
        return future


def _make_client_rpc_method(name: str) -> ClientRpcCallable:
    def rpc_method(
        self: GrpcMultiprocessClient,
        *args: Any,
        **kwargs: Any,
    ) -> MessagingFuture[Any] | MessagingStream[Any]:
        return self._call(self._rpc_methods[name], args, kwargs)

    rpc_method.__name__ = name
    rpc_method.__qualname__ = f"GrpcMultiprocessClient.{name}"
    return rpc_method


def _install_client_rpc_methods() -> None:
    """Install descriptor-derived RPC methods on the concrete client class."""
    for _, method in iter_methods():
        name = client_method_name(method.name)
        if name in GrpcMultiprocessClient.__dict__:
            raise RuntimeError(f"gRPC client method conflicts with {name!r}")
        setattr(GrpcMultiprocessClient, name, _make_client_rpc_method(name))


_install_client_rpc_methods()
