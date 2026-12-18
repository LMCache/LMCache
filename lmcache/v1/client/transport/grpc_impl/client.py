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
from lmcache.v1.transport.grpc.tls import GrpcClientTLSConfig
from lmcache.v1.transport.grpc.utils import GRPC_CHANNEL_OPTIONS, request_error
from lmcache.v1.transport.request_client import RequestClient


@dataclass(frozen=True)
class _ClientRpc:
    stub_method: Any
    codec: GrpcMethodCodec


ClientRpcCallable = Callable[..., MessagingFuture[Any] | MessagingStream[Any]]


class GrpcMultiprocessClient(RequestClient):
    """Expose generated unary and server-streaming RPCs as client methods."""

    def __init__(
        self,
        server_url: str,
        api_key: str | None = None,
        *,
        tls_config: GrpcClientTLSConfig | None = None,
    ) -> None:
        """Open a request channel to an MP gRPC server.

        Args:
            server_url: Endpoint to dial.
            api_key: Optional bearer key for unary and streaming RPCs.
            tls_config: Optional TLS settings. Omit for a plaintext channel.

        Raises:
            ValueError: If the URL is invalid or a configured TLS file is
                unreadable or empty.
        """
        target = parse_grpc_target(server_url)
        channel: grpc.Channel
        if tls_config is not None and tls_config.enabled:
            options: tuple[tuple[str, int | str], ...] = GRPC_CHANNEL_OPTIONS
            if tls_config.server_name_override is not None:
                options = (
                    *options,
                    ("grpc.ssl_target_name_override", tls_config.server_name_override),
                )
            channel = grpc.secure_channel(
                target, tls_config.channel_credentials(), options=options
            )
        else:
            channel = grpc.insecure_channel(target, options=GRPC_CHANNEL_OPTIONS)
        if api_key is not None:
            channel = grpc.intercept_channel(
                channel, GrpcClientAuthenticationInterceptor(api_key)
            )
        self._channel = channel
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
        """Close the underlying gRPC channel."""
        self._channel.close()

    def _call(
        self,
        rpc: _ClientRpc,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> MessagingFuture[Any] | MessagingStream[Any]:
        request = rpc.codec.request_encoder(args, kwargs)
        if isinstance(rpc.stub_method, grpc.UnaryStreamMultiCallable):
            call = rpc.stub_method(
                request, metadata=self._metadata, wait_for_ready=True
            )

            def read(closed: threading.Event) -> Any:
                try:
                    return rpc.codec.response_decoder(next(call))
                except grpc.RpcError as exc:
                    raise request_error(exc) from exc

            return MessagingStream(read, call.cancel)
        future: MessagingFuture[Any] = MessagingFuture()
        call = rpc.stub_method.future(
            request,
            metadata=self._metadata,
            wait_for_ready=True,
        )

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
