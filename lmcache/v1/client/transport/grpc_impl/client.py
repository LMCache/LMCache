# SPDX-License-Identifier: Apache-2.0
"""Method-oriented client built directly from generated gRPC descriptors."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import Any, Callable, cast
import threading
import uuid

# Third Party
import grpc

# First Party
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.transport.errors import MPRequestError, MPServerUnavailableError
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
from lmcache.v1.transport.rpc_context import (
    RpcContext,
    build_rpc_metadata,
    get_rpc_context,
)

_DATA_PLANE_TIMEOUT_S = 15.0
_DEFAULT_RPC_TIMEOUT_S = 30.0
_WAIT_FOR_READY_TIMEOUT_S = 120.0

# Startup/bootstrap RPCs may wait for the server to become ready within a
# finite timeout unless overridden via rpc_context (for example, heartbeat
# probes explicitly set wait_for_ready=False). Data-plane and operational RPCs
# fail fast so they never queue indefinitely across a server stall or restart.
_WAIT_FOR_READY_RPCS = frozenset(
    {
        "ping",
        "get_chunk_size",
        "register_kv_cache",
        "register_kv_cache_engine_driven_context",
    }
)
_DATA_PLANE_RPCS = frozenset(
    {
        "store",
        "retrieve",
        "store_q",
        "sdk_store",
        "sdk_retrieve",
        "prepare_store",
        "commit_store",
        "prepare_retrieve",
        "commit_retrieve",
        "cb_retrieve_pre_computed",
    }
)


def _resolve_call_options(
    rpc_name: str, rpc_ctx: RpcContext | None
) -> tuple[bool, float]:
    """Resolve ``(wait_for_ready, timeout_s)`` for one unary gRPC call."""
    if rpc_ctx is not None and rpc_ctx.wait_for_ready is not None:
        wait_for_ready = rpc_ctx.wait_for_ready
    else:
        wait_for_ready = rpc_name in _WAIT_FOR_READY_RPCS

    if rpc_ctx is not None and rpc_ctx.timeout_s is not None:
        timeout = rpc_ctx.timeout_s
    elif rpc_name in _DATA_PLANE_RPCS:
        timeout = _DATA_PLANE_TIMEOUT_S
    elif rpc_name in _WAIT_FOR_READY_RPCS:
        timeout = _WAIT_FOR_READY_TIMEOUT_S
    else:
        timeout = _DEFAULT_RPC_TIMEOUT_S
    return wait_for_ready, timeout


def _client_request_error(
    rpc_name: str, exc: grpc.RpcError
) -> LMCacheTimeoutError | MPServerUnavailableError | MPRequestError:
    """Convert a gRPC client failure into the LMCache request error contract."""
    call = cast(grpc.Call, exc)
    if call.code() is grpc.StatusCode.DEADLINE_EXCEEDED:
        details = call.details() or "Deadline Exceeded"
        return LMCacheTimeoutError(f"LMCache gRPC {rpc_name} timed out: {details}")
    return request_error(exc)


@dataclass(frozen=True)
class _ClientRpc:
    stub_method: Any
    codec: GrpcMethodCodec
    name: str = ""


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
                name=name,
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
        rpc_ctx = get_rpc_context()
        extra_metadata = build_rpc_metadata(rpc_ctx)
        call_metadata = (
            self._metadata + extra_metadata if extra_metadata else self._metadata
        )
        if isinstance(rpc.stub_method, grpc.UnaryStreamMultiCallable):
            call = rpc.stub_method(request, metadata=call_metadata, wait_for_ready=True)

            def read(closed: threading.Event) -> Any:
                try:
                    return rpc.codec.response_decoder(next(call))
                except grpc.RpcError as exc:
                    raise request_error(exc) from exc

            return MessagingStream(read, call.cancel)
        future: MessagingFuture[Any] = MessagingFuture()
        wait_for_ready, timeout = _resolve_call_options(rpc.name, rpc_ctx)
        call = rpc.stub_method.future(
            request,
            metadata=call_metadata,
            wait_for_ready=wait_for_ready,
            timeout=timeout,
        )
        future.set_cancel_callback(call.cancel)

        def on_done(grpc_future: grpc.Future[Any]) -> None:
            if grpc_future.cancelled():
                future.set_exception(
                    MPServerUnavailableError("CANCELLED", "gRPC request cancelled")
                )
                return
            try:
                result = rpc.codec.response_decoder(grpc_future.result())
            except grpc.FutureCancelledError as exc:
                cancel_err = MPServerUnavailableError(
                    "CANCELLED", "gRPC request cancelled"
                )
                cancel_err.__cause__ = exc
                future.set_exception(cancel_err)
            except grpc.FutureTimeoutError as exc:
                timeout_err = LMCacheTimeoutError(f"LMCache gRPC {rpc.name} timed out")
                timeout_err.__cause__ = exc
                future.set_exception(timeout_err)
            except grpc.RpcError as exc:
                error = _client_request_error(rpc.name, exc)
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
