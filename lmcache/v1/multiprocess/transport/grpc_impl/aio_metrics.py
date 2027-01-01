# SPDX-License-Identifier: Apache-2.0
"""OpenTelemetry gRPC server metrics interceptor for ``grpc.aio``.

``grpcio-observability``'s ``OpenTelemetryPlugin`` holds its census buffer
mutex while constructing Python ``StatsData`` objects (which requires the GIL),
while ``grpc.aio``'s event-loop thread holds the GIL inside C callbacks when
acquiring the same mutex in ``AddCensusDataToBuffer`` (``grpc/grpc#43522``).
Under concurrent load the two threads deadlock and freeze the ``grpc-aio-loop``.

This interceptor records the gRFC A66 ``grpc.server.call.*`` instruments
directly into the active OpenTelemetry ``MeterProvider`` without registering
``grpcio-observability``'s global census plugin.

TODO(grpc/grpc#43678): Remove ``GrpcAioServerMetricsInterceptor`` and re-enable
``grpcio-observability``'s ``OpenTelemetryPlugin`` for ``grpc.aio`` once
https://github.com/grpc/grpc/pull/43678 is released.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from typing import Any, cast
import asyncio
import functools
import inspect
import time

# Third Party
from opentelemetry import metrics
import grpc

_METER_NAME = "lmcache.grpc_aio"
_UNREGISTERED_METHOD = "other"
_STARTED_DESCRIPTION = "Number of server calls started"
_DURATION_DESCRIPTION = (
    "End-to-end time taken to complete a call from server transport's perspective"
)
_SENT_SIZE_DESCRIPTION = "Compressed message bytes sent per server call"
_RCVD_SIZE_DESCRIPTION = "Compressed message bytes received per server call"


def _byte_length(payload: Any) -> int:
    if isinstance(payload, (bytes, bytearray, memoryview)):
        return len(payload)
    return 0


def _unwrap_callable(fn: Any) -> Any:
    while isinstance(fn, functools.partial):
        fn = fn.func
    if inspect.isfunction(fn) or inspect.ismethod(fn):
        return fn
    call_attr = getattr(fn, "__call__", None)  # noqa: B004
    return call_attr if call_attr is not None else fn


def _is_coroutine_callable(fn: Any) -> bool:
    return inspect.iscoroutinefunction(fn) or inspect.iscoroutinefunction(
        _unwrap_callable(fn)
    )


def _is_async_gen_callable(fn: Any) -> bool:
    return inspect.isasyncgenfunction(fn) or inspect.isasyncgenfunction(
        _unwrap_callable(fn)
    )


class _SyncContextProxy:
    """Forward ``grpc.ServicerContext`` calls while capturing status codes.

    ``grpc.aio``'s ``migration_thread_pool`` passes Cython's
    ``_SyncServicerContext`` to synchronous handlers, which exposes
    ``set_code`` and ``abort`` without a ``code()`` getter.
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.recorded_code: grpc.StatusCode | None = None

    def set_code(self, code: grpc.StatusCode) -> None:
        self.recorded_code = code
        self._inner.set_code(code)

    def abort(self, code: grpc.StatusCode, details: str) -> Any:
        self.recorded_code = code
        return self._inner.abort(code, details)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _AioWriteContextProxy:
    """Serialize ``await context.write(...)`` payloads for streaming handlers.

    Wrapped ``RpcMethodHandler`` instances set ``response_serializer=None`` so
    serialized byte lengths can be recorded once per message; proxying
    ``write`` ensures coroutine-style streaming handlers that push responses via
    ``await context.write(msg)`` instead of ``yield msg`` serialize and count
    each frame identically.
    """

    def __init__(
        self,
        inner: grpc.aio.ServicerContext,
        serialize: Callable[[Any], Any],
    ) -> None:
        self._inner = inner
        self._serialize = serialize

    async def write(self, message: Any) -> None:
        await self._inner.write(self._serialize(message))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _resolve_error_status(
    context: grpc.aio.ServicerContext,
    default: grpc.StatusCode,
) -> grpc.StatusCode:
    code = context.code()
    if isinstance(code, grpc.StatusCode) and code is not grpc.StatusCode.OK:
        return code
    return default


def _resolve_ok_status(context: grpc.aio.ServicerContext) -> grpc.StatusCode:
    code = context.code()
    if isinstance(code, grpc.StatusCode) and code is not grpc.StatusCode.OK:
        return code
    return grpc.StatusCode.OK


def _resolve_sync_error_status(
    proxy: _SyncContextProxy,
    default: grpc.StatusCode,
) -> grpc.StatusCode:
    code = proxy.recorded_code
    if isinstance(code, grpc.StatusCode) and code is not grpc.StatusCode.OK:
        return code
    return default


def _resolve_sync_ok_status(proxy: _SyncContextProxy) -> grpc.StatusCode:
    code = proxy.recorded_code
    if isinstance(code, grpc.StatusCode) and code is not grpc.StatusCode.OK:
        return code
    return grpc.StatusCode.OK


# TODO(grpc/grpc#43678): Remove GrpcAioServerMetricsInterceptor once
# https://github.com/grpc/grpc/pull/43678 is released.
class GrpcAioServerMetricsInterceptor(grpc.aio.ServerInterceptor):
    """Record ``grpc.server.call.*`` OpenTelemetry metrics on ``grpc.aio``."""

    def __init__(self) -> None:
        meter = metrics.get_meter(_METER_NAME)
        self._started = meter.create_counter(
            "grpc.server.call.started",
            unit="{call}",
            description=_STARTED_DESCRIPTION,
        )
        self._duration = meter.create_histogram(
            "grpc.server.call.duration",
            unit="s",
            description=_DURATION_DESCRIPTION,
        )
        self._sent_size = meter.create_histogram(
            "grpc.server.call.sent_total_compressed_message_size",
            unit="By",
            description=_SENT_SIZE_DESCRIPTION,
        )
        self._rcvd_size = meter.create_histogram(
            "grpc.server.call.rcvd_total_compressed_message_size",
            unit="By",
            description=_RCVD_SIZE_DESCRIPTION,
        )

    def _record_end(
        self,
        method: str,
        status: grpc.StatusCode,
        started_at: float,
        rcvd_bytes: int,
        sent_bytes: int,
    ) -> None:
        elapsed = max(0.0, time.perf_counter() - started_at)
        attrs = {"grpc.method": method, "grpc.status": status.name}
        self._duration.record(elapsed, attrs)
        self._sent_size.record(sent_bytes, attrs)
        self._rcvd_size.record(rcvd_bytes, attrs)

    async def intercept_service(
        self,
        continuation: Callable[
            [grpc.HandlerCallDetails], Awaitable[grpc.RpcMethodHandler | None]
        ],
        handler_call_details: grpc.HandlerCallDetails,
    ) -> grpc.RpcMethodHandler | None:
        """Wrap the resolved RPC method handler to emit ``grpc.server.call.*``."""
        handler = await continuation(handler_call_details)
        if handler is None:
            # gRFC A66: aggregate unregistered methods under "other" so
            # arbitrary client paths cannot cause label cardinality explosion.
            now = time.perf_counter()
            self._started.add(1, {"grpc.method": _UNREGISTERED_METHOD})
            self._record_end(
                _UNREGISTERED_METHOD, grpc.StatusCode.UNIMPLEMENTED, now, 0, 0
            )
            return None

        # Match grpcio-observability and native_metrics: strip leading slash.
        method = (handler_call_details.method or "").lstrip("/")
        orig_deser = handler.request_deserializer
        orig_ser = handler.response_serializer
        rcvd_bytes = 0
        sent_bytes = 0

        def deserialize(raw: bytes) -> Any:
            nonlocal rcvd_bytes
            rcvd_bytes += _byte_length(raw)
            return orig_deser(raw) if orig_deser is not None else raw

        def serialize_message(msg: Any) -> Any:
            nonlocal sent_bytes
            raw = orig_ser(msg) if orig_ser is not None else msg
            sent_bytes += _byte_length(raw)
            return raw

        if not handler.request_streaming and not handler.response_streaming:
            behavior = handler.unary_unary
            assert behavior is not None

            if _is_coroutine_callable(behavior):

                async def unary_unary(
                    request: Any, context: grpc.aio.ServicerContext
                ) -> Any:
                    started_at = time.perf_counter()
                    self._started.add(1, {"grpc.method": method})
                    status = grpc.StatusCode.OK
                    try:
                        response = await behavior(request, context)
                        raw_response = serialize_message(response)
                        status = _resolve_ok_status(context)
                        return raw_response
                    except grpc.aio.AbortError:
                        status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                        raise
                    except asyncio.CancelledError:
                        status = _resolve_error_status(
                            context, grpc.StatusCode.CANCELLED
                        )
                        raise
                    except BaseException:
                        status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                        raise
                    finally:
                        self._record_end(
                            method, status, started_at, rcvd_bytes, sent_bytes
                        )

                return grpc.unary_unary_rpc_method_handler(
                    unary_unary,
                    request_deserializer=deserialize,
                    response_serializer=None,
                )

            def sync_unary_unary(request: Any, context: grpc.ServicerContext) -> Any:
                started_at = time.perf_counter()
                self._started.add(1, {"grpc.method": method})
                proxy = _SyncContextProxy(context)
                status = grpc.StatusCode.OK
                try:
                    response = behavior(request, proxy)
                    raw_response = serialize_message(response)
                    status = _resolve_sync_ok_status(proxy)
                    return raw_response
                except BaseException:
                    status = _resolve_sync_error_status(proxy, grpc.StatusCode.UNKNOWN)
                    raise
                finally:
                    self._record_end(method, status, started_at, rcvd_bytes, sent_bytes)

            return grpc.unary_unary_rpc_method_handler(
                sync_unary_unary,
                request_deserializer=deserialize,
                response_serializer=None,
            )

        if not handler.request_streaming and handler.response_streaming:
            behavior = handler.unary_stream
            assert behavior is not None

            if _is_async_gen_callable(behavior):

                async def unary_stream(
                    request: Any, context: grpc.aio.ServicerContext
                ) -> AsyncIterator[Any]:
                    started_at = time.perf_counter()
                    self._started.add(1, {"grpc.method": method})
                    write_ctx = _AioWriteContextProxy(context, serialize_message)
                    status = grpc.StatusCode.OK
                    try:
                        async for response in behavior(request, cast(Any, write_ctx)):
                            yield serialize_message(response)
                        status = _resolve_ok_status(context)
                    except grpc.aio.AbortError:
                        status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                        raise
                    except asyncio.CancelledError:
                        status = _resolve_error_status(
                            context, grpc.StatusCode.CANCELLED
                        )
                        raise
                    except BaseException:
                        status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                        raise
                    finally:
                        self._record_end(
                            method, status, started_at, rcvd_bytes, sent_bytes
                        )

                return grpc.unary_stream_rpc_method_handler(
                    unary_stream,
                    request_deserializer=deserialize,
                    response_serializer=None,
                )

            if _is_coroutine_callable(behavior):

                async def coro_unary_stream(
                    request: Any, context: grpc.aio.ServicerContext
                ) -> None:
                    started_at = time.perf_counter()
                    self._started.add(1, {"grpc.method": method})
                    write_ctx = _AioWriteContextProxy(context, serialize_message)
                    status = grpc.StatusCode.OK
                    try:
                        await behavior(request, cast(Any, write_ctx))
                        status = _resolve_ok_status(context)
                    except grpc.aio.AbortError:
                        status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                        raise
                    except asyncio.CancelledError:
                        status = _resolve_error_status(
                            context, grpc.StatusCode.CANCELLED
                        )
                        raise
                    except BaseException:
                        status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                        raise
                    finally:
                        self._record_end(
                            method, status, started_at, rcvd_bytes, sent_bytes
                        )

                return grpc.unary_stream_rpc_method_handler(
                    coro_unary_stream,
                    request_deserializer=deserialize,
                    response_serializer=None,
                )

            def sync_unary_stream(
                request: Any, context: grpc.ServicerContext
            ) -> Iterator[Any]:
                started_at = time.perf_counter()
                self._started.add(1, {"grpc.method": method})
                proxy = _SyncContextProxy(context)
                status = grpc.StatusCode.OK
                try:
                    for response in behavior(request, proxy):
                        yield serialize_message(response)
                    status = _resolve_sync_ok_status(proxy)
                except BaseException:
                    status = _resolve_sync_error_status(proxy, grpc.StatusCode.UNKNOWN)
                    raise
                finally:
                    self._record_end(method, status, started_at, rcvd_bytes, sent_bytes)

            return grpc.unary_stream_rpc_method_handler(
                sync_unary_stream,
                request_deserializer=deserialize,
                response_serializer=None,
            )

        if handler.request_streaming and not handler.response_streaming:
            behavior = handler.stream_unary
            assert behavior is not None

            if _is_coroutine_callable(behavior):

                async def stream_unary(
                    request_iterator: AsyncIterator[Any],
                    context: grpc.aio.ServicerContext,
                ) -> Any:
                    started_at = time.perf_counter()
                    self._started.add(1, {"grpc.method": method})
                    status = grpc.StatusCode.OK
                    try:
                        response = await behavior(request_iterator, context)
                        raw_response = serialize_message(response)
                        status = _resolve_ok_status(context)
                        return raw_response
                    except grpc.aio.AbortError:
                        status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                        raise
                    except asyncio.CancelledError:
                        status = _resolve_error_status(
                            context, grpc.StatusCode.CANCELLED
                        )
                        raise
                    except BaseException:
                        status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                        raise
                    finally:
                        self._record_end(
                            method, status, started_at, rcvd_bytes, sent_bytes
                        )

                return grpc.stream_unary_rpc_method_handler(
                    stream_unary,
                    request_deserializer=deserialize,
                    response_serializer=None,
                )

            def sync_stream_unary(
                request_iterator: Iterator[Any],
                context: grpc.ServicerContext,
            ) -> Any:
                started_at = time.perf_counter()
                self._started.add(1, {"grpc.method": method})
                proxy = _SyncContextProxy(context)
                status = grpc.StatusCode.OK
                try:
                    response = behavior(request_iterator, proxy)
                    raw_response = serialize_message(response)
                    status = _resolve_sync_ok_status(proxy)
                    return raw_response
                except BaseException:
                    status = _resolve_sync_error_status(proxy, grpc.StatusCode.UNKNOWN)
                    raise
                finally:
                    self._record_end(method, status, started_at, rcvd_bytes, sent_bytes)

            return grpc.stream_unary_rpc_method_handler(
                sync_stream_unary,
                request_deserializer=deserialize,
                response_serializer=None,
            )

        behavior = handler.stream_stream
        assert behavior is not None

        if _is_async_gen_callable(behavior):

            async def stream_stream(
                request_iterator: AsyncIterator[Any],
                context: grpc.aio.ServicerContext,
            ) -> AsyncIterator[Any]:
                started_at = time.perf_counter()
                self._started.add(1, {"grpc.method": method})
                write_ctx = _AioWriteContextProxy(context, serialize_message)
                status = grpc.StatusCode.OK
                try:
                    async for response in behavior(
                        request_iterator, cast(Any, write_ctx)
                    ):
                        yield serialize_message(response)
                    status = _resolve_ok_status(context)
                except grpc.aio.AbortError:
                    status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                    raise
                except asyncio.CancelledError:
                    status = _resolve_error_status(context, grpc.StatusCode.CANCELLED)
                    raise
                except BaseException:
                    status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                    raise
                finally:
                    self._record_end(method, status, started_at, rcvd_bytes, sent_bytes)

            return grpc.stream_stream_rpc_method_handler(
                stream_stream,
                request_deserializer=deserialize,
                response_serializer=None,
            )

        if _is_coroutine_callable(behavior):

            async def coro_stream_stream(
                request_iterator: AsyncIterator[Any],
                context: grpc.aio.ServicerContext,
            ) -> None:
                started_at = time.perf_counter()
                self._started.add(1, {"grpc.method": method})
                write_ctx = _AioWriteContextProxy(context, serialize_message)
                status = grpc.StatusCode.OK
                try:
                    await behavior(request_iterator, cast(Any, write_ctx))
                    status = _resolve_ok_status(context)
                except grpc.aio.AbortError:
                    status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                    raise
                except asyncio.CancelledError:
                    status = _resolve_error_status(context, grpc.StatusCode.CANCELLED)
                    raise
                except BaseException:
                    status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                    raise
                finally:
                    self._record_end(method, status, started_at, rcvd_bytes, sent_bytes)

            return grpc.stream_stream_rpc_method_handler(
                coro_stream_stream,
                request_deserializer=deserialize,
                response_serializer=None,
            )

        def sync_stream_stream(
            request_iterator: Iterator[Any],
            context: grpc.ServicerContext,
        ) -> Iterator[Any]:
            started_at = time.perf_counter()
            self._started.add(1, {"grpc.method": method})
            proxy = _SyncContextProxy(context)
            status = grpc.StatusCode.OK
            try:
                for response in behavior(request_iterator, proxy):
                    yield serialize_message(response)
                status = _resolve_sync_ok_status(proxy)
            except BaseException:
                status = _resolve_sync_error_status(proxy, grpc.StatusCode.UNKNOWN)
                raise
            finally:
                self._record_end(method, status, started_at, rcvd_bytes, sent_bytes)

        return grpc.stream_stream_rpc_method_handler(
            sync_stream_stream,
            request_deserializer=deserialize,
            response_serializer=None,
        )
