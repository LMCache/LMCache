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
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
import asyncio
import time

# Third Party
from opentelemetry import metrics
import grpc

_METER_NAME = "lmcache.grpc_aio"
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
        # Match grpcio-observability and native_metrics: strip leading slash.
        method = (handler_call_details.method or "").lstrip("/")
        handler = await continuation(handler_call_details)
        if handler is None:
            now = time.perf_counter()
            self._started.add(1, {"grpc.method": method})
            self._record_end(method, grpc.StatusCode.UNIMPLEMENTED, now, 0, 0)
            return None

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
                    status = _resolve_error_status(context, grpc.StatusCode.CANCELLED)
                    raise
                except BaseException:
                    status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                    raise
                finally:
                    self._record_end(method, status, started_at, rcvd_bytes, sent_bytes)

            return grpc.unary_unary_rpc_method_handler(
                unary_unary,
                request_deserializer=deserialize,
                response_serializer=None,
            )

        if not handler.request_streaming and handler.response_streaming:
            behavior = handler.unary_stream
            assert behavior is not None

            async def unary_stream(
                request: Any, context: grpc.aio.ServicerContext
            ) -> AsyncIterator[Any]:
                started_at = time.perf_counter()
                self._started.add(1, {"grpc.method": method})
                status = grpc.StatusCode.OK
                try:
                    async for response in behavior(request, context):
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

            return grpc.unary_stream_rpc_method_handler(
                unary_stream,
                request_deserializer=deserialize,
                response_serializer=None,
            )

        if handler.request_streaming and not handler.response_streaming:
            behavior = handler.stream_unary
            assert behavior is not None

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
                    status = _resolve_error_status(context, grpc.StatusCode.CANCELLED)
                    raise
                except BaseException:
                    status = _resolve_error_status(context, grpc.StatusCode.UNKNOWN)
                    raise
                finally:
                    self._record_end(method, status, started_at, rcvd_bytes, sent_bytes)

            return grpc.stream_unary_rpc_method_handler(
                stream_unary,
                request_deserializer=deserialize,
                response_serializer=None,
            )

        behavior = handler.stream_stream
        assert behavior is not None

        async def stream_stream(
            request_iterator: AsyncIterator[Any],
            context: grpc.aio.ServicerContext,
        ) -> AsyncIterator[Any]:
            started_at = time.perf_counter()
            self._started.add(1, {"grpc.method": method})
            status = grpc.StatusCode.OK
            try:
                async for response in behavior(request_iterator, context):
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
