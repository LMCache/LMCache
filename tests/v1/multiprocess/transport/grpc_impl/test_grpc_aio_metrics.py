# SPDX-License-Identifier: Apache-2.0
"""Tests for deadlock-free gRPC server metrics on ``GrpcAioMultiprocessServer``."""

# Future
from __future__ import annotations

# Standard
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast
from unittest.mock import MagicMock, patch
import threading

# Third Party
from opentelemetry import metrics as otel_metrics
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
import pytest

# First Party
from lmcache.v1.client.transport.grpc_impl.client import GrpcMultiprocessClient
from lmcache.v1.common.custom_types import KVEventBatch
from lmcache.v1.mp_observability import otel_init
from lmcache.v1.mp_observability.config import (
    ObservabilityConfig,
    init_observability,
)
from lmcache.v1.mp_observability.event_bus import EventBusConfig, init_event_bus
from lmcache.v1.mp_observability.otel_init import (
    _GRPC_LATENCY_BOUNDS,
    _GRPC_SIZE_BOUNDS,
    _grpc_metrics_views,
    init_otel_metrics,
)
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.transport.errors import InvalidRequestError, MPRequestError
from lmcache.v1.transport.futures import MessagingStream
from lmcache.v1.transport.server_module import (
    ServerModuleCallRequest,
    ServerModuleCallResponse,
)

_SERVER_MODULE_CALL = "lmcache.mp.ExtensionService/ServerModuleCall"
_PING = "lmcache.mp.ManagementService/Ping"
_SUBSCRIBE = "lmcache.mp.KVEventService/SubscribeKvEvents"


class _TestModule:
    @request_handler(HandlerType.BLOCKING)
    def server_module_call(
        self, request: ServerModuleCallRequest
    ) -> ServerModuleCallResponse:
        if request.method == "invalid":
            raise InvalidRequestError("bad argument")
        if request.method == "crash":
            raise RuntimeError("boom")
        return ServerModuleCallResponse(
            success=True, payload=request.payload[::-1], error=""
        )

    @request_handler(HandlerType.BLOCKING)
    def ping(self, instance_id: int | None) -> bool:
        return True

    @request_handler()
    def subscribe_kv_events(
        self, instance_id: int, model_name: str, cursor: int, max_events: int
    ) -> MessagingStream[KVEventBatch]:
        emitted = False

        def read(stop: threading.Event) -> KVEventBatch:
            nonlocal emitted
            if emitted or stop.is_set():
                raise StopIteration
            emitted = True
            return KVEventBatch(
                enabled=True,
                incarnation=1,
                next_cursor=1,
                lost=False,
                events=[],
            )

        return MessagingStream(read, lambda: None)


def _collect_metrics(reader: InMemoryMetricReader) -> dict[str, Any]:
    data = reader.get_metrics_data()
    if data is None:
        return {}
    collected: dict[str, Any] = {}
    for rm in data.resource_metrics:
        for sm in rm.scope_metrics:
            for metric in sm.metrics:
                collected[metric.name] = metric
    return collected


def test_init_otel_metrics_skips_plugin_for_aio_while_enabling_grpc_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(otel_metrics, "set_meter_provider", MagicMock())
    monkeypatch.setattr(otel_init, "_GRPC_METRICS_ENABLED", False)
    with (
        patch("prometheus_client.start_http_server"),
        patch(
            "lmcache.v1.mp_observability.otel_init.init_grpc_otel_metrics"
        ) as mock_plugin,
    ):
        init_otel_metrics(
            enable_grpc_metrics=True,
            register_grpc_otel_plugin=False,
            start_http_server=False,
        )
    mock_plugin.assert_not_called()
    assert otel_init.grpc_metrics_enabled() is True


def test_init_observability_forwards_register_grpc_otel_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = ObservabilityConfig(
        enabled=True,
        metrics_enabled=True,
        grpc_metrics_enabled=True,
        logging_enabled=False,
    )
    with patch("lmcache.v1.mp_observability.otel_init.init_otel_metrics") as mock_init:
        bus = init_observability(
            cfg,
            start_prometheus_http_server=False,
            register_grpc_otel_plugin=False,
        )
        bus.stop()
        init_event_bus(EventBusConfig(enabled=False))
    mock_init.assert_called_once()
    assert mock_init.call_args.kwargs["enable_grpc_metrics"] is True
    assert mock_init.call_args.kwargs["register_grpc_otel_plugin"] is False


def test_aio_server_deregisters_existing_grpc_otel_plugin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_plugin = MagicMock()
    monkeypatch.setattr(otel_init, "_GRPC_OTEL_PLUGIN", fake_plugin)
    monkeypatch.setattr(otel_init, "_GRPC_METRICS_ENABLED", False)

    server = build_grpc_request_server(
        cast(list[Any], [_TestModule()]),
        MPServerConfig(
            transport="grpc",
            grpc_server_mode="aio",
            host="127.0.0.1",
            port=0,
            max_cpu_workers=2,
            max_gpu_workers=1,
        ),
    )
    try:
        assert otel_init.grpc_otel_plugin_registered() is False
        fake_plugin.deregister_global.assert_called_once()
    finally:
        server.close(wait=True)


def test_aio_server_exports_grpc_call_metrics_and_handles_concurrent_load(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader], views=_grpc_metrics_views())
    monkeypatch.setattr(otel_metrics, "get_meter", provider.get_meter)
    monkeypatch.setattr(otel_init, "_GRPC_METRICS_ENABLED", True)
    monkeypatch.setattr(otel_init, "_GRPC_OTEL_PLUGIN", None)

    key_file = tmp_path / "api_key.txt"
    key_file.write_text("secret-token-123\n")

    server = build_grpc_request_server(
        cast(list[Any], [_TestModule()]),
        MPServerConfig(
            transport="grpc",
            grpc_server_mode="aio",
            host="127.0.0.1",
            port=0,
            max_cpu_workers=4,
            max_gpu_workers=2,
            api_key_files=[str(key_file)],
        ),
    )
    server.start()
    url = f"grpc://127.0.0.1:{server.bound_port}"
    authed_client = GrpcMultiprocessClient(  # type: ignore[abstract]
        url, api_key="secret-token-123"
    )
    unauthed_client = GrpcMultiprocessClient(url)  # type: ignore[abstract]
    try:
        # 1. Concurrent unary OK load + simultaneous metrics scrapes (deadlock repro)
        num_workers = 8
        calls_per_worker = 40

        def worker(worker_id: int) -> None:
            payload = f"payload-{worker_id}".encode()
            for i in range(calls_per_worker):
                resp = authed_client.server_module_call(
                    ServerModuleCallRequest(method="echo", payload=payload)
                ).result(15)
                assert resp.payload == payload[::-1]
                if i % 10 == 0:
                    _collect_metrics(reader)

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(worker, wid) for wid in range(num_workers)]
            for fut in futures:
                fut.result(30)

        # 2. INVALID_ARGUMENT and UNKNOWN errors
        with pytest.raises(MPRequestError) as invalid_exc:
            authed_client.server_module_call(
                ServerModuleCallRequest(method="invalid", payload=b"x")
            ).result(10)
        assert invalid_exc.value.code == "INVALID_ARGUMENT"

        with pytest.raises(MPRequestError) as crash_exc:
            authed_client.server_module_call(
                ServerModuleCallRequest(method="crash", payload=b"x")
            ).result(10)
        assert crash_exc.value.code == "UNKNOWN"

        # 3. UNAUTHENTICATED rejection through GrpcAioAuthenticationInterceptor
        with pytest.raises(MPRequestError) as unauth_exc:
            unauthed_client.ping(1).result(10)
        assert unauth_exc.value.code == "UNAUTHENTICATED"

        # 4. Server-streaming RPC
        stream = authed_client.subscribe_kv_events(1, "m", 0, 8)
        batches = list(stream)
        assert len(batches) == 1 and batches[0].next_cursor == 1

        collected = _collect_metrics(reader)
    finally:
        unauthed_client.close()
        authed_client.close()
        server.close(wait=True)
        provider.shutdown()

    assert set(collected) >= {
        "grpc.server.call.started",
        "grpc.server.call.duration",
        "grpc.server.call.sent_total_compressed_message_size",
        "grpc.server.call.rcvd_total_compressed_message_size",
    }

    started_pts = {
        pt.attributes["grpc.method"]: pt.value
        for pt in collected["grpc.server.call.started"].data.data_points
    }
    expected_total_module_calls = num_workers * calls_per_worker + 2
    assert started_pts[_SERVER_MODULE_CALL] == expected_total_module_calls
    assert started_pts[_PING] == 1
    assert started_pts[_SUBSCRIBE] == 1

    duration_pts = {
        (pt.attributes["grpc.method"], pt.attributes["grpc.status"]): pt
        for pt in collected["grpc.server.call.duration"].data.data_points
    }
    ok_pt = duration_pts[(_SERVER_MODULE_CALL, "OK")]
    assert ok_pt.count == num_workers * calls_per_worker
    assert tuple(ok_pt.explicit_bounds) == _GRPC_LATENCY_BOUNDS
    assert duration_pts[(_SERVER_MODULE_CALL, "INVALID_ARGUMENT")].count == 1
    assert duration_pts[(_SERVER_MODULE_CALL, "UNKNOWN")].count == 1
    assert duration_pts[(_PING, "UNAUTHENTICATED")].count == 1
    assert duration_pts[(_SUBSCRIBE, "OK")].count == 1

    sent_pts = {
        (pt.attributes["grpc.method"], pt.attributes["grpc.status"]): pt
        for pt in collected[
            "grpc.server.call.sent_total_compressed_message_size"
        ].data.data_points
    }
    rcvd_pts = {
        (pt.attributes["grpc.method"], pt.attributes["grpc.status"]): pt
        for pt in collected[
            "grpc.server.call.rcvd_total_compressed_message_size"
        ].data.data_points
    }
    assert tuple(sent_pts[(_SERVER_MODULE_CALL, "OK")].explicit_bounds) == (
        _GRPC_SIZE_BOUNDS
    )
    assert sent_pts[(_SERVER_MODULE_CALL, "OK")].sum > 0
    assert rcvd_pts[(_SERVER_MODULE_CALL, "OK")].sum > 0
    assert sent_pts[(_PING, "UNAUTHENTICATED")].sum == 0
    assert sent_pts[(_SUBSCRIBE, "OK")].sum > 0
