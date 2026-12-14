# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the ``start_http_server`` flag in OTel metrics init."""

# Standard
from types import ModuleType
from unittest.mock import MagicMock, PropertyMock, patch
import os
import sys
import threading

# Third Party
from prometheus_client.parser import text_string_to_metric_families
import grpc
import pytest

# First Party
from lmcache.v1.mp_observability import otel_init
from lmcache.v1.mp_observability.config import (
    ObservabilityConfig,
    init_observability,
)
from lmcache.v1.mp_observability.event_bus import EventBusConfig, init_event_bus
from lmcache.v1.mp_observability.otel_init import (
    init_grpc_otel_metrics,
    init_otel_metrics,
)

# Saved before the autouse fixture below replaces it.
_grpc_observability_version = otel_init._grpc_observability_version


@pytest.fixture(autouse=True)
def _mock_otel_provider(monkeypatch):
    """Avoid mutating the process-global OTel MeterProvider."""
    # Third Party
    from opentelemetry import metrics as otel_metrics

    monkeypatch.setattr(otel_metrics, "set_meter_provider", MagicMock())
    monkeypatch.setattr(otel_init, "_GRPC_METRICS_ENABLED", False)
    monkeypatch.setattr(otel_init, "_METRICS_RESOURCE", None)
    monkeypatch.setattr(otel_init, "_METRICS_SOURCES", [])


@pytest.fixture(autouse=True)
def _matching_grpcio_observability(monkeypatch):
    """Keep the installed grpcio-observability version out of these tests."""
    monkeypatch.setattr(
        otel_init, "_grpc_observability_version", lambda: grpc.__version__
    )


def test_init_otel_metrics_starts_http_server_by_default():
    with (
        patch("prometheus_client.start_http_server") as mock_start,
        patch(
            "lmcache.v1.mp_observability.otel_init.init_grpc_otel_metrics"
        ) as mock_grpc,
    ):
        init_otel_metrics(prometheus_port=19090)
    mock_start.assert_called_once_with(19090)
    mock_grpc.assert_not_called()


def test_init_otel_metrics_skips_http_server_when_disabled():
    with (
        patch("prometheus_client.start_http_server") as mock_start,
        patch(
            "lmcache.v1.mp_observability.otel_init.init_grpc_otel_metrics"
        ) as mock_grpc,
    ):
        init_otel_metrics(prometheus_port=19091, start_http_server=False)
    mock_start.assert_not_called()
    mock_grpc.assert_not_called()


def test_init_otel_metrics_registers_grpc_metrics_when_enabled():
    with (
        patch("prometheus_client.start_http_server"),
        patch(
            "lmcache.v1.mp_observability.otel_init.init_grpc_otel_metrics"
        ) as mock_grpc,
    ):
        init_otel_metrics(enable_grpc_metrics=True)
    mock_grpc.assert_called_once()


def test_init_otel_metrics_can_disable_grpc_metrics():
    with (
        patch("prometheus_client.start_http_server"),
        patch(
            "lmcache.v1.mp_observability.otel_init.init_grpc_otel_metrics"
        ) as mock_grpc,
    ):
        init_otel_metrics(enable_grpc_metrics=False)
    mock_grpc.assert_not_called()


def test_init_otel_metrics_otlp_mode_never_starts_prom_server():
    """OTLP push mode must not spawn a Prometheus HTTP server,
    regardless of ``start_http_server``."""
    with (
        patch(
            "opentelemetry.exporter.otlp.proto.grpc.metric_exporter.OTLPMetricExporter"
        ),
        patch("prometheus_client.start_http_server") as mock_start,
        patch(
            "lmcache.v1.mp_observability.otel_init.init_grpc_otel_metrics"
        ) as mock_grpc,
    ):
        init_otel_metrics(
            otlp_endpoint="http://localhost:4317",
            start_http_server=True,
        )
    mock_start.assert_not_called()
    mock_grpc.assert_not_called()


def test_init_grpc_otel_metrics_registers_official_plugin(monkeypatch):
    registered_plugins = []

    class FakeOpenTelemetryPlugin:
        def __init__(self, *, meter_provider):
            self.meter_provider = meter_provider

        def register_global(self):
            registered_plugins.append(self)

    module = ModuleType("grpc_observability")
    module.OpenTelemetryPlugin = FakeOpenTelemetryPlugin
    monkeypatch.setitem(sys.modules, "grpc_observability", module)
    monkeypatch.setattr(otel_init.sys, "platform", "linux")
    monkeypatch.setattr(otel_init, "_GRPC_OTEL_PLUGIN", None)

    provider = object()
    init_grpc_otel_metrics(provider)

    assert len(registered_plugins) == 1
    assert registered_plugins[0].meter_provider is provider


@pytest.mark.parametrize("user_value", [None, "1.0"])
def test_init_grpc_otel_metrics_defaults_export_interval(monkeypatch, user_value):
    env_var = "GRPC_PYTHON_CENSUS_EXPORT_BATCH_INTERVAL_SECS"
    if user_value is None:
        monkeypatch.delenv(env_var, raising=False)
    else:
        monkeypatch.setenv(env_var, user_value)
    module = ModuleType("grpc_observability")
    module.OpenTelemetryPlugin = MagicMock()
    monkeypatch.setitem(sys.modules, "grpc_observability", module)
    monkeypatch.setattr(otel_init.sys, "platform", "linux")
    monkeypatch.setattr(otel_init, "_GRPC_OTEL_PLUGIN", None)

    init_grpc_otel_metrics(object())

    assert os.environ[env_var] == (user_value or "0.05")


def test_init_grpc_otel_metrics_is_idempotent(monkeypatch):
    class FakeOpenTelemetryPlugin:
        def __init__(self, *, meter_provider):
            self.meter_provider = meter_provider

        def register_global(self):
            raise AssertionError("should not register again")

    module = ModuleType("grpc_observability")
    module.OpenTelemetryPlugin = FakeOpenTelemetryPlugin
    monkeypatch.setitem(sys.modules, "grpc_observability", module)
    monkeypatch.setattr(otel_init.sys, "platform", "linux")
    monkeypatch.setattr(otel_init, "_GRPC_OTEL_PLUGIN", object())

    init_grpc_otel_metrics(object())


@pytest.mark.parametrize("plugin_version", ["1.78.0", None])
def test_init_grpc_otel_metrics_skips_unverified_plugin(monkeypatch, plugin_version):
    plugin_cls = MagicMock()
    module = ModuleType("grpc_observability")
    module.OpenTelemetryPlugin = plugin_cls
    monkeypatch.setitem(sys.modules, "grpc_observability", module)
    monkeypatch.setattr(otel_init.sys, "platform", "linux")
    monkeypatch.setattr(otel_init, "_GRPC_OTEL_PLUGIN", None)
    monkeypatch.setattr(grpc, "__version__", "1.81.1")
    monkeypatch.setattr(
        otel_init, "_grpc_observability_version", lambda: plugin_version
    )

    with patch("lmcache.v1.mp_observability.otel_init.logger.warning") as mock_warning:
        init_grpc_otel_metrics(object())

    plugin_cls.assert_not_called()
    mock_warning.assert_called_once()


@pytest.mark.parametrize("shadowed", [False, True])
def test_grpc_observability_version_checks_the_imported_copy(
    monkeypatch, tmp_path, shadowed
):
    imported = tmp_path / "imported"
    (imported / "grpc_observability").mkdir(parents=True)
    (imported / "grpc_observability" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(imported))
    monkeypatch.delitem(sys.modules, "grpc_observability", raising=False)
    dist = MagicMock(version="1.85.4")
    dist.locate_file.side_effect = lambda name: (
        (tmp_path / "installed" if shadowed else imported) / name
    )
    monkeypatch.setattr(otel_init.metadata, "distribution", lambda name: dist)

    assert _grpc_observability_version() == (None if shadowed else "1.85.4")


def test_grpc_observability_version_ignores_missing_metadata(monkeypatch, tmp_path):
    (tmp_path / "grpc_observability").mkdir()
    (tmp_path / "grpc_observability" / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "grpc_observability", raising=False)
    dist = MagicMock()
    dist.locate_file.side_effect = lambda name: tmp_path / name
    # What importlib_metadata raises when the METADATA file is missing.
    type(dist).version = PropertyMock(side_effect=TypeError)
    monkeypatch.setattr(otel_init.metadata, "distribution", lambda name: dist)

    assert _grpc_observability_version() is None


def test_init_grpc_otel_metrics_skips_non_linux_without_warning(monkeypatch):
    monkeypatch.setattr(otel_init.sys, "platform", "darwin")
    monkeypatch.delitem(sys.modules, "grpc_observability", raising=False)
    monkeypatch.setattr(otel_init, "_GRPC_OTEL_PLUGIN", None)

    with (
        patch("lmcache.v1.mp_observability.otel_init.logger.info") as mock_info,
        patch("lmcache.v1.mp_observability.otel_init.logger.warning") as mock_warning,
    ):
        init_grpc_otel_metrics(object())

    mock_info.assert_called_once()
    mock_warning.assert_not_called()


def _stub_metrics_subscriber_modules(monkeypatch):
    class _Subscriber:
        def __init__(self, *args, **kwargs):
            pass

        def register(self, bus):
            pass

    sampler_module = ModuleType(
        "lmcache.v1.mp_observability.subscribers.transfer_phase_sampler"
    )
    sampler_module.TransferPhaseSampler = _Subscriber
    monkeypatch.setitem(
        sys.modules,
        "lmcache.v1.mp_observability.subscribers.transfer_phase_sampler",
        sampler_module,
    )

    metrics_module = ModuleType("lmcache.v1.mp_observability.subscribers.metrics")
    for name in [
        "BlendMetricsSubscriber",
        "EngineMetricsSubscriber",
        "EventBusSelfMetricsSubscriber",
        "L0L1ThroughputSubscriber",
        "L0LifecycleSubscriber",
        "L1EvictionLoopSubscriber",
        "L1FailureMetricsSubscriber",
        "L1LifecycleSubscriber",
        "L1MetricsSubscriber",
        "L2FailureMetricsSubscriber",
        "L2MetricsSubscriber",
        "L2ThroughputSubscriber",
        "LookupMetricsSubscriber",
        "MPTransferCountersSubscriber",
        "SMLifecycleSubscriber",
        "TimeoutMetricsSubscriber",
        "TransferPhaseMetricsSubscriber",
    ]:
        setattr(metrics_module, name, _Subscriber)
    monkeypatch.setitem(
        sys.modules,
        "lmcache.v1.mp_observability.subscribers.metrics",
        metrics_module,
    )


@pytest.fixture
def owned_observability():
    """Start observability through the returned factory and tear it down.

    ``init_observability`` starts an EventBus drain thread and replaces the
    global singleton without stopping the previous one. A bus left running
    here keeps draining the native event buffer shared with later CUDA
    recorder tests and steals their events, so every bus started through the
    factory is stopped and the global bus is reset to a disabled one.
    """
    started = []

    def _init(cfg: ObservabilityConfig, **kwargs):
        bus = init_observability(cfg, **kwargs)
        started.append(bus)
        return bus

    yield _init

    for bus in started:
        bus.stop()
    init_event_bus(EventBusConfig(enabled=False))
    leaked = [t.name for t in threading.enumerate() if t.name == "EventBus"]
    assert not leaked, f"EventBus drain threads left running: {leaked}"


def test_init_observability_propagates_flag_false(monkeypatch, owned_observability):
    """``init_observability`` must forward ``False`` to
    ``init_otel_metrics``."""
    _stub_metrics_subscriber_modules(monkeypatch)
    cfg = ObservabilityConfig(enabled=True, metrics_enabled=True, logging_enabled=False)
    with patch("lmcache.v1.mp_observability.otel_init.init_otel_metrics") as mock_init:
        owned_observability(cfg, start_prometheus_http_server=False)
    mock_init.assert_called_once()
    assert mock_init.call_args.kwargs["start_http_server"] is False
    assert mock_init.call_args.kwargs["enable_grpc_metrics"] is False


def test_init_observability_propagates_flag_true_by_default(
    monkeypatch, owned_observability
):
    _stub_metrics_subscriber_modules(monkeypatch)
    cfg = ObservabilityConfig(enabled=True, metrics_enabled=True, logging_enabled=False)
    with patch("lmcache.v1.mp_observability.otel_init.init_otel_metrics") as mock_init:
        owned_observability(cfg)
    mock_init.assert_called_once()
    assert mock_init.call_args.kwargs["start_http_server"] is True
    assert mock_init.call_args.kwargs["enable_grpc_metrics"] is False


def test_init_observability_propagates_grpc_metrics_flag(
    monkeypatch, owned_observability
):
    _stub_metrics_subscriber_modules(monkeypatch)
    cfg = ObservabilityConfig(
        enabled=True,
        metrics_enabled=True,
        grpc_metrics_enabled=False,
        logging_enabled=False,
    )
    with patch("lmcache.v1.mp_observability.otel_init.init_otel_metrics") as mock_init:
        owned_observability(cfg)
    mock_init.assert_called_once()
    assert mock_init.call_args.kwargs["enable_grpc_metrics"] is False


def test_init_observability_propagates_grpc_metrics_enabled(
    monkeypatch, owned_observability
):
    _stub_metrics_subscriber_modules(monkeypatch)
    cfg = ObservabilityConfig(
        enabled=True,
        metrics_enabled=True,
        grpc_metrics_enabled=True,
        logging_enabled=False,
    )
    with patch("lmcache.v1.mp_observability.otel_init.init_otel_metrics") as mock_init:
        owned_observability(cfg)
    mock_init.assert_called_once()
    assert mock_init.call_args.kwargs["enable_grpc_metrics"] is True


def test_metrics_sources_are_exported_with_sdk_metrics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Export native and SDK metrics regardless of exporter scope labels."""
    # Third Party
    from opentelemetry.exporter.prometheus import PrometheusMetricReader
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import (
        AggregationTemporality,
        Metric,
        NumberDataPoint,
        Sum,
    )
    from prometheus_client import REGISTRY, generate_latest

    reader = otel_init._with_metrics_sources(PrometheusMetricReader)()
    provider = MeterProvider(metric_readers=[reader])
    provider.get_meter("sdk").create_counter("sdk.calls").add(1)

    # Nothing registered: the collection is passed on untouched.
    assert otel_init._add_source_metrics(None) is None

    def source():
        point = NumberDataPoint(
            attributes={"kind": "native"},
            start_time_unix_nano=1,
            time_unix_nano=2,
            value=7,
        )
        return [
            Metric(
                name="native.calls",
                description="",
                unit="",
                data=Sum(
                    data_points=[point],
                    aggregation_temporality=AggregationTemporality.CUMULATIVE,
                    is_monotonic=True,
                ),
            )
        ]

    def broken():
        raise RuntimeError("source failed")

    otel_init.register_metrics_source(broken)
    unregister = otel_init.register_metrics_source(source)
    try:
        text = generate_latest(REGISTRY).decode()
    finally:
        unregister()
        provider.shutdown()

    assert any(
        sample.name == "native_calls_total"
        and sample.labels.get("kind") == "native"
        and sample.value == 7
        for family in text_string_to_metric_families(text)
        for sample in family.samples
    )
    assert "sdk_calls_total" in text
    assert otel_init._METRICS_SOURCES == [broken]
