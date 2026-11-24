# SPDX-License-Identifier: Apache-2.0
"""Tests for L2HealthMonitor.

The monitor decides, from the probe results of L2 adapters and the failures
they report from their data path, which ones may take new work. These tests
drive it with adapters whose probe results and reconnect behavior the test
controls, through the public interface only: ``check_once``, ``is_available``,
``report_status`` and the adapter's ``report_failure``.
"""

# Standard
import threading
import time

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import L2HealthConfig
from lmcache.v1.distributed.l2_adapters.fault_inject_l2_adapter import (
    FaultInjectL2Adapter,
)
from lmcache.v1.distributed.l2_adapters.health import (
    HealthProbe,
    L2ReconnectError,
    ProbeStatus,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.l2_health_monitor import L2HealthMonitor

OK = HealthProbe(ProbeStatus.OK)
DOWN = HealthProbe(ProbeStatus.UNREACHABLE, "backend down")
BROKEN = HealthProbe(ProbeStatus.RECONNECT_NEEDED, "connection broken")


class _ProbedAdapter(MockL2Adapter):
    """A mock adapter whose probe results and reconnect the test scripts."""

    def __init__(
        self,
        results: list[HealthProbe],
        *,
        probe_supported: bool = True,
        reconnect_supported: bool = False,
    ) -> None:
        super().__init__(MockL2AdapterConfig(max_size_gb=1, mock_bandwidth_gb=1))
        self._results = list(results)
        self._probe_supported = probe_supported
        self._reconnect_supported = reconnect_supported
        self.probe_calls = 0
        self.reconnect_calls = 0
        # When set, the next probe blocks until the event is set.
        self.hold_probe: threading.Event | None = None
        # When set, reconnect blocks until the event is set.
        self.hold_reconnect: threading.Event | None = None
        # When set, reconnect raises it.
        self.reconnect_error: Exception | None = None
        # Every reporter the monitor installed, in order; a transfer thread
        # may still hold one after the monitor removed it.
        self.installed_reporters: list = []
        self.has_reporter = False

    def set_failure_reporter(self, reporter) -> None:
        if reporter is not None:
            self.installed_reporters.append(reporter)
        self.has_reporter = reporter is not None
        super().set_failure_reporter(reporter)

    def push_result(self, result: HealthProbe) -> None:
        """Make every following probe return ``result``."""
        self._results = [result]

    @property
    def supports_health_probe(self) -> bool:
        return self._probe_supported

    def probe_health(self, timeout_s: float) -> HealthProbe:
        self.probe_calls += 1
        if self.hold_probe is not None:
            self.hold_probe.wait()
        return self._results.pop(0) if len(self._results) > 1 else self._results[0]

    @property
    def supports_reconnect(self) -> bool:
        return self._reconnect_supported

    def reconnect(self) -> None:
        self.reconnect_calls += 1
        if self.hold_reconnect is not None:
            self.hold_reconnect.wait()
        if self.reconnect_error is not None:
            raise self.reconnect_error


def _monitor(
    threshold: int = 2, probe_timeout_s: float = 0.3, check_interval_s: float = 0
) -> L2HealthMonitor:
    return L2HealthMonitor(
        L2HealthConfig(
            check_interval_s=check_interval_s,
            probe_timeout_s=probe_timeout_s,
            failure_threshold=threshold,
        )
    )


def _enabled_monitor(threshold: int = 2) -> L2HealthMonitor:
    """An enabled monitor whose loop never fires during a test; the test drives
    rounds with ``check_once``."""
    return _monitor(threshold=threshold, check_interval_s=3600)


def _wait_until(condition, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


def _state(monitor: L2HealthMonitor, adapter_id: int = 0) -> str:
    adapters = monitor.report_status()["adapters"]
    return next(a["state"] for a in adapters if a["adapter_id"] == adapter_id)


def _wait_for_state(
    monitor: L2HealthMonitor, wanted: str, adapter_id: int = 0, timeout_s: float = 5.0
) -> None:
    deadline = time.monotonic() + timeout_s
    while _state(monitor, adapter_id) != wanted:
        assert time.monotonic() < deadline, (
            f"adapter {adapter_id} still {_state(monitor, adapter_id)}, wanted {wanted}"
        )
        time.sleep(0.02)


@pytest.fixture(autouse=True)
def _capture_monitor_logs(caplog):
    """LMCache loggers do not propagate to the root logger, where pytest
    attaches its caplog handler. Attach the same handler to the monitor's
    logger directly when pytest has not already done so."""
    logger = logging.getLogger(L2HealthMonitor.__module__)
    added = caplog.handler not in logger.handlers
    if added:
        logger.addHandler(caplog.handler)
    yield
    if added:
        logger.removeHandler(caplog.handler)


@pytest.fixture
def adapters():
    created: list[_ProbedAdapter] = []

    def make(*args, **kwargs) -> _ProbedAdapter:
        adapter = _ProbedAdapter(*args, **kwargs)
        created.append(adapter)
        return adapter

    yield make
    for adapter in created:
        adapter.close()


class TestAdaptersWithoutProbeSupport:
    def test_never_probed_and_always_available(self, adapters):
        adapter = adapters([DOWN], probe_supported=False)
        monitor = _monitor()
        monitor.register(0, adapter, "mock")

        for _ in range(5):
            monitor.check_once()

        assert adapter.probe_calls == 0
        assert monitor.is_available(0)
        assert monitor.report_status()["adapters"] == []
        assert not monitor.report_status()["degraded"]

    def test_unknown_adapter_is_available(self):
        assert _monitor().is_available(12345)


class TestFailureDetection:
    def test_unavailable_only_after_threshold_consecutive_failures(self, adapters):
        adapter = adapters([DOWN])
        monitor = _monitor(threshold=3)
        monitor.register(0, adapter, "mock")

        monitor.check_once()
        monitor.check_once()
        assert monitor.is_available(0)
        monitor.check_once()
        assert not monitor.is_available(0)
        assert _state(monitor) == "unavailable"
        status = monitor.report_status()
        assert status["degraded"]
        assert status["adapters"][0]["reason"] == "backend down"

    def test_a_success_resets_the_failure_count(self, adapters):
        adapter = adapters([DOWN, DOWN, OK, DOWN, DOWN, OK])
        monitor = _monitor(threshold=3)
        monitor.register(0, adapter, "mock")

        for _ in range(6):
            monitor.check_once()

        assert monitor.is_available(0)
        assert monitor.report_status()["adapters"][0]["consecutive_failures"] == 0

    def test_available_again_after_one_successful_probe(self, adapters):
        adapter = adapters([DOWN])
        monitor = _monitor(threshold=1)
        monitor.register(0, adapter, "mock")
        monitor.check_once()
        assert not monitor.is_available(0)

        adapter.push_result(OK)
        monitor.check_once()

        assert monitor.is_available(0)
        assert not monitor.report_status()["degraded"]

    def test_a_probe_that_raises_counts_as_a_failure(self, adapters):
        adapter = adapters([OK])
        monitor = _monitor(threshold=1)
        monitor.register(0, adapter, "mock")

        def boom(timeout_s: float) -> HealthProbe:
            raise RuntimeError("probe bug")

        adapter.probe_health = boom  # type: ignore[method-assign]
        monitor.check_once()

        assert not monitor.is_available(0)
        assert "probe bug" in monitor.report_status()["adapters"][0]["reason"]

    def test_a_hung_probe_counts_as_a_failure_without_blocking_others(self, adapters):
        hung = adapters([OK])
        hung.hold_probe = threading.Event()
        healthy = adapters([OK])
        monitor = _monitor(threshold=1, probe_timeout_s=0.2)
        monitor.register(0, hung, "hung")
        monitor.register(1, healthy, "healthy")

        started = time.monotonic()
        monitor.check_once()
        elapsed = time.monotonic() - started

        try:
            assert elapsed < 3.0
            assert not monitor.is_available(0)
            assert monitor.is_available(1)
            assert healthy.probe_calls == 1

            # While the first probe is still stuck, no second one piles up.
            monitor.check_once()
            assert hung.probe_calls == 1
        finally:
            hung.hold_probe.set()

    def test_unregistered_adapter_is_available_again(self, adapters):
        adapter = adapters([DOWN])
        monitor = _monitor(threshold=1)
        monitor.register(0, adapter, "mock")
        monitor.check_once()
        assert not monitor.is_available(0)

        monitor.unregister(0)

        assert monitor.is_available(0)


class TestReconnect:
    def test_reconnects_immediately_once_the_backend_is_back(self, adapters):
        adapter = adapters([DOWN], reconnect_supported=True)
        monitor = _monitor(threshold=1)
        monitor.register(0, adapter, "mock")
        monitor.check_once()
        assert _state(monitor) == "unavailable"

        adapter.push_result(BROKEN)
        monitor.check_once()

        _wait_for_state(monitor, "healthy")
        assert adapter.reconnect_calls == 1
        assert monitor.is_available(0)

    def test_a_healthy_adapter_with_a_broken_connection_needs_the_threshold(
        self, adapters
    ):
        adapter = adapters([BROKEN], reconnect_supported=True)
        monitor = _monitor(threshold=2)
        monitor.register(0, adapter, "mock")

        monitor.check_once()
        assert adapter.reconnect_calls == 0
        assert monitor.is_available(0)

        monitor.check_once()
        _wait_for_state(monitor, "healthy")
        assert adapter.reconnect_calls == 1

    def test_not_available_while_reconnecting(self, adapters):
        adapter = adapters([BROKEN], reconnect_supported=True)
        gate = threading.Event()
        original = adapter.reconnect

        def slow_reconnect() -> None:
            gate.wait()
            original()

        adapter.reconnect = slow_reconnect  # type: ignore[method-assign]
        monitor = _monitor(threshold=1)
        monitor.register(0, adapter, "mock")

        monitor.check_once()
        try:
            assert _state(monitor) == "recovering"
            assert not monitor.is_available(0)
            # Nothing is probed while the reconnect runs.
            monitor.check_once()
            assert adapter.probe_calls == 1
        finally:
            gate.set()
        _wait_for_state(monitor, "healthy")

    def test_failed_reconnect_leaves_it_unavailable_and_is_retried(self, adapters):
        adapter = adapters([BROKEN], reconnect_supported=True)
        adapter.reconnect_error = L2ReconnectError("still down")
        monitor = _monitor(threshold=1)
        monitor.register(0, adapter, "mock")

        monitor.check_once()
        _wait_for_state(monitor, "unavailable")
        assert "still down" in monitor.report_status()["adapters"][0]["reason"]

        adapter.reconnect_error = None
        monitor.check_once()

        _wait_for_state(monitor, "healthy")
        assert adapter.reconnect_calls == 2

    def test_unexpected_reconnect_error_leaves_it_unavailable(self, adapters):
        adapter = adapters([BROKEN], reconnect_supported=True)
        adapter.reconnect_error = RuntimeError("adapter bug")
        monitor = _monitor(threshold=1)
        monitor.register(0, adapter, "mock")

        monitor.check_once()

        _wait_for_state(monitor, "unavailable")

    def test_without_reconnect_support_a_broken_connection_is_a_plain_failure(
        self, adapters
    ):
        adapter = adapters([BROKEN], reconnect_supported=False)
        monitor = _monitor(threshold=2)
        monitor.register(0, adapter, "mock")

        monitor.check_once()
        monitor.check_once()

        assert adapter.reconnect_calls == 0
        assert not monitor.is_available(0)


class TestBackgroundLoop:
    def test_loop_detects_failure_and_recovery(self, adapters):
        adapter = adapters([DOWN])
        monitor = L2HealthMonitor(
            L2HealthConfig(
                check_interval_s=0.05, probe_timeout_s=0.3, failure_threshold=2
            )
        )
        monitor.register(0, adapter, "mock")
        monitor.start()
        try:
            _wait_for_state(monitor, "unavailable")
            adapter.push_result(OK)
            _wait_for_state(monitor, "healthy")
        finally:
            monitor.stop()

    def test_interval_zero_disables_probing(self, adapters):
        adapter = adapters([DOWN])
        monitor = L2HealthMonitor(
            L2HealthConfig(check_interval_s=0, probe_timeout_s=0.3, failure_threshold=1)
        )
        monitor.register(0, adapter, "mock")

        monitor.start()
        time.sleep(0.3)
        monitor.stop()

        assert adapter.probe_calls == 0
        assert monitor.is_available(0)
        assert not monitor.report_status()["enabled"]


class TestStatusReport:
    def test_reports_each_managed_adapter(self, adapters):
        down = adapters([DOWN])
        up = adapters([OK])
        monitor = _monitor(threshold=1)
        monitor.register(3, down, "s3")
        monitor.register(5, up, "resp")

        monitor.check_once()

        status = monitor.report_status()
        by_id = {a["adapter_id"]: a for a in status["adapters"]}
        assert by_id[3]["l2_name"] == "s3"
        assert by_id[3]["state"] == "unavailable"
        assert by_id[5]["state"] == "healthy"
        assert by_id[5]["seconds_since_last_ok"] is not None
        assert status["degraded"]
        observations = dict(
            (attrs["adapter_index"], value)
            for value, attrs in monitor.get_availability_observations()
        )
        assert observations == {3: 0, 5: 1}


class TestFailureReports:
    """``report_failure`` covers a data plane that fails while probes pass."""

    def test_first_report_takes_it_out_and_a_later_probe_brings_it_back(self, adapters):
        adapter = adapters([OK])
        monitor = _enabled_monitor(threshold=3)
        monitor.register(0, adapter, "p2p")
        monitor.check_once()

        adapter.report_failure("RDMA read failed")

        # No probe ran in between: one report is enough, no threshold.
        assert not monitor.is_available(0)
        status = monitor.report_status()["adapters"][0]
        assert status["state"] == "unavailable"
        assert "RDMA read failed" in status["reason"]

        monitor.check_once()
        assert monitor.is_available(0)

    def test_a_probe_running_when_a_failure_is_reported_cannot_clear_it(self, adapters):
        adapter = adapters([OK])
        monitor = _enabled_monitor()
        monitor.register(0, adapter, "p2p")
        adapter.hold_probe = threading.Event()
        probe_round = threading.Thread(target=monitor.check_once)
        probe_round.start()
        _wait_until(lambda: adapter.probe_calls == 1)

        adapter.report_failure("RDMA read failed")
        hold, adapter.hold_probe = adapter.hold_probe, None
        hold.set()
        probe_round.join()

        # That probe answered OK, but it started before the report.
        assert not monitor.is_available(0)
        monitor.check_once()
        assert monitor.is_available(0)

    def test_a_reconnect_running_when_a_failure_is_reported_cannot_clear_it(
        self, adapters
    ):
        adapter = adapters([BROKEN], reconnect_supported=True)
        monitor = _enabled_monitor(threshold=1)
        monitor.register(0, adapter, "p2p")
        adapter.hold_reconnect = threading.Event()
        monitor.check_once()
        _wait_until(lambda: adapter.reconnect_calls == 1)
        assert _state(monitor) == "recovering"

        adapter.report_failure("RDMA read failed")
        adapter.hold_reconnect.set()

        _wait_for_state(monitor, "unavailable")
        assert "data-plane failure" in monitor.report_status()["adapters"][0]["reason"]
        adapter.push_result(OK)
        monitor.check_once()
        assert monitor.is_available(0)

    def test_a_burst_of_reports_never_waits_on_a_hung_probe_and_is_coalesced(
        self, adapters, caplog
    ):
        adapter = adapters([OK])
        monitor = _enabled_monitor()
        monitor.register(0, adapter, "p2p")
        adapter.hold_probe = threading.Event()
        probe_round = threading.Thread(target=monitor.check_once)
        probe_round.start()
        _wait_until(lambda: adapter.probe_calls == 1)

        num_threads, per_thread = 8, 50

        def report_many(i: int) -> None:
            for j in range(per_thread):
                adapter.report_failure(f"transfer {i}/{j} failed")

        reporters = [
            threading.Thread(target=report_many, args=(i,)) for i in range(num_threads)
        ]
        with caplog.at_level("INFO", logger=L2HealthMonitor.__module__):
            for t in reporters:
                t.start()
            for t in reporters:
                t.join(timeout=5)
        # All returned while the probe is still hung.
        assert not any(t.is_alive() for t in reporters)
        assert adapter.probe_calls == 1

        status = monitor.report_status()["adapters"][0]
        assert status["state"] == "unavailable"
        # Only the first report changed anything, and only it was logged.
        assert status["dropped_failure_reports"] == num_threads * per_thread - 1
        assert len(caplog.records) == 1
        adapter.hold_probe.set()
        probe_round.join()

    def test_a_report_racing_unregister_is_ignored(self, adapters, caplog):
        # The transfer thread took the reporter just before unregister removed
        # it, and calls it after. A new adapter registered under the same id
        # must not be affected, and nothing is logged.
        adapter = adapters([OK])
        monitor = _enabled_monitor()
        monitor.register(0, adapter, "p2p")
        (stale_reporter,) = adapter.installed_reporters
        monitor.unregister(0)
        # The adapter no longer holds the monitor's reporter.
        assert not adapter.has_reporter
        monitor.register(0, adapters([OK]), "p2p")

        with caplog.at_level("INFO", logger=L2HealthMonitor.__module__):
            stale_reporter("RDMA read failed")

        assert monitor.is_available(0)
        assert caplog.records == []

    @pytest.mark.parametrize(
        "probe_supported, check_interval_s",
        [(False, 3600), (True, 0)],
        ids=["adapter-without-probe", "monitor-disabled"],
    )
    def test_ignored_when_nothing_could_bring_it_back(
        self, adapters, probe_supported, check_interval_s
    ):
        adapter = adapters([OK], probe_supported=probe_supported)
        monitor = _monitor(check_interval_s=check_interval_s)
        monitor.register(0, adapter, "p2p")

        adapter.report_failure("RDMA read failed")

        assert monitor.is_available(0)

    def test_a_report_from_a_wrapped_adapter_reaches_the_monitor(self, adapters):
        inner = adapters([OK])
        wrapper = FaultInjectL2Adapter(inner, rate=0.0, seed=0, gap_indices=())
        monitor = _enabled_monitor()
        monitor.register(0, wrapper, "fault_inject")

        inner.report_failure("RDMA read failed")

        assert not monitor.is_available(0)


class TestConfigValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"check_interval_s": -1},
            {"probe_timeout_s": 0},
            {"failure_threshold": 0},
        ],
    )
    def test_rejects_invalid_values(self, kwargs):
        with pytest.raises(ValueError):
            L2HealthConfig(**kwargs)
