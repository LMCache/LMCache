# SPDX-License-Identifier: Apache-2.0
"""Tests for L2HealthMonitor.

The monitor decides, from the probe results of L2 adapters and the failures
they report from their data path, which ones may take new work. These tests
drive it with adapters whose probe results and reconnect behavior the test
controls, through the public interface only: ``check_once``, ``is_available``,
``report_status`` and the adapter's ``report_data_plane``.
"""

# Standard
import logging
import random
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
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBusConfig, init_event_bus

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
        # When set, the probe raises it once it is no longer held.
        self.probe_error: Exception | None = None
        # Every reporter the monitor installed, in order; a transfer thread
        # may still hold one after the monitor removed it.
        self.installed_reporters: list = []
        self.has_reporter = False
        # When set, a successful reconnect reports the data plane healthy, as
        # an adapter does once a transfer worked on the new connection.
        self.reconnect_reports_healthy = False
        # Probes and reconnects that were inside the adapter when, or
        # started after, it was marked closed.
        self.closed = False
        self.calls_overlapping_close = 0
        # Seconds that reading ``supports_reconnect`` takes, like a property
        # that asks a native client.
        self.capability_delay_s = 0.0

    def set_data_plane_reporter(self, reporter) -> None:
        if reporter is not None:
            self.installed_reporters.append(reporter)
        self.has_reporter = reporter is not None
        super().set_data_plane_reporter(reporter)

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
        self._note_if_closed()
        if self.probe_error is not None:
            raise self.probe_error
        return self._results.pop(0) if len(self._results) > 1 else self._results[0]

    @property
    def supports_reconnect(self) -> bool:
        time.sleep(self.capability_delay_s)
        self._note_if_closed()
        return self._reconnect_supported

    def reconnect(self, timeout_s: float) -> None:
        self.reconnect_calls += 1
        if self.hold_reconnect is not None:
            self.hold_reconnect.wait()
        self._note_if_closed()
        if self.reconnect_error is not None:
            raise self.reconnect_error
        if self.reconnect_reports_healthy:
            self.report_data_plane(True)

    def _note_if_closed(self) -> None:
        if self.closed:
            self.calls_overlapping_close += 1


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

            # While the first probe is still stuck, no second one piles up,
            # and the stuck probe keeps counting as a failure.
            monitor.check_once()
            assert hung.probe_calls == 1
            status = monitor.report_status()["adapters"][0]
            assert status["consecutive_failures"] == 2
            assert status["reason"] == "previous probe has not returned"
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

    def test_a_result_that_returns_after_unregister_is_ignored(self, adapters):
        # Unregistered while its probe runs, as delete_l2_adapter does before
        # closing it. Acting on the result would reconnect that adapter.
        adapter = adapters([BROKEN], reconnect_supported=True)
        adapter.hold_probe = threading.Event()
        monitor = _monitor(threshold=1)
        monitor.register(0, adapter, "mock")
        probe_round = threading.Thread(target=monitor.check_once)
        probe_round.start()
        _wait_until(lambda: adapter.probe_calls == 1)
        threading.Timer(0.1, adapter.hold_probe.set).start()

        monitor.unregister(0)
        probe_round.join()

        time.sleep(0.1)
        assert adapter.reconnect_calls == 0
        assert monitor.is_available(0)

    def test_a_reconnect_that_finishes_during_unregister_is_ignored(
        self, adapters, caplog
    ):
        adapter = adapters([BROKEN], reconnect_supported=True)
        adapter.hold_reconnect = threading.Event()
        monitor = _monitor(threshold=1)
        monitor.register(0, adapter, "mock")
        monitor.check_once()
        _wait_until(lambda: adapter.reconnect_calls == 1)
        threading.Timer(0.1, adapter.hold_reconnect.set).start()

        caplog.clear()
        with caplog.at_level("INFO", logger=L2HealthMonitor.__module__):
            monitor.unregister(0)
            time.sleep(0.1)

        # The successful reconnect of an adapter being removed is not
        # announced as a state change.
        assert caplog.records == []
        assert monitor.report_status()["adapters"] == []

    def test_a_probe_that_uses_its_whole_budget_still_counts(self, adapters):
        # Returns OK just after the budget; the grace exists for this case.
        adapter = adapters([OK])
        monitor = _monitor(threshold=1, probe_timeout_s=0.3)
        monitor.register(0, adapter, "mock")
        original = adapter.probe_health

        def probe_at_the_deadline(timeout_s: float) -> HealthProbe:
            time.sleep(timeout_s + 0.2)
            return original(timeout_s)

        adapter.probe_health = probe_at_the_deadline  # type: ignore[method-assign]
        monitor.check_once()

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
        adapter.hold_reconnect = gate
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

    def test_an_unavailable_adapter_reconnects_on_the_first_broken_probe(
        self, adapters
    ):
        # A report makes it unavailable with no failed probe counted, so with a
        # threshold of 3 only "reconnect at once" explains a reconnect here.
        adapter = adapters([BROKEN], reconnect_supported=True)
        adapter.reconnect_reports_healthy = True
        monitor = _enabled_monitor(threshold=3)
        monitor.register(0, adapter, "mock")
        adapter.report_data_plane(False, "transfer failed")
        assert _state(monitor) == "unavailable"

        monitor.check_once()

        _wait_for_state(monitor, "healthy")
        assert adapter.reconnect_calls == 1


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


class TestStop:
    """``stop`` and ``unregister`` start no new probe or reconnect, and return
    only once none is inside the adapter (within its budget plus a grace), so
    the caller may close the adapter right after."""

    @staticmethod
    def _close_after(monitor_call, adapter: _ProbedAdapter) -> float:
        """Run ``monitor_call`` then mark ``adapter`` closed, as StorageManager
        does; return how long ``monitor_call`` took."""
        started = time.monotonic()
        monitor_call()
        elapsed = time.monotonic() - started
        adapter.closed = True
        return elapsed

    @staticmethod
    def _wait_for_calls_to_end() -> None:
        """Wait until no probe or reconnect thread is left, so that a call that
        stop() did not wait for has been counted by ``calls_overlapping_close``
        before it is asserted on."""
        _wait_until(
            lambda: (
                not any(
                    t.name.startswith(("l2-probe-", "l2-reconnect-"))
                    for t in threading.enumerate()
                )
            )
        )

    def test_the_round_in_progress_has_finished_when_stop_returns(
        self, adapters, caplog
    ):
        # After its probe returns, the round still reads the adapter's state
        # and logs the change; none of that may happen after stop() returns.
        adapter = adapters([DOWN])
        adapter.hold_probe = threading.Event()
        monitor = L2HealthMonitor(
            L2HealthConfig(
                check_interval_s=0.01, probe_timeout_s=1, failure_threshold=1
            )
        )
        monitor.register(0, adapter, "mock")
        monitor.start()
        _wait_until(lambda: adapter.probe_calls == 1)
        threading.Timer(0.3, adapter.hold_probe.set).start()

        monitor.stop()
        alive_at_return = [
            t.name for t in threading.enumerate() if t.name == "l2-health-monitor"
        ]
        caplog.clear()
        with caplog.at_level("INFO", logger=L2HealthMonitor.__module__):
            time.sleep(0.3)

        assert alive_at_return == []
        assert caplog.records == []

    @pytest.mark.parametrize("call", ["stop", "unregister"])
    def test_waits_for_a_slow_probe_within_its_budget(self, adapters, call):
        adapter = adapters([OK])
        adapter.hold_probe = threading.Event()
        monitor = _monitor(probe_timeout_s=1.0)
        monitor.register(0, adapter, "mock")
        probe_round = threading.Thread(target=monitor.check_once)
        probe_round.start()
        _wait_until(lambda: adapter.probe_calls == 1)
        threading.Timer(0.8, adapter.hold_probe.set).start()

        elapsed = self._close_after(
            monitor.stop if call == "stop" else lambda: monitor.unregister(0),
            adapter,
        )
        probe_round.join()
        self._wait_for_calls_to_end()

        assert adapter.calls_overlapping_close == 0
        assert 0.6 < elapsed < 2.0

    @pytest.mark.parametrize("call", ["stop", "unregister"])
    def test_waits_for_a_slow_reconnect_within_its_budget(self, adapters, call):
        adapter = adapters([BROKEN], reconnect_supported=True)
        adapter.hold_reconnect = threading.Event()
        monitor = L2HealthMonitor(
            L2HealthConfig(
                check_interval_s=0,
                probe_timeout_s=0.3,
                reconnect_timeout_s=2.0,
                failure_threshold=1,
            )
        )
        monitor.register(0, adapter, "mock")
        monitor.check_once()
        _wait_until(lambda: adapter.reconnect_calls == 1)
        threading.Timer(1.5, adapter.hold_reconnect.set).start()

        elapsed = self._close_after(
            monitor.stop if call == "stop" else lambda: monitor.unregister(0),
            adapter,
        )

        self._wait_for_calls_to_end()

        assert adapter.calls_overlapping_close == 0
        assert 1.3 < elapsed < 3.0

    def test_a_probe_that_overruns_its_budget_is_given_up_on(self, adapters, caplog):
        adapter = adapters([OK])
        adapter.hold_probe = threading.Event()
        monitor = _monitor(probe_timeout_s=0.2)
        monitor.register(0, adapter, "mock")
        probe_round = threading.Thread(target=monitor.check_once)
        probe_round.start()
        _wait_until(lambda: adapter.probe_calls == 1)

        with caplog.at_level("WARNING", logger=L2HealthMonitor.__module__):
            elapsed = self._close_after(monitor.stop, adapter)
        adapter.hold_probe.set()
        probe_round.join()

        # Bounded by the budget plus the grace, and logged.
        assert elapsed < 2.0
        assert any(
            "still running past its budget" in r.getMessage() for r in caplog.records
        )

    @pytest.mark.parametrize(
        "case",
        [
            "probe-needs-reconnect",
            "probe-raises",
            "reconnect-succeeds",
            "reconnect-raises",
        ],
    )
    def test_a_call_that_returns_after_the_close_changes_nothing(
        self, adapters, caplog, case
    ):
        # A thread cannot be killed: a call that overran its budget is still
        # inside the adapter when stop() gives up on it, and returns, or fails,
        # once the adapter was closed. That is allowed; it must not change the
        # monitor's state, start a reconnect, or be reported as an error.
        in_probe = case.startswith("probe")
        adapter = adapters(
            [OK if case == "probe-raises" else BROKEN], reconnect_supported=True
        )
        hold = threading.Event()
        if in_probe:
            adapter.hold_probe = hold
        else:
            adapter.hold_reconnect = hold
        if case == "probe-raises":
            adapter.probe_error = RuntimeError("closed")
        if case == "reconnect-raises":
            adapter.reconnect_error = RuntimeError("closed")
        monitor = L2HealthMonitor(
            L2HealthConfig(
                check_interval_s=0,
                probe_timeout_s=0.1,
                reconnect_timeout_s=0.1,
                failure_threshold=1,
            )
        )
        monitor.register(0, adapter, "mock")
        probe_round = threading.Thread(target=monitor.check_once)
        probe_round.start()
        _wait_until(
            lambda: (adapter.probe_calls if in_probe else adapter.reconnect_calls) == 1
        )

        elapsed = self._close_after(monitor.stop, adapter)
        state = _state(monitor)
        caplog.clear()
        with caplog.at_level("INFO", logger=L2HealthMonitor.__module__):
            hold.set()
            probe_round.join()
            time.sleep(0.3)

        assert elapsed < 2.5
        assert _state(monitor) == state
        assert adapter.reconnect_calls == (0 if in_probe else 1)
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert not any("->" in r.getMessage() for r in caplog.records)

    def test_a_probe_that_returns_within_the_grace_is_waited_for(self, adapters):
        # Same grace as for counting the probe's result.
        adapter = adapters([OK])
        adapter.hold_probe = threading.Event()
        monitor = _monitor(probe_timeout_s=0.2)
        monitor.register(0, adapter, "mock")
        probe_round = threading.Thread(target=monitor.check_once)
        probe_round.start()
        _wait_until(lambda: adapter.probe_calls == 1)
        threading.Timer(0.6, adapter.hold_probe.set).start()

        self._close_after(monitor.stop, adapter)
        probe_round.join()
        self._wait_for_calls_to_end()

        assert adapter.calls_overlapping_close == 0

    def test_reconnect_is_given_its_budget(self, adapters):
        adapter = adapters([BROKEN], reconnect_supported=True)
        budgets: list[float] = []
        original = adapter.reconnect

        def recording_reconnect(timeout_s: float) -> None:
            budgets.append(timeout_s)
            original(timeout_s)

        adapter.reconnect = recording_reconnect  # type: ignore[method-assign]
        monitor = L2HealthMonitor(
            L2HealthConfig(
                check_interval_s=0,
                probe_timeout_s=0.3,
                reconnect_timeout_s=7.5,
                failure_threshold=1,
            )
        )
        monitor.register(0, adapter, "mock")

        monitor.check_once()

        _wait_for_state(monitor, "healthy")
        assert budgets == [7.5]

    def test_no_reconnect_starts_after_stop(self, adapters):
        # The probe that will ask for a reconnect is still running when stop()
        # is called, and returns before stop() gives up on it.
        adapter = adapters([BROKEN], reconnect_supported=True)
        adapter.hold_probe = threading.Event()
        monitor = _monitor(threshold=1, probe_timeout_s=1.0)
        monitor.register(0, adapter, "mock")
        probe_round = threading.Thread(target=monitor.check_once)
        probe_round.start()
        _wait_until(lambda: adapter.probe_calls == 1)
        threading.Timer(0.2, adapter.hold_probe.set).start()

        self._close_after(monitor.stop, adapter)
        probe_round.join()
        time.sleep(0.2)
        self._wait_for_calls_to_end()

        assert adapter.reconnect_calls == 0
        assert adapter.calls_overlapping_close == 0

    def test_no_probe_starts_after_stop(self, adapters):
        adapter = adapters([OK])
        monitor = _monitor()
        monitor.register(0, adapter, "mock")
        monitor.stop()

        monitor.check_once()

        assert adapter.probe_calls == 0


class TestEvents:
    def test_every_state_change_is_published(self, adapters):
        bus = init_event_bus(EventBusConfig(enabled=True, max_queue_size=1000))
        events: list[Event] = []
        bus.subscribe(EventType.L2_ADAPTER_HEALTH_CHANGED, events.append)
        bus.start()
        try:
            adapter = adapters([DOWN])
            monitor = _monitor(threshold=1)
            monitor.register(4, adapter, "resp")
            monitor.check_once()
            monitor.check_once()  # No change, no event.
            adapter.push_result(OK)
            monitor.check_once()
            _wait_until(lambda: len(events) == 2)
        finally:
            bus.stop()
            init_event_bus(EventBusConfig(enabled=False))

        assert [e.metadata for e in events] == [
            {
                "adapter_index": 4,
                "l2_name": "resp",
                "old_state": "healthy",
                "new_state": "unavailable",
                "reason": "backend down",
            },
            {
                "adapter_index": 4,
                "l2_name": "resp",
                "old_state": "unavailable",
                "new_state": "healthy",
                "reason": "",
            },
        ]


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


class TestDataPlaneReports:
    """``report_data_plane`` covers a data plane that fails while probes pass."""

    def test_a_failure_report_takes_it_out_and_only_a_healthy_report_brings_it_back(
        self, adapters
    ):
        adapter = adapters([OK])
        monitor = _enabled_monitor(threshold=3)
        monitor.register(0, adapter, "p2p")
        monitor.check_once()

        adapter.report_data_plane(False, "RDMA read failed")

        # No probe ran in between: one report is enough, no threshold.
        assert not monitor.is_available(0)
        status = monitor.report_status()["adapters"][0]
        assert status["state"] == "unavailable"
        assert status["data_plane_ok"] is False
        assert "RDMA read failed" in status["reason"]

        # The backend answers, but the probe cannot see the data plane.
        for _ in range(3):
            monitor.check_once()
        assert not monitor.is_available(0)
        assert "RDMA read failed" in monitor.report_status()["adapters"][0]["reason"]

        adapter.report_data_plane(True)
        assert monitor.is_available(0)
        status = monitor.report_status()["adapters"][0]
        assert status["data_plane_ok"] is True
        assert status["reason"] == ""

    def test_a_probe_running_when_a_failure_is_reported_cannot_clear_it(self, adapters):
        adapter = adapters([OK])
        monitor = _enabled_monitor()
        monitor.register(0, adapter, "p2p")
        adapter.hold_probe = threading.Event()
        probe_round = threading.Thread(target=monitor.check_once)
        probe_round.start()
        _wait_until(lambda: adapter.probe_calls == 1)

        adapter.report_data_plane(False, "RDMA read failed")
        hold, adapter.hold_probe = adapter.hold_probe, None
        hold.set()
        probe_round.join()

        assert not monitor.is_available(0)
        monitor.check_once()
        assert not monitor.is_available(0)

    def test_a_reconnect_that_did_not_report_healthy_leaves_it_unavailable(
        self, adapters
    ):
        adapter = adapters([OK], reconnect_supported=True)
        monitor = _enabled_monitor()
        monitor.register(0, adapter, "p2p")
        adapter.report_data_plane(False, "RDMA read failed")

        monitor.check_once()

        _wait_for_state(monitor, "unavailable")
        assert adapter.reconnect_calls == 1
        assert not monitor.is_available(0)
        assert (
            "not reported healthy" in monitor.report_status()["adapters"][0]["reason"]
        )

    def test_the_reconnects_healthy_report_supersedes_a_failure_during_it(
        self, adapters
    ):
        adapter = adapters([BROKEN], reconnect_supported=True)
        adapter.reconnect_reports_healthy = True
        monitor = _enabled_monitor(threshold=1)
        monitor.register(0, adapter, "p2p")
        adapter.hold_reconnect = threading.Event()
        monitor.check_once()
        _wait_until(lambda: adapter.reconnect_calls == 1)
        assert _state(monitor) == "recovering"

        # A transfer of the old connection fails after the reconnect began; the
        # reconnect then reports healthy first, as it would for the new one.
        adapter.report_data_plane(False, "RDMA read failed")
        adapter.hold_reconnect.set()
        _wait_until(lambda: monitor.report_status()["adapters"][0]["data_plane_ok"])
        _wait_for_state(monitor, "healthy")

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
                adapter.report_data_plane(False, f"transfer {i}/{j} failed")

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
            stale_reporter(False, "RDMA read failed")

        assert monitor.is_available(0)
        assert caplog.records == []

    @pytest.mark.parametrize(
        "probe_supported, check_interval_s",
        [(False, 3600), (True, 0)],
        ids=["adapter-without-probe", "monitor-disabled"],
    )
    def test_ignored_when_the_monitor_does_not_manage_the_adapter(
        self, adapters, probe_supported, check_interval_s
    ):
        adapter = adapters([OK], probe_supported=probe_supported)
        monitor = _monitor(check_interval_s=check_interval_s)
        monitor.register(0, adapter, "p2p")

        adapter.report_data_plane(False, "RDMA read failed")

        assert monitor.is_available(0)

    def test_a_report_from_a_wrapped_adapter_reaches_the_monitor(self, adapters):
        inner = adapters([OK])
        wrapper = FaultInjectL2Adapter(inner, rate=0.0, seed=0, gap_indices=())
        monitor = _enabled_monitor()
        monitor.register(0, wrapper, "fault_inject")

        inner.report_data_plane(False, "RDMA read failed")
        assert not monitor.is_available(0)
        inner.report_data_plane(True)
        assert monitor.is_available(0)

    def test_reports_after_unregister_reach_no_monitor(self, adapters, caplog):
        adapter = adapters([OK])
        monitor = _enabled_monitor()
        monitor.register(0, adapter, "p2p")
        monitor.unregister(0)

        with caplog.at_level("INFO", logger=L2HealthMonitor.__module__):
            adapter.report_data_plane(False, "RDMA read failed")
        # Registered again: a report from before must not have been recorded.
        monitor.register(0, adapter, "p2p")

        assert caplog.records == []
        assert monitor.is_available(0)


class TestDataPlaneStateMachine:
    """The transitions that ``report_data_plane`` adds, case by case and against
    a reference model."""

    def test_an_unreachable_backend_is_not_reconnected_after_a_failure_report(
        self, adapters
    ):
        adapter = adapters([DOWN], reconnect_supported=True)
        monitor = _enabled_monitor(threshold=1)
        monitor.register(0, adapter, "p2p")
        adapter.report_data_plane(False, "RDMA read failed")

        for _ in range(3):
            monitor.check_once()

        # Reconnecting to a peer that does not answer only waits for the
        # handshake to time out.
        assert adapter.reconnect_calls == 0
        assert _state(monitor) == "unavailable"

    def test_a_healthy_report_does_not_outrun_failing_probes(self, adapters):
        adapter = adapters([DOWN])
        monitor = _enabled_monitor(threshold=2)
        monitor.register(0, adapter, "p2p")
        adapter.report_data_plane(False, "RDMA read failed")
        monitor.check_once()
        monitor.check_once()

        adapter.report_data_plane(True)

        # The data plane is fine again, but the backend does not answer.
        assert _state(monitor) == "unavailable"
        status = monitor.report_status()["adapters"][0]
        assert status["data_plane_ok"] is True
        adapter.push_result(OK)
        monitor.check_once()
        assert monitor.is_available(0)

    def test_a_failed_reconnect_keeps_the_data_plane_reported_down(self, adapters):
        adapter = adapters([OK], reconnect_supported=True)
        adapter.reconnect_error = L2ReconnectError("handshake timed out")
        monitor = _enabled_monitor()
        monitor.register(0, adapter, "p2p")
        adapter.report_data_plane(False, "RDMA read failed")

        monitor.check_once()
        _wait_for_state(monitor, "unavailable")
        adapter.reconnect_error = None
        adapter.reconnect_reports_healthy = True
        monitor.check_once()

        # Each round retries until the adapter reports the data plane healthy.
        _wait_for_state(monitor, "healthy")
        assert adapter.reconnect_calls == 2

    def test_a_failure_report_while_unavailable_survives_passing_probes(
        self, adapters, caplog
    ):
        # Failing probes took it out with the marker still set; a transfer then
        # fails too. The marker must follow the report, so that the passing
        # probes that follow cannot put the broken data plane back in rotation.
        adapter = adapters([DOWN])
        monitor = _enabled_monitor(threshold=1)
        monitor.register(0, adapter, "p2p")
        monitor.check_once()
        assert _state(monitor) == "unavailable"
        assert monitor.report_status()["adapters"][0]["data_plane_ok"] is True

        caplog.clear()
        with caplog.at_level("INFO", logger=L2HealthMonitor.__module__):
            adapter.report_data_plane(False, "RDMA read failed")

        status = monitor.report_status()["adapters"][0]
        assert status["data_plane_ok"] is False
        # Only a report of a marker that is already down is a dropped report.
        assert status["dropped_failure_reports"] == 0
        # It was out of rotation already: no second event and no log line.
        assert caplog.records == []
        adapter.push_result(OK)
        for _ in range(3):
            monitor.check_once()
        assert _state(monitor) == "unavailable"

        adapter.report_data_plane(True)
        assert monitor.is_available(0)

    def test_a_reconnect_that_reported_healthy_and_then_raised_stays_down(
        self, adapters
    ):
        adapter = adapters([OK], reconnect_supported=True)
        monitor = _enabled_monitor()
        monitor.register(0, adapter, "p2p")
        adapter.report_data_plane(False, "RDMA read failed")

        def reconnect_then_fail(timeout_s: float) -> None:
            adapter.report_data_plane(True)
            raise L2ReconnectError("verification transfer failed")

        adapter.reconnect = reconnect_then_fail
        monitor.check_once()

        _wait_for_state(monitor, "unavailable")
        assert monitor.report_status()["adapters"][0]["data_plane_ok"] is False

    @pytest.mark.parametrize("reconnect_supported", [True, False])
    @pytest.mark.parametrize("reconnect_outcome", ["reports", "silent", "raises"])
    @pytest.mark.parametrize("seed", range(40))
    def test_random_sequences_follow_the_reference_model(
        self, adapters, seed, reconnect_outcome, reconnect_supported
    ):
        rng = random.Random(seed)
        threshold = 2
        adapter = adapters([OK], reconnect_supported=reconnect_supported)
        adapter.reconnect_reports_healthy = reconnect_outcome == "reports"
        if reconnect_outcome == "raises":
            adapter.reconnect_error = L2ReconnectError("handshake timed out")
        monitor = _enabled_monitor(threshold=threshold)
        monitor.register(0, adapter, "p2p")

        # The reference model: ``state`` is one of H, U, and the data-plane flag.
        state, flag, failures = "healthy", True, 0

        def model_reconnect() -> None:
            nonlocal state, flag, failures
            if reconnect_outcome == "raises":
                state = "unavailable"
                return
            flag = flag or reconnect_outcome == "reports"
            if flag:
                state, failures = "healthy", 0
            else:
                state = "unavailable"

        for step in range(40):
            action = rng.choice(["ok", "down", "broken", "fail", "heal"])
            if action == "fail":
                adapter.report_data_plane(False, "RDMA read failed")
                if flag:
                    flag = False
                    state = "unavailable"
            elif action == "heal":
                adapter.report_data_plane(True)
                if not flag:
                    flag = True
                    if state == "unavailable" and failures < threshold:
                        state = "healthy"
            else:
                adapter.push_result({"ok": OK, "down": DOWN, "broken": BROKEN}[action])
                monitor.check_once()
                if action == "ok":
                    failures = 0
                    if flag:
                        state = "healthy"
                    elif reconnect_supported:
                        model_reconnect()
                else:
                    failures += 1
                    if (
                        action == "broken"
                        and reconnect_supported
                        and (state == "unavailable" or failures >= threshold)
                    ):
                        model_reconnect()
                    elif state == "healthy" and failures >= threshold:
                        state = "unavailable"
                _wait_for_state(monitor, state)

            status = monitor.report_status()["adapters"][0]
            assert (status["state"], status["data_plane_ok"]) == (state, flag), (
                f"step {step} after {action}"
            )
            assert monitor.is_available(0) == (state == "healthy")
            # The invariant that makes the flag meaningful.
            assert status["data_plane_ok"] or status["state"] != "healthy"


class TestConfigValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"check_interval_s": -1},
            {"probe_timeout_s": 0},
            {"reconnect_timeout_s": 0},
            {"failure_threshold": 0},
        ],
    )
    def test_rejects_invalid_values(self, kwargs):
        with pytest.raises(ValueError):
            L2HealthConfig(**kwargs)
