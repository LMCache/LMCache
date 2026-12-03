# SPDX-License-Identifier: Apache-2.0
"""Registration loss must trigger recovery even without a server outage."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.client import heartbeat as heartbeat_mod
from lmcache.v1.client.heartbeat import HeartbeatThread, probe_kv_registration
from lmcache.v1.transport.errors import MPRequestError


class _FakeClock:
    """Deterministic monotonic clock for testing shared probe deadlines."""

    def __init__(self, initial: float = 100.0) -> None:
        """Initialize the clock at ``initial`` seconds.

        Args:
            initial: Starting monotonic timestamp in seconds.
        """
        self._now = initial

    def monotonic(self) -> float:
        """Return the current synthetic monotonic timestamp."""
        return self._now

    def advance(self, delta: float) -> None:
        """Advance the synthetic clock by ``delta`` seconds.

        Args:
            delta: Non-negative elapsed time in seconds.
        """
        self._now += delta


def _install_clock(
    monkeypatch: pytest.MonkeyPatch, initial: float = 100.0
) -> _FakeClock:
    """Replace the clock used by ``lmcache.v1.client.heartbeat``.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        initial: Starting monotonic timestamp in seconds.

    Returns:
        The installed deterministic clock.
    """
    clock = _FakeClock(initial)
    monkeypatch.setattr(
        heartbeat_mod, "time", SimpleNamespace(monotonic=clock.monotonic)
    )
    return clock


@pytest.mark.parametrize("first_recovery", [True, False])
def test_missing_registration_recovers_before_publishing_health(
    first_recovery: bool,
) -> None:
    health = threading.Event()
    health.set()
    recovered = threading.Event()
    calls: list[bool] = []
    heartbeat = HeartbeatThread(MagicMock(), health, interval=0.01)
    heartbeat.register_probe_callback(recovered.is_set)

    def recover() -> bool:
        calls.append(health.is_set())
        return first_recovery or len(calls) == 2

    def publish() -> bool:
        health.set()
        recovered.set()
        return True

    heartbeat.register_recover_callback(recover)
    heartbeat.register_healthy_callback(publish)
    try:
        heartbeat.start()
        assert recovered.wait(5)
    finally:
        heartbeat.stop_and_wait()
    assert calls == [False] * (1 if first_recovery else 2)
    assert health.is_set()


def test_unreachable_server_does_not_attempt_registration() -> None:
    health = threading.Event()
    health.set()
    degraded = threading.Event()
    recover = MagicMock(return_value=True)
    heartbeat = HeartbeatThread(MagicMock(), health, interval=0.01)

    def probe() -> None:
        return None

    heartbeat.register_probe_callback(probe)
    heartbeat.register_recover_callback(recover)
    heartbeat.register_unhealthy_callback(degraded.set)
    try:
        heartbeat.start()
        assert degraded.wait(5)
    finally:
        heartbeat.stop_and_wait()
    recover.assert_not_called()
    assert not health.is_set()


@pytest.mark.parametrize("registered", [True, False])
def test_probe_kv_registration_returns_direct_result(
    monkeypatch: pytest.MonkeyPatch, registered: bool
) -> None:
    """Direct ping_registered answers return without capability or ping RPCs."""
    _install_clock(monkeypatch)
    req_client = MagicMock()
    req_client.ping_registered.return_value.result.return_value = registered

    result = probe_kv_registration(req_client, 42, "register_kv_cache", 5.0)

    assert result is registered
    req_client.ping_registered.assert_called_once_with(42, "register_kv_cache")
    req_client.ping_registered.return_value.result.assert_called_once_with(timeout=5.0)
    req_client.get_experimental.assert_not_called()
    req_client.ping.assert_not_called()


@pytest.mark.parametrize(
    "probe_error",
    [
        MPRequestError("UNIMPLEMENTED", "Method not found"),
        TimeoutError("registration probe timed out"),
    ],
)
@pytest.mark.parametrize("ping_ok", [True, False])
def test_probe_kv_registration_legacy_server_falls_back_to_ping(
    monkeypatch: pytest.MonkeyPatch,
    probe_error: Exception,
    ping_ok: bool,
) -> None:
    """Servers without ping_registered fall back to ordinary PING."""
    _install_clock(monkeypatch)
    req_client = MagicMock()
    req_client.ping_registered.return_value.result.side_effect = probe_error
    req_client.get_experimental.return_value.result.return_value = []
    req_client.ping.return_value.result.return_value = ping_ok

    result = probe_kv_registration(req_client, 7, "register_kv_cache", 5.0)

    assert result is (True if ping_ok else None)
    req_client.ping_registered.assert_called_once_with(7, "register_kv_cache")
    req_client.get_experimental.assert_called_once_with()
    req_client.ping.assert_called_once_with(7)


@pytest.mark.parametrize(
    "probe_error",
    [
        MPRequestError("INTERNAL", "transient server failure"),
        TimeoutError("registration probe timed out"),
    ],
)
def test_probe_kv_registration_returns_none_when_probe_is_supported(
    monkeypatch: pytest.MonkeyPatch, probe_error: Exception
) -> None:
    """Servers advertising ping_registered do not fall back to ordinary PING."""
    _install_clock(monkeypatch)
    req_client = MagicMock()
    req_client.ping_registered.return_value.result.side_effect = probe_error
    req_client.get_experimental.return_value.result.return_value = [
        "other_feature",
        "ping_registered",
    ]

    result = probe_kv_registration(
        req_client, 9, "register_kv_cache_engine_driven_context", 5.0
    )

    assert result is None
    req_client.get_experimental.assert_called_once_with()
    req_client.ping.assert_not_called()


@pytest.mark.parametrize(
    "capability_error",
    [
        MPRequestError("INTERNAL", "capability query failed"),
        TimeoutError("capability query timed out"),
    ],
)
def test_probe_kv_registration_returns_none_when_capability_check_fails(
    monkeypatch: pytest.MonkeyPatch, capability_error: Exception
) -> None:
    """Capability-check failures return None without falling back to PING."""
    _install_clock(monkeypatch)
    req_client = MagicMock()
    req_client.ping_registered.return_value.result.side_effect = MPRequestError(
        "UNIMPLEMENTED", "Method not found"
    )
    req_client.get_experimental.return_value.result.side_effect = capability_error

    result = probe_kv_registration(req_client, 11, "register_kv_cache", 5.0)

    assert result is None
    req_client.get_experimental.assert_called_once_with()
    req_client.ping.assert_not_called()


def test_probe_kv_registration_shares_monotonic_deadline_across_stages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Later fallback RPCs receive only the remaining time from one budget."""
    clock = _install_clock(monkeypatch, initial=100.0)
    req_client = MagicMock()
    observed_timeouts: list[float] = []

    def fail_probe(timeout: float) -> bool:
        observed_timeouts.append(timeout)
        clock.advance(4.0)
        raise MPRequestError("UNIMPLEMENTED", "Method not found")

    def list_features(timeout: float) -> list[str]:
        observed_timeouts.append(timeout)
        clock.advance(3.5)
        return []

    def reply_ping(timeout: float) -> bool:
        observed_timeouts.append(timeout)
        return True

    req_client.ping_registered.return_value.result.side_effect = fail_probe
    req_client.get_experimental.return_value.result.side_effect = list_features
    req_client.ping.return_value.result.side_effect = reply_ping

    result = probe_kv_registration(req_client, 13, "register_kv_cache", 10.0)

    assert result is True
    assert observed_timeouts == pytest.approx([10.0, 6.0, 2.5])
    req_client.ping.assert_called_once_with(13)


def test_probe_kv_registration_skips_capability_check_when_budget_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exhausted deadline after ping_registered skips get_experimental and ping."""
    clock = _install_clock(monkeypatch, initial=200.0)
    req_client = MagicMock()

    def exhaust_on_probe(timeout: float) -> bool:
        assert timeout == pytest.approx(5.0)
        clock.advance(5.0)
        raise TimeoutError("probe timed out")

    req_client.ping_registered.return_value.result.side_effect = exhaust_on_probe

    result = probe_kv_registration(req_client, 15, "register_kv_cache", 5.0)

    assert result is None
    req_client.get_experimental.assert_not_called()
    req_client.ping.assert_not_called()


def test_probe_kv_registration_skips_ping_when_budget_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An exhausted deadline after get_experimental skips the fallback PING."""
    clock = _install_clock(monkeypatch, initial=300.0)
    req_client = MagicMock()
    observed_timeouts: list[float] = []

    def fail_probe(timeout: float) -> bool:
        observed_timeouts.append(timeout)
        clock.advance(2.0)
        raise MPRequestError("UNIMPLEMENTED", "Method not found")

    def exhaust_on_capabilities(timeout: float) -> list[str]:
        observed_timeouts.append(timeout)
        clock.advance(3.0)
        return []

    req_client.ping_registered.return_value.result.side_effect = fail_probe
    req_client.get_experimental.return_value.result.side_effect = (
        exhaust_on_capabilities
    )

    result = probe_kv_registration(req_client, 19, "register_kv_cache", 5.0)

    assert result is None
    assert observed_timeouts == pytest.approx([5.0, 3.0])
    req_client.ping.assert_not_called()


def test_probe_kv_registration_skips_waiting_when_submission_exhausts_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If submission itself consumes the budget, waiting and later RPCs are skipped."""
    clock = _install_clock(monkeypatch, initial=400.0)
    req_client = MagicMock()
    capabilities_future = MagicMock()

    def fail_probe(timeout: float) -> bool:
        assert timeout == pytest.approx(5.0)
        clock.advance(2.0)
        raise MPRequestError("UNIMPLEMENTED", "Method not found")

    def slow_capability_submit() -> MagicMock:
        clock.advance(3.0)
        return capabilities_future

    req_client.ping_registered.return_value.result.side_effect = fail_probe
    req_client.get_experimental.side_effect = slow_capability_submit

    result = probe_kv_registration(req_client, 23, "register_kv_cache", 5.0)

    assert result is None
    capabilities_future.result.assert_not_called()
    req_client.ping.assert_not_called()
