# SPDX-License-Identifier: Apache-2.0
"""Registration loss must trigger recovery even without a server outage."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.client import heartbeat as heartbeat_module
from lmcache.v1.client.heartbeat import HeartbeatThread, probe_worker_registration
from lmcache.v1.transport.futures import MessagingFuture


def test_registration_probe_works_when_a_legacy_server_ignores_unknown_rpcs() -> None:
    """A server that reports no registration RPC can stay healthy via PING."""
    client = MagicMock()
    client.get_experimental.return_value.result.return_value = []
    client.ping_registered.return_value = MessagingFuture[bool]()
    client.ping.return_value.result.return_value = True

    assert probe_worker_registration(client, 0.1, 42, "register_kv_cache") is True
    client.ping_registered.assert_not_called()
    client.ping.assert_called_once_with(42)


@pytest.mark.parametrize(
    "supports_registration_probe", [False, True], ids=["legacy", "registration-aware"]
)
def test_capability_discovery_and_probe_share_timeout(
    monkeypatch: pytest.MonkeyPatch, supports_registration_probe: bool
) -> None:
    """Use the time left after discovery for either kind of health probe."""
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(heartbeat_module, "time", SimpleNamespace(monotonic=clock))
    client = MagicMock()
    features = ["ping_registered"] if supports_registration_probe else []

    def discover(*, timeout: float) -> list[str]:
        assert timeout == 1.0
        clock.return_value = 10.75
        return features

    client.get_experimental.return_value.result.side_effect = discover
    client.ping.return_value.result.return_value = True
    client.ping_registered.return_value.result.return_value = True

    assert probe_worker_registration(client, 1.0, 42, "register_kv_cache") is True
    if supports_registration_probe:
        client.ping_registered.return_value.result.assert_called_once_with(timeout=0.25)
        client.ping.assert_not_called()
    else:
        client.ping.return_value.result.assert_called_once_with(timeout=0.25)
        client.ping_registered.assert_not_called()


@pytest.mark.parametrize(
    "discovery_times_out", [False, True], ids=["reply-at-deadline", "unanswered"]
)
def test_expired_discovery_leaves_no_time_for_a_probe(
    monkeypatch: pytest.MonkeyPatch, discovery_times_out: bool
) -> None:
    """Leave health unconfirmed when discovery uses the entire timeout."""
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(heartbeat_module, "time", SimpleNamespace(monotonic=clock))
    client = MagicMock()

    def discover(*, timeout: float) -> list[str]:
        clock.return_value += timeout
        if discovery_times_out:
            raise TimeoutError("capability discovery timed out")
        return ["ping_registered"]

    client.get_experimental.return_value.result.side_effect = discover
    client.ping_registered.return_value.result.return_value = True

    assert probe_worker_registration(client, 1.0, 42, "register_kv_cache") is None
    client.ping.assert_not_called()
    client.ping_registered.assert_not_called()


def test_missing_registration_and_probe_timeout_return_distinct_results() -> None:
    """Only a confirmed missing registration should return False."""
    client = MagicMock()
    client.get_experimental.return_value.result.return_value = ["ping_registered"]
    result = client.ping_registered.return_value.result
    result.return_value = False
    assert probe_worker_registration(client, 1.0, 42, "register_kv_cache") is False

    result.side_effect = TimeoutError("registration probe timed out")
    assert probe_worker_registration(client, 1.0, 42, "register_kv_cache") is None
    client.ping.assert_not_called()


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
