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
from lmcache.v1.transport.errors import MPRequestError
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2 as management_pb,
)

_PROBE = management_pb.PingRegisteredRequest(
    instance_id=42, registration_type="register_kv_cache"
)


@pytest.mark.parametrize("registered", [True, False], ids=["present", "missing"])
def test_registration_reply_skips_capability_discovery(registered: bool) -> None:
    """Return either registration status when capability discovery would time out."""
    client = MagicMock()
    client.ping_registered.return_value.result.return_value = (
        management_pb.PingRegisteredResponse(registered=registered)
    )
    client.get_experimental.return_value.result.side_effect = TimeoutError(
        "capability discovery timed out"
    )

    assert probe_worker_registration(client, 1.0, 42, "register_kv_cache") is registered
    client.get_experimental.assert_not_called()
    client.ping.assert_not_called()


def test_legacy_grpc_fallback_shares_registration_probe_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use one deadline for a rejected probe, discovery, and ordinary PING."""
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(heartbeat_module, "time", SimpleNamespace(monotonic=clock))
    client = MagicMock()

    def reject_probe(*, timeout: float) -> bool:
        assert timeout == 1.0
        clock.return_value = 10.25
        raise MPRequestError("UNIMPLEMENTED", "registration probe is unavailable")

    def discover(*, timeout: float) -> management_pb.GetExperimentalResponse:
        assert timeout == 0.75
        clock.return_value = 10.75
        return management_pb.GetExperimentalResponse()

    client.ping_registered.return_value.result.side_effect = reject_probe
    client.get_experimental.return_value.result.side_effect = discover
    client.ping.return_value.result.return_value = management_pb.PingResponse(ok=True)

    assert probe_worker_registration(client, 1.0, 42, "register_kv_cache") is True
    client.ping.assert_called_once_with(management_pb.PingRequest(instance_id=42))
    client.ping.return_value.result.assert_called_once_with(timeout=0.25)


@pytest.mark.parametrize(
    "discovery_times_out", [False, True], ids=["reply-at-deadline", "unanswered"]
)
def test_expired_discovery_leaves_no_time_for_plain_ping(
    monkeypatch: pytest.MonkeyPatch, discovery_times_out: bool
) -> None:
    """Leave health unconfirmed when fallback discovery exhausts the deadline."""
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(heartbeat_module, "time", SimpleNamespace(monotonic=clock))
    client = MagicMock()

    def discover(*, timeout: float) -> management_pb.GetExperimentalResponse:
        clock.return_value += timeout
        if discovery_times_out:
            raise TimeoutError("capability discovery timed out")
        return management_pb.GetExperimentalResponse()

    client.ping_registered.return_value.result.side_effect = MPRequestError(
        "UNIMPLEMENTED", "registration probe is unavailable"
    )
    client.get_experimental.return_value.result.side_effect = discover

    assert probe_worker_registration(client, 1.0, 42, "register_kv_cache") is None
    client.ping_registered.assert_called_once_with(_PROBE)
    client.ping.assert_not_called()


def test_expired_registration_probe_skips_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A registration timeout that consumes the deadline leaves health unknown."""
    clock = Mock(return_value=10.0)
    monkeypatch.setattr(heartbeat_module, "time", SimpleNamespace(monotonic=clock))
    client = MagicMock()

    def wait_for_probe(*, timeout: float) -> bool:
        clock.return_value += timeout
        raise TimeoutError("registration probe timed out")

    client.ping_registered.return_value.result.side_effect = wait_for_probe

    assert probe_worker_registration(client, 1.0, 42, "register_kv_cache") is None
    client.get_experimental.assert_not_called()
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
