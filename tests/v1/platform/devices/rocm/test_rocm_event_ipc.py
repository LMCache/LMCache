# SPDX-License-Identifier: Apache-2.0
"""Tests for the opt-in ROCm host event wait and its backend selection."""

# Third Party
import pytest

# First Party
from lmcache.v1.platform.base.event_ipc import DefaultEventIPCBackend
from lmcache.v1.platform.devices.cuda import CudaDeviceSpec
from lmcache.v1.platform.devices.cuda.timeline_semaphore_event_ipc import (
    TimelineSemaphoreEventIPCBackend,
)
from lmcache.v1.platform.devices.rocm import RocmDeviceSpec
from lmcache.v1.platform.devices.rocm.event_ipc import (
    ENV_ROCM_HOST_EVENT_WAIT,
    RocmHostWaitEventIPCBackend,
    is_rocm_host_event_wait_enabled,
)
from lmcache.v1.platform.devices.rocm.event_reuse import ReusingEventIPCBackend
from lmcache.v1.platform.ipc_policy import is_isolated_ipc, set_isolated_ipc
import lmcache.v1.platform.devices.rocm as rocm
import lmcache.v1.platform.devices.rocm.event_ipc as rocm_event_ipc


class _Event:
    """An event that completes after ``pending`` queries."""

    def __init__(self, pending: int = 0) -> None:
        self.pending = pending
        self.stream_waits: list[object] = []

    def query(self) -> bool:
        if self.pending:
            self.pending -= 1
            return False
        return True

    def wait(self, stream: object = None) -> None:
        self.stream_waits.append(stream)


class _EventModule:
    Event = _Event


class _Clock:
    """Fake monotonic clock that ``sleep`` advances."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _backend(clock: _Clock, timeout_s: float = 10.0) -> RocmHostWaitEventIPCBackend:
    return RocmHostWaitEventIPCBackend(
        event_module=_EventModule,
        device_type="cuda",
        timeout_s=timeout_s,
        clock=clock,
        sleep=clock.sleep,
    )


@pytest.fixture
def restore_isolated_ipc():
    """Restore the process-global isolated-IPC switch after the test."""
    previous = is_isolated_ipc()
    yield
    set_isolated_ipc(previous)


def test_wait_event_polls_on_the_host_and_queues_no_stream_wait() -> None:
    """A pending event is waited for on the host, polled every 50 us to 1 ms."""
    clock = _Clock()
    event = _Event(pending=40)

    _backend(clock).wait_event(event, "stream")

    assert event.query() is True
    assert event.stream_waits == []
    assert len(clock.sleeps) == 40
    assert min(clock.sleeps) == pytest.approx(50e-6)
    assert max(clock.sleeps) == pytest.approx(1e-3)


def test_wait_event_returns_at_once_for_a_completed_event() -> None:
    clock = _Clock()
    event = _Event()

    _backend(clock).wait_event(event, "stream")

    assert event.stream_waits == []
    assert clock.sleeps == []


def test_wait_event_falls_back_to_a_stream_wait_at_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An event that never completes ends in the default stream wait."""
    warnings: list[str] = []
    monkeypatch.setattr(
        rocm_event_ipc.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )
    clock = _Clock()
    event = _Event(pending=10**9)

    _backend(clock, timeout_s=2.0).wait_event(event, "stream")

    assert event.stream_waits == ["stream"]
    # The timeout is noticed within one poll interval.
    assert 2.0 <= clock.now < 2.0 + 2e-3
    assert len(warnings) == 1


@pytest.mark.parametrize(
    ("value", "enabled"),
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("1", True),
        ("true", True),
        ("YES", True),
        ("on", True),
    ],
)
def test_host_event_wait_is_enabled_by_the_environment_variable(
    monkeypatch: pytest.MonkeyPatch, value: str | None, enabled: bool
) -> None:
    if value is None:
        monkeypatch.delenv(ENV_ROCM_HOST_EVENT_WAIT, raising=False)
    else:
        monkeypatch.setenv(ENV_ROCM_HOST_EVENT_WAIT, value)

    assert is_rocm_host_event_wait_enabled() is enabled


def test_rocm_device_spec_reuses_events_by_default(
    monkeypatch: pytest.MonkeyPatch, restore_isolated_ipc
) -> None:
    monkeypatch.delenv(ENV_ROCM_HOST_EVENT_WAIT, raising=False)
    set_isolated_ipc(False)
    spec = RocmDeviceSpec()

    backend = spec.event_ipc_backend

    assert type(backend) is ReusingEventIPCBackend
    assert spec.event_ipc_backend is backend


def test_cuda_device_spec_does_not_reuse_events(restore_isolated_ipc) -> None:
    set_isolated_ipc(False)

    assert type(CudaDeviceSpec().event_ipc_backend) is DefaultEventIPCBackend


def test_rocm_device_spec_selects_the_host_wait_backend_when_enabled(
    monkeypatch: pytest.MonkeyPatch, restore_isolated_ipc
) -> None:
    """With the variable set, a server-side wait leaves nothing on the stream."""
    monkeypatch.setenv(ENV_ROCM_HOST_EVENT_WAIT, "1")
    set_isolated_ipc(False)
    spec = RocmDeviceSpec()

    backend = spec.event_ipc_backend
    event = _Event(pending=3)
    backend.wait_event(event, "stream")

    assert isinstance(backend, RocmHostWaitEventIPCBackend)
    assert isinstance(backend, ReusingEventIPCBackend)
    assert backend.device_type == "cuda"
    assert spec.event_ipc_backend is backend
    assert event.query() is True
    assert event.stream_waits == []


def test_rocm_device_spec_ignores_the_variable_under_isolated_ipc(
    monkeypatch: pytest.MonkeyPatch, restore_isolated_ipc
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        rocm.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    monkeypatch.setenv(ENV_ROCM_HOST_EVENT_WAIT, "1")
    set_isolated_ipc(True)

    backend = RocmDeviceSpec().event_ipc_backend

    assert isinstance(backend, TimelineSemaphoreEventIPCBackend)
    assert not isinstance(backend, ReusingEventIPCBackend)
    assert len(warnings) == 1
