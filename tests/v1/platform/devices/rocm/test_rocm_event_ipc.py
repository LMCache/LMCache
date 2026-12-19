# SPDX-License-Identifier: Apache-2.0
"""Tests for the opt-in ROCm host event wait and its backend selection."""

# Standard
import gc
import sys
import weakref

# Third Party
import pytest

# First Party
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.platform.base.event_ipc import DefaultEventIPCBackend
from lmcache.v1.platform.devices.cuda.timeline_semaphore_event_ipc import (
    TimelineSemaphoreEventIPCBackend,
)
from lmcache.v1.platform.devices.rocm import RocmDeviceSpec
from lmcache.v1.platform.devices.rocm.event_ipc import (
    ENV_ROCM_HOST_EVENT_WAIT,
    RocmHostWaitEventIPCBackend,
    is_rocm_host_event_wait_enabled,
)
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


def _set_hip_runtime_version(monkeypatch: pytest.MonkeyPatch, version: int) -> None:
    """Make the loaded HIP runtime report ``version``, with ``rocm.bindings``
    unimportable as in images that do not ship ``rocm-bindings-hip``."""
    monkeypatch.setattr(rocm_event_ipc, "_hip_runtime_version", lambda: version)
    monkeypatch.setitem(sys.modules, "rocm", None)
    monkeypatch.setitem(sys.modules, "rocm.bindings", None)


@pytest.mark.parametrize(
    ("hip_runtime_version", "falls_back"),
    [
        (70_253_211, False),  # ROCm 7.2.4
        (71_399_999, False),
        (71_400_000, True),  # HIP 7.14
        (71_626_361, True),  # ROCm 10.0
    ],
)
def test_wait_event_at_the_timeout_depends_on_the_hip_runtime(
    monkeypatch: pytest.MonkeyPatch, hip_runtime_version: int, falls_back: bool
) -> None:
    """From HIP 7.14 an event that never completes ends in the default stream
    wait; before 7.14 the wait fails and queues nothing."""
    _set_hip_runtime_version(monkeypatch, hip_runtime_version)
    warnings: list[str] = []
    monkeypatch.setattr(
        rocm_event_ipc.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )
    clock = _Clock()
    event = _Event(pending=10**9)
    backend = _backend(clock, timeout_s=2.0)

    if falls_back:
        backend.wait_event(event, "stream")
        assert event.stream_waits == ["stream"]
        assert len(warnings) == 1
    else:
        with pytest.raises(LMCacheTimeoutError):
            backend.wait_event(event, "stream")
        assert event.stream_waits == []
        assert warnings == []
    # The timeout is noticed within one poll interval.
    assert 2.0 <= clock.now < 2.0 + 2e-3


def test_a_failed_wait_keeps_the_event_for_the_life_of_the_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Before HIP 7.14, releasing a pending imported event blocks the releasing
    thread until the event completes, which is never for a dead producer, so
    the caller must not release it. A timed-out event is never released, and
    the error reports how many are kept."""
    _set_hip_runtime_version(monkeypatch, 70_253_211)
    backend = _backend(_Clock(), timeout_s=2.0)
    event = _Event(pending=10**9)
    event_ref = weakref.ref(event)

    with pytest.raises(LMCacheTimeoutError, match=r"\(1 timed-out events kept\)"):
        backend.wait_event(event, "stream")
    del event
    gc.collect()
    kept = event_ref()
    assert kept is not None

    # Not even once it has completed and a later wait has failed.
    kept.pending = 0
    del kept
    with pytest.raises(LMCacheTimeoutError, match=r"\(2 timed-out events kept\)"):
        backend.wait_event(_Event(pending=10**9), "stream")
    gc.collect()
    assert event_ref() is not None


def test_a_timed_out_event_is_kept_even_if_the_version_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The event is kept before the version is read, so a failed read does
    not release it either."""

    def unreadable_version() -> int:
        raise RuntimeError("hipRuntimeGetVersion failed")

    monkeypatch.setattr(rocm_event_ipc, "_hip_runtime_version", unreadable_version)
    backend = _backend(_Clock(), timeout_s=2.0)
    event = _Event(pending=10**9)
    event_ref = weakref.ref(event)

    with pytest.raises(RuntimeError, match="hipRuntimeGetVersion"):
        backend.wait_event(event, "stream")
    del event
    gc.collect()

    assert event_ref() is not None


def test_an_event_that_falls_back_to_the_stream_wait_is_not_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """From HIP 7.14 releasing a pending imported event does not block, so the
    fallback leaves the event to its caller."""
    _set_hip_runtime_version(monkeypatch, 71_400_000)
    monkeypatch.setattr(rocm_event_ipc.logger, "warning", lambda *args: None)
    backend = _backend(_Clock(), timeout_s=2.0)
    event = _Event(pending=10**9)
    event_ref = weakref.ref(event)

    backend.wait_event(event, "stream")
    del event
    gc.collect()

    assert event_ref() is None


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


def test_rocm_device_spec_keeps_the_cuda_backend_by_default(
    monkeypatch: pytest.MonkeyPatch, restore_isolated_ipc
) -> None:
    monkeypatch.delenv(ENV_ROCM_HOST_EVENT_WAIT, raising=False)
    set_isolated_ipc(False)

    backend = RocmDeviceSpec().event_ipc_backend

    assert type(backend) is DefaultEventIPCBackend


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
    assert len(warnings) == 1
