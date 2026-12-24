# SPDX-License-Identifier: Apache-2.0
"""Tests for the ROCm event IPC backends and their selection."""

# Standard
import os

# Third Party
import pytest

# First Party
from lmcache.v1.platform.base.event_ipc import DefaultEventIPCBackend
from lmcache.v1.platform.base.event_reuse import ReusingEventIPCBackend
from lmcache.v1.platform.devices.cuda import CudaDeviceSpec
from lmcache.v1.platform.devices.cuda.timeline_semaphore_event_ipc import (
    TimelineSemaphoreEventIPCBackend,
)
from lmcache.v1.platform.devices.rocm import RocmDeviceSpec
from lmcache.v1.platform.devices.rocm.event_ipc import (
    ENV_ROCM_HOST_EVENT_WAIT,
    RocmEventIPCBackend,
    RocmHostWaitEventIPCBackend,
    is_rocm_host_event_wait_enabled,
    is_shared_signal_event_handle,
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


def _hip_handle(kind: int, pid: int, payload: bytes = b"\x10\x20") -> bytes:
    """A HIP interprocess event handle: type, creator pid, payload."""
    head = kind.to_bytes(4, "little") + pid.to_bytes(4, "little", signed=True)
    return (head + payload).ljust(64, b"\0")


@pytest.mark.parametrize(
    ("handle", "reusable"),
    [
        (_hip_handle(1, 4242), True),  # a ROCr signal this process created
        (_hip_handle(0, 4242, b"/hip_4242_0"), False),  # emulated event
        (_hip_handle(1, 1), False),  # not this process's event
        (b"/hip_4242_0".ljust(64, b"\0"), False),  # ROCm 7.2: only a name
        (b"", False),
    ],
)
def test_only_a_shared_signal_event_of_this_process_can_be_reused(
    handle: bytes, reusable: bool
) -> None:
    assert is_shared_signal_event_handle(handle, 4242) is reusable


@pytest.mark.parametrize(
    ("kind", "pooled"),
    [(1, True), (0, False)],
    ids=["shared-signal", "emulated"],
)
def test_rocm_backend_reuses_events_only_on_a_runtime_that_shares_them(
    kind: int, pooled: bool
) -> None:
    class Event:
        def __init__(self, interprocess: bool = False) -> None:
            self.done = True

        def record(self, stream: object) -> None:
            pass

        def query(self) -> bool:
            return self.done

        def ipc_handle(self) -> bytes:
            return _hip_handle(kind, os.getpid())

    backend = RocmEventIPCBackend(
        event_module=type("Module", (), {"Event": Event}), device_type="cuda"
    )
    peer = backend.for_peer()
    first = peer.create_event("cuda:0")
    peer.record_event(first, "stream")
    handle = peer.export_event(first, "cuda:0")
    peer.reuse_event_after(first, lambda: True)  # its transfer has completed

    assert (len(handle) > 64) is pooled
    assert (peer.create_event("cuda:0") is first) is pooled


def test_rocm_backend_does_not_reuse_an_event_the_runtime_emulates() -> None:
    """HIP chooses the kind per event: it can fall back on a runtime that
    shares its other events."""
    kinds = [1, 1, 0, 1]  # the probe, then three events

    class Event:
        def __init__(self, interprocess: bool = False) -> None:
            self.handle = _hip_handle(kinds.pop(0), os.getpid())

        def record(self, stream: object) -> None:
            pass

        def query(self) -> bool:
            return True

        def ipc_handle(self) -> bytes:
            return self.handle

    backend = RocmEventIPCBackend(
        event_module=type("Module", (), {"Event": Event}), device_type="cuda"
    )
    peer = backend.for_peer()
    events = [peer.create_event("cuda:0") for _ in range(3)]
    handles = [peer.export_event(event, "cuda:0") for event in events]
    for event in events:
        peer.reuse_event_after(event, lambda: True)

    assert [len(handle) > 64 for handle in handles] == [True, False, True]
    assert peer.create_event("cuda:0") is events[0]
    assert peer.create_event("cuda:0") is events[2]


def test_rocm_device_spec_reuses_events_by_default(
    monkeypatch: pytest.MonkeyPatch, restore_isolated_ipc
) -> None:
    monkeypatch.delenv(ENV_ROCM_HOST_EVENT_WAIT, raising=False)
    set_isolated_ipc(False)
    spec = RocmDeviceSpec()

    backend = spec.event_ipc_backend

    assert type(backend) is RocmEventIPCBackend
    assert isinstance(backend, ReusingEventIPCBackend)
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
