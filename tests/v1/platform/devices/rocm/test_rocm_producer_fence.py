# SPDX-License-Identifier: Apache-2.0
"""``wait_producer_event`` on the opt-in ROCm host-wait backend."""

# Third Party
import pytest

# First Party
from lmcache.v1.platform.base.event_ipc import (
    DefaultEventIPCBackend,
    ProducerEventWaitError,
    wait_producer_event,
)
from lmcache.v1.platform.devices.rocm.event_ipc import RocmHostWaitEventIPCBackend
import lmcache.v1.platform.base.event_ipc as event_ipc


class _Event:
    """An imported event that completes after ``pending`` queries."""

    def __init__(self, pending: int = 0) -> None:
        self.pending = pending
        self.log: list[tuple] = []

    def query(self) -> bool:
        self.log.append(("query",))
        if self.pending:
            self.pending -= 1
            return False
        return True

    def wait(self, stream=None) -> None:
        self.log.append(("wait", stream))


class _EventModule:
    Event = _Event


class _Clock:
    """Fake monotonic clock that ``pause`` advances."""

    def __init__(self) -> None:
        self.now = 0.0
        self.pauses: list[float] = []

    def __call__(self) -> float:
        return self.now

    def pause(self, seconds: float) -> None:
        self.pauses.append(seconds)
        self.now += seconds


def _alive() -> bool:
    return True


def _backend() -> RocmHostWaitEventIPCBackend:
    # The backend's own clock never advances: its stream-wait fallback must
    # never be reached from wait_producer_event.
    return RocmHostWaitEventIPCBackend(
        event_module=_EventModule,
        device_type="cuda",
        clock=lambda: 0.0,
        sleep=pytest.fail,
    )


def test_host_wait_backend_is_polled_by_wait_producer_event() -> None:
    assert RocmHostWaitEventIPCBackend.host_ready_before_imported_wait
    clock = _Clock()
    event = _Event(pending=3)
    wait_producer_event(
        _backend(), event, "stream", is_alive=_alive, clock=clock, pause=clock.pause
    )
    # Polled to completion on the host; no stream wait is ever queued.
    assert event.log == [("query",)] * 5
    assert len(clock.pauses) == 3


def test_completed_fence_is_not_delayed() -> None:
    clock = _Clock()
    event = _Event()
    wait_producer_event(
        _backend(), event, "stream", is_alive=_alive, clock=clock, pause=clock.pause
    )
    assert ("wait", "stream") not in event.log
    assert clock.pauses == []


def test_default_backend_queues_the_wait_without_polling() -> None:
    backend = DefaultEventIPCBackend(event_module=_EventModule, device_type="cuda")
    event = _Event(pending=5)
    wait_producer_event(
        backend,
        event,
        "stream",
        is_alive=lambda: pytest.fail("is_alive consulted"),
        timeout_s=0.0,
        pause=pytest.fail,
    )
    assert event.log == [("wait", "stream")]


def test_poll_slows_down_and_warns_before_the_deadline(monkeypatch) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        event_ipc.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    clock = _Clock()
    # Pending for longer than the first warning (10 s at 2 ms polls) and than
    # the backend's own 10 s timeout: still no stream wait.
    event = _Event(pending=6000)
    wait_producer_event(
        _backend(), event, "stream", is_alive=_alive, clock=clock, pause=clock.pause
    )
    assert ("wait", "stream") not in event.log
    assert clock.pauses[0] == pytest.approx(0.0005)
    assert clock.pauses[-1] == pytest.approx(0.002)
    assert clock.now > 10.0
    assert len(warnings) == 1 and "not complete after 10 s" in warnings[0]


def test_stuck_fence_fails_the_transfer_instead_of_a_stream_wait() -> None:
    clock = _Clock()
    event = _Event(pending=10**9)
    with pytest.raises(ProducerEventWaitError, match="limit 30 s"):
        wait_producer_event(
            _backend(),
            event,
            "stream",
            is_alive=_alive,
            timeout_s=30.0,
            clock=clock,
            pause=clock.pause,
        )
    assert ("wait", "stream") not in event.log
    assert 30.0 <= clock.now < 30.01


def test_fence_of_a_gone_engine_fails_the_transfer() -> None:
    clock = _Clock()
    event = _Event(pending=10**9)
    with pytest.raises(ProducerEventWaitError, match="no longer registered"):
        wait_producer_event(
            _backend(),
            event,
            "stream",
            is_alive=lambda: clock.now < 1.0,
            clock=clock,
            pause=clock.pause,
        )
    assert ("wait", "stream") not in event.log
    assert 1.0 <= clock.now < 1.01


def test_engine_liveness_is_not_checked_while_the_poll_is_fast() -> None:
    clock = _Clock()
    event = _Event(pending=3)
    wait_producer_event(
        _backend(),
        event,
        "stream",
        is_alive=lambda: pytest.fail("is_alive consulted"),
        clock=clock,
        pause=clock.pause,
    )
    assert ("wait", "stream") not in event.log


def test_poll_propagates_query_errors() -> None:
    class _Broken(_Event):
        def query(self) -> bool:
            raise RuntimeError("hipEventQuery failed")

    clock = _Clock()
    event = _Broken()
    with pytest.raises(RuntimeError, match="hipEventQuery failed"):
        wait_producer_event(
            _backend(), event, "stream", is_alive=_alive, clock=clock, pause=clock.pause
        )
    assert ("wait", "stream") not in event.log
