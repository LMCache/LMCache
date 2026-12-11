# SPDX-License-Identifier: Apache-2.0
"""Tests for the device-agnostic host event wait."""

# Standard
from collections.abc import Iterator

# Third Party
import pytest

# First Party
from lmcache.v1.platform.base.event_ipc import (
    DefaultEventIPCBackend,
    get_event_ipc_backend,
)
from lmcache.v1.platform.base.host_event_wait import (
    HostWaitEventIPCBackend,
    apply_host_event_wait,
    host_event_wait_operation,
    set_host_event_wait_mode,
    wait_event_on_host,
)
from lmcache.v1.platform.ipc_policy import set_isolated_ipc
import lmcache.v1.platform.base.host_event_wait as host_event_wait


class _Event:
    """An event that completes after ``pending`` queries."""

    def __init__(self, pending: int = 0) -> None:
        self.pending = pending
        self.queries = 0

    def query(self) -> bool:
        self.queries += 1
        return self.queries > self.pending


class _Backend:
    """Records every call; ``wait_event`` is the stream wait."""

    device_type = "fake"

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[object, ...]]] = []

    def check_event_support(self, device: object) -> None:
        self.calls.append(("check_event_support", (device,)))

    def create_event(self, device: object) -> object:
        self.calls.append(("create_event", (device,)))
        return "created"

    def export_event(self, event: object, device: object) -> bytes:
        self.calls.append(("export_event", (event, device)))
        return b"handle"

    def import_event(self, handle: bytes, device: object) -> object:
        self.calls.append(("import_event", (handle, device)))
        return "imported"

    def record_event(self, event: object, stream: object) -> None:
        self.calls.append(("record_event", (event, stream)))

    def wait_event(self, event: object, stream: object) -> None:
        self.calls.append(("wait_event", (event, stream)))

    def query_event(self, event: object) -> bool:
        return bool(event.query())  # type: ignore[attr-defined]

    def synchronize_event(self, event: object, device: object) -> None:
        self.calls.append(("synchronize_event", (event, device)))

    def stream_waits(self) -> list[tuple[object, ...]]:
        return [args for name, args in self.calls if name == "wait_event"]


class _Clock:
    """Monotonic fake clock advanced by the fake sleep."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.fixture(autouse=True)
def _restore_mode(restore_isolated_ipc) -> Iterator[None]:
    previous = host_event_wait._mode
    set_isolated_ipc(False)
    yield
    set_host_event_wait_mode(previous)
    host_event_wait._wrappers.clear()
    host_event_wait._warned_isolated_ipc = False


def _host_wait(inner: _Backend, event: _Event, clock: _Clock, **kwargs: float):
    wait_event_on_host(
        inner.query_event,
        inner.wait_event,
        event,
        "stream",
        clock=clock,
        sleep=clock.sleep,
        **kwargs,
    )


def test_mode_defaults_to_off_and_rejects_unknown_modes() -> None:
    assert host_event_wait._mode == "off"
    with pytest.raises(ValueError, match="both"):
        set_host_event_wait_mode("both")
    assert host_event_wait._mode == "off"


def test_wrapper_delegates_everything_but_wait_event() -> None:
    inner = _Backend()
    backend = HostWaitEventIPCBackend(inner, "all")

    backend.check_event_support("dev")
    assert backend.create_event("dev") == "created"
    assert backend.export_event("ev", "dev") == b"handle"
    assert backend.import_event(b"h", "dev") == "imported"
    backend.record_event("ev", "stream")
    backend.synchronize_event("ev", "dev")
    assert backend.query_event(_Event()) is True

    assert inner.calls == [
        ("check_event_support", ("dev",)),
        ("create_event", ("dev",)),
        ("export_event", ("ev", "dev")),
        ("import_event", (b"h", "dev")),
        ("record_event", ("ev", "stream")),
        ("synchronize_event", ("ev", "dev")),
    ]
    assert backend.device_type == "fake"


@pytest.mark.parametrize(
    ("mode", "operation", "on_host"),
    [
        ("all", None, True),
        ("all", "store", True),
        ("all", "retrieve", True),
        ("store", None, False),
        ("store", "store", True),
        ("store", "retrieve", False),
        ("retrieve", None, False),
        ("retrieve", "store", False),
        ("retrieve", "retrieve", True),
    ],
)
def test_wait_event_waits_on_the_host_where_the_mode_selects(
    mode: str, operation: str | None, on_host: bool
) -> None:
    inner = _Backend()
    event = _Event(pending=3)
    backend = HostWaitEventIPCBackend(inner, mode)

    if operation is None:
        backend.wait_event(event, "stream")
    else:
        with host_event_wait_operation(operation):
            backend.wait_event(event, "stream")

    if on_host:
        assert inner.stream_waits() == []
        assert event.queries == 4
    else:
        assert inner.stream_waits() == [(event, "stream")]
        assert event.queries == 0


def test_host_wait_returns_at_once_for_a_completed_event() -> None:
    inner = _Backend()
    clock = _Clock()

    _host_wait(inner, _Event(), clock)

    assert inner.stream_waits() == []
    assert clock.sleeps == []


def test_host_wait_backs_off_up_to_1_ms() -> None:
    clock = _Clock()

    _host_wait(_Backend(), _Event(pending=10), clock)

    assert clock.sleeps[:3] == [50e-6, 100e-6, 200e-6]
    assert max(clock.sleeps) == pytest.approx(1e-3)


def test_host_wait_falls_back_to_the_stream_wait_at_the_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        host_event_wait.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )
    inner = _Backend()
    clock = _Clock()
    event = _Event(pending=10**9)

    _host_wait(inner, event, clock, timeout_s=2.0)

    assert inner.stream_waits() == [(event, "stream")]
    assert 2.0 <= clock.now < 2.0 + 2e-3
    assert len(warnings) == 1


def test_operation_tag_is_scoped_to_the_block() -> None:
    inner = _Backend()
    backend = HostWaitEventIPCBackend(inner, "store")

    with host_event_wait_operation("retrieve"):
        with host_event_wait_operation("store"):
            backend.wait_event(_Event(), "inner")
        backend.wait_event(_Event(), "outer")
    backend.wait_event(_Event(), "after")

    assert [args[1] for args in inner.stream_waits()] == ["outer", "after"]


def test_apply_returns_the_backend_unchanged_when_off() -> None:
    backend = _Backend()

    assert apply_host_event_wait(backend) is backend


@pytest.mark.parametrize("mode", ["all", "store", "retrieve"])
def test_apply_wraps_once_per_backend_and_mode(mode: str) -> None:
    backend = _Backend()
    set_host_event_wait_mode(mode)

    wrapped = apply_host_event_wait(backend)

    assert isinstance(wrapped, HostWaitEventIPCBackend)
    assert wrapped._inner is backend
    assert wrapped._mode == mode
    assert apply_host_event_wait(backend) is wrapped
    assert apply_host_event_wait(_Backend()) is not wrapped


def test_apply_ignores_the_mode_with_isolated_ipc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    warnings: list[str] = []
    monkeypatch.setattr(
        host_event_wait.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )
    backend = _Backend()
    set_host_event_wait_mode("all")
    set_isolated_ipc(True)

    assert apply_host_event_wait(backend) is backend
    assert apply_host_event_wait(backend) is backend
    assert len(warnings) == 1


def test_get_event_ipc_backend_applies_the_mode() -> None:
    plain = get_event_ipc_backend("cpu")
    assert isinstance(plain, DefaultEventIPCBackend)

    set_host_event_wait_mode("store")
    wrapped = get_event_ipc_backend("cpu")

    assert isinstance(wrapped, HostWaitEventIPCBackend)
    assert wrapped._inner is plain
    assert get_event_ipc_backend("cpu") is wrapped
