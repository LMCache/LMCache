# SPDX-License-Identifier: Apache-2.0
# Standard
import gc
import inspect
import threading
import time
import weakref

# Third Party
import pytest

# First Party
from lmcache import torch_device_type
from lmcache.v1.platform.base.device_spec import DeviceSpec
from lmcache.v1.platform.base.event_ipc import (
    _EXPORTED_EVENT_RING_SIZE,
    DefaultEventIPCBackend,
    _BackgroundReleaser,
    EventIPCBackend,
    get_event_ipc_backend,
)
import lmcache.v1.platform as platform

pytestmark = pytest.mark.skipif(
    torch_device_type == "xpu",
    reason="Event IPC tests are not supported on XPU",
)


class _FakeEvent:
    def __init__(self, interprocess: bool = False) -> None:
        self.interprocess = interprocess
        self.calls: list[tuple] = []

    def ipc_handle(self) -> bytes:
        return b"handle-bytes"

    @classmethod
    def from_ipc_handle(cls, device, handle):
        ev = cls(interprocess=True)
        ev.calls.append(("from_ipc_handle", device, handle))
        return ev

    def record(self, stream=None):
        self.calls.append(("record", stream))

    def wait(self, stream=None):
        self.calls.append(("wait", stream))

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        self.calls.append(("synchronize",))


class _FakeEventModule:
    Event = _FakeEvent


class _NoInterprocessEvent:
    def __init__(self) -> None:  # no interprocess parameter
        pass

    @classmethod
    def from_ipc_handle(cls, device, handle):
        return cls()


class _NoInterprocessModule:
    Event = _NoInterprocessEvent


class _Device:
    def __init__(self, type_: str) -> None:
        self.type = type_


class _FakeDeviceSpec:
    def __init__(self, backend: EventIPCBackend | None) -> None:
        self.event_ipc_backend = backend


def test_default_backend_create_export_import_delegate():
    backend = DefaultEventIPCBackend(
        event_module=_FakeEventModule(), device_type="fake"
    )
    event = backend.create_event(_Device("fake"))
    assert isinstance(event, _FakeEvent) and event.interprocess is True
    assert backend.export_event(event, _Device("fake")) == b"handle-bytes"
    imported = backend.import_event(b"h", _Device("fake"))
    assert (
        "from_ipc_handle",
        _is_device := imported.calls[0][1],
        b"h",
    ) == imported.calls[0]


def test_export_event_retains_event_while_handle_is_usable():
    """An IPC handle dangles if its event dies, so export must retain it.

    The exporter previously dropped its only reference on return, so whether a
    peer could still import the handle depended on refcount/GC timing.
    """
    backend = DefaultEventIPCBackend(
        event_module=_FakeEventModule(), device_type="fake"
    )
    event = backend.create_event(_Device("fake"))
    alive = weakref.ref(event)

    backend.export_event(event, _Device("fake"))
    del event
    gc.collect()

    assert alive() is not None


def test_exported_event_retention_is_bounded():
    """Retention must not grow without limit on a long-lived backend."""
    backend = DefaultEventIPCBackend(
        event_module=_FakeEventModule(), device_type="fake"
    )
    for _ in range(_EXPORTED_EVENT_RING_SIZE + 64):
        backend.export_event(backend.create_event(_Device("fake")), _Device("fake"))

    assert len(backend._exported_events) == _EXPORTED_EVENT_RING_SIZE


def test_event_leaving_the_export_ring_is_destroyed_off_the_exporting_thread():
    """Destroying an IPC event can block until the device drains (ROCm 7.2),
    so the export that pushes an event out of the ring must not destroy it."""
    dropped_on: list[str] = []

    class _TrackedEvent(_FakeEvent):
        def __del__(self) -> None:
            dropped_on.append(threading.current_thread().name)

    class _TrackedModule:
        Event = _TrackedEvent

    backend = DefaultEventIPCBackend(event_module=_TrackedModule(), device_type="fake")
    for _ in range(_EXPORTED_EVENT_RING_SIZE + 1):
        backend.export_event(backend.create_event(_Device("fake")), _Device("fake"))

    deadline = time.monotonic() + 5
    while not dropped_on and time.monotonic() < deadline:
        time.sleep(0.01)
    assert dropped_on == ["lmcache-event-release"]


def test_release_thread_drops_everything_when_stopped():
    """At exit nothing is left to be destroyed on the release thread, and later
    hand-overs are dropped by the caller."""
    dropped_on: list[str] = []

    class _TrackedEvent(_FakeEvent):
        def __del__(self) -> None:
            dropped_on.append(threading.current_thread().name)

    releaser = _BackgroundReleaser()
    releaser.release(_TrackedEvent())
    releaser.stop()
    assert dropped_on == ["lmcache-event-release"]

    releaser.release(_TrackedEvent())
    assert dropped_on == ["lmcache-event-release", threading.current_thread().name]


def test_default_backend_record_wait_query_synchronize_delegate():
    backend = DefaultEventIPCBackend(
        event_module=_FakeEventModule(), device_type="fake"
    )
    event = backend.create_event(_Device("fake"))
    backend.record_event(event, "STREAM")
    backend.wait_event(event, "STREAM")
    assert backend.query_event(event) is True
    backend.synchronize_event(event, _Device("fake"))
    assert ("record", "STREAM") in event.calls
    assert ("wait", "STREAM") in event.calls
    assert ("synchronize",) in event.calls


def test_check_event_support_raises_with_device_name_when_no_interprocess():
    backend = DefaultEventIPCBackend(
        event_module=_NoInterprocessModule(), device_type="weirddev"
    )
    with pytest.raises(RuntimeError, match="weirddev"):
        backend.check_event_support(_Device("weirddev"))


def test_check_event_support_passes_for_capable_module():
    backend = DefaultEventIPCBackend(
        event_module=_FakeEventModule(), device_type="fake"
    )
    backend.check_event_support(_Device("fake"))  # must not raise


def test_get_event_ipc_backend_resolves_cpu_to_default():
    backend = get_event_ipc_backend(_Device("cpu"))
    assert isinstance(backend, EventIPCBackend)
    assert isinstance(backend, DefaultEventIPCBackend)


def test_get_event_ipc_backend_requires_device() -> None:
    signature = inspect.signature(get_event_ipc_backend)
    assert signature.parameters["device"].default is inspect.Parameter.empty


def test_get_event_ipc_backend_accepts_string_device_type():
    assert isinstance(get_event_ipc_backend("cpu"), DefaultEventIPCBackend)


@pytest.mark.parametrize(
    ("device", "expected_device_type"),
    [
        pytest.param(0, torch_device_type, id="integer-index"),
        pytest.param(2, torch_device_type, id="nonzero-integer-index"),
        pytest.param(
            f"{torch_device_type}:0",
            torch_device_type,
            id="indexed-active-device-string",
        ),
        pytest.param("musa:3", "musa", id="indexed-musa-string"),
    ],
)
def test_get_event_ipc_backend_normalizes_indexed_devices(
    monkeypatch: pytest.MonkeyPatch,
    device: object,
    expected_device_type: str,
) -> None:
    """Backend lookup uses the base type for integer and indexed devices."""
    backend = DefaultEventIPCBackend(
        event_module=_FakeEventModule(), device_type="fake"
    )
    resolved_device_types: list[str] = []

    def fake_get_device_spec(device_type: str) -> _FakeDeviceSpec:
        resolved_device_types.append(device_type)
        return _FakeDeviceSpec(backend)

    monkeypatch.setattr(platform, "get_device_spec", fake_get_device_spec)

    assert get_event_ipc_backend(device) is backend
    assert resolved_device_types == [expected_device_type]


def test_get_event_ipc_backend_rejects_unregistered_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unregistered device is a platform configuration error."""
    monkeypatch.setattr(platform, "get_device_spec", lambda device_type: None)

    with pytest.raises(
        RuntimeError,
        match="No DeviceSpec registered for device type 'unregistered'",
    ):
        get_event_ipc_backend("unregistered:0")


def test_get_event_ipc_backend_rejects_unsupported_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A registered device must explicitly provide event IPC support."""
    monkeypatch.setattr(
        platform,
        "get_device_spec",
        lambda device_type: _FakeDeviceSpec(None),
    )

    with pytest.raises(
        RuntimeError,
        match="Device type 'unsupported' does not support event IPC",
    ):
        get_event_ipc_backend("unsupported")


def test_get_event_ipc_backend_cpu_uses_stub_when_accelerator_is_active() -> None:
    """Explicit CPU lookups do not use the active accelerator event module."""
    backend = get_event_ipc_backend("cpu")
    backend.check_event_support("cpu")
    event = backend.create_event("cpu")

    assert backend.export_event(event, "cpu") == b"stub_ipc_handle"


def test_device_spec_does_not_expose_event_backend() -> None:
    spec = DeviceSpec()
    assert spec.event_ipc_backend is None


def test_default_backend_stub_end_to_end():
    # Uses the real active torch_dev (StubCPUDevice/StubEvent) via the default.
    backend = get_event_ipc_backend("cpu")
    backend.check_event_support("cpu")
    event = backend.create_event("cpu")
    handle = backend.export_event(event, "cpu")
    assert isinstance(handle, bytes)
    remote = backend.import_event(handle, "cpu")
    backend.record_event(event, None)
    assert backend.query_event(remote) is True
    backend.synchronize_event(remote, "cpu")


def test_protocol_signatures_match_default_backend():
    proto_methods = {
        "check_event_support",
        "create_event",
        "export_event",
        "import_event",
        "record_event",
        "wait_event",
        "query_event",
        "synchronize_event",
    }
    for name in proto_methods:
        assert callable(getattr(DefaultEventIPCBackend, name))
        assert inspect.signature(getattr(DefaultEventIPCBackend, name)) is not None
