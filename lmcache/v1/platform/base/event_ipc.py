# SPDX-License-Identifier: Apache-2.0
"""Platform device-event IPC abstraction.

The ``lmcache_driven`` multiprocess handle path orders cross-process KV-cache
transfers with device events. Accelerators expose different event IPC ABIs.
This module defines a small backend-neutral interface so generic MP code never
imports a specific backend or branches on device type.

Event, device, and stream values are intentionally typed as opaque ``object``
handles: their concrete types differ per backend and generic code must not
depend on any one of them. See
``docs/design/v1/platform/base/event_ipc_abstraction.md``.
"""

# Future
from __future__ import annotations

# Standard
from collections import deque
from typing import Callable, Protocol, runtime_checkable
import atexit
import inspect
import os
import queue
import threading
import time

# First Party
from lmcache import torch_dev, torch_device_type


def _accepts_interprocess(event_cls: object) -> bool:
    """Return whether ``event_cls`` accepts an ``interprocess`` parameter."""
    for obj in (
        event_cls,
        getattr(event_cls, "__init__", None),
        getattr(event_cls, "__new__", None),
    ):
        if obj is None:
            continue
        try:
            signature = inspect.signature(obj)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            continue
        if "interprocess" in signature.parameters:
            return True
    return False


def _resolve_device_type(device: object) -> str:
    """Resolve a device-type string from a device-like object.

    Args:
        device: A ``torch.device``-like object (has ``.type``), a device-type
            string, or an integer device index.

    Returns:
        The device-type string. Integer indices use the active
        ``torch_device_type`` for backend selection; the original integer is
        still passed unchanged to backend operations by the caller.
    """
    if isinstance(device, int):
        return torch_device_type
    device_type = getattr(device, "type", None)
    if isinstance(device_type, str):
        return device_type
    if isinstance(device, str):
        return device.split(":", maxsplit=1)[0]
    return str(device)


@runtime_checkable
class EventIPCBackend(Protocol):
    """Backend-neutral device-event IPC operations.

    Implementations serialize/deserialize device events across processes and
    order stream work against them. ``check_event_support`` must raise before
    any cross-process memory transfer when the backend cannot provide IPC
    ordering (fail closed).
    """

    device_type: str

    def check_event_support(self, device: object) -> None:
        """Validate that event IPC is available for ``device``.

        Args:
            device: Device that will create or import IPC events.

        Raises:
            RuntimeError: If the backend cannot provide event IPC support.
        """
        ...

    def create_event(self, device: object) -> object:
        """Create an interprocess event on ``device``.

        Args:
            device: Device on which to create the event.

        Returns:
            A backend-native event object.
        """
        ...

    def export_event(self, event: object, device: object) -> bytes:
        """Serialize ``event`` for import by another process.

        Args:
            event: Backend-native event to export.
            device: Device that owns the event.

        Returns:
            Serialized event handle.
        """
        ...

    def import_event(self, handle: bytes, device: object) -> object:
        """Import a serialized event handle on ``device``.

        Args:
            handle: Serialized event handle from another process.
            device: Device on which to import the event.

        Returns:
            The imported backend-native event.
        """
        ...

    def record_event(self, event: object, stream: object) -> None:
        """Record ``event`` on ``stream``.

        Args:
            event: Backend-native event to record.
            stream: Stream that should record the event.
        """
        ...

    def wait_event(self, event: object, stream: object) -> None:
        """Make ``stream`` wait for ``event``.

        Args:
            event: Backend-native event to wait for.
            stream: Stream that should wait for the event.
        """
        ...

    def query_event(self, event: object) -> bool:
        """Return whether ``event`` has completed.

        Args:
            event: Backend-native event to query.

        Returns:
            ``True`` when the event has completed; otherwise ``False``.
        """
        ...

    def synchronize_event(self, event: object, device: object) -> None:
        """Block the host until ``event`` completes.

        Args:
            event: Backend-native event to synchronize.
            device: Device that owns the event.
        """
        ...


# Persist the reference to the IPC events for a while so that the inference engine
# won't access the dangling references to the events.
_EXPORTED_EVENT_RING_SIZE = 2048

# Seconds an object handed to the release thread is kept before it is dropped,
# so that the thread that handed it over has dropped its own references.
_RELEASE_GRACE_S = 0.1


class _BackgroundReleaser:
    """Drops references on a daemon thread, started on first use.

    Destroying an interprocess event can block the destroying thread: on
    ROCm 7.2 it waits until all of the process's work on the device has
    drained (``~IPCEvent`` -> ``ihipHostUnregister`` -> ``SyncAllStreams``,
    ROCm/rocm-systems#7520). Events leaving the export ring are therefore
    dropped here instead of on the thread that exports the next event, which
    is the engine's forward thread on the worker and a transfer thread on the
    server. The destroy is not cheaper here: while the device is busy, other
    threads' HIP calls can still wait behind it, so this helps a process whose
    device has idle gaps, not one that keeps it saturated.

    At interpreter exit the thread drops what it still holds and is joined, so
    no event is destroyed on it while the process tears the device runtime
    down. Objects handed over after that are dropped by the caller.
    """

    _STOP = object()

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: queue.SimpleQueue[object] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._pid = 0
        # Process whose release thread was stopped; it drops objects inline.
        self._stopped_pid = 0
        atexit.register(self.stop)

    def release(self, obj: object) -> None:
        """Hand ``obj`` over to be dropped on the release thread."""
        with self._lock:
            if self._stopped_pid == os.getpid():
                return
            if self._pid != os.getpid():
                # First use, or a forked child without the parent's thread.
                self._queue = queue.SimpleQueue()
                self._pid = os.getpid()
                self._thread = threading.Thread(
                    target=self._run,
                    args=(self._queue,),
                    daemon=True,
                    name="lmcache-event-release",
                )
                self._thread.start()
            self._queue.put(obj)

    def stop(self) -> None:
        """Drop everything handed over so far and stop the release thread."""
        with self._lock:
            self._stopped_pid = os.getpid()
            thread = self._thread if self._pid == os.getpid() else None
            self._thread = None
            if thread is None:
                return
            self._queue.put(self._STOP)
        thread.join()

    @classmethod
    def _run(cls, items: "queue.SimpleQueue[object]") -> None:
        held: deque[tuple[float, object]] = deque()
        while True:
            timeout = (
                max(0.0, held[0][0] + _RELEASE_GRACE_S - time.monotonic())
                if held
                else None
            )
            try:
                obj = items.get(timeout=timeout)
                if obj is cls._STOP:
                    return
                held.append((time.monotonic(), obj))
                del obj
            except queue.Empty:
                pass
            now = time.monotonic()
            while held and now - held[0][0] >= _RELEASE_GRACE_S:
                held.popleft()


_background_releaser = _BackgroundReleaser()


class DefaultEventIPCBackend(EventIPCBackend):
    """Event IPC backend over an injectable event module.

    Works for any backend whose ``Event`` class supports interprocess handles,
    including the ``StubEvent`` used when no accelerator is present.

    Args:
        event_module: Object exposing an ``Event`` class that supports
            ``Event(interprocess=True)``, ``ipc_handle()``,
            ``from_ipc_handle(device, handle)``, ``record(stream)``,
            ``wait(stream)``, ``query()`` and ``synchronize()``. Defaults to the
            active ``torch_dev`` module; injectable for testing.
        device_type: Device-type label used in error messages. Defaults to the
            active ``torch_device_type``.
    """

    def __init__(
        self,
        event_module: object | None = None,
        device_type: str | None = None,
    ) -> None:
        self._event_module = event_module if event_module is not None else torch_dev
        self.device_type = device_type if device_type is not None else torch_device_type
        self._exported_events: deque[object] = deque(maxlen=_EXPORTED_EVENT_RING_SIZE)

    def check_event_support(self, device: object) -> None:
        """Raise ``RuntimeError`` if interprocess events are unsupported.

        Args:
            device: The target device (used only for the error message here).

        Raises:
            RuntimeError: If no ``Event`` class is available, it does not accept
                ``interprocess=True``, or ``from_ipc_handle`` is missing.
        """
        event_cls = getattr(self._event_module, "Event", None)
        if event_cls is None:
            raise RuntimeError(
                f"Device backend '{self.device_type}' does not support "
                "interprocess events: no Event class is available."
            )
        if not _accepts_interprocess(event_cls):
            raise RuntimeError(
                f"Device backend '{self.device_type}' does not support "
                "interprocess events: Event does not accept interprocess=True."
            )
        if not hasattr(event_cls, "from_ipc_handle"):
            raise RuntimeError(
                f"Device backend '{self.device_type}' does not support "
                "interprocess event handles: Event.from_ipc_handle is missing."
            )

    def create_event(self, device: object) -> object:
        """Create a new interprocess-capable event."""
        return self._event_module.Event(interprocess=True)  # type: ignore[union-attr]

    def export_event(self, event: object, device: object) -> bytes:
        """Serialize ``event`` into a process-portable IPC handle.

        Args:
            event: The interprocess-capable event to export.
            device: Device that owns the event (unused; part of the protocol
                signature).

        Returns:
            The IPC handle bytes for ``event``.
        """
        handle = event.ipc_handle()  # type: ignore[attr-defined]
        if len(self._exported_events) == _EXPORTED_EVENT_RING_SIZE:
            # Destroying an event can block; drop the oldest off this thread.
            _background_releaser.release(self._exported_events.popleft())
        self._exported_events.append(event)
        return handle

    def import_event(self, handle: bytes, device: object) -> object:
        """Reconstruct an event from an IPC handle on ``device``."""
        return self._event_module.Event.from_ipc_handle(  # type: ignore[union-attr]
            device, handle
        )

    def record_event(self, event: object, stream: object) -> None:
        """Record ``event`` on ``stream``."""
        event.record(stream)  # type: ignore[attr-defined]

    def wait_event(self, event: object, stream: object) -> None:
        """Make ``stream`` wait for ``event``."""
        event.wait(stream)  # type: ignore[attr-defined]

    def query_event(self, event: object) -> bool:
        """Return whether ``event`` has completed."""
        return bool(event.query())  # type: ignore[attr-defined]

    def synchronize_event(self, event: object, device: object) -> None:
        """Block the host until ``event`` completes."""
        event.synchronize()  # type: ignore[attr-defined]


def get_event_ipc_backend(device: object) -> EventIPCBackend:
    """Return the event IPC backend for ``device``'s device type.

    Args:
        device: A ``torch.device``-like object, a device-type string, or an
            integer device index. Integer indices use the active
            ``torch_device_type``.

    Returns:
        The registered ``EventIPCBackend`` for the resolved device type.

    Raises:
        RuntimeError: If the device type has no registered ``DeviceSpec`` or
            its specification does not provide an event IPC backend.
    """
    device_type = _resolve_device_type(device)
    # Platform subclass discovery can import this module before
    # platform.__init__ has defined get_device_spec, so this import must stay
    # lazy to avoid a circular-initialization failure.
    # First Party
    from lmcache.v1.platform import get_device_spec

    spec = get_device_spec(device_type)
    if spec is None:
        raise RuntimeError(f"No DeviceSpec registered for device type {device_type!r}.")

    backend = spec.event_ipc_backend
    if backend is None:
        raise RuntimeError(f"Device type {device_type!r} does not support event IPC.")
    return backend


# Experimental feature a server advertises when it keeps the events it imports
# through reusable handles (see ``lmcache.v1.platform.base.event_reuse``).
REUSABLE_EVENT_HANDLES = "reusable_event_handles"


def reuses_events(backend: EventIPCBackend) -> bool:
    """Return whether ``backend`` can reuse interprocess events with a peer."""
    return getattr(backend, "for_peer", None) is not None


def peer_event_ipc_backend(backend: EventIPCBackend) -> EventIPCBackend:
    """Return the backend to use for one registration with a peer that keeps
    the events it imports through reusable handles.

    A backend that reuses events (ROCm) returns a view that pools the events
    of that registration. Any other backend is returned as is.

    Args:
        backend: The device's event IPC backend.

    Returns:
        The backend the registration should use for its event calls.
    """
    if not reuses_events(backend):
        return backend
    return backend.for_peer()  # type: ignore[attr-defined]


def reuse_event_after(
    backend: EventIPCBackend, event: object, transfer_done: Callable[[], bool]
) -> None:
    """Let ``backend`` record ``event`` again once a transfer has completed.

    Called for each transfer ``event`` was exported for. A backend that does
    not pool its events ignores it.

    Args:
        backend: The backend that created ``event``.
        event: An event that was exported for a transfer.
        transfer_done: Returns whether the transfer has completed; raises if
            it failed.
    """
    hook = getattr(backend, "reuse_event_after", None)
    if hook is not None:
        hook(event, transfer_done)
