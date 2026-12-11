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
import inspect
import time

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.common.logging import init_logger

logger = init_logger(__name__)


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
    # True when ``wait_event`` waits for the event on the host instead of on
    # the stream; ``wait_producer_event`` then polls the fence itself, with an
    # engine-liveness check and a deadline, before calling ``wait_event``.
    host_ready_before_imported_wait: bool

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


# Host polling of an imported producer event (``wait_producer_event``). A producer
# fence trails the engine step in flight: a decode step is tens of ms, a prefill
# step up to about a second.
_PRODUCER_POLL_S = 0.0005
_PRODUCER_SLOW_POLL_S = 0.002
_PRODUCER_SLOW_AFTER_S = 0.1
_PRODUCER_WARN_AFTER_S = 10.0
_PRODUCER_WARN_EVERY_S = 60.0
# Deadline for one producer fence, over 100x the longest engine step. It is half
# the engine adapters' default mq_timeout (DEFAULT_MQ_TIMEOUT, 300 s, in
# integration/vllm/vllm_multi_process_adapter.py and
# integration/atom/multi_process_adapter.py), the longest an engine waits for a
# store before it reuses that store's KV blocks (flush_inflight_stores). The
# bound is per fence: the poll blocks the server's GPU affinity worker, and a
# worker shared by several connections (the default is one worker) can sit
# behind several stuck fences in a row, so a store queued behind them can start
# after its engine gave up on it. Give each connection its own worker
# (--max-gpu-workers) where engines may stall. Without this poll, a fence that
# never completes leaves a stream wait that blocks that GPU's transfer stream
# for good.
_PRODUCER_WAIT_TIMEOUT_S = 150.0


class ProducerEventWaitError(RuntimeError):
    """A producer fence was given up on before it completed.

    Raised by :func:`wait_producer_event` when the fence's engine is no
    longer registered or the fence is still pending at the deadline. No
    stream wait has been queued, so the caller must fail the transfer
    without touching the engine's buffers.
    """


def wait_producer_event(
    backend: EventIPCBackend,
    event: object,
    stream: object,
    *,
    is_alive: Callable[[], bool],
    timeout_s: float = _PRODUCER_WAIT_TIMEOUT_S,
    clock: Callable[[], float] = time.monotonic,
    pause: Callable[[float], None] = time.sleep,
) -> None:
    """Make ``stream`` wait for ``event``, a producer fence imported from
    another process (``import_event``).

    On a backend with ``host_ready_before_imported_wait`` (the opt-in ROCm
    host-wait backend), the host polls ``query_event`` until the fence has
    completed and only then calls ``wait_event``, which then returns at once
    and queues nothing. Every other backend queues the wait directly;
    ``is_alive`` and ``timeout_s`` do not apply to it.

    The poll gives up, without queueing the wait, when ``is_alive`` returns
    False (checked once the poll has slowed down) or the fence is still
    pending after ``timeout_s``. A pending fence is logged after 10 s and then
    every 60 s.

    Args:
        backend: The event IPC backend that imported ``event``.
        event: The imported producer event.
        stream: Stream that should wait for ``event``.
        is_alive: Returns whether the producer's engine is still registered
            (False once it is unregistered or reaped).
        timeout_s: Seconds to poll before giving up.
        clock: Monotonic clock in seconds; injectable for testing.
        pause: Sleep function in seconds; injectable for testing.

    Raises:
        ProducerEventWaitError: The poll gave up (engine gone or deadline
            passed); no stream wait was queued.
    """
    if backend.host_ready_before_imported_wait:
        start = clock()
        warn_at = _PRODUCER_WARN_AFTER_S
        while not backend.query_event(event):
            waited = clock() - start
            slow = waited >= _PRODUCER_SLOW_AFTER_S
            if slow and not is_alive():
                raise ProducerEventWaitError(
                    f"producer event still pending after {waited:.1f} s and its "
                    "engine is no longer registered; giving up on it"
                )
            if waited >= timeout_s:
                raise ProducerEventWaitError(
                    f"producer event still pending after {waited:.0f} s "
                    f"(limit {timeout_s:.0f} s); giving up on it"
                )
            if waited >= warn_at:
                logger.warning(
                    "Producer event not complete after %.0f s; its transfer "
                    "holds the GPU worker until it is (limit %.0f s).",
                    waited,
                    timeout_s,
                )
                warn_at += _PRODUCER_WARN_EVERY_S
            pause(_PRODUCER_SLOW_POLL_S if slow else _PRODUCER_POLL_S)
    backend.wait_event(event, stream)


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

    # See ``wait_producer_event``: whether a producer event must have completed
    # (host poll) before a stream is made to wait for it.
    host_ready_before_imported_wait: bool = False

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
