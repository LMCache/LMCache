# SPDX-License-Identifier: Apache-2.0
"""Opt-in host-side wait for imported events, for any device backend.

A stream wait on another process's pending event can slow that process's
kernels: the queued wait competes with the producer's work on the device.
A host wait instead polls the event until it has completed and queues
nothing on the stream; the calling thread blocks until then.

The LMCache MP server picks where it applies with ``--device-host-event-wait``
(:func:`set_host_event_wait_mode`):

- ``off`` (the default): every ``wait_event`` is the device backend's stream
  wait.
- ``all``: every ``wait_event`` in the process waits on the host.
- ``store`` / ``retrieve``: only waits made while the server handles that RPC
  operation (:func:`host_event_wait_operation`) wait on the host; the others
  keep the stream wait.

:func:`get_event_ipc_backend` applies the mode set when it is called, so set
it before any backend is resolved. With isolated IPC the mode is ignored, as
for ``LMCACHE_ROCM_HOST_EVENT_WAIT``. Device backends that always wait on the
host (ROCm with that variable set) keep doing so whatever the mode.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING
import threading
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.platform.ipc_policy import get_ipc_policy

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.platform.base.event_ipc import EventIPCBackend

logger = init_logger(__name__)

HOST_EVENT_WAIT_MODES = ("off", "all", "store", "retrieve")

# An engine step is well under a second, so an event still pending after this
# long has a stuck or dead producer. The poll blocks the caller's thread, so it
# is bounded rather than left to wait for such an event.
HOST_EVENT_WAIT_TIMEOUT_S = 10.0

_POLL_MIN_S = 50e-6
_POLL_MAX_S = 1e-3

_mode = "off"
_operation: ContextVar[str | None] = ContextVar(
    "lmcache_host_event_wait_operation", default=None
)
_wrappers: dict[tuple[int, str], tuple[EventIPCBackend, HostWaitEventIPCBackend]] = {}
_wrappers_lock = threading.Lock()
_warned_isolated_ipc = False


def set_host_event_wait_mode(mode: str) -> None:
    """Set where this process waits for events on the host.

    Args:
        mode: One of :data:`HOST_EVENT_WAIT_MODES`.

    Raises:
        ValueError: If ``mode`` is not a known mode.
    """
    global _mode
    if mode not in HOST_EVENT_WAIT_MODES:
        raise ValueError(
            f"Unknown host event wait mode {mode!r}; "
            f"expected one of {HOST_EVENT_WAIT_MODES}"
        )
    _mode = mode


@contextmanager
def host_event_wait_operation(operation: str) -> Iterator[None]:
    """Mark the event waits made inside the block as part of ``operation``.

    In the ``store`` / ``retrieve`` modes a wait waits on the host only when
    its operation matches the mode.

    Args:
        operation: RPC operation being served, e.g. ``"store"``.
    """
    token = _operation.set(operation)
    try:
        yield
    finally:
        _operation.reset(token)


def wait_event_on_host(
    query_event: Callable[[object], bool],
    stream_wait: Callable[[object, object], None],
    event: object,
    stream: object,
    timeout_s: float = HOST_EVENT_WAIT_TIMEOUT_S,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Return once ``event`` has completed, without a wait on ``stream``.

    The host polls ``query_event`` every 50 us to 1 ms. Work queued on
    ``stream`` after this returns runs after ``event``, as a stream wait would
    order it, but the calling thread blocks until then. If ``event`` is still
    pending after ``timeout_s``, a warning is logged and ``stream_wait`` queues
    the wait on ``stream`` instead, so ordering is kept.

    Args:
        query_event: Returns whether an event has completed.
        stream_wait: Queues a wait for an event on a stream.
        event: Backend-native event to wait for.
        stream: Stream whose later work must run after ``event``.
        timeout_s: Seconds to poll before falling back to ``stream_wait``.
        clock: Monotonic clock in seconds; injectable for testing.
        sleep: Sleep function in seconds; injectable for testing.
    """
    deadline = clock() + timeout_s
    delay = _POLL_MIN_S
    while not query_event(event):
        if clock() >= deadline:
            logger.warning(
                "Event still pending after %.0f s on the host; queueing a "
                "stream wait for it instead",
                timeout_s,
            )
            stream_wait(event, stream)
            return
        sleep(delay)
        delay = min(delay * 2, _POLL_MAX_S)


class HostWaitEventIPCBackend:
    """Event IPC backend whose ``wait_event`` may wait on the host.

    Every other operation is the wrapped backend's. ``wait_event`` waits on
    the host when ``mode`` is ``all``, or when it matches the operation set by
    :func:`host_event_wait_operation`; otherwise it is the wrapped backend's
    stream wait.

    Args:
        inner: The device's event IPC backend.
        mode: ``all``, ``store`` or ``retrieve``.
    """

    def __init__(self, inner: EventIPCBackend, mode: str) -> None:
        self._inner = inner
        self._mode = mode
        self.device_type = inner.device_type

    def check_event_support(self, device: object) -> None:
        """Delegate to the wrapped backend."""
        self._inner.check_event_support(device)

    def create_event(self, device: object) -> object:
        """Delegate to the wrapped backend."""
        return self._inner.create_event(device)

    def export_event(self, event: object, device: object) -> bytes:
        """Delegate to the wrapped backend."""
        return self._inner.export_event(event, device)

    def import_event(self, handle: bytes, device: object) -> object:
        """Delegate to the wrapped backend."""
        return self._inner.import_event(handle, device)

    def record_event(self, event: object, stream: object) -> None:
        """Delegate to the wrapped backend."""
        self._inner.record_event(event, stream)

    def wait_event(self, event: object, stream: object) -> None:
        """Wait for ``event`` on the host or on ``stream``, per the mode.

        Args:
            event: Backend-native event to wait for.
            stream: Stream whose later work must run after ``event``.
        """
        if self._mode == "all" or self._mode == _operation.get():
            wait_event_on_host(
                self._inner.query_event, self._inner.wait_event, event, stream
            )
        else:
            self._inner.wait_event(event, stream)

    def query_event(self, event: object) -> bool:
        """Delegate to the wrapped backend."""
        return self._inner.query_event(event)

    def synchronize_event(self, event: object, device: object) -> None:
        """Delegate to the wrapped backend."""
        self._inner.synchronize_event(event, device)


def apply_host_event_wait(backend: EventIPCBackend) -> EventIPCBackend:
    """Return ``backend`` wrapped for the current host event wait mode.

    With the mode ``off``, or with isolated IPC, ``backend`` is returned
    unchanged. Otherwise one :class:`HostWaitEventIPCBackend` per backend and
    mode is created and reused.

    Args:
        backend: A device's event IPC backend.

    Returns:
        The backend to use.
    """
    global _warned_isolated_ipc
    mode = _mode
    if mode == "off":
        return backend
    if get_ipc_policy().isolated_ipc:
        if not _warned_isolated_ipc:
            _warned_isolated_ipc = True
            logger.warning(
                "--device-host-event-wait %s is ignored with isolated IPC",
                mode,
            )
        return backend
    key = (id(backend), mode)
    with _wrappers_lock:
        entry = _wrappers.get(key)
        if entry is None:
            # The entry keeps ``backend`` alive, so its id is not reused.
            entry = (backend, HostWaitEventIPCBackend(backend, mode))
            _wrappers[key] = entry
            logger.info(
                "Device host event wait '%s' enabled for %s: those event waits "
                "block the calling thread instead of the stream",
                mode,
                type(backend).__name__,
            )
    return entry[1]
