# SPDX-License-Identifier: Apache-2.0
"""ROCm event IPC backends.

:class:`RocmEventIPCBackend` reuses interprocess events on the runtimes whose
events can be reused (see ``lmcache.v1.platform.base.event_reuse``).

:class:`RocmHostWaitEventIPCBackend` is the opt-in variant that also waits for
an event on the host. A stream wait on another process's pending event can
slow that process's kernels on ROCm: both hardware queues may share a compute
pipe of the command processor. With ``LMCACHE_ROCM_HOST_EVENT_WAIT`` set,
``wait_event`` polls the event from the host until it has completed and queues
nothing on the stream. See
``docs/design/v1/platform/devices/rocm/host_event_wait.md``.
"""

# Standard
from typing import Callable
import os
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.platform.base.event_reuse import ReusingEventIPCBackend

logger = init_logger(__name__)

ENV_ROCM_HOST_EVENT_WAIT = "LMCACHE_ROCM_HOST_EVENT_WAIT"

# An engine step is well under a second, so an event still pending after this
# long has a stuck or dead producer. The poll blocks the caller's thread, so it
# is bounded rather than left to wait for such an event.
HOST_EVENT_WAIT_TIMEOUT_S = 10.0

_POLL_MIN_S = 50e-6
_POLL_MAX_S = 1e-3


def is_rocm_host_event_wait_enabled() -> bool:
    """Return whether this process opted into the ROCm host event wait."""
    return os.environ.get(ENV_ROCM_HOST_EVENT_WAIT, "").lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


# ``ihipIpcEventHandleType`` of an event backed by a ROCr signal that the
# processes share. It is the first field of the handle, followed by the pid of
# the process that created the event (hipamd ``hip_internal.hpp``).
_HIP_SHARED_SIGNAL_EVENT = 1


def is_shared_signal_event_handle(handle: bytes, pid: int) -> bool:
    """Return whether ``handle`` is the one of a HIP event that can be reused.

    HIP has two kinds of interprocess event. One is a ROCr signal shared by
    the processes: an import follows every later record. The other is emulated
    over shared memory (the only kind up to ROCm 7.2, and the fallback after
    it): an import fails once the event has been recorded 32 times, and a
    handle that is opened again does not see the pending record.

    Args:
        handle: Handle of an event this process created.
        pid: This process's ID.

    Returns:
        True only for a handle laid out as a shared-signal event of ``pid``.
    """
    return (
        len(handle) >= 8
        and int.from_bytes(handle[:4], "little") == _HIP_SHARED_SIGNAL_EVENT
        and int.from_bytes(handle[4:8], "little", signed=True) == pid
    )


class RocmEventIPCBackend(ReusingEventIPCBackend):
    """ROCm event IPC backend: reuses the events that the processes share."""

    def reuse_supported(self, device: object) -> bool:
        """Return whether this HIP runtime shares interprocess events.

        Reads the handle of a throwaway event on the current device.
        """
        probe = self.create_event(device)
        return self.handle_reusable(
            bytes(probe.ipc_handle())  # type: ignore[attr-defined]
        )

    def handle_reusable(self, handle: bytes) -> bool:
        """Return whether ``handle`` is the one of a shared-signal event.

        HIP chooses the kind per event: it falls back to an emulated event
        when it cannot create the signal.
        """
        return is_shared_signal_event_handle(handle, os.getpid())


class RocmHostWaitEventIPCBackend(RocmEventIPCBackend):
    """ROCm event IPC backend whose ``wait_event`` waits on the host.

    Every other operation is the one of ``RocmEventIPCBackend``, so events
    are reused as without the host wait.

    Args:
        event_module: Object exposing the CUDA-style ``Event`` class
            (``torch.cuda`` on ROCm).
        device_type: Device-type label used in error messages.
        timeout_s: Seconds ``wait_event`` polls before it falls back to a
            stream wait.
        clock: Monotonic clock in seconds; injectable for testing.
        sleep: Sleep function in seconds; injectable for testing.
    """

    def __init__(
        self,
        event_module: object,
        device_type: str,
        timeout_s: float = HOST_EVENT_WAIT_TIMEOUT_S,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(event_module=event_module, device_type=device_type)
        self._timeout_s = timeout_s
        self._clock = clock
        self._sleep = sleep

    def wait_event(self, event: object, stream: object) -> None:
        """Return once ``event`` has completed, without a wait on ``stream``.

        The host polls ``query_event`` every 50 us to 1 ms. Work queued on
        ``stream`` after this returns runs after ``event``, as a stream wait
        would order it, but the calling thread blocks until then.

        If ``event`` is still pending after ``timeout_s``, a warning is logged
        and the wait is queued on ``stream`` instead, so ordering is kept.

        Args:
            event: Backend-native event to wait for.
            stream: Stream whose later work must run after ``event``.
        """
        deadline = self._clock() + self._timeout_s
        delay = _POLL_MIN_S
        while not self.query_event(event):
            if self._clock() >= deadline:
                logger.warning(
                    "Event still pending after %.0f s on the host; queueing a "
                    "stream wait for it instead",
                    self._timeout_s,
                )
                super().wait_event(event, stream)
                return
            self._sleep(delay)
            delay = min(delay * 2, _POLL_MAX_S)
