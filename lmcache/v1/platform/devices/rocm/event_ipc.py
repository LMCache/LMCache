# SPDX-License-Identifier: Apache-2.0
"""Opt-in ROCm event IPC backend that waits for an event on the host.

A stream wait on another process's pending event can slow that process's
kernels on ROCm: both hardware queues may share a compute pipe of the command
processor. With ``LMCACHE_ROCM_HOST_EVENT_WAIT`` set, ``wait_event`` polls the
event from the host until it has completed and queues nothing on the stream.
See ``docs/design/v1/platform/devices/rocm/host_event_wait.md``.
"""

# Standard
from typing import Callable
import ctypes
import functools
import os
import time

# First Party
from lmcache.v1.common.errors import LMCacheTimeoutError
from lmcache.v1.common.logging import init_logger
from lmcache.v1.platform.base.event_ipc import DefaultEventIPCBackend

logger = init_logger(__name__)

ENV_ROCM_HOST_EVENT_WAIT = "LMCACHE_ROCM_HOST_EVENT_WAIT"

# An engine step is well under a second, so an event still pending after this
# long has a stuck or dead producer. The poll blocks the caller's thread, so it
# is bounded rather than left to wait for such an event.
HOST_EVENT_WAIT_TIMEOUT_S = 10.0

# From HIP 7.14 (ROCm/rocm-systems#5575) a stream wait on an imported event is a
# command-processor barrier. Before it, the wait is a kernel that holds a
# compute unit until the event completes, which deadlocks a producer kernel
# that needs every compute unit.
_BARRIER_STREAM_WAIT_MIN_HIP_RUNTIME_VERSION = 71_400_000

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


@functools.cache
def _hip_runtime_version() -> int:
    """Return the version of the HIP runtime library this process has loaded.

    ``hipRuntimeGetVersion`` is called through ``ctypes`` in the
    ``libamdhip64`` listed in ``/proc/self/maps``, so no extra package is
    needed. ``torch.version.hip`` is not used: it is the version PyTorch was
    built against and can differ from the loaded runtime.

    Raises:
        RuntimeError: If no HIP runtime is loaded or ``hipRuntimeGetVersion``
            fails.
    """
    with open("/proc/self/maps", encoding="utf-8") as maps:
        paths = [line.split()[-1] for line in maps if "libamdhip64" in line]
    if not paths:
        raise RuntimeError("No HIP runtime library is loaded in this process")
    get_version = ctypes.CDLL(paths[0]).hipRuntimeGetVersion
    get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    get_version.restype = ctypes.c_int
    version = ctypes.c_int()
    err = get_version(ctypes.byref(version))
    if err != 0:
        raise RuntimeError(f"hipRuntimeGetVersion failed: {err}")
    return version.value


def _is_stream_wait_a_barrier() -> bool:
    """Return whether the loaded HIP runtime is 7.14 or newer.

    Raises:
        RuntimeError: If the HIP runtime version cannot be read.
    """
    return _hip_runtime_version() >= _BARRIER_STREAM_WAIT_MIN_HIP_RUNTIME_VERSION


class RocmHostWaitEventIPCBackend(DefaultEventIPCBackend):
    """ROCm event IPC backend whose ``wait_event`` waits on the host.

    Every other operation is the CUDA-style one of ``DefaultEventIPCBackend``.

    Args:
        event_module: Object exposing the CUDA-style ``Event`` class
            (``torch.cuda`` on ROCm).
        device_type: Device-type label used in error messages.
        timeout_s: Seconds ``wait_event`` polls before it times out.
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
        self._timed_out_events: list[object] = []

    def wait_event(self, event: object, stream: object) -> None:
        """Return once ``event`` has completed, without a wait on ``stream``.

        The host polls ``query_event`` every 50 us to 1 ms. Work queued on
        ``stream`` after this returns runs after ``event``, as a stream wait
        would order it, but the calling thread blocks until then.

        If ``event`` is still pending after ``timeout_s``, then with HIP
        runtime 7.14 or newer a warning is logged and the wait is queued on
        ``stream`` instead, so ordering is kept. With an older runtime the
        wait fails and nothing is queued. The backend then keeps ``event``
        for its own lifetime: an event pending for that long has a dead
        producer, and releasing a pending imported event on such a runtime
        blocks the releasing thread until the event completes. It is also
        kept if the runtime version cannot be read. ``LMCacheTimeoutError``
        reports how many timed-out events are kept.

        Args:
            event: Backend-native event to wait for.
            stream: Stream whose later work must run after ``event``.

        Raises:
            LMCacheTimeoutError: If ``event`` is still pending after
                ``timeout_s`` and the HIP runtime is older than 7.14.
            RuntimeError: If ``event`` is still pending after ``timeout_s``
                and the HIP runtime version cannot be read.
        """
        deadline = self._clock() + self._timeout_s
        delay = _POLL_MIN_S
        while not self.query_event(event):
            if self._clock() >= deadline:
                # Kept before the version is read, so a failed read does not
                # release the event either.
                self._timed_out_events.append(event)
                if not _is_stream_wait_a_barrier():
                    raise LMCacheTimeoutError(
                        f"Event still pending after {self._timeout_s:.0f} s on "
                        "the host; a stream wait before HIP 7.14 would hold a "
                        "compute unit, so the wait fails "
                        f"({len(self._timed_out_events)} timed-out events kept)"
                    )
                self._timed_out_events.remove(event)
                logger.warning(
                    "Event still pending after %.0f s on the host; queueing a "
                    "stream wait for it instead",
                    self._timeout_s,
                )
                super().wait_event(event, stream)
                return
            self._sleep(delay)
            delay = min(delay * 2, _POLL_MAX_S)
