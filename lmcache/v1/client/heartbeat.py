# SPDX-License-Identifier: Apache-2.0
"""Shared client heartbeat for LMCache multiprocess integrations."""

# Standard
from collections.abc import Callable
from typing import TypeVar
import threading
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.periodic_thread import (
    PeriodicThread,
    ThreadLevel,
    ThreadRunSummary,
)
from lmcache.v1.transport.errors import REQUEST_FAILURES
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.request_client import RequestClient

logger = init_logger(__name__)
_ProbeResult = TypeVar("_ProbeResult")


def _wait_for_probe(
    future: MessagingFuture[_ProbeResult], deadline: float
) -> _ProbeResult | None:
    """Wait within the shared heartbeat budget and cancel an abandoned probe.

    Args:
        future: Submitted probe future whose response is awaited.
        deadline: Monotonic timestamp marking the end of the heartbeat budget.

    Returns:
        The probe response, or ``None`` if the budget already expired before
        waiting (in which case ``future`` is cancelled).

    Raises:
        TimeoutError: If the local wait expires or the server disconnects
            (after cancelling ``future``).
        MPRequestError: If the server returns an RPC failure.
    """
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        future.cancel()
        return None
    try:
        return future.result(timeout=remaining)
    except REQUEST_FAILURES:
        future.cancel()
        raise


def send_ping(
    req_client: RequestClient,
    timeout: float,
    instance_id: int | None = None,
) -> bool:
    """Send one MP server health probe and cancel it if the wait expires.

    Args:
        req_client: Request client used to send the probe.
        timeout: Maximum seconds to wait for the response.
        instance_id: Worker registration or scheduler subscription to refresh,
            or ``None`` for an untracked probe.

    Returns:
        ``True`` when the server responds healthy, otherwise ``False``.
    """
    future = None
    try:
        future = req_client.ping(instance_id)
        return future.result(timeout=timeout)
    except TimeoutError:
        if future is not None:
            future.cancel()
        return False
    except Exception:
        logger.debug("LMCache heartbeat ping failed", exc_info=True)
        return False


def probe_worker_registration(
    req_client: RequestClient,
    timeout: float,
    instance_id: int,
    registration_type: str,
) -> bool | None:
    """Probe the worker's registration before checking for legacy support.

    If the registration probe fails, fall back to an ordinary ping only when
    capability discovery confirms the server does not support the probe.
    All three requests share one deadline, including time spent submitting
    each request. Cancel outstanding probes when that deadline expires.

    Args:
        req_client: Client used for the probe and any compatibility requests.
        timeout: Total time allowed for the probe and fallback requests.
        instance_id: Worker registration to check and refresh.
        registration_type: The registration RPC used by the transfer context.

    Returns:
        True for a live registration or a successful legacy ping, False for
        missing registration, or None when the probe cannot establish health.
    """
    deadline = time.monotonic() + timeout
    try:
        probe = req_client.ping_registered(instance_id, registration_type)
        return _wait_for_probe(probe, deadline)
    except REQUEST_FAILURES:
        logger.debug("Worker registration probe failed", exc_info=True)

    if time.monotonic() >= deadline:
        return None
    try:
        capabilities = req_client.get_experimental()
        features = _wait_for_probe(capabilities, deadline)
    except REQUEST_FAILURES:
        logger.debug("Worker heartbeat capability check failed", exc_info=True)
        return None
    if features is None or "ping_registered" in features:
        return None
    if time.monotonic() >= deadline:
        return None
    try:
        ping_future = req_client.ping(instance_id)
        return True if _wait_for_probe(ping_future, deadline) else None
    except REQUEST_FAILURES:
        logger.debug("Worker heartbeat fallback ping failed", exc_info=True)
        return None


class HeartbeatThread(PeriodicThread):
    """Probe an MP server and publish health transitions to an adapter.

    The recover callback runs before health is published, allowing an adapter
    to restore server-side registration before new work is admitted. Adapters
    retain ownership of when the heartbeat starts and how recovery is done.
    """

    def __init__(
        self,
        req_client: RequestClient,
        health_event: threading.Event,
        interval: float = 10.0,
        instance_id: int | None = None,
        *,
        name: str = "lmcache-heartbeat",
    ) -> None:
        """Initialize an MP heartbeat.

        Args:
            req_client: Request client used to send PING requests.
            health_event: Adapter-owned event that represents server health.
            interval: Seconds between probes and the timeout for each probe.
            instance_id: Worker registration or scheduler subscription to
                refresh, or ``None`` for an untracked probe.
            name: Background thread name.
        """
        super().__init__(
            name=name,
            interval=interval,
            level=ThreadLevel.CRITICAL,
        )
        self._req_client = req_client
        self._health_event = health_event
        self._instance_id = instance_id
        self._recover_callback: Callable[[], bool] = lambda: True
        self._unhealthy_callback: Callable[[], None] = lambda: None
        self._healthy_callback: Callable[[], bool] = self._set_health_event
        self._probe_callback: Callable[[], bool | None] = self._probe_server

    def register_probe_callback(self, callback: Callable[[], bool | None]) -> None:
        """Replace the server probe before starting the heartbeat.

        Args:
            callback: Bounded probe returning True for a usable registration,
                False for a reachable server with missing registration, or None
                when the server cannot be reached. False triggers recovery with
                health cleared. None leaves recovery for a later reachable probe.
        """
        self._probe_callback = callback

    def register_recover_callback(self, callback: Callable[[], bool]) -> None:
        """Register work required after an outage or lost registration.

        Args:
            callback: Function returning whether recovery succeeded. Health
                stays cleared on failure and recovery retries on the next
                reachable probe.
        """
        self._recover_callback = callback

    def register_unhealthy_callback(self, callback: Callable[[], None]) -> None:
        """Register a callback for a healthy-to-unhealthy transition.

        Args:
            callback: Function that publishes adapter-specific unhealthy state.
        """
        self._unhealthy_callback = callback

    def register_healthy_callback(self, callback: Callable[[], bool]) -> None:
        """Register a callback that publishes adapter-specific healthy state.

        Args:
            callback: Function returning whether health was published.
        """
        self._healthy_callback = callback

    def stop_and_wait(self) -> None:
        """Stop and wait for an in-flight callback without a join timeout."""
        self.stop()
        thread = self._thread
        if (
            thread is not None
            and thread is not threading.current_thread()
            and thread.is_alive()
        ):
            thread.join()

    def _set_health_event(self) -> bool:
        self._health_event.set()
        return True

    def _probe_server(self) -> bool | None:
        return (
            True
            if send_ping(self._req_client, self.interval, self._instance_id)
            else None
        )

    def _publish_unhealthy(self) -> None:
        self._health_event.clear()
        self._unhealthy_callback()

    def _execute(self) -> ThreadRunSummary:
        was_healthy = self._health_event.is_set()
        probe = self._probe_callback()
        healthy = probe is True
        if self.stop_requested:
            return ThreadRunSummary(
                success=True,
                message="stop requested; skipping health update",
            )

        if probe is False and was_healthy:
            self._publish_unhealthy()

        if probe is not None and (probe is False or not was_healthy):
            logger.warning("LMCache server is reachable, restoring worker registration")
            try:
                healthy = self._recover_callback()
            except Exception:
                logger.exception("LMCache heartbeat recovery callback failed")
                healthy = False

        if self.stop_requested:
            return ThreadRunSummary(
                success=True,
                message="stop requested; skipping health update",
            )

        if healthy:
            try:
                healthy = self._healthy_callback()
            except Exception:
                logger.exception("LMCache heartbeat healthy callback failed")
                healthy = False

        if not healthy and self._health_event.is_set():
            logger.warning("LMCache server is unhealthy — entering degraded mode")
            self._publish_unhealthy()
        elif healthy and not was_healthy:
            logger.warning(
                "LMCache server is healthy again — resuming normal operation"
            )

        return ThreadRunSummary(
            success=True,
            message="healthy" if healthy else "unhealthy",
        )
