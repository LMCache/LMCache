# SPDX-License-Identifier: Apache-2.0
"""Probe L2 adapters' backends and route around the ones that are down.

The monitor owns one :class:`BackendState` per registered adapter. It acts only
on adapters that declare ``supports_health_probe``; every other adapter stays
``HEALTHY`` forever, so adapters that have not opted in behave as before.

Each round (``check_once``) probes every managed adapter on its own thread,
bounded by ``probe_timeout_s`` plus a short grace, so a probe that hangs (a
dead NFS mount, a silent peer) delays neither the round nor the other
adapters. A hung probe counts as a failed probe.

State transitions, driven by the probe result:

* ``OK``: failure count resets; ``UNAVAILABLE`` becomes ``HEALTHY``.
* ``UNREACHABLE``: after ``failure_threshold`` consecutive failures a
  ``HEALTHY`` adapter becomes ``UNAVAILABLE``.
* ``RECONNECT_NEEDED``: the adapter's own connection is broken although the
  backend answers. If the adapter supports it, ``reconnect`` runs (immediately
  when ``UNAVAILABLE``, after ``failure_threshold`` consecutive failures when
  ``HEALTHY``), with the state ``RECOVERING`` meanwhile. Otherwise it counts
  like ``UNREACHABLE``.

A probe cannot see a data plane that fails while the control plane answers, so
an adapter can also report a failure from its data path
(``L2AdapterInterface.report_failure``). The first report makes a ``HEALTHY``
adapter ``UNAVAILABLE`` at once. Every report also advances the adapter's
failure generation, and the result of a probe or reconnect that started under
an older generation is discarded, so only a probe that started after the
latest report can bring the adapter back.

Shutdown: :meth:`stop` and :meth:`unregister` start no new probe or reconnect,
which is all the monitor can guarantee. A thread cannot be killed, so the ones
already calling into the adapter are joined for at most their budget
(``probe_timeout_s``, ``reconnect_timeout_s``) plus a grace; one that has not
returned by then is logged and left running, and may still be inside the
adapter after the caller closed it. Its result is discarded. An adapter must
return from ``probe_health`` and ``reconnect`` within the budget they are
given, and must tolerate being called while or after it is closed (see
``L2AdapterInterface``).
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
import functools
import threading
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.config import L2HealthConfig
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.health import (
    BackendState,
    HealthProbe,
    L2ReconnectError,
    ProbeStatus,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus

logger = init_logger(__name__)

# How long past its budget a probe or reconnect may take before the monitor
# gives up on it. A call that spends its whole budget returns just after the
# budget is gone; without the grace its result would race the deadline.
_PROBE_GRACE_S = 1.0


@dataclass
class _Entry:
    """Monitor-side record of one adapter. Fields marked "lock" are guarded by
    ``L2HealthMonitor._lock``."""

    adapter: L2AdapterInterface
    name: str
    # The adapter's capabilities, read once at registration so that the monitor
    # reads nothing from the adapter outside a probe or reconnect thread.
    supports_probe: bool = False
    supports_reconnect: bool = False
    state: BackendState = BackendState.HEALTHY  # lock
    consecutive_failures: int = 0  # lock
    last_reason: str = ""  # lock
    last_change_unix_s: float = 0.0  # lock
    last_ok_unix_s: float | None = None  # lock
    # Advanced by every failure report. A probe or reconnect records it when
    # it starts; a result recorded under an older generation is discarded.
    failure_generation: int = 0  # lock
    # Reports that changed nothing because the adapter was already out of
    # rotation; they still advance ``failure_generation``.
    dropped_failure_reports: int = 0  # lock
    # The latest probe and reconnect threads, so that shutdown can join them.
    # Created, registered here and started under the lock, only while the entry
    # is live, so shutdown either sees a thread or stops it from being created.
    probe_thread: threading.Thread | None = None  # lock
    reconnect_thread: threading.Thread | None = None  # lock
    # Written by the probe thread just before it exits; read by the loop thread
    # only after the thread has exited.
    probe_result: HealthProbe | None = None


class L2HealthMonitor:
    """Tracks whether each L2 adapter's backend is usable.

    Controllers ask :meth:`is_available` before routing work to an adapter.
    """

    def __init__(self, config: L2HealthConfig) -> None:
        """
        Args:
            config: Probe interval, probe timeout and failure threshold. An
                interval of ``0`` disables the monitor: :meth:`start` is a
                no-op and no failure reporter is installed, so no adapter
                ever leaves ``HEALTHY``.
        """
        self._config = config
        self._lock = threading.Lock()
        self._entries: dict[int, _Entry] = {}
        # Set under ``_lock`` by :meth:`stop`; no probe or reconnect starts
        # afterwards.
        self._stopping = False
        self._stop_flag = threading.Event()
        self._thread: threading.Thread | None = None
        self._event_bus = get_event_bus()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register(self, adapter_id: int, adapter: L2AdapterInterface, name: str) -> None:
        """Start tracking an adapter, initially ``HEALTHY``.

        For an adapter that supports probing, and while the monitor is
        enabled, this also installs the adapter's failure reporter (see
        ``L2AdapterInterface.report_failure``). Without probing nothing could
        bring a reported adapter back, so no reporter is installed then.

        Args:
            adapter_id: The adapter's stable id, as controllers know it.
            adapter: The adapter to probe.
            name: The adapter's type name, for logs, events and status.
        """
        entry = _Entry(
            adapter=adapter,
            name=name,
            supports_probe=adapter.supports_health_probe,
            supports_reconnect=adapter.supports_reconnect,
            last_change_unix_s=time.time(),
        )
        with self._lock:
            self._entries[adapter_id] = entry
        if self._config.check_interval_s > 0 and entry.supports_probe:
            adapter.set_failure_reporter(
                functools.partial(self._on_failure_report, adapter_id, entry)
            )

    def unregister(self, adapter_id: int) -> None:
        """Stop tracking an adapter and remove its failure reporter.

        No probe or reconnect starts on the adapter afterwards. The ones already
        running are joined for at most their budget plus a grace; one that has
        not returned by then is logged and left running, and its outcome is
        discarded.
        """
        with self._lock:
            entry = self._entries.pop(adapter_id, None)
            if entry is None:
                return
            threads = self._threads_of_locked([(adapter_id, entry)])
        entry.adapter.set_failure_reporter(None)
        self._join_threads(threads)

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def is_available(self, adapter_id: int) -> bool:
        """Whether new work may be routed to the adapter.

        Args:
            adapter_id: The adapter's stable id.

        Returns:
            ``False`` only while a tracked adapter is ``UNAVAILABLE`` or
            ``RECOVERING``. An id the monitor does not track is available.
        """
        with self._lock:
            entry = self._entries.get(adapter_id)
            return entry is None or entry.state is BackendState.HEALTHY

    def report_status(self) -> dict:
        """Return a JSON-serializable snapshot for ``/status``.

        Returns:
            ``{"enabled": bool, "degraded": bool, "adapters": [...]}``. Each
            adapter entry has ``adapter_id`` (int), ``l2_name`` (str), ``state``
            (str, a ``BackendState`` value), ``reason`` (str, the cause of the
            last probe result or state change), ``consecutive_failures``
            (int), ``seconds_since_last_ok`` (float, ``None`` if never probed
            OK) and ``dropped_failure_reports`` (int, failure reports that
            arrived while the adapter was already out of rotation). Only
            adapters that support probing are listed; ``degraded`` is true
            when any of them is not ``HEALTHY``.
        """
        now = time.time()
        with self._lock:
            adapters = [
                {
                    "adapter_id": adapter_id,
                    "l2_name": entry.name,
                    "state": entry.state.value,
                    "reason": entry.last_reason,
                    "consecutive_failures": entry.consecutive_failures,
                    "seconds_since_last_ok": (
                        None
                        if entry.last_ok_unix_s is None
                        else round(now - entry.last_ok_unix_s, 1)
                    ),
                    "dropped_failure_reports": entry.dropped_failure_reports,
                }
                for adapter_id, entry in sorted(self._entries.items())
                if entry.supports_probe
            ]
        return {
            "enabled": self._config.check_interval_s > 0,
            "degraded": any(a["state"] != BackendState.HEALTHY.value for a in adapters),
            "adapters": adapters,
        }

    def get_availability_observations(
        self,
    ) -> list[tuple[int | float, dict[str, object]]]:
        """Per-adapter availability in OTel-observation shape.

        Returns:
            ``(1 or 0, {"l2_name": ..., "adapter_index": ...})`` for every
            adapter that supports probing; ``1`` means ``HEALTHY``.
        """
        with self._lock:
            return [
                (
                    int(entry.state is BackendState.HEALTHY),
                    {"l2_name": entry.name, "adapter_index": adapter_id},
                )
                for adapter_id, entry in sorted(self._entries.items())
                if entry.supports_probe
            ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        """Start the probe loop thread (does nothing when the interval is 0)."""
        if self._config.check_interval_s <= 0 or self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._loop, daemon=True, name="l2-health-monitor"
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop probing.

        No probe or reconnect starts once this is called. The ones already
        running are joined for at most their budget plus a grace; one that has
        not returned by then is logged and left running, so it may still be
        inside an adapter that the caller closes afterwards.
        """
        self._stop_flag.set()
        with self._lock:
            self._stopping = True
            threads = self._threads_of_locked(list(self._entries.items()))
        self._join_threads(threads)
        # Every call has returned or been given up on, so the round in progress
        # ends within its probe deadline.
        if self._thread is not None:
            self._thread.join(timeout=self._config.probe_timeout_s + 2 * _PROBE_GRACE_S)
            if self._thread.is_alive():
                logger.error("L2 health monitor loop did not stop")

    # ------------------------------------------------------------------
    # Probing
    # ------------------------------------------------------------------

    def check_once(self) -> None:
        """Run one probe round and apply the results, then return.

        The loop thread calls this every ``check_interval_s``; tests call it
        directly. Adapters being reconnected are skipped.
        """
        # The generation is read before the probe starts, so a report that
        # arrives while it runs leaves it behind.
        with self._lock:
            managed = [
                (adapter_id, entry, entry.failure_generation)
                for adapter_id, entry in self._entries.items()
                if entry.supports_probe and entry.state is not BackendState.RECOVERING
            ]

        started: list[tuple[int, _Entry, threading.Thread, int]] = []
        for adapter_id, entry, generation in managed:
            if entry.probe_thread is not None and entry.probe_thread.is_alive():
                self._apply(
                    adapter_id,
                    entry,
                    HealthProbe(
                        ProbeStatus.UNREACHABLE, "previous probe has not returned"
                    ),
                    generation,
                )
                continue
            entry.probe_result = None
            thread = threading.Thread(
                target=self._run_probe,
                args=(adapter_id, entry),
                daemon=True,
                name=f"l2-probe-{adapter_id}",
            )
            # Registered and started under the lock that stop() and
            # unregister() take, so they either join this probe or prevent it.
            with self._lock:
                if not self._is_live_locked(adapter_id, entry):
                    continue
                entry.probe_thread = thread
                thread.start()
            started.append((adapter_id, entry, thread, generation))

        deadline = time.monotonic() + self._config.probe_timeout_s + _PROBE_GRACE_S
        for adapter_id, entry, thread, generation in started:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            result = None if thread.is_alive() else entry.probe_result
            if result is None:
                result = HealthProbe(
                    ProbeStatus.UNREACHABLE,
                    "probe did not return within "
                    f"{self._config.probe_timeout_s + _PROBE_GRACE_S}s",
                )
            self._apply(adapter_id, entry, result, generation)

    def _is_live_locked(self, adapter_id: int, entry: _Entry) -> bool:
        """Whether ``entry`` is still registered under ``adapter_id`` and the
        monitor is not stopping. Results for an entry that is not live are
        discarded, and no probe or reconnect starts on it. Caller holds
        ``_lock``."""
        return not self._stopping and self._entries.get(adapter_id) is entry

    def _threads_of_locked(
        self, entries: list[tuple[int, _Entry]]
    ) -> list[tuple[int, str, threading.Thread, float]]:
        """The probe and reconnect threads of ``entries``, with the time by
        which each should be done: its budget plus a grace from now. Caller
        holds ``_lock``, and has made the entries not live."""
        now = time.monotonic()
        budgets = (
            (self._config.probe_timeout_s, "probe_thread"),
            (self._config.reconnect_timeout_s, "reconnect_thread"),
        )
        return [
            (adapter_id, entry.name, thread, now + budget_s + _PROBE_GRACE_S)
            for adapter_id, entry in entries
            for budget_s, attr in budgets
            if (thread := getattr(entry, attr)) is not None
        ]

    def _join_threads(
        self, threads: list[tuple[int, str, threading.Thread, float]]
    ) -> None:
        """Join ``threads``, each until its deadline, and log the ones still
        running. The deadlines are absolute and the threads run in parallel, so
        joining them one after another takes no longer than the latest one."""
        for adapter_id, name, thread, deadline in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                logger.warning(
                    "L2 adapter %d (%s): %s is still running past its budget; it "
                    "may overlap with the adapter's close",
                    adapter_id,
                    name,
                    thread.name,
                )

    def _loop(self) -> None:
        while not self._stop_flag.wait(self._config.check_interval_s):
            try:
                self.check_once()
            except Exception:
                logger.exception("L2 health check round failed")

    def _run_probe(self, adapter_id: int, entry: _Entry) -> None:
        try:
            entry.probe_result = entry.adapter.probe_health(
                self._config.probe_timeout_s
            )
        except Exception as exc:
            self._log_raised(adapter_id, entry, "probe_health")
            entry.probe_result = HealthProbe(
                ProbeStatus.UNREACHABLE, f"probe raised {type(exc).__name__}: {exc}"
            )

    def _log_raised(self, adapter_id: int, entry: _Entry, call: str) -> None:
        """Log an exception raised by ``call`` into the adapter. Called from the
        ``except`` block. An adapter that was already closed may fail any call,
        and its result is discarded anyway, so that case is not an error."""
        with self._lock:
            live = self._is_live_locked(adapter_id, entry)
        if live:
            logger.exception("L2 adapter %s %s raised", entry.name, call)
        else:
            logger.warning(
                "L2 adapter %s %s raised after the adapter was removed or the "
                "monitor stopped; ignored",
                entry.name,
                call,
            )

    # ------------------------------------------------------------------
    # Failure reports
    # ------------------------------------------------------------------

    def _on_failure_report(self, adapter_id: int, entry: _Entry, reason: str) -> None:
        """The reporter installed on an adapter by :meth:`register`.

        Runs on whichever adapter thread saw the failure. It holds the lock
        only for a few field updates, which no probe or reconnect holds it
        across, so it never waits on one; it logs and publishes an event only
        on the report that takes the adapter out of rotation.
        """
        with self._lock:
            if not self._is_live_locked(adapter_id, entry):
                return
            entry.failure_generation += 1
            if entry.state is not BackendState.HEALTHY:
                entry.dropped_failure_reports += 1
                return
            entry.state = BackendState.UNAVAILABLE
            entry.last_reason = f"data-plane failure reported: {reason}"
            entry.last_change_unix_s = time.time()
            new_reason = entry.last_reason
        self._announce(
            adapter_id,
            entry,
            BackendState.HEALTHY,
            BackendState.UNAVAILABLE,
            new_reason,
        )

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _apply(
        self, adapter_id: int, entry: _Entry, probe: HealthProbe, generation: int
    ) -> None:
        """Fold one probe result into the adapter's state.

        Args:
            adapter_id: The adapter's stable id.
            entry: The adapter's record.
            probe: The probe result.
            generation: ``failure_generation`` when the probe started. A
                failure reported since then supersedes the result.
        """
        with self._lock:
            if not self._is_live_locked(adapter_id, entry):
                return
            if entry.state is BackendState.RECOVERING:
                return
            if entry.failure_generation != generation:
                return
            old_state = entry.state
            entry.last_reason = probe.reason
            if probe.status is ProbeStatus.OK:
                entry.consecutive_failures = 0
                entry.last_ok_unix_s = time.time()
                entry.state = BackendState.HEALTHY
            else:
                entry.consecutive_failures += 1
                threshold_reached = (
                    entry.consecutive_failures >= self._config.failure_threshold
                )
                if (
                    probe.status is ProbeStatus.RECONNECT_NEEDED
                    and entry.supports_reconnect
                ):
                    if old_state is BackendState.UNAVAILABLE or threshold_reached:
                        entry.state = BackendState.RECOVERING
                        # Registered and started with the state change, under
                        # the lock that stop() and unregister() take, so they
                        # either join this reconnect or prevent it.
                        entry.reconnect_thread = threading.Thread(
                            target=self._run_reconnect,
                            args=(adapter_id, entry, generation),
                            daemon=True,
                            name=f"l2-reconnect-{adapter_id}",
                        )
                        entry.reconnect_thread.start()
                elif old_state is BackendState.HEALTHY and threshold_reached:
                    entry.state = BackendState.UNAVAILABLE
            new_state = entry.state
            if new_state is not old_state:
                entry.last_change_unix_s = time.time()
        if new_state is not old_state:
            self._announce(adapter_id, entry, old_state, new_state, probe.reason)

    def _run_reconnect(self, adapter_id: int, entry: _Entry, generation: int) -> None:
        try:
            entry.adapter.reconnect(self._config.reconnect_timeout_s)
        except L2ReconnectError as exc:
            logger.warning("L2 adapter %s reconnect failed: %s", entry.name, exc)
            outcome = BackendState.UNAVAILABLE
            reason = f"reconnect failed: {exc}"
        except Exception as exc:
            self._log_raised(adapter_id, entry, "reconnect")
            outcome = BackendState.UNAVAILABLE
            reason = f"reconnect raised {type(exc).__name__}: {exc}"
        else:
            outcome = BackendState.HEALTHY
            reason = ""
        with self._lock:
            if not self._is_live_locked(adapter_id, entry):
                return
            if (
                outcome is BackendState.HEALTHY
                and entry.failure_generation != generation
            ):
                # A failure reported while reconnecting may predate the new
                # connection or not; let a fresh probe decide.
                outcome = BackendState.UNAVAILABLE
                reason = "data-plane failure reported during reconnect"
            entry.state = outcome
            entry.last_reason = reason
            entry.last_change_unix_s = time.time()
            if outcome is BackendState.HEALTHY:
                entry.consecutive_failures = 0
                entry.last_ok_unix_s = time.time()
        self._announce(adapter_id, entry, BackendState.RECOVERING, outcome, reason)

    def _announce(
        self,
        adapter_id: int,
        entry: _Entry,
        old_state: BackendState,
        new_state: BackendState,
        reason: str,
    ) -> None:
        log = logger.warning if new_state is not BackendState.HEALTHY else logger.info
        log(
            "L2 adapter %d (%s): %s -> %s%s",
            adapter_id,
            entry.name,
            old_state.value,
            new_state.value,
            f" ({reason})" if reason else "",
        )
        self._event_bus.publish(
            Event(
                event_type=EventType.L2_ADAPTER_HEALTH_CHANGED,
                metadata={
                    "adapter_index": adapter_id,
                    "l2_name": entry.name,
                    "old_state": old_state.value,
                    "new_state": new_state.value,
                    "reason": reason,
                },
            )
        )
