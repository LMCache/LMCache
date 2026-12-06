# SPDX-License-Identifier: Apache-2.0
"""
Store Controller: asynchronously copies data from L1 to L2 after writes complete.

The controller runs a background thread with an event-driven loop that:
1. Listens for L1 write and deletion events via StoreListener.
2. Submits store tasks to L2 adapters based on StorePolicy decisions.
3. Monitors L2 task completion via event fds.
4. Releases L1 read locks and optionally deletes keys from L1.
"""

# Standard
from collections import Counter, OrderedDict, defaultdict, deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass
import enum
import select
import statistics
import threading
import time
import weakref

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey, is_l1_only
from lmcache.v1.distributed.config import EvictionConfig
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface, L1ManagerListener
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.storage_controller import StorageControllerInterface
from lmcache.v1.distributed.storage_controllers.adapter_lifecycle import (
    AddAdapterOp,
    RemoveAdapterOp,
)
from lmcache.v1.distributed.storage_controllers.store_policy import (
    StorePolicy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.platform import (
    consume_fd,
    create_event_notifier,
)

logger = init_logger(__name__)

# Poll timeout in milliseconds for the store loop
STORE_LOOP_POLL_TIMEOUT_MS = 500

# Store size while stores yield to prefetch loads, so a load that arrives
# waits behind at most this many keys.
STORE_SLICE_MAX_KEYS = 4

# Queued keys hold no L1 lock and can be evicted before they reach L2, so
# stores stop yielding past this many.
STORE_YIELD_MAX_QUEUED_KEYS = 512

# Keys per store once stores stop yielding.
STORE_CATCH_UP_MAX_KEYS = 32

# Past the yield limit, each this many more queued keys allow one more store
# in flight per adapter, for L2s that keep up only with several stores.
STORE_CATCH_UP_STEP_KEYS = 128

# Upper bound of StoreWindow.limit, in slices.
STORE_WINDOW_MAX_SLICES = 8

# Throughput gain a doubled StoreWindow probe must reach to stay at the new
# limit.
STORE_WINDOW_GROW_GAIN = 0.25

# Multiple of the settled limit's baseline time per byte counted as congested.
STORE_WINDOW_SHRINK_RATIO = 1.5

# Rounds StoreWindow waits after a shrink before probing again, doubled on
# each failed steady-state probe up to STORE_WINDOW_MAX_HOLD_ROUNDS.
STORE_WINDOW_HOLD_ROUNDS = 4
STORE_WINDOW_MAX_HOLD_ROUNDS = 64

# Steady-state congested rounds in a row before StoreWindow halves its limit.
STORE_WINDOW_SHRINK_ROUNDS = 2

# Rounds' worth of slices in a row that go out below a probed limit before the
# probe reverts, so bursts too short to fill the window do not keep it raised.
STORE_WINDOW_PROBE_MAX_UNFULL_ROUNDS = 2

# Fewest slices in one StoreWindow round, so one slow first store cannot
# decide a probe, and recent healthy rounds kept for the settled limit's
# baseline.
STORE_WINDOW_MIN_ROUND_SLICES = 4
STORE_WINDOW_BASE_HISTORY = 8


def _store_shape(key: ObjectKey) -> tuple[str, int]:
    """Return the fields of ``key`` that determine its KV cache shape.

    Today the shape is pinned by ``(model_name, kv_rank)`` — ``kv_rank``
    packs ``world_size`` and parallelism config, so different TP/PP setups
    get different shapes. Extend the tuple when a new shape-affecting field
    is added to ``ObjectKey``.
    """
    return (key.model_name, key.kv_rank)


def _group_keys_by_shape(
    keys: list[ObjectKey],
) -> dict[tuple, list[ObjectKey]]:
    """Group ``keys`` by :func:`_store_shape`.

    Each bucket shares a single ``(shape, dtype)``, so each bucket can be
    submitted as one ``submit_store_task`` call.
    """
    groups: dict[tuple, list[ObjectKey]] = defaultdict(list)
    for key in keys:
        groups[_store_shape(key)].append(key)
    return groups


# Helper classes (module-level, before main class)


class StoreListener(L1ManagerListener):
    """
    Listener that records the keys written to and deleted from L1 for the
    StoreController's background loop.

    The callbacks are invoked inside L1Manager's lock, so they must be
    non-blocking. ``on_l1_keys_write_finished`` appends keys to an internal
    list and signals an eventfd to wake up the controller's select.poll().
    """

    def __init__(self) -> None:
        self._pending_keys: list[ObjectKey] = []
        # Keys deleted from L1 since the last pop. A pending key deleted
        # before the pop leaves ``_pending_keys``.
        self._deleted_keys: list[ObjectKey] = []
        self._lock = threading.Lock()
        self._event_fd = create_event_notifier()

    def get_event_fd(self) -> int:
        """
        Return the notifier fd that is signaled when new keys are
        available.

        Returns:
            int: The readable file descriptor for poller registration.
        """
        return self._event_fd.fileno()

    def notify(self) -> None:
        """Signal the notifier to wake any blocked poll() waiter."""
        self._event_fd.notify()

    def pop_pending_changes(self) -> tuple[list[ObjectKey], list[ObjectKey]]:
        """
        Pop the keys written to and deleted from L1 since the last pop.

        This is non-blocking. Both lists are popped together, so the
        written keys are all newer than any deletion of the same key.

        Returns:
            tuple[list[ObjectKey], list[ObjectKey]]: The written keys and
            the deleted keys.
        """
        with self._lock:
            written, deleted = self._pending_keys, self._deleted_keys
            self._pending_keys, self._deleted_keys = [], []
        return written, deleted

    def pending_count(self) -> int:
        """Return the number of pending keys waiting to be processed."""
        with self._lock:
            return len(self._pending_keys)

    # L1ManagerListener implementation

    def on_l1_keys_write_finished(self, keys: list[ObjectKey]) -> None:
        """
        Enqueue keys and signal the notifier.

        Called inside L1Manager's lock. Must be fast and must not
        call any L1Manager methods (would deadlock).

        Args:
            keys (list[ObjectKey]): Keys that finished writing.
        """
        with self._lock:
            self._pending_keys.extend(keys)
        self._event_fd.notify()

    def on_l1_keys_reserved_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_read_finished(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_reserved_write(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]) -> None:
        """Record ``keys`` so the controller drops them from its queue."""
        if not keys:
            return
        with self._lock:
            if self._pending_keys:
                deleted = set(keys)
                self._pending_keys = [k for k in self._pending_keys if k not in deleted]
            self._deleted_keys.extend(keys)

    def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]) -> None:
        # No op here because we don't want to trigger store when the
        # objects are prefetched to L1.
        pass

    def on_l1_keys_accessed(self, keys: list[ObjectKey]) -> None:
        pass

    def close(self) -> None:
        """Close the notifier."""
        self._event_fd.close()


class StoreWindow:
    """How many store slices one L2 adapter may have in flight while stores
    yield to prefetch loads.

    A round is ``max(limit, STORE_WINDOW_MIN_ROUND_SLICES)`` slices that went
    out with a full window. Its time per byte is the upper median of their
    completion times divided by their sizes, and its throughput is ``limit``
    over that time:

    - While doubling raises throughput by at least ``STORE_WINDOW_GROW_GAIN``
      over the median of the recent rounds at the old limit, as on L2s bound
      by round trips (object stores), the limit keeps doubling up to
      ``STORE_WINDOW_MAX_SLICES``. A probe that gains less reverts to the
      previous limit, ends slow start, and holds for
      ``STORE_WINDOW_HOLD_ROUNDS`` rounds, doubled after each failed
      steady-state probe up to ``STORE_WINDOW_MAX_HOLD_ROUNDS``. A probe also
      reverts this way once ``STORE_WINDOW_PROBE_MAX_UNFULL_ROUNDS`` rounds'
      worth of slices in a row went out below its limit.
    - At a settled limit, ``STORE_WINDOW_SHRINK_ROUNDS`` rounds in a row at
      least ``STORE_WINDOW_SHRINK_RATIO`` times the baseline (about the lower
      quartile of the last ``STORE_WINDOW_BASE_HISTORY`` healthy rounds) halve
      the limit and reset the hold.

    The round after a limit change only refills the window. Once a submit
    round ends with no store in flight, only one slice goes out until a store
    finishes, so a load arriving as a new burst starts waits behind one
    slice, not a whole window.

    Only the store loop thread uses it.
    """

    def __init__(self) -> None:
        self.limit = 1
        self._prev_limit = 1
        self._prev_tput = 0.0
        self._slot_history: deque[float] = deque(maxlen=STORE_WINDOW_BASE_HISTORY)
        self._round: list[float] = []
        # Slices in a row that went out below the limit during a probe.
        self._unfull_slices = 0
        self._refilling = False
        self._slow_start = True
        self._probing = False
        self._congested_rounds = 0
        self._hold_rounds = STORE_WINDOW_HOLD_ROUNDS
        self._hold_left = 0
        self._idle = False
        self._restarting = False

    @property
    def round_size(self) -> int:
        """Full-window slices needed to complete the current round."""
        return max(self.limit, STORE_WINDOW_MIN_ROUND_SLICES)

    def slices_allowed(self, in_flight: int) -> int:
        """Return how many slices may be in flight on the adapter now.

        Args:
            in_flight: Store tasks in flight on the adapter.
        """
        if in_flight == 0 and self._idle:
            self._restarting = True
            self._idle = False
        return 1 if self._restarting else self.limit

    def mark_idle(self) -> None:
        """Record that a submit round ended with no store in flight."""
        self._idle = True

    def on_store_done(self) -> None:
        """Record that a store task on the adapter finished."""
        self._restarting = False

    def on_slice_done(
        self, elapsed_s: float, size_bytes: int, sent_in_flight: int
    ) -> None:
        """Record a finished slice of ``STORE_SLICE_MAX_KEYS`` keys.

        Args:
            elapsed_s: Seconds from submit to completion.
            size_bytes: Bytes of the objects in the slice.
            sent_in_flight: Slices in flight on the adapter once this one went
                out, itself included.
        """
        if size_bytes <= 0:
            return
        if sent_in_flight != self.limit:
            if self._probing:
                self._unfull_slices += 1
                if (
                    self._unfull_slices
                    >= STORE_WINDOW_PROBE_MAX_UNFULL_ROUNDS * self.round_size
                ):
                    self._fail_probe()
                    self._round = []
                    self._refilling = True
            return
        self._unfull_slices = 0
        self._round.append(elapsed_s / size_bytes)
        if len(self._round) < self.round_size:
            return

        round_s_per_byte = max(statistics.median_high(self._round), 1e-15)
        self._round = []
        if self._refilling:
            self._refilling = False
            return

        old_limit = self.limit
        tput = self.limit / round_s_per_byte
        if self._prev_tput == 0.0:
            self._prev_tput = tput
            self._slot_history.append(round_s_per_byte)
            self._start_probe()
        elif self._probing:
            if tput >= self._prev_tput * (1.0 + STORE_WINDOW_GROW_GAIN):
                self._prev_tput = tput
                self._slot_history.clear()
                self._slot_history.append(round_s_per_byte)
                self._congested_rounds = 0
                if self._slow_start and self.limit < STORE_WINDOW_MAX_SLICES:
                    self._start_probe()
                else:
                    self._probing = False
                    self._slow_start = False
                    self._hold_rounds = STORE_WINDOW_HOLD_ROUNDS
            else:
                self._fail_probe()
        elif not self._slot_history:
            # First judged round after a congestion shrink seeds the new limit.
            self._slot_history.append(round_s_per_byte)
            self._prev_tput = tput
            if self._hold_left > 0:
                self._hold_left -= 1
        else:
            if round_s_per_byte >= STORE_WINDOW_SHRINK_RATIO * self._slot_base_s():
                self._congested_rounds += 1
                if self._congested_rounds >= STORE_WINDOW_SHRINK_ROUNDS:
                    self.limit = max(1, self.limit // 2)
                    self._congested_rounds = 0
                    self._hold_rounds = STORE_WINDOW_HOLD_ROUNDS
                    self._hold_left = self._hold_rounds
                    self._slot_history.clear()
            else:
                self._congested_rounds = 0
                self._slot_history.append(round_s_per_byte)
                # The median, not the best rounds, so that a probe round is
                # compared with a typical round at the old limit.
                self._prev_tput = self.limit / statistics.median(self._slot_history)
                if self._hold_left > 0:
                    self._hold_left -= 1
                else:
                    self._start_probe()

        if self.limit != old_limit:
            self._refilling = True

    def _slot_base_s(self) -> float:
        """Time per byte at about the lower quartile of recent healthy rounds
        at ``limit``, rounded up so one fast round among few is not the
        baseline."""
        ordered = sorted(self._slot_history)
        return ordered[(len(ordered) + 2) // 4]

    def _start_probe(self) -> None:
        """Double ``limit`` to probe for more throughput, or end slow start at
        the cap."""
        if self.limit < STORE_WINDOW_MAX_SLICES:
            self._prev_limit = self.limit
            self.limit = min(STORE_WINDOW_MAX_SLICES, 2 * self.limit)
            self._probing = True
            self._unfull_slices = 0
        else:
            self._probing = False
            self._slow_start = False

    def _fail_probe(self) -> None:
        """Revert a probe to the previous limit and hold before the next one,
        doubling the hold after a failed steady-state probe."""
        self.limit = self._prev_limit
        self._probing = False
        self._congested_rounds = 0
        if self._slow_start:
            self._slow_start = False
            self._hold_rounds = STORE_WINDOW_HOLD_ROUNDS
        else:
            self._hold_rounds = min(STORE_WINDOW_MAX_HOLD_ROUNDS, 2 * self._hold_rounds)
        self._hold_left = self._hold_rounds


class StorePhase(enum.Enum):
    """Phases a store task may be in. Currently there is only an
    L2_STORE phase; new phases (e.g. verify, ack) would be added here and
    threaded through ``signaled_adapters`` without changing
    ``_advance_request``'s signature."""

    L2_STORE = enum.auto()


@dataclass
class InFlightStoreTask:
    """
    Tracks a single submitted L2 store task so the controller can
    release L1 read locks and perform cleanup when it completes.
    """

    adapter_index: int
    """Which L2 adapter this task was submitted to."""

    keys: list[ObjectKey]
    """All keys that were submitted in this store task."""

    read_locked_keys: list[ObjectKey]
    """The subset of keys for which reserve_read succeeded
    (i.e., keys holding an L1 read lock that must be released)."""

    l2_store_result: bool | None = None
    """L2 outcome (True=success, False=failure, None=still in flight)."""

    l2_bytes_transferred: int = 0
    """Bytes actually transferred by the adapter for this task."""

    submitted_at: float = 0.0
    """``time.monotonic()`` when the task went out."""

    submitted_bytes: int = 0
    """Bytes of the objects submitted in this task."""

    sent_in_flight: int | None = None
    """For a task of ``STORE_SLICE_MAX_KEYS`` keys while stores yield, the
    slices in flight on its adapter once it went out; None otherwise."""


# Main class


class StoreController(StorageControllerInterface):
    """
    Asynchronously stores L1 data to L2 adapters after write completion.

    The controller:
    1. Registers a StoreListener with L1Manager to receive
       on_keys_write_finished callbacks.
    2. Runs a background thread with an event-driven loop using
       select.poll() on the listener eventfd and all L2 adapter
       store eventfds.
    3. On new keys: consults StorePolicy to decide targets,
       calls reserve_read to get MemoryObjs, and submits store
       tasks to L2 adapters. Keys that cannot go out yet (past the
       budget, or held back for prefetch loads) wait unlocked.
    4. On L2 task completion: releases read locks, optionally
       deletes keys from L1 per policy.

    Args:
        l1_manager: The L1 manager instance.
        l2_adapters: List of L2 adapter instances.
        adapter_descriptors: Descriptors for each L2 adapter (same order).
        policy: The store policy for deciding targets and deletions.
        eviction_config: The L1's eviction settings. A store goes out only
            while in-flight stores lock less than
            ``trigger_watermark * (1 - eviction_ratio)`` of L1, so they can
            end up over by one store. ``None`` or the ``noop`` policy means
            no limit.
        has_inflight_loads: Returns whether prefetch loads are running on
            any of the given adapter indices. When set, stores are cut from
            the queue, limited per adapter by its StoreWindow, and yield to
            loads (see ``_submit_queued``); ``None`` sends whole groups.
    """

    # Singleton dispatch for ``lmcache_mp.num_inflight_l2_stores``: tests may
    # construct multiple controllers but the OTel SDK only honors the first
    # gauge registration, so the callback reads from the most recently built
    # instance via ``_gauge_target``.
    _gauge_registered: bool = False
    _gauge_target: "StoreController | None" = None
    _gauge_targets: weakref.WeakValueDictionary[str, "StoreController"] = (
        weakref.WeakValueDictionary()
    )

    def __init__(
        self,
        l1_manager: L1ManagerInterface,
        l2_adapters: list[L2AdapterInterface],
        adapter_descriptors: list[L2AdapterDescriptor],
        policy: StorePolicy,
        eviction_config: EvictionConfig | None = None,
        has_inflight_loads: Callable[[Iterable[int]], bool] | None = None,
    ) -> None:
        self._l1_manager = l1_manager
        self._eviction_config = eviction_config
        self._has_inflight_loads = has_inflight_loads
        self._l2_adapters: dict[int, L2AdapterInterface] = {
            desc.index: adapter
            for desc, adapter in zip(adapter_descriptors, l2_adapters, strict=True)
        }
        self._adapter_descriptors: dict[int, L2AdapterDescriptor] = {
            desc.index: desc for desc in adapter_descriptors
        }
        self._policy = policy

        # Adapters that are being drained and will be removed after all
        # the in-flight operations are done.
        self._draining: dict[int, threading.Event] = {}

        # Control-plane queue for runtime add/remove, used by the internal
        # loop thread
        self._adapter_ops_lock = threading.Lock()
        self._pending_adapter_ops: list[AddAdapterOp | RemoveAdapterOp] = []
        self._adapter_ctrl_efd = create_event_notifier()

        self._listener = StoreListener()
        self._l1_manager.register_listener(self._listener)
        self._event_bus = get_event_bus()

        # (adapter_index, task_id) -> InFlightStoreTask
        # Composite key is needed because task IDs are only unique
        # within a single adapter, not across adapters.
        self._in_flight_tasks: dict[tuple[int, L2TaskId], InFlightStoreTask] = {}
        # Stored keys whose L1 deletion was refused because a reader held them.
        # Only the store loop thread changes these.
        self._deferred_l1_deletions: set[ObjectKey] = set()
        self._last_l1_deletion_retry = 0.0

        # Shadow counter for status reporting (updated in background loop)
        self._status_in_flight_count: int = 0

        # Same-shape key groups waiting for the budget.
        self._queued: deque[list[ObjectKey]] = deque()
        # The keys in ``_queued``, so deletions needn't scan the queue.
        self._queued_keys: set[ObjectKey] = set()
        # Read-locked keys still counted against the budget -> (stores holding
        # it, physical L1 size). A key stored to several adapters counts once.
        self._locked_objects: dict[ObjectKey, tuple[int, int]] = {}
        self._in_flight_bytes: int = 0
        self._read_ttl_seconds = l1_manager.config.read_ttl_seconds
        # In-flight tasks still counted against the budget -> when their read
        # locks lapse. Deadlines ascend in insertion order.
        self._budget_deadlines: OrderedDict[tuple[int, L2TaskId], float] = OrderedDict()
        # Adapter index -> its StoreWindow, used only while stores yield.
        self._windows: defaultdict[int, StoreWindow] = defaultdict(StoreWindow)

        StoreController._gauge_target = self
        StoreController._gauge_targets[l1_manager.config.tag] = self
        if not StoreController._gauge_registered:
            StoreController._gauge_registered = True
            register_gauge(
                "lmcache.l2_store",
                "lmcache_mp.num_inflight_l2_stores",
                "L2 store tasks currently executing, per adapter",
                lambda: [
                    observation
                    for c in list(StoreController._gauge_targets.values())
                    for observation in c.get_inflight_stores_observations()
                ],
            )
            register_gauge(
                "lmcache.l2_store",
                "lmcache_mp.l2_store_adapters",
                (
                    "Count of L2 adapters attached to the store controller, "
                    "tagged by ``state`` (active or draining)."
                ),
                lambda: [
                    (count, {**attrs, "l1_tag": tag})
                    for tag, c in list(StoreController._gauge_targets.items())
                    for count, attrs in c.get_adapter_state_observations()
                ],
            )

        # Map store eventfd -> adapter id for quick lookup in poll results
        self._efd_to_adapter_index: dict[int, int] = {}
        for adapter_id, adapter in self._l2_adapters.items():
            self._efd_to_adapter_index[adapter.get_store_event_fd()] = adapter_id

        self._stop_flag = threading.Event()
        self._thread = threading.Thread(
            target=self._store_loop,
            daemon=True,
        )

    def start(self) -> None:
        """Start the background store loop thread."""
        logger.info("Starting StoreController...")
        self._thread.start()

    def stop(self) -> None:
        """
        Signal the loop to stop, wait for the thread to join.

        Releases all in-flight read locks on shutdown so that
        L1 objects are not permanently locked.
        """
        self._stop_flag.set()
        # Wake up the poll loop so it can exit promptly
        self._listener.notify()
        self._thread.join()
        self._cleanup_in_flight_tasks()
        self._listener.close()
        self._adapter_ctrl_efd.close()
        if StoreController._gauge_targets.get(self._l1_manager.config.tag) is self:
            del StoreController._gauge_targets[self._l1_manager.config.tag]

    def wake(self) -> None:
        """Wake the store loop so held-back slices go out without waiting
        for the poll timeout. Safe from any thread; a no-op after stop()."""
        if not self._stop_flag.is_set():
            self._listener.notify()

    def report_status(self) -> dict:
        """Return a status dict for the store controller."""
        is_healthy = self._thread.is_alive()
        num_draining = len(self._draining)
        return {
            "is_healthy": is_healthy,
            "thread_alive": is_healthy,
            "pending_keys_count": self._listener.pending_count(),
            "in_flight_task_count": self._status_in_flight_count,
            "queued_keys_count": len(self._queued_keys),
            "num_l2_adapters": len(self._l2_adapters),
            "num_active_adapters": len(self._l2_adapters) - num_draining,
            "num_draining_adapters": num_draining,
            "deferred_l1_deletion_count": len(self._deferred_l1_deletions),
        }

    def add_adapter(
        self,
        adapter_id: int,
        adapter: L2AdapterInterface,
        descriptor: L2AdapterDescriptor,
    ) -> None:
        """Blocking function to add a new adapter into the store controller
        with the specified adapter ID and descriptor.

        Args:
            adapter_id: Stable id assigned by the StorageManager.
            adapter: The adapter instance to attach.
            descriptor: The adapter's descriptor (``descriptor.index`` must
                equal ``adapter_id``).

        Raises:
            RuntimeError: If the background loop did not apply the op in
                time (e.g. the loop is not running).
        """
        op = AddAdapterOp(
            adapter_id=adapter_id,
            adapter=adapter,
            descriptor=descriptor,
            done=threading.Event(),
        )
        with self._adapter_ops_lock:
            self._pending_adapter_ops.append(op)
        self._adapter_ctrl_efd.notify()
        if not op.done.wait(timeout=STORE_LOOP_POLL_TIMEOUT_MS / 1000 + 5.0):
            raise RuntimeError(
                f"StoreController did not attach adapter {adapter_id} in time"
            )

    def request_remove_adapter(self, adapter_id: int) -> threading.Event:
        """Non-blocking function to request the removal of a L2 adapter
        specified by the adapter ID.

        New store tasks stop routing to the adapter immediately; in-flight
        tasks are allowed to complete.

        Args:
            adapter_id: Stable id of the adapter to drain.

        Returns:
            An Event signaled when the adapter is fully drained.
        """
        op = RemoveAdapterOp(adapter_id=adapter_id, done=threading.Event())
        with self._adapter_ops_lock:
            self._pending_adapter_ops.append(op)
        self._adapter_ctrl_efd.notify()
        return op.done

    def get_adapter_state_observations(
        self,
    ) -> list[tuple[int | float, dict[str, object]]]:
        """``(count, {"state": ...})`` tuples for the ``lmcache_mp.l2_adapters``
        gauge. ``len()`` reads are GIL-atomic, safe from the OTel thread."""
        num_draining = len(self._draining)
        return [
            (len(self._l2_adapters) - num_draining, {"state": "active"}),
            (num_draining, {"state": "draining"}),
        ]

    def get_inflight_stores_observations(
        self,
    ) -> list[tuple[int | float, dict[str, object]]]:
        """Per-adapter ``(count, attributes)`` snapshot for the
        ``lmcache_mp.num_inflight_l2_stores`` gauge.

        ``dict.copy()`` is GIL-atomic in CPython, so reading from the
        OTel reader thread while the store loop mutates is safe; the
        snapshot may be one mutation stale, which is fine at the 10 s
        scrape cadence.
        """
        counts: dict[int, int] = defaultdict(int)
        for adapter_index, _ in self._in_flight_tasks.copy():
            counts[adapter_index] += 1
        observations: list[tuple[int | float, dict[str, object]]] = []
        for idx, count in counts.items():
            # A just-finalized adapter may be gone from the descriptor map
            # while a stale in-flight snapshot still references it; skip it
            # rather than KeyError on the OTel reader thread.
            desc = self._adapter_descriptors.get(idx)
            if desc is None:
                continue
            observations.append(
                (count, {"l2_name": desc.type_name, "adapter_index": idx})
            )
        return observations

    # Private methods

    def _store_loop(self) -> None:
        """
        Main event-driven loop running in a background thread.

        Uses select.poll() to wait on:
        - The StoreListener's eventfd (new keys from L1 writes).
        - Each L2 adapter's store eventfd (completed store tasks).

        Exits when the stop flag is set.
        """
        poller = select.poll()

        listener_efd = self._listener.get_event_fd()
        poller.register(listener_efd, select.POLLIN)
        poller.register(self._adapter_ctrl_efd.fileno(), select.POLLIN)

        for efd in self._efd_to_adapter_index:
            poller.register(efd, select.POLLIN)

        while not self._stop_flag.is_set():
            # First, apply runtime add/remove of the L2 adapters.
            self._apply_pending_adapter_ops(poller)

            ready = poller.poll(STORE_LOOP_POLL_TIMEOUT_MS)

            signaled_adapters: dict[StorePhase, set[int]] = {
                phase: set() for phase in StorePhase
            }
            for fd, events in ready:
                if not (events & select.POLLIN):
                    continue

                # Consume the notifier value
                try:
                    consume_fd(fd)
                except (OSError, BlockingIOError):
                    pass

                try:
                    if fd != listener_efd:
                        adapter_idx = self._efd_to_adapter_index.get(fd)
                        if adapter_idx is not None:
                            signaled_adapters[StorePhase.L2_STORE].add(adapter_idx)
                except Exception:
                    logger.exception(
                        "Unexpected error in store loop while processing fd %d",
                        fd,
                    )

            # Every round, not only on the listener fd: deletions don't
            # signal it.
            try:
                self._process_l1_changes()
            except Exception:
                logger.exception("Unexpected error processing L1 key changes")

            if any(signaled_adapters.values()):
                try:
                    self._drain_l2_store_completions(
                        signaled_adapters[StorePhase.L2_STORE]
                    )
                except Exception:
                    logger.exception("Unexpected error draining L2 store completions")
                for task_key, task in list(self._in_flight_tasks.items()):
                    try:
                        self._advance_request(task_key, task)
                    except Exception:
                        logger.exception(
                            "Unexpected error advancing in-flight store task "
                            "(adapter %d, task %d)",
                            task_key[0],
                            task_key[1],
                        )

            # Every round: lapsed read locks free budget without a signal.
            try:
                self._submit_queued()
            except Exception:
                logger.exception("Unexpected error submitting queued stores")

            # Finalize any draining adapter no longer have any in-flight
            # tasks.
            self._finalize_drained_adapters(poller)

            try:
                self._retry_deferred_l1_deletions()
            except Exception:
                logger.exception("Unexpected error retrying deferred L1 deletions")

    def _apply_pending_adapter_ops(self, poller: "select.poll") -> None:
        """Apply queued add/remove ops on the store loop thread."""
        with self._adapter_ops_lock:
            ops = self._pending_adapter_ops
            self._pending_adapter_ops = []
        for op in ops:
            if isinstance(op, AddAdapterOp):
                self._l2_adapters[op.adapter_id] = op.adapter
                self._adapter_descriptors[op.adapter_id] = op.descriptor
                efd = op.adapter.get_store_event_fd()
                self._efd_to_adapter_index[efd] = op.adapter_id
                poller.register(efd, select.POLLIN)
                logger.info("StoreController attached adapter %d", op.adapter_id)
                op.done.set()
            elif isinstance(op, RemoveAdapterOp):
                if op.adapter_id not in self._l2_adapters:
                    # Already gone (double remove); signal so the caller
                    # doesn't block.
                    op.done.set()
                    continue
                # Mark draining; routing skips it immediately. The adapter
                # stays registered so in-flight completions still process.
                self._draining[op.adapter_id] = op.done
                logger.info(
                    "StoreController draining adapter %d (no new stores routed)",
                    op.adapter_id,
                )

    def _adapter_in_use(self, adapter_id: int) -> bool:
        """True if any in-flight store task targets ``adapter_id``."""
        for task_adapter_id, _ in self._in_flight_tasks:
            if task_adapter_id == adapter_id:
                return True
        return False

    def _finalize_drained_adapters(self, poller: "select.poll") -> None:
        """Detach draining adapters that no longer have in-flight tasks."""
        for adapter_id in list(self._draining):
            if self._adapter_in_use(adapter_id):
                continue
            adapter = self._l2_adapters.pop(adapter_id)
            self._adapter_descriptors.pop(adapter_id, None)
            efd = adapter.get_store_event_fd()
            self._efd_to_adapter_index.pop(efd, None)
            try:
                poller.unregister(efd)
            except (KeyError, OSError):
                pass
            done = self._draining.pop(adapter_id)
            self._windows.pop(adapter_id, None)
            logger.info("StoreController detached adapter %d", adapter_id)
            done.set()

    def _process_l1_changes(self) -> None:
        """Drop keys deleted from L1 from the queue, then queue the newly
        written keys, so the queue only holds keys still in L1."""
        written, deleted = self._listener.pop_pending_changes()
        gone = self._queued_keys.intersection(deleted)
        if gone:
            self._queued_keys -= gone
            queued: deque[list[ObjectKey]] = deque()
            for group in self._queued:
                kept = [key for key in group if key not in gone]
                if kept:
                    queued.append(kept)
            self._queued = queued
            # These keys never reach L2. Report them as the reserve_read
            # failure they would have hit when submitted.
            self._event_bus.publish(
                Event(
                    event_type=EventType.L1_READ_FAILED,
                    metadata={
                        "during": "l2_store",
                        "reason": "not_found",
                        "keys": list(gone),
                    },
                )
            )
        if written:
            self._process_new_keys(written)

    def _process_new_keys(self, keys: list[ObjectKey]) -> None:
        """
        Queue a batch of newly written keys, one group per shape, then
        submit what the budget allows (see ``_submit_queued``). Keys marked
        L1-only (see :func:`is_l1_only`) are never queued, so no policy
        stores them to L2.

        Args:
            keys (list[ObjectKey]): Keys that finished writing to L1.
        """

        # A rewritten key is deleted again once its own store finishes.
        self._deferred_l1_deletions.difference_update(keys)
        # Lookups read unfull-chunk tails from L1 only, so an L2 copy would
        # never be read (#6747).
        keys = [key for key in keys if not is_l1_only(key)]
        for group in _group_keys_by_shape(keys).values():
            self._queued.append(group)
            self._queued_keys.update(group)
        self._submit_queued()

    def _submit_queued(self) -> None:
        """Submit queued groups, oldest first, while under the budget. Keys
        deleted since the last round are skipped by ``reserve_read``.

        With ``has_inflight_loads`` set, a store goes out only while every
        active adapter has fewer stores in flight than it allows; as with the
        budget, a store stops counting once its read locks lapse. While at
        most ``STORE_YIELD_MAX_QUEUED_KEYS`` keys wait, an adapter allows what
        its StoreWindow allows, and each store takes ``STORE_SLICE_MAX_KEYS``
        keys and waits for prefetch loads to finish. Past that, stores take up
        to ``STORE_CATCH_UP_MAX_KEYS`` same-shape keys and go out anyway, and
        every ``STORE_CATCH_UP_STEP_KEYS`` more queued keys allow one more in
        flight, or the window if that is larger."""
        try:
            self._submit_queued_until_blocked()
        finally:
            self._mark_idle_windows()

    def _mark_idle_windows(self) -> None:
        """Mark the StoreWindow of every active adapter with no store in
        flight as idle."""
        if self._has_inflight_loads is None:
            return
        in_flight = Counter(idx for idx, _ in self._budget_deadlines)
        for idx in self._l2_adapters:
            if idx not in self._draining and in_flight[idx] == 0:
                self._windows[idx].mark_idle()

    def _submit_queued_until_blocked(self) -> None:
        """The loop of ``_submit_queued``."""
        self._release_lapsed_budget()
        has_inflight_loads = self._has_inflight_loads
        while self._queued and not self._over_budget():
            if has_inflight_loads is None:
                keys = self._queued.popleft()
            else:
                queued = len(self._queued_keys)
                excess = max(0, queued - STORE_YIELD_MAX_QUEUED_KEYS)
                catch_up = 1 + excess // STORE_CATCH_UP_STEP_KEYS
                active = {idx for idx in self._l2_adapters if idx not in self._draining}
                in_flight = Counter(idx for idx, _ in self._budget_deadlines)
                if any(
                    in_flight[idx]
                    >= max(catch_up, self._windows[idx].slices_allowed(in_flight[idx]))
                    for idx in active
                ):
                    return
                if queued > STORE_YIELD_MAX_QUEUED_KEYS:
                    keys = self._pop_queued(STORE_CATCH_UP_MAX_KEYS)
                elif has_inflight_loads(active):
                    return
                else:
                    keys = self._pop_queued(STORE_SLICE_MAX_KEYS)
            self._queued_keys.difference_update(keys)
            self._submit_store_for_single_shape(keys)

    def _pop_queued(self, limit: int) -> list[ObjectKey]:
        """Pop up to ``limit`` keys from the front of the queue, merging
        following groups of the same shape."""
        shape = _store_shape(self._queued[0][0])
        keys: list[ObjectKey] = []
        while self._queued and len(keys) < limit:
            group = self._queued[0]
            if _store_shape(group[0]) != shape:
                break
            take = limit - len(keys)
            keys.extend(group[:take])
            if len(group) > take:
                self._queued[0] = group[take:]
            else:
                self._queued.popleft()
        return keys

    def _release_lapsed_budget(self) -> None:
        """Stop counting stores whose read locks have lapsed."""
        now = time.monotonic()
        while self._budget_deadlines:
            task_key, deadline = next(iter(self._budget_deadlines.items()))
            if deadline > now:
                break
            del self._budget_deadlines[task_key]
            self._release_budget(self._in_flight_tasks[task_key])

    def _release_budget(self, task: InFlightStoreTask) -> None:
        """Stop counting ``task``'s read-locked objects against the budget."""
        for key in task.read_locked_keys:
            holders, size = self._locked_objects.pop(key)
            if holders > 1:
                self._locked_objects[key] = (holders - 1, size)
            else:
                self._in_flight_bytes -= size

    def _over_budget(self) -> bool:
        """Whether in-flight stores already read-lock the whole budget."""
        cfg = self._eviction_config
        if cfg is None or cfg.eviction_policy == "noop" or self._in_flight_bytes == 0:
            # Nothing in flight: let one group go even if it alone is larger.
            return False
        _, total_bytes = self._l1_manager.get_memory_usage()
        budget = total_bytes * cfg.trigger_watermark * (1 - cfg.eviction_ratio)
        return self._in_flight_bytes >= budget

    def _submit_store_for_single_shape(self, keys: list[ObjectKey]) -> None:
        """Submit ``keys`` (all same shape) to their target adapters."""
        # Only route to adapters that are live (not draining). Descriptors
        # for draining adapters are kept for in-flight completion handling
        # but excluded here so no new task targets them.
        routing_descriptors = [
            desc
            for adapter_id, desc in self._adapter_descriptors.items()
            if adapter_id not in self._draining
        ]
        plan = self._policy.select_store_targets(keys, routing_descriptors)

        l1_mgr = self._l1_manager

        for adapter_index, target_keys in plan.items():
            if not target_keys:
                continue

            if adapter_index not in self._l2_adapters:
                logger.error(
                    "StorePolicy returned invalid adapter id %d "
                    "(not among attached adapters). Skipping.",
                    adapter_index,
                )
                continue

            # Reserve read to get MemoryObj references and hold read locks
            read_results = l1_mgr.reserve_read(target_keys)

            successful_keys = []
            successful_objs = []
            not_found_keys: list[ObjectKey] = []
            write_locked_keys: list[ObjectKey] = []
            for key in target_keys:
                result = read_results.get(key)
                if result is None:
                    continue
                err, obj = result
                if err != L1Error.SUCCESS or obj is None:
                    if err == L1Error.KEY_NOT_EXIST:
                        not_found_keys.append(key)
                    elif err == L1Error.KEY_NOT_READABLE:
                        write_locked_keys.append(key)
                    logger.debug(
                        "Skipping key %s for L2 store (adapter %d): %s",
                        key,
                        adapter_index,
                        err,
                    )
                    continue
                successful_keys.append(key)
                successful_objs.append(obj)

            # L1 read-failure anomaly reporting: target_keys come from an
            # L1_WRITE_FINISHED notification, so failing to reserve_read them
            # immediately after means an unexpected eviction or lock race.
            if not_found_keys:
                self._event_bus.publish(
                    Event(
                        event_type=EventType.L1_READ_FAILED,
                        metadata={
                            "during": "l2_store",
                            "reason": "not_found",
                            "keys": not_found_keys,
                        },
                    )
                )
            if write_locked_keys:
                self._event_bus.publish(
                    Event(
                        event_type=EventType.L1_READ_FAILED,
                        metadata={
                            "during": "l2_store",
                            "reason": "write_locked",
                            "keys": write_locked_keys,
                        },
                    )
                )

            if not successful_keys:
                continue

            adapter = self._l2_adapters[adapter_index]
            try:
                task_id = adapter.submit_store_task(successful_keys, successful_objs)
            except Exception:
                logger.exception(
                    "Failed to submit store task to adapter %d for %d keys.",
                    adapter_index,
                    len(successful_keys),
                )
                l1_mgr.finish_read(successful_keys)
                continue

            # All objects for a single store task share one layout (L1
            # allocates uniform MemoryObjs per chunk), so total bytes is
            # size * count — avoids summing N identical values.
            total_bytes = successful_objs[0].get_size() * len(successful_objs)
            now = time.monotonic()
            sent_in_flight: int | None = None
            if (
                self._has_inflight_loads is not None
                and len(successful_keys) == STORE_SLICE_MAX_KEYS
            ):
                sent_in_flight = 1 + sum(
                    1
                    for idx, tid in self._budget_deadlines
                    if idx == adapter_index
                    and len(self._in_flight_tasks[(idx, tid)].keys)
                    == STORE_SLICE_MAX_KEYS
                )
            self._in_flight_tasks[(adapter_index, task_id)] = InFlightStoreTask(
                adapter_index=adapter_index,
                keys=successful_keys,
                read_locked_keys=list(successful_keys),
                submitted_at=now,
                submitted_bytes=total_bytes,
                sent_in_flight=sent_in_flight,
            )
            self._budget_deadlines[(adapter_index, task_id)] = (
                now + self._read_ttl_seconds
            )
            self._status_in_flight_count += 1
            for key, obj in zip(successful_keys, successful_objs, strict=True):
                holders, size = self._locked_objects.get(key, (0, 0))
                if holders == 0:
                    size = obj.get_physical_size()
                    self._in_flight_bytes += size
                self._locked_objects[key] = (holders + 1, size)

            self._event_bus.publish(
                Event(
                    event_type=EventType.L2_STORE_SUBMITTED,
                    metadata={
                        "adapter_index": adapter_index,
                        "task_id": task_id,
                        "l2_name": self._adapter_descriptors[adapter_index].type_name,
                        "key_count": len(successful_keys),
                        "total_bytes": total_bytes,
                        "key_count_per_salt": Counter(
                            k.cache_salt for k in successful_keys
                        ),
                    },
                )
            )

            logger.debug(
                "Submitted store task %d to adapter %d with %d keys.",
                task_id,
                adapter_index,
                len(successful_keys),
            )

    def _drain_l2_store_completions(self, signaled_adapters: set[int]) -> None:
        """Deposit each signaled adapter's L2 outcomes onto their in-flight
        tasks, to be consumed by ``_advance_request``."""
        for adapter_index in signaled_adapters:
            adapter = self._l2_adapters[adapter_index]
            completed = adapter.pop_completed_store_tasks()
            for task_id, result in completed.items():
                task = self._in_flight_tasks.get((adapter_index, task_id))
                if task is None:
                    logger.warning(
                        "Completed store task %d (adapter %d) not found in tracking.",
                        task_id,
                        adapter_index,
                    )
                    continue
                task.l2_store_result = result.is_successful()
                task.l2_bytes_transferred = result.bytes_transferred()

    def _advance_request(
        self,
        task_key: tuple[int, L2TaskId],
        task: InFlightStoreTask,
    ) -> None:
        """State-transition dispatcher. Delegate to ``_finalize_store``
        once the L2 outcome has been recorded by
        ``_drain_l2_store_completions``."""
        if task.l2_store_result is None:
            return
        self._finalize_store(task_key, task)

    def _finalize_store(
        self,
        task_key: tuple[int, L2TaskId],
        task: InFlightStoreTask,
    ) -> None:
        """Release read locks, publish completion, apply policy L1 deletions
        on success, and remove the tracking entry."""
        adapter_index, task_id = task_key
        l1_mgr = self._l1_manager
        success = task.l2_store_result

        l1_mgr.finish_read(task.read_locked_keys)
        in_budget = self._budget_deadlines.pop(task_key, None) is not None
        if in_budget:
            self._release_budget(task)
        if self._has_inflight_loads is not None:
            window = self._windows[adapter_index]
            if success and in_budget and task.sent_in_flight is not None:
                window.on_slice_done(
                    time.monotonic() - task.submitted_at,
                    task.submitted_bytes,
                    task.sent_in_flight,
                )
            window.on_store_done()
        del self._in_flight_tasks[task_key]
        self._status_in_flight_count -= 1

        l2_name = self._adapter_descriptors[adapter_index].type_name
        completion_meta: dict[str, object] = {
            "adapter_index": adapter_index,
            "task_id": task_id,
            "l2_name": l2_name,
            "bytes_transferred": task.l2_bytes_transferred,
        }
        if success:
            self._event_bus.publish(
                Event(
                    event_type=EventType.L2_STORE_COMPLETED,
                    metadata={
                        **completion_meta,
                        "succeeded_count": len(task.keys),
                        "failed_count": 0,
                        "key_count_per_salt": Counter(k.cache_salt for k in task.keys),
                    },
                )
            )
            logger.debug(
                "L2 store task %d completed: adapter %d, %d keys.",
                task_id,
                adapter_index,
                len(task.keys),
            )
            delete_keys = self._policy.select_l1_deletions(
                task.keys, self._adapter_descriptors[adapter_index]
            )
            if delete_keys:
                self._delete_from_l1(delete_keys)
        else:
            self._event_bus.publish(
                Event(
                    event_type=EventType.L2_STORE_COMPLETED,
                    metadata={
                        **completion_meta,
                        "succeeded_count": 0,
                        "failed_count": len(task.keys),
                    },
                )
            )
            logger.warning(
                "Store task %d to adapter %d failed for keys: %s",
                task_id,
                adapter_index,
                task.keys,
            )

    def _delete_from_l1(self, keys: list[ObjectKey]) -> None:
        """Delete ``keys`` from L1 and defer the ones a reader still holds."""
        for key, err in self._l1_manager.delete(keys).items():
            if err == L1Error.KEY_IS_LOCKED:
                self._deferred_l1_deletions.add(key)
            else:
                self._deferred_l1_deletions.discard(key)

    def _retry_deferred_l1_deletions(self) -> None:
        """Retry deferred L1 deletions at most once per poll interval."""
        if not self._deferred_l1_deletions:
            return
        now = time.monotonic()
        if now - self._last_l1_deletion_retry < STORE_LOOP_POLL_TIMEOUT_MS / 1000:
            return
        self._last_l1_deletion_retry = now
        self._delete_from_l1(list(self._deferred_l1_deletions))

    def _cleanup_in_flight_tasks(self) -> None:
        """
        Release all held read locks for any in-flight tasks that
        haven't completed, and drop the queued keys. Called during stop().
        """
        l1_mgr = self._l1_manager
        for (adapter_index, task_id), task in self._in_flight_tasks.items():
            logger.warning(
                "Cleaning up in-flight store task %d (adapter %d, %d keys).",
                task_id,
                adapter_index,
                len(task.read_locked_keys),
            )
            l1_mgr.finish_read(task.read_locked_keys)
        self._in_flight_tasks.clear()
        self._status_in_flight_count = 0
        self._locked_objects.clear()
        self._in_flight_bytes = 0
        self._budget_deadlines.clear()
        self._queued.clear()
        self._queued_keys.clear()
