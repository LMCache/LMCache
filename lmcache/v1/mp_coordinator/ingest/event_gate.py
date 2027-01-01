# SPDX-License-Identifier: Apache-2.0
"""Admission stage of the coordinator's cache-event ingest layer.

Every cache event the coordinator acts on enters through
:meth:`EventGate.ingest` or :meth:`EventGate.ingest_batches`, which own
the per-emitter stream cursor and decide what reaches the consumers
holding the state.

See ``docs/design/v1/mp_coordinator/ingest.md``.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import cast
import threading
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import Tier
from lmcache.v1.mp_coordinator.api import CacheEventBatch
from lmcache.v1.mp_coordinator.ingest.event_broadcaster import CacheEventBroadcaster
from lmcache.v1.mp_coordinator.metric_sources import (
    MetricSource,
    register_metric_source,
)
from lmcache.v1.mp_coordinator.persistence.durable_component import (
    DurableComponent,
    PersistenceType,
)
from lmcache.v1.mp_coordinator.persistence.quiesce import QuiesceLock

logger = init_logger(__name__)


class IngestResult(str, Enum):
    """Outcome of offering one batch to the gate; only ``ADMITTED``
    reaches the consumers."""

    ADMITTED = "admitted"
    DUPLICATE = "duplicate"
    STALE_INCARNATION = "stale_incarnation"


@dataclass(frozen=True)
class CacheEventIngestSummary:
    """Aggregate outcomes from ingesting one ordered list of batches.

    Attributes:
        applied: Batches admitted and broadcast to consumers.
        duplicates: Batches dropped because their sequence was already seen.
        stale: Batches dropped because their incarnation was outdated.
    """

    applied: int = 0
    duplicates: int = 0
    stale: int = 0


@dataclass(frozen=True)
class InstanceStreamStats:
    """The gate's cursor for one emitter stream.

    The loss counts cover the emitter's current incarnation, since this
    coordinator process began tracking it; they are not checkpointed.

    Attributes:
        incarnation: The emitter incarnation the cursor belongs to.
        last_seq: Highest ``seq`` admitted from that incarnation.
        gap_detected: The coordinator knows it is missing part of this
            emitter's slice: a batch skipped a ``seq`` or reported more
            dropped events. Cleared only when the slice is rebuilt (a new
            incarnation, or the emitter leaving).
        missing_batches: Batches that never arrived: the ``seq`` values
            skipped. The first batch of a stream the gate was not tracking
            counts none, since earlier batches were sent before it listened.
        events_dropped: Events the emitter reported dropping before they
            reached the coordinator (the increases of ``dropped_events``).
        seconds_since_last_event: Seconds since the gate last admitted a
            batch from this emitter, or since it restored the cursor from a
            checkpoint if none was admitted since.
        event_delivery_delay_seconds: For the last admitted batch, the
            emitter's send time (``ts``) to admission, measured across the
            two hosts' clocks; ``None`` until a batch carrying ``ts``
            arrives.
    """

    incarnation: int
    last_seq: int
    gap_detected: bool
    missing_batches: int = 0
    events_dropped: int = 0
    seconds_since_last_event: float = 0.0
    event_delivery_delay_seconds: float | None = None


@dataclass
class EventGateStats:
    """What the gate has seen from the emitters.

    The totals cover every emitter since this process started: unlike the
    per-stream counts they never reset when an emitter restarts or leaves,
    and they are not checkpointed.

    Attributes:
        batches_applied: Batches admitted and broadcast to the consumers.
        batches_duplicate: Batches dropped because their ``seq`` was seen.
        batches_stale: Batches dropped because their incarnation was older.
        batches_missing: Batches that never arrived (skipped ``seq``
            values in streams the gate was already tracking).
        events_dropped: Events the emitters reported dropping before they
            reached the coordinator.
        streams: Each tracked emitter's cursor, keyed by ``instance_id``.
    """

    batches_applied: int = 0
    batches_duplicate: int = 0
    batches_stale: int = 0
    batches_missing: int = 0
    events_dropped: int = 0
    streams: dict[str, InstanceStreamStats] = field(default_factory=dict)


@dataclass
class _StreamCursor:
    """Mutable form of :class:`InstanceStreamStats`.

    ``last_dropped_events`` is the ``dropped_events`` of the last admitted
    batch, or ``None`` until the gate knows it (a stream joined midway).
    ``last_admitted_monotonic`` is when the cursor last admitted a batch, or
    when it was created or restored.
    """

    incarnation: int
    last_seq: int = 0
    gap_detected: bool = False
    last_dropped_events: int | None = None
    missing_batches: int = 0
    events_dropped: int = 0
    last_admitted_monotonic: float = field(default_factory=time.monotonic)
    event_delivery_delay_seconds: float | None = None


class EventGate(DurableComponent, MetricSource):
    """Ordering and fencing gate in front of the cache-event consumers.

    Thread-safe: one lock guards the cursor map and is held across the
    broadcast, so an emitter's batches reach the consumers in admission
    order. Consumers must therefore not call back into the gate.

    Args:
        broadcaster: Fan-out for admitted batches.
        quiesce: Held across every mutating call, so whoever captures
            durable state never sees a half-applied batch.
    """

    def __init__(
        self, broadcaster: CacheEventBroadcaster, quiesce: QuiesceLock
    ) -> None:
        self._lock = threading.Lock()
        self._broadcaster = broadcaster
        self._cursors: dict[str, _StreamCursor] = {}
        self._departed: dict[str, int] = {}
        self._registered_incarnations: dict[str, int] = {}
        # Acquired outside self._lock on every mutating path, so a capture
        # and an ingest take the two locks in the same order.
        self._quiesce = quiesce
        # The totals; ``streams`` stays empty here and is filled from the
        # cursors when stats() takes a snapshot.
        self._stats = EventGateStats()
        register_metric_source(self)

    def ingest(self, batch: CacheEventBatch) -> IngestResult:
        """Offer one batch to the consumers, applying incarnation
        fencing, ``seq`` dedup, and loss detection.

        Args:
            batch: The batch to offer.

        Returns:
            Whether it was admitted (broadcast before returning), or why
            it was dropped.
        """
        with self._quiesce.applying(), self._lock:
            result = self._admit(batch)
            if result == IngestResult.ADMITTED:
                self._stats.batches_applied += 1
            elif result == IngestResult.DUPLICATE:
                self._stats.batches_duplicate += 1
            else:
                self._stats.batches_stale += 1
        return result

    def ingest_batches(self, batches: list[CacheEventBatch]) -> CacheEventIngestSummary:
        """Offer ``batches`` to the gate in list order.

        Args:
            batches: Event batches ordered by their source.

        Returns:
            Counts of admitted, duplicate, and stale batches.

        Raises:
            RuntimeError: If :meth:`ingest` returns an unknown outcome.
        """
        applied = 0
        duplicates = 0
        stale = 0
        for batch in batches:
            result = self.ingest(batch)
            if result == IngestResult.ADMITTED:
                applied += 1
            elif result == IngestResult.DUPLICATE:
                duplicates += 1
            elif result == IngestResult.STALE_INCARNATION:
                stale += 1
            else:
                raise RuntimeError(f"unknown cache-event ingest result: {result!r}")
        return CacheEventIngestSummary(
            applied=applied,
            duplicates=duplicates,
            stale=stale,
        )

    def drop_instance(self, instance_id: str, incarnation: int | None = None) -> bool:
        """Fence ``instance_id`` and forget its cursor, remembering its
        incarnation so late L1 batches from the departed process are dropped.

        For deregistration and heartbeat-timeout eviction. When ``incarnation``
        is supplied (process-originated shutdown) and is older than what the
        gate already knows for ``instance_id``, the call is ignored and returns
        ``False`` so a departing process cannot fence a newer replacement.

        Args:
            instance_id: The departing instance.
            incarnation: Optional incarnation of the departing process, or
                ``None`` for unconditional eviction/admin deregistration.

        Returns:
            ``True`` if the instance was fenced/dropped, ``False`` if
            ``incarnation`` was older than the gate's current incarnation.

        Raises:
            ValueError: If ``incarnation`` is negative.
        """
        if incarnation is not None and incarnation < 0:
            raise ValueError(f"incarnation must be >= 0 (got {incarnation})")
        with self._quiesce.applying(), self._lock:
            cursor = self._cursors.get(instance_id)
            departed = self._departed.get(instance_id)
            registered = self._registered_incarnations.get(instance_id)
            floor = max(
                (
                    v
                    for v in (
                        cursor.incarnation if cursor is not None else None,
                        departed,
                        registered,
                    )
                    if v is not None
                ),
                default=None,
            )
            if incarnation is not None and floor is not None and incarnation < floor:
                return False
            self._broadcaster.fence_instance(instance_id)
            self._cursors.pop(instance_id, None)
            dropped_incarnation = max(
                (v for v in (floor, incarnation) if v is not None),
                default=None,
            )
            if dropped_incarnation is not None:
                self._departed[instance_id] = dropped_incarnation
            return True

    def tracked_instances(self) -> set[str]:
        """Return instance ids with an active cursor or registered incarnation.

        Used at startup after checkpoint restore to identify instances that
        must re-register within ``instance_timeout`` or be evicted, including
        replacements checkpointed before emitting their first batch.
        """
        with self._lock:
            return set(self._cursors) | set(self._registered_incarnations)

    def readmit_instance(
        self, instance_id: str, incarnation: int | None = None
    ) -> bool:
        """Update the L1 fence for ``instance_id`` on (re-)registration.

        When ``incarnation`` is supplied:
        - A stale registration (older than the active cursor, last departed
          incarnation, or highest registered incarnation) is rejected and
          returns ``False``.
        - A same-incarnation re-registration (the live process reconnecting
          after being forgotten) lifts the departure fence so its stream can
          resume, while still fencing any older active cursor (such as one
          created by a late L2 batch).
        - A newer incarnation records the replacement floor while keeping any
          departure fence intact so late L1 batches from the departed process
          stay rejected, and immediately fences an older active cursor if the
          previous process has not yet departed.

        When ``incarnation`` is ``None`` (legacy callers that do not report a
        process incarnation), the departure fence is lifted unconditionally.

        Args:
            instance_id: The instance that registered.
            incarnation: The registering process's incarnation, or ``None`` for
                legacy callers.

        Returns:
            ``True`` if the registration was accepted, ``False`` if it carried
            a stale incarnation older than what the gate already knows for
            ``instance_id``.

        Raises:
            ValueError: If ``incarnation`` is negative.
        """
        if incarnation is not None and incarnation < 0:
            raise ValueError(f"incarnation must be >= 0 (got {incarnation})")
        with self._quiesce.applying(), self._lock:
            if incarnation is None:
                self._departed.pop(instance_id, None)
                self._registered_incarnations.pop(instance_id, None)
                return True

            cursor = self._cursors.get(instance_id)
            departed = self._departed.get(instance_id)
            registered = self._registered_incarnations.get(instance_id)
            floor = max(
                (
                    v
                    for v in (
                        cursor.incarnation if cursor is not None else None,
                        departed,
                        registered,
                    )
                    if v is not None
                ),
                default=None,
            )
            if floor is not None and incarnation < floor:
                return False

            self._registered_incarnations[instance_id] = incarnation
            if cursor is not None and incarnation > cursor.incarnation:
                self._broadcaster.fence_instance(instance_id)
                del self._cursors[instance_id]
                if departed is not None and incarnation == departed:
                    del self._departed[instance_id]
                else:
                    self._departed[instance_id] = (
                        cursor.incarnation
                        if departed is None
                        else max(departed, cursor.incarnation)
                    )
            elif departed is not None and incarnation == departed:
                del self._departed[instance_id]
            return True

    @property
    def name(self) -> str:
        """Name of the gate's section in a checkpoint."""
        return "stream_cursors"

    @property
    def persistence_type(self) -> PersistenceType:
        """Cursors describe the stream the placements came from, so they
        ride with the placements."""
        return PersistenceType.CHECKPOINT

    def capture(self) -> Mapping[str, object]:
        """Return the per-emitter cursors.

        Placements restored without these are unfenceable: fencing
        compares against a prior incarnation, and a gate with no cursor
        has nothing to compare, so a restarted server's stale L1 slice
        would be advertised forever.

        ``last_dropped_events`` rides along, so a restarted coordinator
        measures the next report against the last one instead of losing a
        whole report to re-learning it.

        Returns:
            ``{"cursors": {instance_id: (incarnation, last_seq,
            gap_detected, last_dropped_events)}}``; ``last_dropped_events`` is
            ``None`` when not yet known. When non-empty, ``departed`` and
            ``registered_incarnations`` are included so departure and
            replacement fences survive coordinator restarts.
        """
        with self._lock:
            state: dict[str, object] = {
                "cursors": {
                    instance_id: (
                        cursor.incarnation,
                        cursor.last_seq,
                        cursor.gap_detected,
                        cursor.last_dropped_events,
                    )
                    for instance_id, cursor in self._cursors.items()
                }
            }
            if self._departed:
                state["departed"] = dict(self._departed)
            if self._registered_incarnations:
                state["registered_incarnations"] = dict(self._registered_incarnations)
            return state

    def restore(self, state: Mapping[str, object]) -> None:
        """Load captured cursors and admission fences into an empty gate.

        Args:
            state: A :meth:`capture` value. Cursors captured before the
                ``last_dropped_events`` existed hold three fields; they
                restore with it unknown. Checkpoints without ``departed`` or
                ``registered_incarnations`` restore with empty fence maps.

        Raises:
            ValueError: If the gate already holds cursors or fences, or if
                any restored incarnation is negative.
            TypeError: If ``departed`` or ``registered_incarnations`` has an
                invalid shape or element type.
        """
        cursors = cast(
            "Mapping[str, tuple[int, int, bool] | tuple[int, int, bool, int | None]]",
            state["cursors"],
        )
        restored_cursors = {
            instance_id: _StreamCursor(
                incarnation=fields[0],
                last_seq=fields[1],
                gap_detected=fields[2],
                last_dropped_events=fields[3] if len(fields) > 3 else None,
            )
            for instance_id, fields in cursors.items()
        }
        restored_departed = self._parse_incarnation_map(
            state.get("departed"), "departed"
        )
        restored_registered = self._parse_incarnation_map(
            state.get("registered_incarnations"), "registered_incarnations"
        )
        with self._lock:
            if self._cursors or self._departed or self._registered_incarnations:
                raise ValueError(
                    "restore() requires a gate that has admitted nothing "
                    f"(holds {len(self._cursors)} cursors, "
                    f"{len(self._departed)} departed fences, "
                    f"{len(self._registered_incarnations)} registered incarnations)"
                )
            self._cursors.update(restored_cursors)
            self._departed.update(restored_departed)
            self._registered_incarnations.update(restored_registered)

    def stats(self) -> EventGateStats:
        """Return a snapshot of the totals and every emitter's cursor."""
        now = time.monotonic()
        with self._lock:
            return replace(
                self._stats,
                streams={
                    instance_id: InstanceStreamStats(
                        incarnation=cursor.incarnation,
                        last_seq=cursor.last_seq,
                        gap_detected=cursor.gap_detected,
                        missing_batches=cursor.missing_batches,
                        events_dropped=cursor.events_dropped,
                        seconds_since_last_event=now - cursor.last_admitted_monotonic,
                        event_delivery_delay_seconds=(
                            cursor.event_delivery_delay_seconds
                        ),
                    )
                    for instance_id, cursor in self._cursors.items()
                },
            )

    # -- Internals ------------------------------------------------------------

    def _admit(self, batch: CacheEventBatch) -> IngestResult:
        """Decide ``batch``'s fate and, if admitted, account its loss and
        broadcast it. Call holding the quiesce and ``self._lock``."""
        registered = self._registered_incarnations.get(batch.instance_id)
        if registered is not None and batch.incarnation < registered:
            if batch.tier == Tier.L1:
                return IngestResult.STALE_INCARNATION
        departed = self._departed.get(batch.instance_id)
        if departed is not None:
            if batch.incarnation > departed and (
                registered is None or batch.incarnation >= registered
            ):
                del self._departed[batch.instance_id]
            elif batch.tier == Tier.L1:
                return IngestResult.STALE_INCARNATION
        cursor = self._cursors.get(batch.instance_id)
        # Loss is measured only from a known starting point: a stream the
        # gate already tracks, including across a restart.
        tracked = cursor is not None
        if cursor is not None:
            if batch.incarnation < cursor.incarnation:
                return IngestResult.STALE_INCARNATION
            if batch.incarnation > cursor.incarnation:
                # Restart: the emitter's memory is empty, so the L1
                # facts its previous incarnation reported are void.
                self._broadcaster.fence_instance(batch.instance_id)
                cursor = None
            elif batch.seq <= cursor.last_seq:
                return IngestResult.DUPLICATE
        if cursor is None:
            cursor = _StreamCursor(
                incarnation=batch.incarnation,
                # A new incarnation, or a stream seen from its first batch,
                # has dropped nothing yet; one joined midway has an unknown
                # history, so its first report is only remembered.
                last_dropped_events=0 if tracked or batch.seq == 1 else None,
            )
            self._cursors[batch.instance_id] = cursor

        skipped = batch.seq - cursor.last_seq - 1
        if skipped > 0:
            self._mark_gap(
                cursor,
                batch,
                f"seq jumped {cursor.last_seq} -> {batch.seq}",
            )
            if tracked:
                cursor.missing_batches += skipped
                self._stats.batches_missing += skipped
        if cursor.last_dropped_events is not None:
            dropped = batch.dropped_events - cursor.last_dropped_events
            if dropped > 0:
                self._mark_gap(
                    cursor, batch, f"emitter reported {dropped} dropped events"
                )
                cursor.events_dropped += dropped
                self._stats.events_dropped += dropped
        cursor.last_dropped_events = batch.dropped_events
        cursor.last_seq = batch.seq
        cursor.last_admitted_monotonic = time.monotonic()
        if batch.ts > 0:
            cursor.event_delivery_delay_seconds = time.time() - batch.ts
        self._broadcaster.broadcast(batch)
        return IngestResult.ADMITTED

    @staticmethod
    def _parse_incarnation_map(raw: object, field_name: str) -> dict[str, int]:
        """Validate an optional ``{instance_id: incarnation}`` checkpoint map."""
        if raw is None:
            return {}
        if not isinstance(raw, Mapping):
            raise TypeError(f"{field_name} must be a mapping, got {type(raw).__name__}")
        parsed: dict[str, int] = {}
        for instance_id, incarnation in raw.items():
            if not isinstance(instance_id, str):
                raise TypeError(
                    f"{field_name} keys must be str, got {type(instance_id).__name__}"
                )
            if isinstance(incarnation, bool) or not isinstance(incarnation, int):
                raise TypeError(
                    f"{field_name}[{instance_id!r}] must be int, "
                    f"got {type(incarnation).__name__}"
                )
            if incarnation < 0:
                raise ValueError(
                    f"{field_name}[{instance_id!r}] must be >= 0 (got {incarnation})"
                )
            parsed[instance_id] = incarnation
        return parsed

    @staticmethod
    def _mark_gap(cursor: _StreamCursor, batch: CacheEventBatch, reason: str) -> None:
        """Flag ``cursor``'s slice incomplete, warning the first time."""
        if cursor.gap_detected:
            return
        cursor.gap_detected = True
        logger.warning(
            "Event loss for instance %s (incarnation %d): %s; slice needs replay",
            batch.instance_id,
            batch.incarnation,
            reason,
        )
