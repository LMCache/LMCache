# SPDX-License-Identifier: Apache-2.0
"""MP-server-side cache-event emission for the coordinator key directory.

A :class:`CacheEventSubscriber` on the observability event bus turns the
storage layer's L1/L2 key events (plus the store path's token-binding
events) into ordered :class:`CacheEventBatch`
lists and delivers them through a :class:`CacheEventSink` — the
transport seam (direct HTTP or Kafka). Mapping and batching run on the
bus's drain thread; delivery runs asynchronously on the sink's own
sender thread (a dedicated daemon thread for HTTP, the producer thread
for Kafka). See ``docs/design/v1/mp_coordinator/cache_events.md``.
"""

# Standard
from abc import ABC, abstractmethod
from collections import OrderedDict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING
import functools
import math
import threading
import time

# Third Party
import httpx

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import CapacitySnapshot, L1BackendType, ObjectKey, Tier
from lmcache.v1.distributed.internal_api import L1ObjectMeta
from lmcache.v1.mp_coordinator.api import (
    UNKNOWN_TOKEN_OFFSET,
    CacheEventBatch,
    CacheEventEntry,
    CacheEventType,
)
from lmcache.v1.mp_coordinator.schemas import CacheEventsRequest
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventCallback, EventSubscriber
from lmcache.v1.mp_observability.trace.lifecycle import get_active_trace_recorder
from lmcache.v1.mp_observability.trace.recorder import EventsTraceRecorder
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    HTTPFrontendConfig,
    KafkaCacheEventSinkConfig,
    MPServerConfig,
)

if TYPE_CHECKING:
    # Third Party
    from confluent_kafka import KafkaError, Message

logger = init_logger(__name__)

_DEFAULT_FLUSH_INTERVAL = 1.0

# Max cache events (entries) HttpCacheEventSink queues while the coordinator is
# slow or unreachable. Counted in entries, not flushes, so the stall it absorbs
# depends on the event rate and not on the flush interval.
_HTTP_MAX_QUEUED_ENTRIES = 16384
# Seconds between attempts to deliver one flush.
_HTTP_RETRY_INTERVAL = 1.0
# Seconds after which a failing flush is dropped, so one the coordinator never
# accepts cannot block the ones behind it forever.
_HTTP_RETRY_WINDOW = 30.0

# Seconds closing the Kafka sink waits for queued records.
_KAFKA_SHUTDOWN_FLUSH_TIMEOUT = 10.0
# Kafka producer buffer cap in KiB (64 MiB).
_KAFKA_MAX_BUFFER_KBYTES = 64 * 1024

# Token-binding cache bound: covers the window between a chunk's
# token-binding event and its last (async L2) store event.
_TOKEN_BINDING_CACHE_SIZE = 65536


class CacheEventPublishError(Exception):
    """A sink failed to deliver a list of cache-event batches."""


class CacheEventSink(ABC):
    """Transport seam for delivering cache-event batches to the directory.

    Successful calls preserve batch order within and across
    :meth:`publish` calls. Retrying an uncertain call is safe because the
    gate deduplicates sequence numbers. Dropping a failed call consumes
    sequence numbers and exposes a gap; a non-durable source such as HTTP
    cannot repair it.
    """

    @abstractmethod
    def publish(self, batches: list[CacheEventBatch]) -> None:
        """Accept ``batches`` for delivery to the directory, in list order.

        A sink may deliver after returning; it then counts a later failure in
        :attr:`dropped_events` instead of raising.

        Args:
            batches: The batches to deliver.

        Raises:
            CacheEventPublishError: If the batches were not accepted. Retrying
                is safe; dropping may leave the coordinator's view stale. Replay
                can repair only events already retained by a durable source.
        """
        raise NotImplementedError

    @property
    def dropped_events(self) -> int:
        """Return the cache events (entries) this sink has dropped so far.

        The subscriber stamps it on every batch it builds, so the
        coordinator learns how much was lost from the first batch built after
        the loss. A sink that never drops reports ``0``.
        """
        return 0

    def close(self) -> None:  # noqa: B027
        """Release transport resources. Called once at shutdown."""
        pass


class HttpCacheEventSink(CacheEventSink):
    """Sink that POSTs batches to the coordinator's ``/events`` asynchronously.

    :meth:`publish` enqueues flushes onto a bounded FIFO queue drained by a
    single daemon sender thread, so a slow or unresponsive coordinator never
    stalls the event bus's drain thread. When the queue is full or the sink is
    closed, :meth:`publish` drops the incoming batches, counts their entries
    in :attr:`dropped_events`, and raises :class:`CacheEventPublishError`.

    Order is preserved across flushes: a flush that fails transiently (no
    answer, or a 5xx) is re-sent for up to 30 seconds before the next one goes
    out. The entries of one that is rejected or runs out of time are logged
    and counted in :attr:`dropped_events`; its capacity declaration is still
    re-sent until it gets through, because nothing else would repeat it.

    Args:
        coordinator_url: Coordinator base URL.
        timeout: Per-request timeout in seconds.
        api_key_files: MP server key files, used to authenticate to the
            coordinator.
    """

    def __init__(
        self,
        coordinator_url: str,
        timeout: float = 2.0,
        api_key_files: Sequence[str] = (),
    ) -> None:
        # First Party
        from lmcache.v1.transport.auth import (
            request_client_auth_headers,
        )

        self._base_url = coordinator_url.rstrip("/")
        self._timeout = timeout
        self._client = httpx.Client(
            timeout=timeout,
            headers=request_client_auth_headers(api_key_files),
        )
        self._cond = threading.Condition()
        self._queue: deque[list[CacheEventBatch]] = deque()
        self._queued_entries = 0
        self._dropped_events = 0
        self._closed = False
        self._stop_deadline = 0.0
        self._thread = threading.Thread(
            target=self._send_loop, daemon=True, name="HttpCacheEventSink"
        )
        self._thread.start()

    def publish(self, batches: list[CacheEventBatch]) -> None:
        """Enqueue ``batches`` for ordered ``POST /events`` delivery.

        Args:
            batches: The batches to deliver.

        Raises:
            CacheEventPublishError: If the sink is already closed or its
                bounded queue is full.
        """
        entries = _entry_count(batches)
        with self._cond:
            if self._closed:
                self._dropped_events += entries
                raise CacheEventPublishError(
                    f"HTTP cache-event sink for {self._base_url} is closed; "
                    f"dropping {len(batches)} cache-event batches"
                )
            # A flush over the bound on its own is still taken when nothing waits.
            if self._queue and (
                self._queued_entries + entries > _HTTP_MAX_QUEUED_ENTRIES
            ):
                self._dropped_events += entries
                raise CacheEventPublishError(
                    f"HTTP cache-event queue full ({self._queued_entries} entries) "
                    f"for {self._base_url}; dropping {len(batches)} "
                    "cache-event batches"
                )
            self._queue.append(batches)
            self._queued_entries += entries
            self._cond.notify()

    @property
    def dropped_events(self) -> int:
        """Return the entries of every flush given up on so far."""
        with self._cond:
            return self._dropped_events

    def close(self) -> None:
        """Stop accepting flushes and try each queued one a last time.

        Flushes not started within ``timeout`` seconds are dropped. The
        deadline is checked between requests, so one already in flight may
        finish after it; the wait is at most ``2 * timeout + 1.0`` seconds.
        """
        with self._cond:
            self._closed = True
            self._stop_deadline = time.monotonic() + self._timeout
            self._cond.notify_all()
        self._thread.join(timeout=self._timeout * 2 + 1.0)
        if self._thread.is_alive():
            logger.warning(
                "HTTP cache-event sender for %s is still in a request at shutdown",
                self._base_url,
            )

    def _send_loop(self) -> None:
        """Deliver queued flushes in FIFO order until closed and drained."""
        with self._client:
            while True:
                with self._cond:
                    self._cond.wait_for(lambda: self._queue or self._closed)
                    if not self._queue:
                        return
                    if self._closed and time.monotonic() >= self._stop_deadline:
                        self._dropped_events += self._queued_entries
                        logger.warning(
                            "Dropped %d queued cache-event flushes (%d entries) "
                            "for %s at shutdown",
                            len(self._queue),
                            self._queued_entries,
                            self._base_url,
                        )
                        self._queue.clear()
                        return
                    batches = self._queue.popleft()
                    self._queued_entries -= _entry_count(batches)
                self._deliver(batches)

    def _deliver(self, batches: list[CacheEventBatch]) -> None:
        """Send one flush, retrying transient failures.

        If they persist, or the coordinator rejects the flush, only its
        capacity declaration is kept and retried until the sink closes. A
        retry re-sends the same ``seq`` numbers, so the gate discards whatever
        an earlier attempt already applied.
        """
        give_up_at = time.monotonic() + _HTTP_RETRY_WINDOW
        while True:
            try:
                self._post(batches)
                return
            except httpx.HTTPError as e:
                transient = isinstance(e, httpx.TransportError) or (
                    isinstance(e, httpx.HTTPStatusError) and e.response.is_server_error
                )
                with self._cond:
                    if self._closed:
                        kept = []
                    elif transient and time.monotonic() < give_up_at:
                        kept = batches
                    else:
                        kept = [
                            batch
                            for batch in batches
                            if batch.event_type == CacheEventType.CONFIG
                        ]
                    # A timed-out request the coordinator still applied is
                    # counted too: the sink cannot tell, so this is an upper
                    # bound.
                    dropped = _entry_count(batches) - _entry_count(kept)
                    self._dropped_events += dropped
                logger.warning(
                    "Failed to send %d cache-event batches to %s "
                    "(%d entries dropped, %d batches to retry): %s",
                    len(batches),
                    self._base_url,
                    dropped,
                    len(kept),
                    e,
                )
                if not kept:
                    return
                batches = kept
            except Exception:
                # Thread boundary: one bad flush must not end delivery.
                with self._cond:
                    self._dropped_events += _entry_count(batches)
                logger.exception(
                    "Unexpected error sending %d cache-event batches to %s; dropped",
                    len(batches),
                    self._base_url,
                )
                return
            with self._cond:
                self._cond.wait_for(lambda: self._closed, timeout=_HTTP_RETRY_INTERVAL)

    def _post(self, batches: list[CacheEventBatch]) -> None:
        """POST one flush.

        Raises:
            httpx.HTTPError: If the request failed or the answer was not 2xx.
        """
        body = CacheEventsRequest(batches=batches)
        resp = self._client.post(
            f"{self._base_url}/events",
            json=body.model_dump(mode="json"),
        )
        resp.raise_for_status()


class KafkaCacheEventSink(CacheEventSink):
    """Sink that publishes cache-event batches as keyed Kafka records.

    Each :class:`CacheEventBatch` becomes one JSON record keyed by
    ``instance_id``. Kafka therefore assigns every batch from one emitter to
    the same partition, preserving the per-instance order required by the
    coordinator.

    :meth:`publish` does not wait for the broker; the producer retries in
    order for up to ``delivery_timeout``. A record that does not fit the
    buffer or is never delivered is dropped and counted, leaving a seq gap.

    ``confluent-kafka`` is the optional ``lmcache[kafka]`` extra and is
    imported only here, so deployments on the HTTP transport never load it.

    Args:
        config: Validated Kafka connection and delivery settings.

    Raises:
        ImportError: If ``confluent-kafka`` is not installed.
    """

    def __init__(self, config: KafkaCacheEventSinkConfig) -> None:
        try:
            # Third Party
            from confluent_kafka import KafkaException, Producer
        except ImportError as e:
            raise ImportError(
                "The kafka cache-event transport needs confluent-kafka: "
                "pip install 'lmcache[kafka]'"
            ) from e
        self._kafka_exception: type[Exception] = KafkaException
        self._topic = config.topic
        self._dropped_batches = 0
        self._dropped_events = 0
        self._producer = Producer(
            {
                "bootstrap.servers": config.bootstrap_servers,
                "client.id": "lmcache-cache-events",
                "enable.idempotence": True,
                "acks": "all",
                "message.timeout.ms": math.ceil(config.delivery_timeout * 1000),
                "queue.buffering.max.kbytes": _KAFKA_MAX_BUFFER_KBYTES,
            }
        )

    @property
    def dropped_batches(self) -> int:
        """Return how many batches were dropped so far."""
        return self._dropped_batches

    @property
    def dropped_events(self) -> int:
        """Return the entries of every refused or undelivered batch so far."""
        return self._dropped_events

    def publish(self, batches: list[CacheEventBatch]) -> None:
        """Queue batches in list order without waiting for the broker.

        Args:
            batches: Batches to publish. Each becomes one keyed Kafka record.

        Raises:
            CacheEventPublishError: If the producer refused a batch; it and
                the rest of the list are dropped.
        """
        for queued, batch in enumerate(batches):
            payload = CacheEventsRequest(batches=[batch]).model_dump_json().encode()
            try:
                self._producer.produce(
                    topic=self._topic,
                    key=batch.instance_id.encode(),
                    value=payload,
                    on_delivery=functools.partial(
                        self._on_delivery, len(batch.entries)
                    ),
                )
            except (BufferError, self._kafka_exception) as e:
                dropped = len(batches) - queued
                self._dropped_batches += dropped
                self._dropped_events += _entry_count(batches[queued:])
                raise CacheEventPublishError(
                    f"Kafka producer refused {dropped} of {len(batches)} "
                    f"cache-event batches for topic {self._topic!r}: {e}"
                ) from e
            finally:
                self._producer.poll(0)

    def close(self) -> None:
        """Flush queued records, waiting at most 10 seconds."""
        try:
            remaining = self._producer.flush(_KAFKA_SHUTDOWN_FLUSH_TIMEOUT)
        except self._kafka_exception as e:
            logger.warning(
                "Failed to flush Kafka cache-event producer during shutdown: %s",
                e,
            )
            return
        if remaining:
            logger.warning(
                "%d Kafka cache-event record(s) remained queued at shutdown",
                remaining,
            )

    def _on_delivery(
        self, entry_count: int, error: "KafkaError | None", message: "Message"
    ) -> None:
        """Count and log a record the producer gave up on.

        Args:
            entry_count: Cache events the record's batch carries.
            error: Why delivery failed, or ``None`` on success.
            message: The reported record.
        """
        if error is None:
            return
        self._dropped_batches += 1
        self._dropped_events += entry_count
        logger.warning(
            "Kafka did not deliver a cache-event record for instance %r "
            "(%d dropped so far): %s",
            message.key(),
            self._dropped_batches,
            error,
        )


#: ``Record.qualname`` of one cache-event batch in an ``events``-level trace.
#: ``args`` is the batch in wire form: one element of
#: ``CacheEventsRequest.batches`` as ``POST /events`` would carry it.
EVENTS_TRACE_BATCH = "events.batch"
#: ``Record.qualname`` of a lifecycle mark in an ``events``-level trace.
#: ``args`` carries ``phase`` (:class:`TraceLifecyclePhase`) and
#: ``instance_id``; at start also the rest of the emitter's identity:
#: ``incarnation``, ``ip``, ``http_port``, ``mq_port``.
EVENTS_TRACE_LIFECYCLE = "events.lifecycle"


class TraceLifecyclePhase(str, Enum):
    """Where in the emitter's life an ``events.lifecycle`` record was written."""

    START = "start"
    """The subscriber began emitting; the record carries its identity."""
    STOP = "stop"
    """The sink closed at shutdown; no batch follows in this file."""


class TraceCacheEventSink(CacheEventSink):
    """Sink that appends every batch to an ``events``-level trace file.

    Each batch becomes one :data:`EVENTS_TRACE_BATCH` record holding the
    exact wire form ``HttpCacheEventSink`` would have posted, so a replayer
    can hand the file's records to a coordinator's ``POST /events`` with no
    conversion. Nothing is needed on the other end: a server with no
    coordinator configured can record what it would have reported.

    Runs on the bus's drain thread like every sink. The recorder's own lock
    serializes the file, and its error handling counts a failed write
    rather than raising, so a full disk never stalls event dispatch.

    Args:
        recorder: The open ``events``-level recorder to write into.
    """

    def __init__(self, recorder: EventsTraceRecorder) -> None:
        self._recorder = recorder
        self._instance_id = ""

    def record_lifecycle(
        self,
        phase: TraceLifecyclePhase,
        instance_id: str = "",
        incarnation: int = 0,
        ip: str = "",
        http_port: int = 0,
        mq_port: int = 0,
    ) -> None:
        """Write one :data:`EVENTS_TRACE_LIFECYCLE` record.

        Every mark names the emitter, so a file's marks stay attributable
        once its records are merged with other servers'. The ``STOP`` mark
        takes the id from the ``START`` mark written before it.

        Args:
            phase: Which mark this is.
            instance_id: The emitter's id (``START`` only).
            incarnation: The emitter's incarnation (``START`` only).
            ip: The IP the emitter advertises to a coordinator, or empty
                when it defers to its outbound address (``START`` only).
            http_port: The emitter's HTTP port (``START`` only).
            mq_port: The emitter's message-queue port, ``0`` when P2P is
                off (``START`` only).
        """
        if phase is TraceLifecyclePhase.START:
            self._instance_id = instance_id
        args: dict[str, object] = {
            "phase": phase.value,
            "instance_id": self._instance_id,
        }
        if phase is TraceLifecyclePhase.START:
            args.update(
                incarnation=incarnation,
                ip=ip,
                http_port=http_port,
                mq_port=mq_port,
            )
        self._recorder.write_record(
            EVENTS_TRACE_LIFECYCLE, args, t_wall=time.time(), t_mono=time.monotonic()
        )

    def publish(self, batches: list[CacheEventBatch]) -> None:
        """Append ``batches`` to the trace, one record each, in list order.

        Args:
            batches: The batches to record.
        """
        t_wall = time.time()
        t_mono = time.monotonic()
        wire = CacheEventsRequest(batches=batches).model_dump(mode="json")
        for batch in wire["batches"]:
            self._recorder.write_record(
                EVENTS_TRACE_BATCH, batch, t_wall=t_wall, t_mono=t_mono
            )

    def close(self) -> None:
        """Mark the end of the stream. The recorder closes with the bus."""
        self.record_lifecycle(TraceLifecyclePhase.STOP)


class MultiCacheEventSink(CacheEventSink):
    """Sink that delivers every batch list to several sinks in turn.

    Used when a server both reports to a coordinator and records an
    ``events`` trace. Every sink is attempted even if an earlier one
    fails, so a coordinator outage does not stop the recording (or the
    reverse); the failures are then raised together.

    Args:
        sinks: The sinks to deliver to, in order.

    Raises:
        ValueError: If ``sinks`` is empty.
    """

    def __init__(self, sinks: Sequence[CacheEventSink]) -> None:
        if not sinks:
            raise ValueError("MultiCacheEventSink needs at least one sink")
        self._sinks = tuple(sinks)

    def publish(self, batches: list[CacheEventBatch]) -> None:
        """Deliver ``batches`` to every sink.

        Args:
            batches: The batches to deliver.

        Raises:
            CacheEventPublishError: If any sink failed, after every sink
                was tried; the message names each failure.
        """
        failures: list[str] = []
        for sink in self._sinks:
            try:
                sink.publish(batches)
            except CacheEventPublishError as e:
                failures.append(f"{type(sink).__name__}: {e}")
        if failures:
            raise CacheEventPublishError(
                f"{len(failures)} of {len(self._sinks)} cache-event sinks failed: "
                + "; ".join(failures)
            )

    @property
    def dropped_events(self) -> int:
        """Return the events every sink has dropped so far, summed."""
        return sum(sink.dropped_events for sink in self._sinks)

    def close(self) -> None:
        """Close every sink, in order."""
        for sink in self._sinks:
            sink.close()


@dataclass(frozen=True)
class _ChunkTokens:
    """One chunk's token content, held between its token-binding event
    and the store events that carry it to the directory.

    Attributes:
        token_ids: The chunk's token ids.
        token_offset: Position of its first token in the stored sequence.
    """

    token_ids: tuple[int, ...]
    token_offset: int


# Stands in for a chunk the binding cache does not know, so a STORE entry
# is built the same way whether or not its tokens are still held.
_NO_BINDING = _ChunkTokens(token_ids=(), token_offset=UNKNOWN_TOKEN_OFFSET)


@dataclass
class _PendingBatch:
    """A buffered batch-to-be: entries sharing one ``(event_type, tier,
    backend, shared)`` identity. Becomes exactly one
    :class:`CacheEventBatch` at flush, which stamps ``seq`` and ``ts``."""

    event_type: CacheEventType
    tier: Tier
    backend: str
    shared: bool
    entries: list[CacheEventEntry]


class CacheEventSubscriber(EventSubscriber):
    """Event-bus subscriber that emits the fleet cache-event stream.

    Not thread-safe by design: every method runs on the bus's single
    drain thread (``EventBus.stop()`` invokes :meth:`shutdown` only
    after that thread has been joined), so no locking is needed.

    Args:
        sink: Transport that delivers flushed batches.
        instance_id: This MP server's id (sent with every batch).
        incarnation: This server process's incarnation (its start time);
            fences out placements reported before a restart.
        flush_interval: Minimum seconds between event-driven flushes
            (must be >= 0).

    Raises:
        ValueError: If ``flush_interval`` is negative.
    """

    def __init__(
        self,
        sink: CacheEventSink,
        instance_id: str,
        incarnation: int,
        flush_interval: float = _DEFAULT_FLUSH_INTERVAL,
    ) -> None:
        if flush_interval < 0:
            raise ValueError(f"flush_interval must be >= 0 (got {flush_interval})")
        self._sink = sink
        self._instance_id = instance_id
        self._incarnation = incarnation
        self._flush_interval = flush_interval
        self._last_flush = time.monotonic()
        self._seq = 0
        # Consecutive same-identity entries append to the last pending
        # batch; an identity change starts a new one (order-preserving).
        self._pending_batches: list[_PendingBatch] = []
        # At most one pending declaration: each is the whole topology, so
        # a newer one supersedes rather than queues behind an older.
        self._pending_capacity: CapacitySnapshot | None = None
        # Numbered here, beside _seq, and for the same reason: the bus
        # drains on one thread, so neither counter needs a lock, and the
        # number cannot come apart from the topology it labels. Coalesced
        # publishes therefore share one revision instead of burning several.
        self._capacity_revision = 0
        # Chunk hash → token content from token-binding events (published
        # ahead of the write-finished events), used to stamp STORE
        # entries. LRU-bounded; a miss stamps nothing.
        self._token_bindings: OrderedDict[bytes, _ChunkTokens] = OrderedDict()

    def get_subscriptions(self) -> dict[EventType, EventCallback]:
        """Return the bus events this subscriber consumes."""
        return {
            EventType.L1_WRITE_FINISHED: self._on_l1_store,
            EventType.L1_WRITE_FINISHED_AND_READ_RESERVED: self._on_l1_store,
            EventType.L1_KEYS_EVICTED: self._on_l1_delete,
            EventType.L1_KEYS_ACCESSED: self._on_l1_access,
            EventType.L2_KEYS_STORED: self._on_l2_store,
            EventType.L2_KEYS_DELETED: self._on_l2_delete,
            EventType.L2_KEYS_ACCESSED: self._on_l2_access,
            EventType.MP_TOKENS: self._on_tokens,
            EventType.SM_CAPACITY_CHANGED: self._on_capacity_changed,
            # TODO: decouple the flush tick from the eviction loop (e.g. a
            # bus-owned periodic hook) so cache-event freshness does not
            # silently depend on the eviction loop's cadence.
            EventType.L1_EVICTION_LOOP_TICK: self._on_tick,
        }

    def flush(self) -> None:
        """Drain the buffer and publish one batch per pending batch.

        Publish failures are logged and the drained list is dropped.
        """
        if not self._pending_batches and self._pending_capacity is None:
            return
        pending_batches = self._pending_batches
        self._pending_batches = []
        capacity = self._pending_capacity
        self._pending_capacity = None
        ts = time.time()
        dropped_events = self._sink.dropped_events
        # Declaration first, so a flush that also carries placements gives
        # the coordinator its denominator before the bytes it divides.
        batches = self._capacity_batches(capacity, ts, dropped_events)
        batches += [
            CacheEventBatch(
                instance_id=self._instance_id,
                incarnation=self._incarnation,
                seq=self._seq + len(batches) + offset + 1,
                event_type=pending.event_type,
                tier=pending.tier,
                backend=pending.backend,
                entries=pending.entries,
                shared=pending.shared,
                ts=ts,
                dropped_events=dropped_events,
            )
            for offset, pending in enumerate(pending_batches)
        ]
        self._seq += len(batches)
        try:
            self._sink.publish(batches)
        except CacheEventPublishError as e:
            # Placement batches are lost for good, but a declaration is the
            # whole topology, so restore it for the next flush. A newer one
            # arriving first just supersedes it.
            if capacity is not None and self._pending_capacity is None:
                self._pending_capacity = capacity
            logger.warning(
                "Cache-event publish failed (instance %s); unsent batches "
                "are dropped and leave a seq gap: %s",
                self._instance_id,
                e,
            )

    def _capacity_batches(
        self, capacity: "CapacitySnapshot | None", ts: float, dropped_events: int
    ) -> list[CacheEventBatch]:
        """Expand one declaration into a ``config`` batch per compartment.

        Bumps the revision once and stamps every batch of the declaration
        with it, which is what lets the coordinator tell a fresh declaration
        from a continuation and retire compartments the new one omits.

        Args:
            capacity: The declaration to expand, or ``None`` for no
                declaration this flush.
            ts: Emitter wall-clock seconds to stamp the batches with.
            dropped_events: The sink's dropped-event count to stamp.

        Returns:
            One batch per compartment, seq-numbered from the current
            cursor; empty when there is nothing to declare.
        """
        if capacity is None:
            return []
        self._capacity_revision += 1
        return [
            CacheEventBatch(
                instance_id=self._instance_id,
                incarnation=self._incarnation,
                seq=self._seq + offset + 1,
                event_type=CacheEventType.CONFIG,
                tier=module.tier,
                backend=module.backend,
                shared=module.shared,
                ts=ts,
                capacity_bytes=module.capacity_bytes,
                capacity_revision=self._capacity_revision,
                dropped_events=dropped_events,
            )
            for offset, module in enumerate(capacity.modules)
        ]

    def shutdown(self) -> None:
        """Flush buffered events and close the sink. Called by
        ``EventBus.stop()`` after the final drain."""
        self.flush()
        self._sink.close()

    # -- Event handlers (bus drain thread) ------------------------------------

    def _on_capacity_changed(self, event: Event) -> None:
        """Hold the new declaration for the next flush."""
        snapshot: CapacitySnapshot = event.metadata["snapshot"]
        self._pending_capacity = snapshot
        self._flush_if_due()

    def _on_tick(self, event: Event) -> None:
        self._flush_if_due()

    def _on_l1_store(self, event: Event) -> None:
        self._record_l1_placements(CacheEventType.STORE, event)

    def _on_l1_delete(self, event: Event) -> None:
        self._record_l1_placements(CacheEventType.DELETE, event)

    def _on_l1_access(self, event: Event) -> None:
        keys: list[ObjectKey] = event.metadata["keys"]
        # ACCESS updates key-level recency and access count only; it
        # carries no placement identity, so the backend is empty by contract.
        self._record(
            CacheEventType.ACCESS,
            Tier.L1,
            "",
            [CacheEventEntry(key=key.to_encoded_object_key()) for key in keys],
        )

    def _on_l2_store(self, event: Event) -> None:
        keys: list[ObjectKey] = event.metadata["keys"]
        sizes: list[int] = event.metadata["sizes"]
        self._record(
            CacheEventType.STORE,
            Tier.L2,
            event.metadata["backend"],
            [
                self._store_entry(key, size)
                for key, size in zip(keys, sizes, strict=True)
            ],
            shared=event.metadata.get("shared", False),
        )

    def _on_tokens(self, event: Event) -> None:
        chunk_hashes: list[bytes] = event.metadata["chunk_hashes"]
        token_chunks: list[list[int]] = event.metadata["token_chunks"]
        token_offsets: list[int] = event.metadata["token_offsets"]
        for chunk_hash, chunk, offset in zip(
            chunk_hashes, token_chunks, token_offsets, strict=True
        ):
            self._token_bindings[chunk_hash] = _ChunkTokens(
                token_ids=tuple(chunk), token_offset=offset
            )
            self._token_bindings.move_to_end(chunk_hash)
        if len(self._token_bindings) <= _TOKEN_BINDING_CACHE_SIZE:
            return
        # Evict in one batch down to half the bound: the next eviction is
        # then thousands of stores away, so this stays a rare event (and
        # a rare log line) instead of firing on every store while full.
        evicted = 0
        while len(self._token_bindings) > _TOKEN_BINDING_CACHE_SIZE // 2:
            self._token_bindings.popitem(last=False)
            evicted += 1
        logger.warning(
            "Token binding cache hit its %d-entry bound: evicted the %d oldest "
            "bindings; STORE events for those chunks carry no token ids "
            "(stores completing far behind their submission)",
            _TOKEN_BINDING_CACHE_SIZE,
            evicted,
        )

    def _on_l2_delete(self, event: Event) -> None:
        self._record_l2_keys(CacheEventType.DELETE, event)

    def _on_l2_access(self, event: Event) -> None:
        self._record_l2_keys(CacheEventType.ACCESS, event)

    # -- Internals -------------------------------------------------------------

    def _record_l1_placements(self, event_type: CacheEventType, event: Event) -> None:
        """Record one ``event_type`` batch per medium found in the
        event's ``meta`` list (parallel to ``keys``)."""
        keys: list[ObjectKey] = event.metadata["keys"]
        metadata: list[L1ObjectMeta] = event.metadata["meta"]
        by_backend: dict[L1BackendType, list[CacheEventEntry]] = {}
        is_store = event_type is CacheEventType.STORE
        for key, meta in zip(keys, metadata, strict=True):
            by_backend.setdefault(meta.backend, []).append(
                self._store_entry(key, meta.size_bytes)
                if is_store
                else CacheEventEntry(key=key.to_encoded_object_key())
            )
        for backend, entries in by_backend.items():
            self._record(event_type, Tier.L1, backend.value, entries)

    def _record_l2_keys(self, event_type: CacheEventType, event: Event) -> None:
        """Record a size-less L2 batch (deletes and accesses)."""
        keys: list[ObjectKey] = event.metadata["keys"]
        self._record(
            event_type,
            Tier.L2,
            event.metadata["backend"],
            [CacheEventEntry(key=key.to_encoded_object_key()) for key in keys],
            shared=event.metadata.get("shared", False),
        )

    def _store_entry(self, key: ObjectKey, size_bytes: int) -> CacheEventEntry:
        """Build a STORE entry, stamping the chunk's token content when the
        token-binding cache knows the chunk."""
        binding = self._token_bindings.get(key.chunk_hash, _NO_BINDING)
        return CacheEventEntry(
            key=key.to_encoded_object_key(),
            size_bytes=size_bytes,
            token_ids=list(binding.token_ids),
            token_offset=binding.token_offset,
        )

    def _record(
        self,
        event_type: CacheEventType,
        tier: Tier,
        backend: str,
        entries: list[CacheEventEntry],
        shared: bool = False,
    ) -> None:
        """Buffer ``entries``, then flush if the flush interval elapsed."""
        if not entries:
            return
        last = self._pending_batches[-1] if self._pending_batches else None
        if (
            last is not None
            and last.event_type == event_type
            and last.tier == tier
            and last.backend == backend
            and last.shared == shared
        ):
            last.entries.extend(entries)
        else:
            self._pending_batches.append(
                _PendingBatch(
                    event_type=event_type,
                    tier=tier,
                    backend=backend,
                    shared=shared,
                    entries=list(entries),
                )
            )
        self._flush_if_due()

    def _flush_if_due(self) -> None:
        """Flush once ``flush_interval`` has elapsed since the last flush."""
        if time.monotonic() - self._last_flush >= self._flush_interval:
            self.flush()
            # Stamped after the flush, so a slow sink cannot make every
            # following event flush again.
            self._last_flush = time.monotonic()


def create_cache_event_sink(
    config: CoordinatorConfig,
    api_key_files: Sequence[str] = (),
) -> CacheEventSink:
    """Create the configured MP-server cache-event transport.

    Args:
        config: Coordinator connection and event-sink configuration.
        api_key_files: MP server key files, used to authenticate to the
            coordinator.

    Returns:
        The configured HTTP or Kafka sink.

    Raises:
        ValueError: If HTTP delivery is selected without a coordinator URL.
    """
    if isinstance(config.event_sink_config, KafkaCacheEventSinkConfig):
        return KafkaCacheEventSink(config.event_sink_config)
    if not config.url:
        raise ValueError("HTTP cache-event reporting requires a coordinator URL")
    return HttpCacheEventSink(config.url, api_key_files=api_key_files)


def maybe_create_cache_event_subscriber(
    mp_config: MPServerConfig,
    http_config: HTTPFrontendConfig | None,
    coordinator_config: CoordinatorConfig,
    *,
    mq_port: int,
) -> CacheEventSubscriber | None:
    """Create the cache-event subscriber, or ``None`` if nothing wants the stream.

    Destinations, either or both: the coordinator (``--coordinator-url`` with
    ``--coordinator-event-reporting``, when the HTTP frontend exists) and an
    ``events``-level trace file (``--trace-level events``). The trace needs no
    coordinator. The incarnation is the server start time; the trace opens
    with a ``start`` mark carrying it and the server's identity.

    Args:
        mp_config: The server's identity and event-sink configuration.
        http_config: The HTTP frontend, or ``None`` when it is not running.
        coordinator_config: Coordinator connection and event-sink settings.
        mq_port: The bound P2P control RPC port, or ``0`` when P2P is disabled.

    Returns:
        The subscriber to register on the event bus, or ``None``.
    """
    sinks: list[CacheEventSink] = []
    if (
        http_config is not None
        and coordinator_config.url
        and coordinator_config.event_reporting
    ):
        sinks.append(
            create_cache_event_sink(coordinator_config, mp_config.api_key_files)
        )
    trace_sink: TraceCacheEventSink | None = None
    recorder = get_active_trace_recorder()
    if isinstance(recorder, EventsTraceRecorder):
        trace_sink = TraceCacheEventSink(recorder)
        sinks.append(trace_sink)
    if not sinks:
        return None

    incarnation = int(time.time())
    if trace_sink is not None:
        trace_sink.record_lifecycle(
            TraceLifecyclePhase.START,
            instance_id=mp_config.instance_id,
            incarnation=incarnation,
            ip=coordinator_config.advertise_ip,
            http_port=http_config.http_port if http_config is not None else 0,
            mq_port=mq_port,
        )
    return CacheEventSubscriber(
        sink=sinks[0] if len(sinks) == 1 else MultiCacheEventSink(sinks),
        instance_id=mp_config.instance_id,
        incarnation=incarnation,
        flush_interval=coordinator_config.event_flush_interval,
    )


def _entry_count(batches: Sequence[CacheEventBatch]) -> int:
    """Return the cache events (entries) carried by ``batches``."""
    return sum(len(batch.entries) for batch in batches)
