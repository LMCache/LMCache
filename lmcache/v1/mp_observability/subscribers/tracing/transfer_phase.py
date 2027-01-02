# SPDX-License-Identifier: Apache-2.0

"""Gather/DMA phase breakdown of each transfer as child spans.

Consumes ``MP_TRANSFER_PHASE_SAMPLES`` and emits, per transfer, two children
under the request's ``mp.store`` / ``mp.retrieve`` span -- ``transfer.kernel_interval``
and ``transfer.staging`` -- stacked back to back, each as long as that
phase's total elapsed, with the phase totals as attributes.

Samples arrive after the parent span has ended (``TransferPhaseSampler``
pops them on ``MP_*_END``); a transfer is emitted at the first samples event
after its END. Design: ``docs/design/observability/request-event-span.md``
(Example 3).
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass, field
from typing import Any
import heapq
import time

# First Party
from lmcache.lmcache_native import TransferDirection
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.ops_types import TransferPhase
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventCallback, EventSubscriber
from lmcache.v1.mp_observability.subscribers.tracing.span_registry import SpanRegistry

logger = init_logger(__name__)

try:
    # Third Party
    from opentelemetry import trace

    _tracer = trace.get_tracer("lmcache_mp.transfer")
    _HAS_OTEL = True
except ImportError:
    _HAS_OTEL = False

# Parent logical span name (as registered by MPServerTracingSubscriber).
_PARENT_BY_DIRECTION: dict[int, str] = {
    int(TransferDirection.D2H): "store",
    int(TransferDirection.H2D): "retrieve",
}
_PARENT_BY_EVENT: dict[EventType, str] = {
    EventType.MP_STORE_START: "store",
    EventType.MP_STORE_END: "store",
    EventType.MP_RETRIEVE_START: "retrieve",
    EventType.MP_RETRIEVE_END: "retrieve",
}
_SPAN_NAME_BY_PHASE: dict[int, str] = {
    int(TransferPhase.KERNEL): "transfer.kernel_interval",
    int(TransferPhase.STAGING): "transfer.staging",
}
_STAGING_PHASE = int(TransferPhase.STAGING)


@dataclass
class _PhaseTotals:
    """Running totals of one phase of one transfer."""

    first_start_s: float  # earliest section start (real time)
    last_end_s: float  # latest section end (real time)
    elapsed_s: float = 0.0  # sum of section durations (same stream: no overlap)
    nbytes: int = 0
    num_steps: int = 0


@dataclass
class _TransferTotals:
    """Running totals of one transfer, per phase."""

    session_id: str  # the request, for the span attribute
    parent: str  # "store" / "retrieve"; a sample's direction must agree
    parent_ctx: Any
    captured_at: float  # time.monotonic() at MP_*_START; drives the TTL
    device_index: int = -1  # set by the first sample
    phases: dict[int, _PhaseTotals] = field(default_factory=dict)
    ended: bool = False  # MP_*_END seen


class TransferPhaseTracingSubscriber(EventSubscriber):
    """Attaches a per-phase breakdown of each transfer to its request's span.

    Must be registered after ``MPServerTracingSubscriber`` on the same
    registry: it reads the ``store`` / ``retrieve`` span that subscriber
    opens under the same ``transfer_key`` on the same ``MP_*_START`` event.

    Args:
        registry: Shared span registry the MP server subscriber writes to.
        parent_ttl_s: How long a captured parent context (and its totals)
            is kept waiting for samples before it is dropped; normally it
            is released as soon as the transfer's spans are emitted.
    """

    def __init__(self, registry: SpanRegistry, parent_ttl_s: float = 120.0) -> None:
        self._registry = registry
        self._transfer_ttl_s = parent_ttl_s
        # transfer_key -> running totals; the pop is process-global, so one
        # samples batch can span transfers.
        self._transfers: dict[str, _TransferTotals] = {}
        # Min-heap of (captured_at, transfer_key, transfer) for O(1) amortized
        # TTL eviction instead of scanning all live transfers on every event.
        self._expiry_heap: list[tuple[float, str, _TransferTotals]] = []

    def get_subscriptions(self) -> dict[EventType, EventCallback]:
        return {
            EventType.MP_STORE_START: self._on_transfer_start,
            EventType.MP_RETRIEVE_START: self._on_transfer_start,
            EventType.MP_STORE_END: self._on_transfer_end,
            EventType.MP_RETRIEVE_END: self._on_transfer_end,
            EventType.MP_TRANSFER_PHASE_SAMPLES: self._on_samples,
        }

    def shutdown(self) -> None:
        for transfer in self._transfers.values():
            self._emit(transfer)
        self._transfers.clear()
        self._expiry_heap.clear()

    # -- Transfer lifecycle ---------------------------------------------------

    def _on_transfer_start(self, event: Event) -> None:
        """Open a transfer under its key, capturing the parent context its
        phase spans hang under; samples arrive after that span has ended."""
        if not _HAS_OTEL or not event.session_id:
            return
        transfer_key = event.metadata.get("transfer_key")
        if not transfer_key:
            return
        parent = _PARENT_BY_EVENT[event.event_type]
        key = str(transfer_key)
        ctx = self._registry.get_context(event.session_id, parent, transfer_key=key)
        if ctx is None:
            return
        transfer = _TransferTotals(
            session_id=event.session_id,
            parent=parent,
            parent_ctx=ctx,
            captured_at=time.monotonic(),
        )
        self._transfers[key] = transfer
        heapq.heappush(self._expiry_heap, (transfer.captured_at, key, transfer))

    def _on_transfer_end(self, event: Event) -> None:
        """Mark this transfer complete (END is stream-published: all of its
        sections are done)."""
        self._expire_transfers()
        key = str(event.metadata.get("transfer_key", ""))
        transfer = self._transfers.get(key)
        if transfer is None:
            return
        transfer.ended = True

    # -- Sample accumulation --------------------------------------------------

    def _on_samples(self, event: Event) -> None:
        if not _HAS_OTEL:
            return
        self._expire_transfers()
        transfers = self._transfers
        first_touched: str | None = None
        extra_touched: set[str] | None = None

        # Consecutive samples in a batch usually belong to the same transfer;
        # keep the last resolved transfer inline to skip repeated str() and
        # dict lookups on the drain thread.
        last_raw_sid: Any = None
        last_key = ""
        last_transfer: _TransferTotals | None = None
        last_parent = ""

        for sample in event.metadata.get("samples", ()):
            if len(sample) != 8:
                continue
            (
                phase,
                direction,
                device_index,
                elapsed_ms,
                nbytes,
                session_id,
                t0,
                t1,
            ) = sample
            if not isinstance(t0, (int, float)) or not isinstance(t1, (int, float)):
                continue
            if not isinstance(elapsed_ms, (int, float)) or not isinstance(nbytes, int):
                continue
            if t0 <= 0 or t1 < t0:
                continue
            try:
                parent = _PARENT_BY_DIRECTION.get(direction)
                known_phase = phase in _SPAN_NAME_BY_PHASE
            except TypeError:  # unhashable field
                continue
            if parent is None or not known_phase:
                continue

            if last_transfer is not None and (
                session_id is last_raw_sid or session_id == last_raw_sid
            ):
                if last_parent != parent:
                    continue
                key = last_key
                resolved_transfer = last_transfer
            else:
                key = str(session_id)
                cached_transfer = transfers.get(key)
                # The key alone identifies the transfer; the direction still has to
                # agree, or a mislabelled sample would hang a retrieve phase under a
                # store span.
                if cached_transfer is None or cached_transfer.parent != parent:
                    continue
                resolved_transfer = cached_transfer
                last_raw_sid = session_id
                last_key = key
                last_transfer = cached_transfer
                last_parent = parent

            phase_id = int(phase)
            totals = resolved_transfer.phases.get(phase_id)
            if totals is None:
                resolved_transfer.phases[phase_id] = _PhaseTotals(
                    first_start_s=t0,
                    last_end_s=t1,
                    elapsed_s=elapsed_ms / 1e3,
                    nbytes=nbytes,
                    num_steps=1,
                )
            else:
                if t0 < totals.first_start_s:
                    totals.first_start_s = t0
                if t1 > totals.last_end_s:
                    totals.last_end_s = t1
                totals.elapsed_s += elapsed_ms / 1e3
                totals.nbytes += nbytes
                totals.num_steps += 1
            resolved_transfer.device_index = int(device_index)

            if first_touched is None:
                first_touched = key
            elif key != first_touched:
                if extra_touched is None:
                    extra_touched = {first_touched, key}
                else:
                    extra_touched.add(key)

        # The batch an END published names its transfer: that pop ran after
        # the transfer's last section, so its samples are complete even if
        # they all arrived in earlier batches (or never existed).
        ended_key = str(event.metadata.get("ended_transfer_key", ""))
        if extra_touched is not None:
            extra_touched.add(ended_key)
            for key in extra_touched:
                ended_transfer = transfers.get(key)
                if ended_transfer is not None and ended_transfer.ended:
                    self._emit(transfers.pop(key))
            return

        if first_touched is not None:
            touched_transfer = transfers.get(first_touched)
            if touched_transfer is not None and touched_transfer.ended:
                self._emit(transfers.pop(first_touched))
        if ended_key and ended_key != first_touched:
            ended_candidate = transfers.get(ended_key)
            if ended_candidate is not None and ended_candidate.ended:
                self._emit(transfers.pop(ended_key))

    def _emit(self, transfer: _TransferTotals) -> None:
        """Emit the stacked phase spans of one transfer."""
        phases = transfer.phases
        if not phases:
            return
        # Stacked in execution order from the transfer's real start.
        if len(phases) == 1:
            ordered = list(phases.items())
        elif len(phases) == 2:
            items = list(phases.items())
            ordered = (
                items
                if items[0][1].first_start_s <= items[1][1].first_start_s
                else [items[1], items[0]]
            )
        else:
            ordered = sorted(phases.items(), key=lambda kv: kv[1].first_start_s)
        cursor_s = ordered[0][1].first_start_s
        parent_ctx = transfer.parent_ctx
        session_id = transfer.session_id
        device_index = transfer.device_index
        for phase, totals in ordered:
            span = _tracer.start_span(
                _SPAN_NAME_BY_PHASE[phase],
                context=parent_ctx,
                start_time=int(cursor_s * 1e9),
            )
            span.set_attribute("session_id", session_id)
            span.set_attribute("device_index", device_index)
            span.set_attribute("num_steps", totals.num_steps)
            span.set_attribute("nbytes", totals.nbytes)
            span.set_attribute("elapsed_seconds", totals.elapsed_s)
            span.set_attribute("first_start_s", totals.first_start_s)
            span.set_attribute("last_end_s", totals.last_end_s)
            # Staging only: the kernel ratio would read SM wait as a rate
            # (docs/design/observability/request-event-span.md).
            if phase == _STAGING_PHASE and totals.elapsed_s > 0:
                span.set_attribute(
                    "throughput_GB_per_second",
                    totals.nbytes / totals.elapsed_s / 1e9,
                )
            cursor_s += totals.elapsed_s
            span.end(end_time=int(cursor_s * 1e9))

    def _expire_transfers(self) -> None:
        """Drop transfers whose parent context is older than the TTL."""
        heap = self._expiry_heap
        transfers = self._transfers
        if heap:
            cutoff = time.monotonic() - self._transfer_ttl_s
            while heap and heap[0][0] < cutoff:
                _, key, transfer = heapq.heappop(heap)
                if transfers.get(key) is transfer:
                    del transfers[key]
        if len(heap) > 2 * len(transfers) + 64:
            self._expiry_heap = [
                (transfer.captured_at, key, transfer)
                for key, transfer in transfers.items()
            ]
            heapq.heapify(self._expiry_heap)
