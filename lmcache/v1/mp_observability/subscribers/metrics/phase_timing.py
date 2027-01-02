# SPDX-License-Identifier: Apache-2.0

"""Gather/DMA phase transfer metrics subscriber.

Consumes ``MP_TRANSFER_PHASE_SAMPLES`` events and emits, labeled by
``device_index`` and ``direction``:

  - ``lmcache_mp.transfer_staging_throughput`` — per-batch-step GB/s of
    host<->device DMA staging sections (GPU staging buffers <-> pinned
    host memory)

There is deliberately no kernel counterpart: a kernel section's elapsed is
mostly the wait for the co-resident engine's SMs, so its bytes/elapsed reads
contention as a rate (rationale: docs/design/v1/mp_observability/METRICS.md).
  - ``lmcache_mp.transfer_phase_bytes`` / ``lmcache_mp.transfer_phase_elapsed``
    — cumulative bytes and elapsed seconds per phase (extra ``phase``
    label). ``rate(bytes) / rate(elapsed)`` gives the byte-weighted
    aggregate throughput the per-step histograms cannot provide, and
    ``rate(elapsed)`` against wall time gives each phase's time share.

Sample layout: see ``EventType.MP_TRANSFER_PHASE_SAMPLES``.
"""

# Future
from __future__ import annotations

# Standard
from typing import Any

# Third Party
from opentelemetry import metrics

# First Party
from lmcache.lmcache_native import TransferDirection
from lmcache.v1.common.ops_types import TransferPhase
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventCallback, EventSubscriber

# Label names derived from the enum members; pybind11 enums do not raise
# ValueError on unknown values, so name lookup must not rely on construction.
_DIRECTION_NAMES = {
    int(member): name.lower() for name, member in TransferDirection.__members__.items()
}

_PHASE_KERNEL = int(TransferPhase.KERNEL)
_PHASE_STAGING = int(TransferPhase.STAGING)
_KERNEL_PHASE_NAME = TransferPhase.KERNEL.name.lower()
_STAGING_PHASE_NAME = TransferPhase.STAGING.name.lower()
_ATTR_CACHE_MAXSIZE = 256
_UNSET = object()


def _direction_name(direction: Any) -> str:
    """Map a ``TransferDirection`` value to its lowercase label name.

    Falls back to ``str(direction)`` for values a version-skewed native
    module might emit that this build's enum does not know.
    """
    try:
        return _DIRECTION_NAMES.get(direction, str(direction))
    except TypeError:
        return str(direction)


class TransferPhaseMetricsSubscriber(EventSubscriber):
    """Records per-phase transfer metrics from executor timing samples."""

    def __init__(self) -> None:
        meter = metrics.get_meter("lmcache_mp.perf")
        self._staging_hist = meter.create_histogram(
            "lmcache_mp.transfer_staging_throughput",
            description=(
                "Histogram of DMA staging-section throughput in GB/s, one "
                "sample per plan-executor batch step."
            ),
            unit="GB/s",
        )
        self._bytes_counter = meter.create_counter(
            "lmcache_mp.transfer_phase_bytes",
            description=(
                "Cumulative bytes moved per transfer phase (label 'phase'). "
                "Divide its rate by transfer_phase_elapsed's rate for the "
                "byte-weighted DMA rate -- for phase='staging' only; see that "
                "metric's description for why the kernel ratio is not one."
            ),
            unit="By",
        )
        self._elapsed_counter = meter.create_counter(
            "lmcache_mp.transfer_phase_elapsed",
            description=(
                "Cumulative stream interval per transfer phase (label "
                "'phase'): the time between the section's two CUDA events, "
                "which for 'staging' is the DMA itself but for 'kernel' is "
                "mostly the wait for the co-resident engine to free the SMs. "
                "Divide bytes by it for 'staging' only."
            ),
            unit="s",
        )
        # Bounded cache mapping (device_index, direction) ->
        # (staging_attrs, kernel_phase_attrs, staging_phase_attrs).
        self._attr_cache: dict[
            tuple[Any, Any],
            tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
        ] = {}

    # -- EventSubscriber interface -----------------------------------------

    def get_subscriptions(self) -> dict[EventType, EventCallback]:
        return {
            EventType.MP_TRANSFER_PHASE_SAMPLES: self._on_samples,
        }

    # -- Recording ----------------------------------------------------------

    def _on_samples(self, event: Event) -> None:
        """Record a batch of executor timing samples.

        Only the first five fields (phase, direction, device_index,
        elapsed_ms, nbytes) feed metrics; the session and wall-clock fields
        are for tracing. Malformed or degenerate samples (wrong arity,
        non-numeric fields, non-positive time/bytes, unknown phase) are
        dropped silently so a version-skewed native module cannot break the
        drain thread.
        """
        samples = event.metadata.get("samples", ())
        if not samples:
            return

        staging_record = self._staging_hist.record
        attr_cache = self._attr_cache
        last_cache_key: Any = _UNSET
        last_attrs: tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None = None
        last_hashable = True

        first_key: Any = None
        first_attrs_entry: (
            tuple[dict[str, Any], dict[str, Any], dict[str, Any]] | None
        ) = None
        first_is_staging = False
        first_bytes = 0
        first_elapsed = 0.0
        batch_totals: dict[Any, list[Any]] | None = None

        for sample in samples:
            try:
                (
                    phase,
                    direction,
                    device_index,
                    elapsed_ms,
                    nbytes,
                    _,
                    _,
                    _,
                ) = sample
            except (TypeError, ValueError):
                continue
            if not (
                (
                    type(elapsed_ms) is float
                    or type(elapsed_ms) is int
                    or isinstance(elapsed_ms, (int, float))
                )
                and (
                    type(nbytes) is int
                    or type(nbytes) is float
                    or isinstance(nbytes, (int, float))
                )
            ):
                continue
            if elapsed_ms <= 0 or nbytes <= 0:
                continue
            if phase == _PHASE_STAGING:
                is_staging = True
            elif phase == _PHASE_KERNEL:
                is_staging = False
            else:
                continue

            cache_key = (device_index, direction)
            if cache_key != last_cache_key:
                hashable = True
                try:
                    attrs_entry = attr_cache.get(cache_key)
                except TypeError:
                    hashable = False
                    attrs_entry = None
                if attrs_entry is None:
                    dev_str = str(device_index)
                    dir_str = _direction_name(direction)
                    staging_attrs: dict[str, Any] = {
                        "device_index": dev_str,
                        "direction": dir_str,
                    }
                    kernel_attrs: dict[str, Any] = {
                        "device_index": dev_str,
                        "direction": dir_str,
                        "phase": _KERNEL_PHASE_NAME,
                    }
                    staging_phase_attrs: dict[str, Any] = {
                        "device_index": dev_str,
                        "direction": dir_str,
                        "phase": _STAGING_PHASE_NAME,
                    }
                    attrs_entry = (
                        staging_attrs,
                        kernel_attrs,
                        staging_phase_attrs,
                    )
                    if hashable:
                        if len(attr_cache) >= _ATTR_CACHE_MAXSIZE:
                            attr_cache.clear()
                        attr_cache[cache_key] = attrs_entry
                last_cache_key = cache_key
                last_attrs = attrs_entry
                last_hashable = hashable
            else:
                attrs_entry = last_attrs
                hashable = last_hashable

            if attrs_entry is None:
                continue
            staging_attrs, kernel_attrs, staging_phase_attrs = attrs_entry
            if is_staging:
                elapsed_s = elapsed_ms / 1e3
                staging_record(nbytes / elapsed_s / 1e9, staging_attrs)

            nbytes_int = int(nbytes)
            agg_key = (
                cache_key
                if hashable
                else (
                    staging_attrs["device_index"],
                    staging_attrs["direction"],
                )
            )
            if batch_totals is None:
                if first_attrs_entry is None:
                    first_key = agg_key
                    first_attrs_entry = attrs_entry
                    first_is_staging = is_staging
                    first_bytes = nbytes_int
                    first_elapsed = elapsed_ms
                    continue
                f_staging, f_kernel, f_staging_phase = first_attrs_entry
                batch_totals = {
                    first_key: [
                        f_kernel,
                        f_staging_phase,
                        0 if first_is_staging else first_bytes,
                        0.0 if first_is_staging else first_elapsed,
                        first_bytes if first_is_staging else 0,
                        first_elapsed if first_is_staging else 0.0,
                    ]
                }

            totals = batch_totals.get(agg_key)
            if totals is None:
                if is_staging:
                    batch_totals[agg_key] = [
                        kernel_attrs,
                        staging_phase_attrs,
                        0,
                        0.0,
                        nbytes_int,
                        elapsed_ms,
                    ]
                else:
                    batch_totals[agg_key] = [
                        kernel_attrs,
                        staging_phase_attrs,
                        nbytes_int,
                        elapsed_ms,
                        0,
                        0.0,
                    ]
            elif is_staging:
                totals[4] += nbytes_int
                totals[5] += elapsed_ms
            else:
                totals[2] += nbytes_int
                totals[3] += elapsed_ms

        bytes_add = self._bytes_counter.add
        elapsed_add = self._elapsed_counter.add
        if batch_totals is None:
            if first_attrs_entry is not None:
                phase_attrs = (
                    first_attrs_entry[2] if first_is_staging else first_attrs_entry[1]
                )
                bytes_add(first_bytes, phase_attrs)
                elapsed_add(first_elapsed / 1e3, phase_attrs)
            return

        for (
            kernel_attrs,
            staging_phase_attrs,
            kernel_bytes,
            kernel_elapsed_ms,
            staging_bytes,
            staging_elapsed_ms,
        ) in batch_totals.values():
            if kernel_bytes:
                bytes_add(kernel_bytes, kernel_attrs)
                elapsed_add(kernel_elapsed_ms / 1e3, kernel_attrs)
            if staging_bytes:
                bytes_add(staging_bytes, staging_phase_attrs)
                elapsed_add(staging_elapsed_ms / 1e3, staging_phase_attrs)
