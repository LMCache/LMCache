# SPDX-License-Identifier: Apache-2.0

"""Tests for TransferPhaseMetricsSubscriber (gather/DMA phase throughput)."""

# Third Party
import pytest

# First Party
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.subscribers.metrics.phase_timing import (
    TransferPhaseMetricsSubscriber,
)
from tests.v1.mp_observability.subscribers.metrics.otel_setup import reader as _reader

_STAGING_METRIC = "lmcache_mp.transfer_staging_throughput"
_BYTES_METRIC = "lmcache_mp.transfer_phase_bytes"
_ELAPSED_METRIC = "lmcache_mp.transfer_phase_elapsed"


def _data_points(name: str) -> list:
    data = _reader.get_metrics_data()
    if data is None:
        return []
    return [
        dp
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
        if metric.name == name
        for dp in metric.data.data_points
    ]


def _total_count(name: str) -> int:
    return sum(dp.count for dp in _data_points(name))


def _counter_total(name: str) -> float:
    return sum(dp.value for dp in _data_points(name))


def _attribute_sets(name: str) -> list[dict]:
    return [dict(dp.attributes) for dp in _data_points(name)]


def _handle(subscriber: TransferPhaseMetricsSubscriber, samples: list) -> None:
    handler = subscriber.get_subscriptions()[EventType.MP_TRANSFER_PHASE_SAMPLES]
    handler(
        Event(
            event_type=EventType.MP_TRANSFER_PHASE_SAMPLES,
            metadata={"samples": samples},
        )
    )


def test_only_staging_gets_a_throughput_histogram():
    """Both phases feed the byte/time counters; only staging is a throughput.

    A kernel section's elapsed is dominated by waiting for the co-resident
    inference engine to release the SMs, so a bytes/elapsed ratio for it would
    report contention rather than the kernel -- see the subscriber's docstring.
    """
    subscriber = TransferPhaseMetricsSubscriber()
    staging_before = _total_count(_STAGING_METRIC)
    bytes_before = _counter_total(_BYTES_METRIC)
    # (phase, direction, device_index, elapsed_ms, nbytes, session_id, t0, t1)
    _handle(
        subscriber,
        [(0, 1, 0, 100.0, 10**9, "s", 0.0, 0.0), (1, 1, 0, 50.0, 10**9, "s", 0.0, 0.0)],
    )
    # One staging sample in the histogram, and both phases' bytes in the
    # counter -- 1 GB each, so the counter advances by both samples' payload.
    assert _total_count(_STAGING_METRIC) == staging_before + 1
    assert _counter_total(_BYTES_METRIC) == bytes_before + 2 * 10**9


@pytest.mark.parametrize(
    "sample",
    [
        (0, 1, 0, 100.0),  # wrong arity
        (0, 1, 0, 0.0, 10**9, "s", 0.0, 0.0),  # non-positive time
        (0, 1, 0, 100.0, 0, "s", 0.0, 0.0),  # non-positive bytes
        (7, 1, 0, 100.0, 10**9, "s", 0.0, 0.0),  # unknown phase
        (0, 1, 0, "100.0", 10**9, "s", 0.0, 0.0),  # non-numeric time
        (0, 1, 0, 100.0, "big", "s", 0.0, 0.0),  # non-numeric bytes
        ("kernel", 1, 0, 100.0, 10**9, "s", 0.0, 0.0),  # non-numeric phase
    ],
)
def test_malformed_samples_dropped(sample):
    subscriber = TransferPhaseMetricsSubscriber()
    staging_before = _total_count(_STAGING_METRIC)
    bytes_before = _counter_total(_BYTES_METRIC)
    _handle(subscriber, [sample])
    assert _total_count(_STAGING_METRIC) == staging_before
    assert _counter_total(_BYTES_METRIC) == bytes_before


def test_phase_counters_accumulate_bytes_and_elapsed():
    subscriber = TransferPhaseMetricsSubscriber()
    bytes_before = _counter_total(_BYTES_METRIC)
    elapsed_before = _counter_total(_ELAPSED_METRIC)
    # 100 ms kernel + 400 ms staging over 1 GB + 3 GB.
    _handle(
        subscriber,
        [
            (0, 1, 0, 100.0, 10**9, "s", 0.0, 0.0),
            (1, 1, 0, 400.0, 3 * 10**9, "s", 0.0, 0.0),
        ],
    )
    assert _counter_total(_BYTES_METRIC) == bytes_before + 4 * 10**9
    assert _counter_total(_ELAPSED_METRIC) == pytest.approx(elapsed_before + 0.5)


def test_sample_labels():
    """Histograms carry device_index/direction; counters add the phase."""
    subscriber = TransferPhaseMetricsSubscriber()
    _handle(subscriber, [(1, 0, 3, 50.0, 10**9, "s", 0.0, 0.0)])
    assert {"device_index": "3", "direction": "h2d"} in _attribute_sets(_STAGING_METRIC)
    expected = {"device_index": "3", "direction": "h2d", "phase": "staging"}
    assert expected in _attribute_sets(_BYTES_METRIC)
    assert expected in _attribute_sets(_ELAPSED_METRIC)


def test_batch_aggregates_counters_while_preserving_per_step_staging_histogram():
    """Multi-sample batches fold counters per (device, direction, phase) while
    keeping one staging histogram observation per valid staging sample."""
    subscriber = TransferPhaseMetricsSubscriber()
    bytes_calls = 0
    elapsed_calls = 0
    hist_calls = 0

    orig_bytes_add = subscriber._bytes_counter.add
    orig_elapsed_add = subscriber._elapsed_counter.add
    orig_hist_record = subscriber._staging_hist.record

    def counted_bytes_add(amount, attributes=None):
        nonlocal bytes_calls
        bytes_calls += 1
        return orig_bytes_add(amount, attributes=attributes)

    def counted_elapsed_add(amount, attributes=None):
        nonlocal elapsed_calls
        elapsed_calls += 1
        return orig_elapsed_add(amount, attributes=attributes)

    def counted_hist_record(amount, attributes=None):
        nonlocal hist_calls
        hist_calls += 1
        return orig_hist_record(amount, attributes=attributes)

    subscriber._bytes_counter.add = counted_bytes_add  # type: ignore[method-assign]
    subscriber._elapsed_counter.add = counted_elapsed_add  # type: ignore[method-assign]
    subscriber._staging_hist.record = counted_hist_record  # type: ignore[method-assign]

    staging_before = _total_count(_STAGING_METRIC)
    bytes_before = _counter_total(_BYTES_METRIC)
    elapsed_before = _counter_total(_ELAPSED_METRIC)

    # 5 samples all on device 2, direction h2d (3 staging + 2 kernel).
    batch = [
        (1, 0, 2, 100.0, 10**9, "s", 0.0, 0.0),
        (0, 0, 2, 20.0, 5 * 10**8, "s", 0.0, 0.0),
        (1, 0, 2, 200.0, 2 * 10**9, "s", 0.0, 0.0),
        (0, 0, 2, 30.0, 5 * 10**8, "s", 0.0, 0.0),
        (1, 0, 2, 300.0, 3 * 10**9, "s", 0.0, 0.0),
    ]
    _handle(subscriber, batch)

    # Only 2 counter.add() calls (staging + kernel) instead of 10.
    assert bytes_calls == 2
    assert elapsed_calls == 2
    # Histogram still receives all 3 individual staging observations.
    assert hist_calls == 3
    assert _total_count(_STAGING_METRIC) == staging_before + 3
    assert _counter_total(_BYTES_METRIC) == bytes_before + 7 * 10**9
    assert _counter_total(_ELAPSED_METRIC) == pytest.approx(elapsed_before + 0.65)


def test_single_sample_and_unhashable_and_cache_bound():
    """Single-sample batches, unknown/unhashable directions, and >256 distinct
    devices are handled without errors or unbounded cache growth."""
    subscriber = TransferPhaseMetricsSubscriber()
    bytes_before = _counter_total(_BYTES_METRIC)
    elapsed_before = _counter_total(_ELAPSED_METRIC)

    # Single valid sample (fast path without batch dict).
    _handle(subscriber, [(1, 1, 0, 50.0, 10**9, "s", 0.0, 0.0)])
    # Unknown direction int, unhashable direction/phase/device_index, and wrong arity.
    _handle(
        subscriber,
        [
            (1, 99, 0, 25.0, 10**8, "s", 0.0, 0.0),
            (1, ["bad"], 0, 25.0, 10**8, "s", 0.0, 0.0),
            (1, 1, ["dev"], 25.0, 10**8, "s", 0.0, 0.0),
            (["bad"], 1, 0, 25.0, 10**8, "s", 0.0, 0.0),  # unknown phase dropped
            (1, 1, 0, 25.0, 10**8),  # wrong arity dropped
            (0, 1, 0, 50.0, 10**8, "s", 0.0, 0.0),
        ],
    )
    assert _counter_total(_BYTES_METRIC) == bytes_before + 14 * 10**8
    assert _counter_total(_ELAPSED_METRIC) == pytest.approx(elapsed_before + 0.175)

    # Exceed bounded attribute cache capacity (256) and verify cap holds.
    many = [(1, 0, dev, 10.0, 10**7, "s", 0.0, 0.0) for dev in range(300)]
    _handle(subscriber, many)
    assert len(subscriber._attr_cache) <= 256
    assert _counter_total(_BYTES_METRIC) == bytes_before + 44 * 10**8
