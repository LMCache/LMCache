# SPDX-License-Identifier: Apache-2.0
# Standard
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Third Party
import metrics


def rec(n, seen, leading, total, hit=0):
    return metrics.record_request(n, seen, leading, total, hit)


def test_empty_records():
    m = metrics.compute_run_metrics([])
    assert m["total_requests"] == 0
    assert m["previously_seen_chunks"] == 0
    assert m["reusable_prefix_chunks"] == 0
    assert m["seen_misses"] == 0
    assert m["reuse_rate"] is None
    assert m["stranded_ratio"] is None


def test_single_full_hit():
    m = metrics.compute_run_metrics([rec(4, 4, 4, 4)])
    assert m["previously_seen_chunks"] == 4
    assert m["reusable_prefix_chunks"] == 4
    assert m["seen_misses"] == 0
    assert m["reuse_rate"] == 1.0
    assert m["stored_but_unusable_chunks"] == 0
    assert m["stranded_ratio"] == 0.0
    assert m["cache_misses"] == 0


def test_gap_strands_tail():
    m = metrics.compute_run_metrics([rec(5, 5, 2, 4)])
    assert m["reusable_prefix_chunks"] == 2
    assert m["stored_but_unusable_chunks"] == 2
    assert m["resident_requested_chunks"] == 4
    assert m["stranded_ratio"] == 0.5
    assert m["seen_misses"] == 3
    assert m["cache_misses"] == 3


def test_first_time_chunks_not_seen():
    m = metrics.compute_run_metrics([rec(3, 0, 0, 0), rec(3, 3, 3, 3)])
    assert m["previously_seen_chunks"] == 3
    assert m["reuse_rate"] == 1.0
    assert m["seen_misses"] == 0


def test_reuse_rate_none_when_no_seen():
    m = metrics.compute_run_metrics([rec(2, 0, 0, 0)])
    assert m["reuse_rate"] is None
    assert m["seen_misses"] == 0


def test_stranded_none_when_nothing_resident():
    m = metrics.compute_run_metrics([rec(2, 2, 0, 0)])
    assert m["stranded_ratio"] is None
    assert m["seen_misses"] == 2
    assert m["reuse_rate"] == 0.0


def test_aggregation_across_requests():
    records = [rec(4, 4, 4, 4), rec(6, 5, 3, 5), rec(2, 1, 0, 1)]
    m = metrics.compute_run_metrics(records)
    assert m["total_requests"] == 3
    assert m["previously_seen_chunks"] == 10
    assert m["reusable_prefix_chunks"] == 7
    assert m["seen_misses"] == 3
    assert m["reuse_rate"] == 0.7
    assert m["stored_but_unusable_chunks"] == 3
    assert m["resident_requested_chunks"] == 10
    assert m["stranded_ratio"] == 0.3
    assert m["cache_misses"] == 5


def test_finalize_row_merges_fields():
    base = {"backend": "dragonfly", "seed": 3}
    row = metrics.finalize_row(base, [rec(1, 1, 1, 1)], {"evicted_chunks": 9})
    assert row["backend"] == "dragonfly"
    assert row["seed"] == 3
    assert row["evicted_chunks"] == 9
    assert row["reuse_rate"] == 1.0
    for field in metrics.CSV_FIELDS:
        if field in (
            "achieved_rate",
            "request_rate",
            "workload",
            "pressure",
            "effective_capacity_bytes",
            "peak_memory_bytes",
        ):
            continue
        assert field in row


def test_loaded_seen_misses_counts_only_loaded_hits():
    m = metrics.compute_run_metrics([rec(5, 5, 2, 2, 1)])
    assert m["previously_seen_chunks"] == 5
    assert m["reusable_prefix_chunks"] == 2
    assert m["seen_misses"] == 3
    assert m["loaded_seen_misses"] == 4
