# SPDX-License-Identifier: Apache-2.0
# Third Party
import analyze
import benchmark
import metrics
import pytest
import workload


def test_l1_load_shortfall_is_distinct_from_stranded_tail():
    row = metrics.compute_run_metrics([metrics.record_request(9, 8, 5, 7, 3)])
    assert row["seen_misses"] == 3
    assert row["loaded_seen_misses"] == 5
    assert row["found_not_loaded_prefix_chunks"] == 2
    assert row["stored_but_unusable_chunks"] == 2
    assert row["cache_misses"] == 4


@pytest.mark.parametrize("counts", [(9, 7, 3, 4, 4), (9, 2, 3, 4, 1), (9, 5, 4, 2, 0)])
def test_invalid_counts_do_not_silently_contaminate_results(counts):
    with pytest.raises(ValueError):
        metrics.record_request(*counts)


def test_incompatible_calibration_rejected(tmp_path):
    path = tmp_path / "calibration.json"
    path.write_text('{"chunk_bytes":65536,"points":[]}')
    with pytest.raises(ValueError, match="incompatible"):
        benchmark.load_calibration(path)


def test_pressure_levels_do_not_collapse():
    # Fixed sample points let this unit test run without a server or prior results.
    points = [
        (256, 2048),
        (288, 2368),
        (320, 2688),
        (352, 2976),
        (384, 3040),
        (416, 3296),
        (448, 3680),
        (480, 3968),
        (512, 4256),
        (576, 4736),
        (640, 5184),
        (704, 5792),
        (768, 6304),
        (832, 6752),
        (896, 7296),
    ]
    calibration = {
        "points": [
            {"status": "ok", "effective_chunks": n, "maxmemory_mb": mb}
            for mb, n in points
        ]
    }
    for name in workload.GENERATORS:
        for seed in benchmark.SEEDS:
            distinct = workload.trace_stats(workload.generate(name, seed))[
                "distinct_chunks"
            ]
            selected = [
                benchmark.pick_maxmemory(calibration, int(distinct * ratio))[
                    "effective_chunks"
                ]
                for ratio in (0.55, 0.75, 1)
            ]
            assert selected[0] < selected[1] < selected[2]
            assert all(
                abs(n / distinct - ratio) < 0.07
                for n, ratio in zip(selected, (0.55, 0.75, 1), strict=False)
            )


def test_unpaired_rows_excluded_and_duplicates_rejected():
    row = dict(workload="middle_gap", pressure="high", seed="0", backend="dragonfly")
    assert list(analyze.checked_pairs([row])) == [(("middle_gap", "high", 0), None)]
    with pytest.raises(ValueError, match="duplicate"):
        list(analyze.checked_pairs([row, row]))


def test_budget_mismatch_rejected():
    row = dict(
        workload="middle_gap",
        pressure="high",
        seed="0",
        backend="dragonfly",
        effective_capacity_bytes="2",
    )
    other = dict(row, backend="lmcache_lru", effective_capacity_bytes="3")
    with pytest.raises(ValueError, match="mismatched"):
        list(analyze.checked_pairs([row, other]))
