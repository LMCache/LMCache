# SPDX-License-Identifier: Apache-2.0
"""Tests for the LMCache cache simulator tool."""

# Standard
from pathlib import Path
import json
import tempfile

# Third Party
import pytest

# First Party
from lmcache.tools.cache_simulator.lru_cache import LRUCache, LRUCacheFast
from lmcache.tools.cache_simulator.simulator import (
    _percentiles,
    compute_kv_bytes_per_chunk,
    load_lookup_events,
    print_statistics,
    simulate,
    simulate_capacity_sweep,
)

# ---------------------------------------------------------------------------
# LRUCacheFast
# ---------------------------------------------------------------------------


class TestLRUCacheFast:
    def test_basic_insert_and_contains(self):
        cache = LRUCacheFast(3)
        cache.insert("a")
        assert cache.contains("a")
        assert not cache.contains("b")

    def test_evicts_lru_when_full(self):
        cache = LRUCacheFast(2)
        cache.insert("a")
        cache.insert("b")
        cache.insert("c")  # should evict "a"
        assert not cache.contains("a")
        assert cache.contains("b")
        assert cache.contains("c")
        assert cache.eviction_count == 1

    def test_access_refreshes_lru_order(self):
        cache = LRUCacheFast(2)
        cache.insert("a")
        cache.insert("b")
        cache.access("a")  # "a" is now MRU; "b" is LRU
        cache.insert("c")  # should evict "b"
        assert cache.contains("a")
        assert not cache.contains("b")
        assert cache.contains("c")

    def test_insert_existing_key_does_not_grow(self):
        cache = LRUCacheFast(2)
        cache.insert("a")
        cache.insert("a")
        assert len(cache) == 1
        assert cache.eviction_count == 0

    def test_capacity_one(self):
        cache = LRUCacheFast(1)
        cache.insert("a")
        cache.insert("b")
        assert not cache.contains("a")
        assert cache.contains("b")
        assert cache.eviction_count == 1

    def test_invalid_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            LRUCacheFast(-1)


# ---------------------------------------------------------------------------
# LRUCache
# ---------------------------------------------------------------------------


class TestLRUCache:
    def test_basic_insert_and_contains(self):
        cache = LRUCache(3)
        cache.insert("a")
        assert cache.contains("a")
        assert not cache.contains("z")

    def test_evicts_lru_when_full(self):
        cache = LRUCache(2)
        cache.insert("a")
        cache.insert("b")
        cache.insert("c")  # evicts "a"
        assert not cache.contains("a")
        assert cache.eviction_count == 1

    def test_position_mru_is_zero(self):
        cache = LRUCache(3)
        cache.insert("a")
        cache.insert("b")
        cache.insert("c")
        # "c" was inserted last → MRU → position 0
        assert cache.position("c") == 0
        # "a" was inserted first → LRU → position 2
        assert cache.position("a") == 2

    def test_access_moves_to_mru(self):
        cache = LRUCache(3)
        cache.insert("a")
        cache.insert("b")
        cache.insert("c")
        cache.access("a")  # "a" becomes MRU
        assert cache.position("a") == 0
        assert cache.position("c") == 1
        assert cache.position("b") == 2

    def test_invalid_capacity_raises(self) -> None:
        with pytest.raises(ValueError):
            LRUCache(-1)


@pytest.mark.parametrize("cache_cls", [LRUCacheFast, LRUCache])
def test_insert_returns_evicted_key(cache_cls: type[LRUCacheFast | LRUCache]) -> None:
    """Callers can remove the same key from their secondary index."""
    cache = cache_cls(2)
    assert cache.insert("a") is None
    assert cache.insert("b") is None
    assert cache.insert("a") is None
    assert cache.insert("c") == "b"
    assert cache.contains("a")
    assert cache.contains("c")
    assert not cache.contains("b")
    assert cache.eviction_count == 1


@pytest.mark.parametrize("cache_cls", [LRUCacheFast, LRUCache])
def test_zero_capacity_cache_stays_empty(
    cache_cls: type[LRUCacheFast | LRUCache],
) -> None:
    """A cache with no slots must never admit or evict an entry."""
    cache = cache_cls(0)
    for key in ["a", "b", "a"]:
        assert cache.insert(key) is None
        assert not cache.contains(key)
        assert len(cache) == 0
    assert cache.eviction_count == 0


@pytest.mark.parametrize("fast", [False, True])
def test_simulation_rejects_negative_capacity(fast: bool) -> None:
    """A negative byte budget cannot describe a cache."""
    with pytest.raises(ValueError, match="capacity must be >= 0"):
        simulate([], cache_capacity_bytes=-1, kv_bytes_per_chunk=1024, fast=fast)


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("capacity_bytes", [0, 1, 1023, 1024])
def test_simulation_capacity_respects_chunk_footprint(
    fast: bool, capacity_bytes: int
) -> None:
    """Repeated lookups can hit only if the budget fits a complete chunk."""
    event = {"chunk_hashes": ["0xaa"], "seq_len": 256, "chunk_size": 256}
    result = simulate(
        [event, event], capacity_bytes, kv_bytes_per_chunk=1024, fast=fast
    )
    slots = capacity_bytes // 1024
    assert result["cache_capacity_chunks"] == slots
    assert result["cache_size_at_end_chunks"] == slots
    assert result["total_requests"] == 2
    assert result["total_tokens"] == 512
    assert result["total_hit_tokens"] == slots * 256
    assert result["total_miss_tokens"] == 512 - slots * 256
    assert result["token_hit_rate"] == slots * 0.5
    assert result["eviction_count"] == 0
    if not fast:
        assert result["per_request_token_hit_rates"] == [0.0, float(slots)]
        assert result["hit_prefix_lengths"] == [0, slots]


# ---------------------------------------------------------------------------
# compute_kv_bytes_per_chunk
# ---------------------------------------------------------------------------


class TestComputeKvBytesPerChunk:
    def test_float16(self):
        event = {"shapes": [[32, 256, 128]], "dtypes": ["float16"]}
        assert compute_kv_bytes_per_chunk(event) == 32 * 256 * 128 * 2

    def test_multiple_tensors(self):
        # Two tensors: one float16, one float8_e4m3fn
        event = {
            "shapes": [[4, 256, 64], [4, 256, 64]],
            "dtypes": ["float16", "float8_e4m3fn"],
        }
        expected = 4 * 256 * 64 * 2 + 4 * 256 * 64 * 1
        assert compute_kv_bytes_per_chunk(event) == expected

    def test_torch_qualified_dtype(self):
        # The server serialises dtypes as str(torch.dtype), so a float8 KV
        # cache is logged as "torch.float8_e4m3fn"
        event = {"shapes": [[32, 256, 128]], "dtypes": ["torch.float8_e4m3fn"]}
        assert compute_kv_bytes_per_chunk(event) == 32 * 256 * 128 * 1

    def test_torch_qualified_and_bare_dtypes_mixed(self):
        event = {
            "shapes": [[4, 256, 64], [4, 256, 64]],
            "dtypes": ["torch.float16", "float8_e4m3fn"],
        }
        expected = 4 * 256 * 64 * 2 + 4 * 256 * 64 * 1
        assert compute_kv_bytes_per_chunk(event) == expected

    def test_unknown_qualified_dtype_still_warns(self):
        event = {"shapes": [[2, 2]], "dtypes": ["torch.float64"]}
        with pytest.warns(UserWarning, match="Unknown dtype 'torch.float64'"):
            assert compute_kv_bytes_per_chunk(event) == 0

    def test_empty_shapes_returns_zero(self):
        assert compute_kv_bytes_per_chunk({"shapes": [], "dtypes": []}) == 0

    def test_missing_fields_returns_zero(self):
        assert compute_kv_bytes_per_chunk({}) == 0


# ---------------------------------------------------------------------------
# load_lookup_events
# ---------------------------------------------------------------------------


class TestLoadLookupEvents:
    def _write_jsonl(self, lines):
        f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, dir="/tmp")
        for line in lines:
            f.write(json.dumps(line) + "\n")
        f.close()
        return Path(f.name)

    def test_loads_and_sorts_by_timestamp(self):
        path = self._write_jsonl(
            [
                {
                    "timestamp": 2.0,
                    "chunk_hashes": ["0xbb"],
                    "seq_len": 256,
                    "chunk_size": 256,
                },
                {
                    "timestamp": 1.0,
                    "chunk_hashes": ["0xaa"],
                    "seq_len": 256,
                    "chunk_size": 256,
                },
            ]
        )
        events = load_lookup_events([path])
        assert events[0]["chunk_hashes"] == ["0xaa"]
        assert events[1]["chunk_hashes"] == ["0xbb"]
        path.unlink()

    def test_model_filter(self):
        path = self._write_jsonl(
            [
                {
                    "timestamp": 1.0,
                    "model_name": "A",
                    "chunk_hashes": [],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
                {
                    "timestamp": 2.0,
                    "model_name": "B",
                    "chunk_hashes": [],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
            ]
        )
        events = load_lookup_events([path], model="A")
        assert len(events) == 1
        assert events[0]["model_name"] == "A"
        path.unlink()

    def test_max_samples(self):
        path = self._write_jsonl(
            [
                {
                    "timestamp": float(i),
                    "chunk_hashes": [],
                    "seq_len": 0,
                    "chunk_size": 256,
                }
                for i in range(10)
            ]
        )
        events = load_lookup_events([path], max_samples=3)
        assert len(events) == 3
        path.unlink()

    def test_skips_malformed_lines(self):
        f = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, dir="/tmp")
        f.write(
            '{"timestamp": 1.0, "chunk_hashes": [], "seq_len": 0, "chunk_size": 256}\n'
        )
        f.write("not json\n")
        f.write(
            '{"timestamp": 2.0, "chunk_hashes": [], "seq_len": 0, "chunk_size": 256}\n'
        )
        f.close()
        # Standard
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            events = load_lookup_events([Path(f.name)])
        assert len(events) == 2
        Path(f.name).unlink()

    def test_nan_timestamp_raises_with_file_and_line(self):
        path = self._write_jsonl(
            [
                {"timestamp": 0, "chunk_hashes": [], "seq_len": 0, "chunk_size": 256},
                {"timestamp": 1, "chunk_hashes": [], "seq_len": 0, "chunk_size": 256},
                {"timestamp": 2, "chunk_hashes": [], "seq_len": 0, "chunk_size": 256},
                {
                    "timestamp": float("nan"),
                    "chunk_hashes": [],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
                {"timestamp": 0, "chunk_hashes": [], "seq_len": 0, "chunk_size": 256},
            ]
        )
        try:
            with pytest.raises(ValueError) as exc_info:
                load_lookup_events([path], max_samples=2)
            message = str(exc_info.value)
            assert str(path) in message
            assert ":4:" in message
            assert "invalid timestamp" in message
        finally:
            path.unlink()

    @pytest.mark.parametrize(
        "timestamp",
        [
            pytest.param(float("nan"), id="nan"),
            pytest.param(float("inf"), id="pos-inf"),
            pytest.param(float("-inf"), id="neg-inf"),
        ],
    )
    def test_non_finite_timestamp_raises(self, timestamp):
        path = self._write_jsonl(
            [
                {
                    "timestamp": timestamp,
                    "chunk_hashes": [],
                    "seq_len": 0,
                    "chunk_size": 256,
                }
            ]
        )
        try:
            with pytest.raises(ValueError, match="invalid timestamp"):
                load_lookup_events([path])
        finally:
            path.unlink()

    @pytest.mark.parametrize(
        "timestamp",
        [
            pytest.param(True, id="bool"),
            pytest.param("10", id="string"),
            pytest.param(None, id="null"),
        ],
    )
    def test_non_numeric_timestamp_raises(self, timestamp):
        path = self._write_jsonl(
            [
                {
                    "timestamp": timestamp,
                    "chunk_hashes": [],
                    "seq_len": 0,
                    "chunk_size": 256,
                }
            ]
        )
        try:
            with pytest.raises(ValueError, match="invalid timestamp"):
                load_lookup_events([path])
        finally:
            path.unlink()

    def test_huge_integer_timestamp_raises_value_error(self):
        path = self._write_jsonl(
            [
                {
                    "timestamp": 10**400,
                    "chunk_hashes": [],
                    "seq_len": 0,
                    "chunk_size": 256,
                }
            ]
        )
        try:
            with pytest.raises(ValueError, match="invalid timestamp"):
                load_lookup_events([path])
        finally:
            path.unlink()

    def test_nan_timestamp_rejected_without_sample_limit(self):
        path = self._write_jsonl(
            [
                {"timestamp": 1.0, "chunk_hashes": [], "seq_len": 0, "chunk_size": 256},
                {
                    "timestamp": float("nan"),
                    "chunk_hashes": [],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
            ]
        )
        try:
            with pytest.raises(ValueError, match="invalid timestamp"):
                load_lookup_events([path], max_samples=None)
        finally:
            path.unlink()

    def test_valid_integer_and_fractional_timestamps_sort(self):
        path = self._write_jsonl(
            [
                {
                    "timestamp": 1,
                    "chunk_hashes": ["b"],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
                {
                    "timestamp": 0.5,
                    "chunk_hashes": ["a"],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
            ]
        )
        try:
            events = load_lookup_events([path])
            assert [e["chunk_hashes"] for e in events] == [["a"], ["b"]]
            assert [e["timestamp"] for e in events] == [0.5, 1]
        finally:
            path.unlink()

    def test_missing_timestamp_defaults_to_zero_when_sorting(self):
        path = self._write_jsonl(
            [
                {
                    "timestamp": 1.0,
                    "chunk_hashes": ["late"],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
                {"chunk_hashes": ["missing"], "seq_len": 0, "chunk_size": 256},
            ]
        )
        try:
            events = load_lookup_events([path])
            assert [e["chunk_hashes"] for e in events] == [
                ["missing"],
                ["late"],
            ]
            assert "timestamp" not in events[0]
        finally:
            path.unlink()

    def test_zero_and_fractional_timestamps_are_preserved(self):
        path = self._write_jsonl(
            [
                {
                    "timestamp": 0.5,
                    "chunk_hashes": ["half"],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
                {
                    "timestamp": 0,
                    "chunk_hashes": ["zero"],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
                {
                    "timestamp": 1,
                    "chunk_hashes": ["one"],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
            ]
        )
        try:
            events = load_lookup_events([path])
            assert [e["timestamp"] for e in events] == [0, 0.5, 1]
            assert [e["chunk_hashes"] for e in events] == [["zero"], ["half"], ["one"]]
        finally:
            path.unlink()

    def test_model_filter_runs_before_timestamp_validation(self):
        path = self._write_jsonl(
            [
                {
                    "timestamp": float("nan"),
                    "model_name": "other",
                    "chunk_hashes": [],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
                {
                    "timestamp": 1.0,
                    "model_name": "current",
                    "chunk_hashes": ["ok"],
                    "seq_len": 0,
                    "chunk_size": 256,
                },
            ]
        )
        try:
            events = load_lookup_events([path], model="current")
            assert len(events) == 1
            assert events[0]["model_name"] == "current"
            assert events[0]["chunk_hashes"] == ["ok"]
        finally:
            path.unlink()


# ---------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "budgets",
    [
        [],
        [8],
        list(range(24)),
        [0, 1, 7] * 10,
        [24, 0, 7, 8, 16, 15, 8, 32, 48, 40, 56, 64, 72, 80, 88, 96],
    ],
)
def test_capacity_sweep_matches_fast_replay(budgets: list[int]) -> None:
    """Check prefix breaks, repeated keys, suffix refreshes and tail tokens."""
    events = [
        {"chunk_hashes": ["a", "b", "c"], "seq_len": 12, "chunk_size": 4},
        {"chunk_hashes": ["b", "c", "b"], "seq_len": 7, "chunk_size": 2},
        {"chunk_hashes": ["b", "x", "c"], "seq_len": 12, "chunk_size": 4},
        {"chunk_hashes": ["c", "x"], "seq_len": 8, "chunk_size": 4},
        {"chunk_hashes": [], "seq_len": 3, "chunk_size": 4},
    ]
    expected = [simulate(events, b, 8, fast=True)["token_hit_rate"] for b in budgets]
    assert simulate_capacity_sweep(events, budgets, 8) == expected
    assert simulate_capacity_sweep([], budgets, 8) == [0.0] * len(budgets)


def test_capacity_sweep_uses_forward_lru_order() -> None:
    """The second request evicts A at one slot but retains it at two."""
    events = [
        {"chunk_hashes": hashes, "seq_len": len(hashes), "chunk_size": 1}
        for hashes in [["A"], ["A", "B"], ["A"]]
    ]
    budgets = list(range(1, 31))
    assert simulate_capacity_sweep(events, budgets, 1) == [0.25] + [0.5] * 29


def test_capacity_sweep_matches_replay_after_eviction() -> None:
    """Forward insertion evicts A before B when X arrives at two slots."""
    events = [
        {"chunk_hashes": hashes, "seq_len": len(hashes), "chunk_size": 1}
        for hashes in [["A", "B"], ["X"], ["A", "B"]]
    ]
    budgets = list(range(1, 31))
    expected = [simulate(events, b, 1, fast=True)["token_hit_rate"] for b in budgets]
    assert expected[1] == 0.0
    assert simulate_capacity_sweep(events, budgets, 1) == expected


@pytest.mark.parametrize("budget, cost", [(-1, 8), (8, 0), (8, -1)])
def test_capacity_sweep_rejects_invalid_sizes(budget: int, cost: int) -> None:
    with pytest.raises(ValueError):
        simulate_capacity_sweep([], [*range(10), budget], cost)


class TestSimulate:
    """Core simulation correctness tests."""

    def _make_events(self, specs):
        """Build minimal event dicts from (chunk_hashes, seq_len) pairs."""
        return [
            {"chunk_hashes": hashes, "seq_len": seq_len, "chunk_size": 256}
            for hashes, seq_len in specs
        ]

    def test_cold_cache_zero_hits(self):
        events = self._make_events(
            [
                (["0xaa", "0xbb"], 600),
            ]
        )
        res = simulate(events, cache_capacity_bytes=100, kv_bytes_per_chunk=1)
        assert res["token_hit_rate"] == 0.0
        assert res["total_hit_tokens"] == 0
        assert res["total_tokens"] == 600

    def test_second_identical_request_hits(self):
        # r1: cold miss; r2: full prefix hit (2 chunks × 256 = 512 tokens)
        events = self._make_events(
            [
                (["0xaa", "0xbb"], 600),
                (["0xaa", "0xbb"], 600),
            ]
        )
        res = simulate(events, cache_capacity_bytes=100, kv_bytes_per_chunk=1)
        assert res["total_hit_tokens"] == 512
        assert res["total_tokens"] == 1200
        assert abs(res["token_hit_rate"] - 512 / 1200) < 1e-9

    def test_prefix_semantics_breaks_on_first_miss(self):
        # r1 populates 0xaa, 0xbb, 0xcc
        # r2: 0xaa hits, 0xdd misses → prefix=1; 0xbb is in cache but not counted
        events = self._make_events(
            [
                (["0xaa", "0xbb", "0xcc"], 768),
                (["0xaa", "0xdd", "0xbb"], 768),
            ]
        )
        res = simulate(events, cache_capacity_bytes=100, kv_bytes_per_chunk=1)
        # Only 0xaa is a prefix hit in r2 → 1 × 256 = 256 hit tokens
        assert res["total_hit_tokens"] == 256

    def test_tail_tokens_always_miss(self):
        # seq_len=300, chunk_size=256 → 1 full chunk + 44 tail tokens
        # On second request the full chunk hits but tail is always a miss
        events = self._make_events(
            [
                (["0xaa"], 300),
                (["0xaa"], 300),
            ]
        )
        res = simulate(events, cache_capacity_bytes=100, kv_bytes_per_chunk=1)
        # hit tokens = 256, total = 600 → tail (44 tokens per request) is miss
        assert res["total_hit_tokens"] == 256
        assert res["total_tokens"] == 600

    def test_eviction_reduces_hits(self):
        # capacity = 1 chunk; insert 0xaa then 0xbb evicts 0xaa
        events = self._make_events(
            [
                (["0xaa"], 256),  # populates 0xaa
                (["0xbb"], 256),  # evicts 0xaa, populates 0xbb
                (["0xaa"], 256),  # 0xaa was evicted → miss; evicts 0xbb
            ]
        )
        res = simulate(events, cache_capacity_bytes=1, kv_bytes_per_chunk=1)
        assert res["total_hit_tokens"] == 0
        assert res["eviction_count"] == 2

    def test_spans_after_eviction_and_reinsertion(self) -> None:
        """A reinserted chunk starts a new span but keeps its earlier hits."""
        events = self._make_events(
            [
                (["a", "b"], 512),
                (["a", "c", "b"], 768),
                (["b", "a"], 512),
                (["a"], 256),
            ]
        )
        result = simulate(events, cache_capacity_bytes=2, kv_bytes_per_chunk=1)
        assert result["hit_prefix_lengths"] == [0, 1, 1, 1]
        assert result["global_span_distribution"] == [2, 1, 1]
        assert result["chunk_reuse_counts"] == {"a": 2, "b": 1}

    def test_fast_mode_matches_normal_token_hit_rate(self):
        events = self._make_events(
            [
                (["0xaa", "0xbb"], 600),
                (["0xaa", "0xbb"], 600),
                (["0xcc"], 300),
            ]
        )
        cap, bpc = 100, 1
        res_normal = simulate(events, cap, bpc, fast=False)
        res_fast = simulate(events, cap, bpc, fast=True)
        assert abs(res_normal["token_hit_rate"] - res_fast["token_hit_rate"]) < 1e-9

    def test_invalid_kv_bytes_raises(self):
        with pytest.raises(ValueError):
            simulate([], cache_capacity_bytes=100, kv_bytes_per_chunk=0)


# ---------------------------------------------------------------------------
# Percentiles
# ---------------------------------------------------------------------------


class TestPercentiles:
    def test_whole_ranks_do_not_advance_to_the_next_sample(self):
        vals = [float(i) for i in range(1, 101)]
        # Every one of these lands on a whole rank, the case where treating the
        # rank as a 0-based index reports the single worst sample as p99.
        assert _percentiles(vals, [25, 50, 75, 90, 99]) == {
            "p25": 25.0,
            "p50": 50.0,
            "p75": 75.0,
            "p90": 90.0,
            "p99": 99.0,
        }

    def test_fractional_rank_rounds_up(self):
        vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
        # 50 × 7 / 100 = 3.5 → rank 4 → index 3
        assert _percentiles(vals, [50]) == {"p50": 40.0}


# ---------------------------------------------------------------------------
# print_statistics
# ---------------------------------------------------------------------------


class TestPrintStatistics:
    def test_reported_p99_is_the_ninety_ninth_sample_not_the_max(self, capsys):
        events = [
            {"chunk_hashes": ["0xaa"], "seq_len": 300, "chunk_size": 256},
            {"chunk_hashes": ["0xaa"], "seq_len": 300, "chunk_size": 256},
        ]
        results = simulate(events, cache_capacity_bytes=100, kv_bytes_per_chunk=1)
        results["hit_prefix_lengths"] = list(range(1, 101))

        print_statistics(results)

        stat2 = capsys.readouterr().out.split("Stat 2")[1]
        p99 = next(
            line for line in stat2.splitlines() if line.strip().startswith("p99")
        )
        assert p99.endswith(": 99")
