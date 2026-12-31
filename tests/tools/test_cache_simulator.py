# SPDX-License-Identifier: Apache-2.0
"""Tests for the LMCache cache simulator tool."""

# Standard
from pathlib import Path
import json
import subprocess
import sys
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
from tests.import_utils import lmcache_subprocess_env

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

    def test_insert_returns_evicted_key(self) -> None:
        """Callers can remove the same key from their secondary index."""
        cache = LRUCacheFast(2)
        assert cache.insert("a") is None
        assert cache.insert("b") is None
        assert cache.insert("a") is None
        assert cache.insert("c") == "b"
        assert cache.contains("a")
        assert cache.contains("c")
        assert not cache.contains("b")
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

    def test_small_sample_bounds_memory(self, tmp_path: Path) -> None:
        """A small sample should not keep the entire decoded trace in memory."""
        path = tmp_path / "events.jsonl"
        hashes = ["ab" * 16] * 64
        with path.open("w", encoding="utf-8") as stream:
            for ts in range(1024, 0, -1):
                row = {"timestamp": ts, "chunk_hashes": hashes}
                stream.write(json.dumps(row) + "\n")

        # tracemalloc also sees allocations from unrelated threads in this process.
        measure = """
from pathlib import Path
import json
import sys
import tracemalloc

from lmcache.tools.cache_simulator.simulator import load_lookup_events

tracemalloc.start()
tracemalloc.clear_traces()
events = load_lookup_events([Path(sys.argv[1])], max_samples=8)
peak = tracemalloc.get_traced_memory()[1]
print(json.dumps([peak, [e["timestamp"] for e in events]]))
"""
        output = subprocess.check_output(
            [sys.executable, "-c", measure, str(path)],
            env=lmcache_subprocess_env(),
            text=True,
            timeout=60,
        )
        peak_bytes, timestamps = json.loads(output.splitlines()[-1])
        assert timestamps == list(range(1, 9))
        # The encoded file alone is over 2 MiB, well above eight decoded rows.
        assert peak_bytes < path.stat().st_size

    @pytest.mark.parametrize("limit", [None, 0, -1, 3, 10])
    def test_max_samples_keeps_all(self, tmp_path: Path, limit: int | None) -> None:
        """Disabled and non-binding limits still return every row in order."""
        path = tmp_path / "events.jsonl"
        path.write_text(
            '{"timestamp": 2}\n{"timestamp": 1}\n{"timestamp": 3}\n',
            encoding="utf-8",
        )
        events = load_lookup_events([path], max_samples=limit)
        assert [e["timestamp"] for e in events] == [1, 2, 3]

    def test_single_sample_after_malformed_line(self, tmp_path: Path) -> None:
        """Keep scanning for earlier events and warn even after reaching the limit."""
        path = tmp_path / "events.jsonl"
        path.write_text(
            '{"timestamp": 2}\n{"timestamp": 1}\nnot json\n{"request_id": "zero"}\n',
            encoding="utf-8",
        )
        with pytest.warns(UserWarning, match=r":3: skipping malformed JSON"):
            events = load_lookup_events([path], max_samples=1)
        assert events == [{"request_id": "zero"}]

    def test_max_samples_across_files(self, tmp_path: Path) -> None:
        """Keep the earliest matching events, breaking ties in input order."""
        first = tmp_path / "lookup_hashes_1.jsonl"
        second = tmp_path / "lookup_hashes_2.jsonl"
        first.write_text(
            '{"timestamp": 0, "model_name": "B"}\n'
            '{"timestamp": 8, "model_name": "A"}\n'
            '{"timestamp": 2, "model_name": "A", "request_id": "first"}\n'
            '{"timestamp": 4, "model_name": "A"}\n'
            '{"timestamp": 5, "model_name": "A"}\n',
            encoding="utf-8",
        )
        second.write_text(
            '{"timestamp": 2, "model_name": "A", "request_id": "second"}\n'
            '{"timestamp": 6, "model_name": "A"}\n'
            '{"timestamp": 1, "model_name": "A", "request_id": "earliest"}\n',
            encoding="utf-8",
        )

        full = load_lookup_events([tmp_path], model="A")
        assert [e["request_id"] for e in full[:2]] == ["earliest", "first"]
        for limit in (1, 2, 3, 4, 7, 8):
            assert (
                load_lookup_events([tmp_path], model="A", max_samples=limit)
                == full[:limit]
            )

    @pytest.mark.parametrize(
        "value, limit",
        [
            ("NaN", None),
            ("NaN", 1),
            ("1e999", 1),
            ("null", None),
            ("true", None),
            ('"1"', None),
        ],
    )
    def test_invalid_timestamp(
        self, tmp_path: Path, value: str, limit: int | None
    ) -> None:
        """Report the physical line even if the sample is already full."""
        path = tmp_path / "events.jsonl"
        path.write_text(
            f'{{"timestamp": 0}}\n\n{{"timestamp": 1}}\n{{"timestamp": {value}}}\n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=r"events\.jsonl:4: .*timestamp"):
            load_lookup_events([path], max_samples=limit)

    @pytest.mark.parametrize(
        "command",
        [
            ["simulate", "--cache-capacity-gib", "1"],
            ["sweep"],
            ["gen-dataset", "--tokenizer", "."],
        ],
    )
    def test_cli_reports_invalid_timestamp(
        self, tmp_path: Path, command: list[str]
    ) -> None:
        """Report the offending line without overwriting a previous run."""
        path = tmp_path / "events.jsonl"
        path.write_text('{"timestamp": 1}\n{"timestamp": NaN}\n', encoding="utf-8")
        output = tmp_path / "report"
        output.write_bytes(b"previous")
        cli = [sys.executable, "-m", "lmcache.cli.main", "tool", "cache-simulator"]
        result = subprocess.run(
            [*cli, *command, "-i", str(path), "-n", "1", "-o", str(output)],
            env=lmcache_subprocess_env(),
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 1, result.stderr
        assert f"{path}:2:" in result.stderr and "timestamp" in result.stderr
        assert "Traceback" not in result.stderr
        assert output.read_bytes() == b"previous"

    def test_timestamp_after_model_filter(self, tmp_path: Path) -> None:
        """Only validate timestamps of matching events and leave their fields intact."""
        path = tmp_path / "events.jsonl"
        events = [
            {"model_name": "A", "timestamp": 10**400},
            {"model_name": "A"},
            {"model_name": "A", "timestamp": -0.0},
        ]
        path.write_text(
            '{"model_name": "B", "timestamp": NaN}\n'
            + "".join(json.dumps(row) + "\n" for row in events),
            encoding="utf-8",
        )
        assert load_lookup_events([path], model="A") == [
            events[1],
            events[2],
            events[0],
        ]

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
