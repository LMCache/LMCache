# SPDX-License-Identifier: Apache-2.0
"""Blend matcher tests: optimized vs current lookup equivalence, and
content-fingerprint dedup (``--enable-dedup-content-fingerprint``).

Merged from test_optimized_lookup.py and test_blend_dedup_content.py in
the blend package split.

Optimized vs current lookup — pure-Python module test.

Compares two lookup designs over the same matcher state:

* ``current_lookup`` — single ``match_sub_sequence`` call returning one
  flat list; each result is classified as prefix/non-prefix at retrieve
  time via ``old_st == cur_st``.

* ``optimal_lookup`` — chain-walk first (contiguous aligned prefix),
  matcher probe filtered to ``cur_chunk_idx >= K``, partitioned into
  ``prefix_hits`` / ``cb_aligned`` / ``cb_shifted``.

Both paths share the same matcher (same registrations, same hashes), so the
union of optimal's buckets must equal the the current lookup result set (after dedupe).
Re-rope decisions must match: ``cb_shifted`` ↔ ``old_st != cur_st``,
``prefix_hits ∪ cb_aligned`` ↔ ``old_st == cur_st``.
"""

# Standard
from collections.abc import Callable
from dataclasses import dataclass
import time

# Third Party
import numpy as np
import pytest

# First Party
from lmcache.v1.common.custom_types import CBMatchResult
from lmcache.v1.common.token_hasher import rolling_hash_windows_numba
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.multiprocess.modules.blend.matcher import (
    BlendTokenRangeMatcher,
    _unique_token_coverage,
    covered_chunks,
    merge_intervals,
)

CHUNK_SIZE = 256
# vLLM v1's typical paged-block size; retrieve drops cur_st % BLOCK_SIZE != 0.
BLOCK_SIZE = 16
COMPACT_ID_TEST_TABLE_SIZE = 8


class _SmallTableBlendTokenRangeMatcher(BlendTokenRangeMatcher):
    """Use a small direct-address table for compact-ID lifecycle tests."""

    _TABLE_BITS: int = 3
    _TABLE_SIZE: int = COMPACT_ID_TEST_TABLE_SIZE


# ---------------------------------------------------------------------------
# Lookup implementations under test
# ---------------------------------------------------------------------------


def _greedy_leftmost_dedupe(matches: list[CBMatchResult]) -> list[CBMatchResult]:
    """Drop overlapping matches keeping the leftmost — same as the current lookup."""
    matches = sorted(matches, key=lambda r: r.cur_st)
    out: list[CBMatchResult] = []
    covered_end = -1
    for r in matches:
        if r.cur_st >= covered_end:
            out.append(r)
            covered_end = r.cur_ed
    return out


def current_lookup(
    matcher: BlendTokenRangeMatcher,
    query: list[int],
) -> list[CBMatchResult]:
    """Mirror of the current lookup body (without the storage-prefetch round)."""
    matches = matcher.match_sub_sequence(query)
    return _greedy_leftmost_dedupe(matches)


@dataclass
class OptimalLookupResult:
    """Three-bucket plan emitted by the optimal lookup."""

    prefix_hits: list[CBMatchResult]  # chain walk; old_st == cur_st, contiguous from 0
    cb_aligned: list[CBMatchResult]  # matcher hit; old_st == cur_st, past chain break
    cb_shifted: list[CBMatchResult]  # matcher hit; old_st != cur_st


def _simulate_chain_walk(
    matches_by_chunk: dict[int, CBMatchResult],
    num_chunks: int,
) -> list[CBMatchResult]:
    """Longest contiguous prefix where each chunk i has an aligned match.

    Stand-in for the real chain walker, which probes storage by chained
    chunk hash. Here we use ``matches_by_chunk`` (built from the matcher's
    output) as the ground truth for "chunk i is in storage and aligns".
    """
    out: list[CBMatchResult] = []
    for i in range(num_chunks):
        m = matches_by_chunk.get(i)
        if m is None or m.old_st != m.cur_st:
            break
        out.append(m)
    return out


def optimal_lookup(
    matcher: BlendTokenRangeMatcher,
    query: list[int],
    chunk_size: int,
    chain_walk_fn=None,
) -> OptimalLookupResult:
    """Chain walk + filtered matcher probe + three-bucket partition.

    Args:
        matcher: matcher with registered chunks.
        query: Query token sequence.
        chunk_size: Chunk size.
        chain_walk_fn: Optional callable ``(query, chunk_size) -> list[CBMatchResult]``
            that simulates the chain-walk storage probe **without** touching the
            matcher. When provided and it covers the full query, the matcher
            probe is skipped (early-out). When ``None``, the chain walk is
            derived from the matcher's own output (no early-out — used by
            equivalence tests to keep the implementation closed-form).
    """
    num_chunks = len(query) // chunk_size

    if chain_walk_fn is not None:
        prefix_hits = chain_walk_fn(query, chunk_size)
        if len(prefix_hits) == num_chunks:
            return OptimalLookupResult(
                prefix_hits=prefix_hits, cb_aligned=[], cb_shifted=[]
            )
        K = len(prefix_hits)
        matches = _greedy_leftmost_dedupe(matcher.match_sub_sequence(query))
    else:
        matches = _greedy_leftmost_dedupe(matcher.match_sub_sequence(query))
        aligned_by_chunk: dict[int, CBMatchResult] = {}
        for m in matches:
            if m.cur_st % chunk_size == 0 and m.old_st == m.cur_st:
                aligned_by_chunk.setdefault(m.cur_st // chunk_size, m)
        prefix_hits = _simulate_chain_walk(aligned_by_chunk, num_chunks)
        K = len(prefix_hits)

    cb_aligned: list[CBMatchResult] = []
    cb_shifted: list[CBMatchResult] = []
    for m in matches:
        if m.cur_st // chunk_size < K:
            continue  # already covered by prefix_hits
        if m.old_st == m.cur_st:
            cb_aligned.append(m)
        else:
            cb_shifted.append(m)

    return OptimalLookupResult(
        prefix_hits=prefix_hits,
        cb_aligned=cb_aligned,
        cb_shifted=cb_shifted,
    )


def make_chain_walk_storage(
    stored_chunks: list[tuple[int, list[int]]],
) -> Callable:
    """Build a chain-walk callable backed by a dict.

    Models the real chain-walk path: walks contiguous chunks from position 0,
    probes a fast in-memory map keyed by ``(chunk_idx, tuple(tokens))``, stops
    at the first miss. **Does not** touch the matcher.

    Args:
        stored_chunks: List of ``(chunk_idx, tokens)`` pairs known to be in
            storage at that chunk index.

    Returns:
        Function ``(query, chunk_size) -> list[CBMatchResult]``.
    """
    storage: dict[tuple[int, tuple[int, ...]], bytes] = {}
    for idx, toks in stored_chunks:
        storage[(idx, tuple(toks))] = ObjectKey.IntHash2Bytes(900000 + idx)

    def walk(query: list[int], chunk_size: int) -> list[CBMatchResult]:
        out: list[CBMatchResult] = []
        for i in range(len(query) // chunk_size):
            toks = tuple(query[i * chunk_size : (i + 1) * chunk_size])
            h = storage.get((i, toks))
            if h is None:
                break
            out.append(
                CBMatchResult(
                    old_st=i * chunk_size,
                    old_ed=(i + 1) * chunk_size,
                    cur_st=i * chunk_size,
                    cur_ed=(i + 1) * chunk_size,
                    hash=h,
                )
            )
        return out

    return walk


def match_strided(
    matcher: BlendTokenRangeMatcher,
    query: list[int],
    chunk_size: int,
    stride: int,
    start_pos: int = 0,
) -> list[CBMatchResult]:
    """Aligned-only probe — same hash function as the current lookup but only probes
    positions ``{start_pos, start_pos + stride, start_pos + 2*stride, ...}``.

    Equivalent to the current ``match_sub_sequence`` post-filtered to
    ``cur_st % stride == 0 and cur_st >= start_pos``, except this version
    does not visit non-strided positions in its probe loop, so it scales
    as ``O(N / stride)`` instead of ``O(N)``.

    Accesses matcher internals directly — module test only.

    Args:
        matcher: matcher with registered chunks.
        query: Query token sequence.
        chunk_size: Chunk size (must match matcher.chunk_size).
        stride: Step between probe positions (e.g., BLOCK_SIZE).
        start_pos: First position to probe (used for trim — skip the
            chain-walk-covered prefix).
    """
    if len(query) < chunk_size:
        return []
    arr = np.array(query, dtype=np.uint64)
    rolling = rolling_hash_windows_numba(arr, chunk_size, matcher._BASE)
    n_positions = rolling.shape[0]

    with matcher._lock:
        if not matcher._chunk_token_hash:
            return []

        results: list[CBMatchResult] = []
        seen_cids: set[int] = set()
        mask = int(matcher._mask)
        for q_pos in range(start_pos, n_positions, stride):
            r = int(rolling[q_pos])
            cid = int(matcher._table_id[r & mask])
            if cid < 0 or cid in seen_cids:
                continue
            if r != matcher._chunk_poly_hash[cid]:
                continue  # bucket collision
            th = matcher._chunk_token_hash[cid]
            if th is None:
                continue  # evicted
            old_st = matcher._token_hash_to_start.get(th)
            if old_st is None:
                continue
            seen_cids.add(cid)
            results.append(
                CBMatchResult(
                    old_st=old_st,
                    old_ed=old_st + chunk_size,
                    cur_st=q_pos,
                    cur_ed=q_pos + chunk_size,
                    hash=th,
                )
            )
        return results


def optimal_lookup_aligned(
    matcher: BlendTokenRangeMatcher,
    query: list[int],
    chunk_size: int,
    block_size: int,
    chain_walk_fn,
) -> OptimalLookupResult:
    """Chain walk + block-aligned probe + chain-walk trim + fused partition.

    Implements Opts 1–3 from the design discussion:
    * Probe only at ``block_size`` stride (Opt 1) — zero coverage loss vs
      the current lookup because retrieve already drops non-block-aligned ``cur_st``.
    * Trim probe range to skip ``[0, K * chunk_size)`` (Opt 2) — the
      chain walk already covers it.
    * Partition into aligned/shifted in the same pass as the probe
      (Opt 3) — no extra Python loop.
    """
    num_chunks = len(query) // chunk_size

    prefix_hits = chain_walk_fn(query, chunk_size)
    if len(prefix_hits) == num_chunks:
        return OptimalLookupResult(
            prefix_hits=prefix_hits, cb_aligned=[], cb_shifted=[]
        )
    K = len(prefix_hits)
    start_pos = K * chunk_size

    raw = match_strided(matcher, query, chunk_size, block_size, start_pos=start_pos)
    raw = _greedy_leftmost_dedupe(raw)

    cb_aligned: list[CBMatchResult] = []
    cb_shifted: list[CBMatchResult] = []
    for m in raw:
        if m.old_st == m.cur_st:
            cb_aligned.append(m)
        else:
            cb_shifted.append(m)

    return OptimalLookupResult(
        prefix_hits=prefix_hits, cb_aligned=cb_aligned, cb_shifted=cb_shifted
    )


# ---------------------------------------------------------------------------
# Equivalence assertions
# ---------------------------------------------------------------------------


def _match_key(m: CBMatchResult) -> tuple[int, int, bytes]:
    return (m.cur_st, m.old_st, m.hash)


def assert_equivalent(
    cur_result: list[CBMatchResult],
    opt: OptimalLookupResult,
) -> None:
    """Optimal's three buckets cover the current lookup's list with no overlap
    and the same classes."""
    union = opt.prefix_hits + opt.cb_aligned + opt.cb_shifted

    # 1. Union == the current lookup (same set of match keys).
    cur_keys = {_match_key(m) for m in cur_result}
    union_keys = {_match_key(m) for m in union}
    assert union_keys == cur_keys, (
        f"Union mismatch:\n  Current only:   {cur_keys - union_keys}\n  "
        f"Opt only:  {union_keys - cur_keys}"
    )

    # 2. No bucket overlap.
    p_keys = {_match_key(m) for m in opt.prefix_hits}
    a_keys = {_match_key(m) for m in opt.cb_aligned}
    s_keys = {_match_key(m) for m in opt.cb_shifted}
    assert not (p_keys & a_keys), "prefix_hits ∩ cb_aligned non-empty"
    assert not (p_keys & s_keys), "prefix_hits ∩ cb_shifted non-empty"
    assert not (a_keys & s_keys), "cb_aligned ∩ cb_shifted non-empty"

    # 3. cb_shifted ↔ old_st != cur_st; prefix_hits ∪ cb_aligned ↔ aligned.
    for m in opt.prefix_hits:
        assert m.old_st == m.cur_st, "prefix_hits contains shifted match"
    for m in opt.cb_aligned:
        assert m.old_st == m.cur_st, "cb_aligned contains shifted match"
    for m in opt.cb_shifted:
        assert m.old_st != m.cur_st, "cb_shifted contains aligned match"

    # 4. prefix_hits is contiguous from chunk 0 and strictly ordered.
    for i, m in enumerate(opt.prefix_hits):
        assert m.cur_st == i * CHUNK_SIZE, (
            f"prefix_hits[{i}].cur_st = {m.cur_st}, expected {i * CHUNK_SIZE}"
        )


# ---------------------------------------------------------------------------
# Test fixtures
# ---------------------------------------------------------------------------


def _register(
    matcher: BlendTokenRangeMatcher,
    tokens: list[int],
    chunk_hash_seeds: list[int],
    position_offset: int = 0,
) -> None:
    hashes = [ObjectKey.IntHash2Bytes(s) for s in chunk_hash_seeds]
    matcher.on_new_token_hashes(tokens, hashes, position_offset=position_offset)


def _chunk(seed: int) -> list[int]:
    """Deterministic chunk_size tokens derived from seed; unique per seed."""
    return [seed * CHUNK_SIZE + i + 1 for i in range(CHUNK_SIZE)]


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------


class TestOptimizedLookupEquivalence:
    """Same matcher, two lookup paths — outputs must be equivalent."""

    def test_full_prefix_hit(self):
        """Query == stored sequence verbatim → all chunks become prefix_hits."""
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        stored = _chunk(1) + _chunk(2) + _chunk(3) + _chunk(4)
        _register(matcher, stored, [101, 102, 103, 104])

        cur = current_lookup(matcher, stored)
        opt = optimal_lookup(matcher, stored, CHUNK_SIZE)

        assert_equivalent(cur, opt)
        assert len(opt.prefix_hits) == 4
        assert opt.cb_aligned == []
        assert opt.cb_shifted == []

    def test_no_hits(self):
        """Disjoint query → empty result, empty buckets."""
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        _register(matcher, _chunk(1) + _chunk(2), [201, 202])

        query = _chunk(9) + _chunk(8)
        cur = current_lookup(matcher, query)
        opt = optimal_lookup(matcher, query, CHUNK_SIZE)

        assert cur == []
        assert opt.prefix_hits == []
        assert opt.cb_aligned == []
        assert opt.cb_shifted == []

    def test_segmented_prefix_aligned_gap(self):
        """First chunk differs (chain breaks at 0), later chunks align positionally.

        Stored: [A B C D] at positions 0..4*c
        Query:  [X B C D] — chunk 0 differs, chunks 1..3 are aligned hits.
        Expected: prefix_hits=[], cb_aligned=[chunk1..chunk3], cb_shifted=[].
        """
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        a, b, c, d, x = _chunk(1), _chunk(2), _chunk(3), _chunk(4), _chunk(99)
        stored = a + b + c + d
        _register(matcher, stored, [301, 302, 303, 304])

        query = x + b + c + d
        cur = current_lookup(matcher, query)
        opt = optimal_lookup(matcher, query, CHUNK_SIZE)

        assert_equivalent(cur, opt)
        assert opt.prefix_hits == []
        assert len(opt.cb_aligned) == 3
        assert opt.cb_shifted == []
        for i, m in enumerate(opt.cb_aligned, start=1):
            assert m.cur_st == i * CHUNK_SIZE
            assert m.old_st == m.cur_st

    def test_pure_non_prefix_shifted(self):
        """Stored chunk reappears at a different position → cb_shifted only."""
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        a, b = _chunk(1), _chunk(2)
        stored = a + b
        _register(matcher, stored, [401, 402])

        # Insert two filler chunks before chunk 'b' — pushes it to position 3*c.
        f1, f2, f3 = _chunk(50), _chunk(51), _chunk(52)
        query = f1 + f2 + f3 + b
        cur = current_lookup(matcher, query)
        opt = optimal_lookup(matcher, query, CHUNK_SIZE)

        assert_equivalent(cur, opt)
        assert opt.prefix_hits == []
        assert opt.cb_aligned == []
        assert len(opt.cb_shifted) == 1
        m = opt.cb_shifted[0]
        assert m.old_st == CHUNK_SIZE  # was second chunk in stored seq
        assert m.cur_st == 3 * CHUNK_SIZE  # now at position 3 in query

    def test_mixed_prefix_then_shifted(self):
        """Contiguous prefix hit, chain break, shifted hit past the break."""
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        a, b, c, d = _chunk(1), _chunk(2), _chunk(3), _chunk(4)
        stored_main = a + b + c + d  # registered as a single 4-chunk run
        _register(matcher, stored_main, [501, 502, 503, 504])
        # Separately register chunk 'd' as if it had been stored at position 0
        # — gives us a registration with old_st=0 we can shift in a query.
        _register(matcher, d, [505])

        # Query: a, b, unrelated, d. Prefix hits = [a, b]; shifted = [d@0 → 3c].
        g1 = _chunk(60)
        query = a + b + g1 + d
        cur = current_lookup(matcher, query)
        opt = optimal_lookup(matcher, query, CHUNK_SIZE)

        assert_equivalent(cur, opt)
        # 'd' has multiple stored registrations; matcher picks one. Just check shapes.
        assert len(opt.prefix_hits) == 2
        # 'd' at query position 3c could match either old_st=3c (aligned) or
        # old_st=0 (shifted).
        assert len(opt.cb_aligned) + len(opt.cb_shifted) == 1

    def test_mixed_prefix_gap_shifted(self):
        """Prefix hit at chunk 0, gap, aligned hit, shifted hit — all three buckets."""
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        a, b, c = _chunk(1), _chunk(2), _chunk(3)
        # Register one sequence [a, b, c] with positions 0, c, 2c
        _register(matcher, a + b + c, [601, 602, 603])
        # Register chunk 'c' alone, recorded at position 0 — shifted candidate.
        _register(matcher, c, [604])

        # Query: a (prefix), unrelated (gap), c at 2c (aligned), c again at 3c.
        g = _chunk(70)
        query = a + g + c + c
        cur = current_lookup(matcher, query)
        opt = optimal_lookup(matcher, query, CHUNK_SIZE)

        assert_equivalent(cur, opt)
        # Prefix walk reaches chunk 0 only (chunk 1 is unrelated).
        assert len(opt.prefix_hits) == 1
        assert opt.prefix_hits[0].cur_st == 0
        assert opt.prefix_hits[0].old_st == 0

    def test_partial_sequence_registration(self):
        """Registration with position_offset > 0; queries find at that offset."""
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        b, c = _chunk(2), _chunk(3)
        # Pretend b, c were stored at absolute positions [c, 2c] — register with offset.
        _register(matcher, b + c, [701, 702], position_offset=CHUNK_SIZE)

        # Query containing b, c at positions c, 2c — both aligned (cb_aligned).
        a = _chunk(80)
        query = a + b + c
        cur = current_lookup(matcher, query)
        opt = optimal_lookup(matcher, query, CHUNK_SIZE)

        assert_equivalent(cur, opt)
        # Chunk 0 (a) has no registration → prefix walk stops at 0.
        assert opt.prefix_hits == []
        # b, c found at their original positions → both aligned.
        assert len(opt.cb_aligned) == 2
        assert opt.cb_shifted == []


class TestOptimizedLookupTiming:
    """Timing comparison — informational only, no asserts.

    The optimal path's win comes from its **early-out**: when the chain walk
    covers the whole query, the matcher is skipped entirely. The tests below
    drive ``optimal_lookup`` with a chain-walk callable backed by a dict, so
    the timing reflects the real cost model (chain walk = O(K) dict probes,
    matcher = O(N) numba probe).
    """

    @pytest.mark.parametrize(
        "n_chunks,scenario",
        [
            (128, "full_prefix"),  # K = N → early-out, matcher skipped
            (
                128,
                "no_prefix_shifted",
            ),  # K = 0 → chain walk fails fast, matcher does all
            (128, "half_prefix"),  # K = N/2 → both pay something
        ],
    )
    def test_timing(self, n_chunks, scenario, capsys):
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        stored: list[int] = []
        seeds = []
        chunks_for_storage: list[tuple[int, list[int]]] = []
        for i in range(n_chunks):
            c = _chunk(i)
            stored.extend(c)
            seeds.append(1000 + i)
            chunks_for_storage.append((i, c))
        _register(matcher, stored, seeds)
        chain_walk = make_chain_walk_storage(chunks_for_storage)

        if scenario == "full_prefix":
            query = list(stored)
        elif scenario == "no_prefix_shifted":
            rotated: list[int] = []
            for i in range(n_chunks):
                rotated.extend(_chunk((i + 1) % n_chunks))
            query = rotated
        elif scenario == "half_prefix":
            half = n_chunks // 2
            query = stored[: half * CHUNK_SIZE]
            for i in range(half, n_chunks):
                query.extend(_chunk((i + 1) % n_chunks))
        else:
            raise ValueError(scenario)

        # Warm up numba JIT.
        matcher.match_sub_sequence(query)
        chain_walk(query, CHUNK_SIZE)

        n_iter = 50
        t0 = time.perf_counter()
        for _ in range(n_iter):
            current_lookup(matcher, query)
        t_cur = (time.perf_counter() - t0) / n_iter * 1e6  # µs

        t0 = time.perf_counter()
        for _ in range(n_iter):
            optimal_lookup(matcher, query, CHUNK_SIZE, chain_walk_fn=chain_walk)
        t_opt = (time.perf_counter() - t0) / n_iter * 1e6  # µs

        with capsys.disabled():
            print(
                f"\n  [{scenario:>20s}] N={n_chunks:>4d} chunks  "
                f"CUR={t_cur:8.1f}µs  OPT={t_opt:8.1f}µs  "
                f"OPT/CUR={t_opt / t_cur:.2f}x"
            )


# =============================================================================
# Block-aligned probe (Opt 1) + trim (Opt 2) + fused partition (Opt 3)
# =============================================================================


def _current_filtered_to_block_aligned(
    cur_result: list[CBMatchResult], block_size: int
) -> set[tuple[int, int, bytes]]:
    """Set of current-lookup matches that survive retrieve's
    ``cur_st % block_size == 0`` drop.

    Strided probe's correctness target: it must find at least every
    block-aligned chunk-content occurrence in the query. The current lookup's
    first-cur_st
    behavior may keep a non-block-aligned position for a chunk that also
    has a block-aligned occurrence; the strided probe will find the
    block-aligned occurrence instead. So the strided probe is a superset
    by **content** (hash) of what the current lookup surfaces after the retrieve filter.
    """
    return {_match_key(m) for m in cur_result if m.cur_st % block_size == 0}


class TestStridedProbe:
    """Block-aligned probe must give zero-loss coverage vs the current lookup +
    retrieve filter."""

    def test_returns_only_block_aligned_cur_st(self):
        """Every match has cur_st divisible by BLOCK_SIZE."""
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        a, b = _chunk(1), _chunk(2)
        _register(matcher, a + b, [801, 802])

        # Insert a 32-token shim (block-aligned, not chunk-aligned).
        shim = list(range(70000, 70032))  # length 32 = 2 * BLOCK_SIZE
        query = shim + a + b
        results = match_strided(matcher, query, CHUNK_SIZE, BLOCK_SIZE)

        assert len(results) >= 1
        for r in results:
            assert r.cur_st % BLOCK_SIZE == 0

    def test_finds_block_aligned_shifted_match(self):
        """Stored chunk at block-aligned, non-chunk-aligned query pos → found.

        The current probe (stride=1) finds these too; strided (stride=block) must
        as well.
        """
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        a = _chunk(1)
        _register(matcher, a, [901])

        # Query: 32-token prefix (block-aligned but not chunk-aligned start).
        shim = list(range(80000, 80032))
        query = shim + a
        results = match_strided(matcher, query, CHUNK_SIZE, BLOCK_SIZE)

        assert len(results) == 1
        assert results[0].old_st == 0
        assert results[0].cur_st == 32
        assert results[0].cur_st % BLOCK_SIZE == 0

    def test_zero_loss_vs_current_filtered(self):
        """Strided probe content-hash set ⊇ the current lookup's set filtered to
        block-aligned cur_st."""
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        chunks = [_chunk(i) for i in range(5)]
        stored = sum(chunks, [])
        _register(matcher, stored, [1100 + i for i in range(5)])

        # Mixed query: shifted by 48 tokens (3 * BLOCK_SIZE, not chunk-aligned).
        shim = list(range(90000, 90048))
        query = shim + stored

        cur = current_lookup(matcher, query)
        cur_block_aligned = _current_filtered_to_block_aligned(cur, BLOCK_SIZE)
        strided = match_strided(matcher, query, CHUNK_SIZE, BLOCK_SIZE)
        strided_hashes = {m.hash for m in strided}
        cur_block_aligned_hashes = {key[2] for key in cur_block_aligned}

        # Every block-aligned-cur_st hit that the current lookup surfaces must be
        # discoverable
        # by the strided probe (same hash). Strided may discover additional
        # block-aligned occurrences that the current lookup dropped in favor of an
        # earlier
        # non-block-aligned cur_st.
        assert cur_block_aligned_hashes <= strided_hashes, (
            f"Strided missed hashes the current lookup found:\n"
            f"  cur block-aligned: {cur_block_aligned_hashes}\n"
            f"  strided:          {strided_hashes}"
        )

    def test_trim_skips_prefix_range(self):
        """``start_pos > 0`` skips the chain-walk-covered prefix."""
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        a, b, c = _chunk(1), _chunk(2), _chunk(3)
        _register(matcher, a + b + c, [1201, 1202, 1203])

        query = a + b + c
        # start_pos at chunk 1's beginning: must skip chunk 0's match.
        strided = match_strided(
            matcher, query, CHUNK_SIZE, BLOCK_SIZE, start_pos=CHUNK_SIZE
        )

        assert len(strided) == 2
        for r in strided:
            assert r.cur_st >= CHUNK_SIZE


class TestOptimalLookupAligned:
    """End-to-end equivalence for optimal_lookup_aligned."""

    def _make(self):
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        chunks = [_chunk(i) for i in range(4)]
        stored = sum(chunks, [])
        _register(matcher, stored, [1300 + i for i in range(4)])
        chain_walk = make_chain_walk_storage(list(enumerate(chunks)))
        return matcher, stored, chunks, chain_walk

    def test_full_prefix_early_out(self):
        matcher, stored, _, chain_walk = self._make()
        opt = optimal_lookup_aligned(
            matcher, stored, CHUNK_SIZE, BLOCK_SIZE, chain_walk
        )
        assert len(opt.prefix_hits) == 4
        assert opt.cb_aligned == []
        assert opt.cb_shifted == []

    def test_segmented_prefix(self):
        """Chunk 0 mismatch → cb_aligned picks up the rest with no re-rope."""
        matcher, _, chunks, chain_walk = self._make()
        x = _chunk(99)
        query = x + chunks[1] + chunks[2] + chunks[3]
        opt = optimal_lookup_aligned(matcher, query, CHUNK_SIZE, BLOCK_SIZE, chain_walk)
        assert opt.prefix_hits == []
        assert len(opt.cb_aligned) == 3
        assert opt.cb_shifted == []
        for m in opt.cb_aligned:
            assert m.old_st == m.cur_st
            assert m.cur_st % BLOCK_SIZE == 0

    def test_shifted_at_block_boundary(self):
        """Stored chunk appears at block-aligned but not chunk-aligned cur_st."""
        matcher, _, chunks, chain_walk = self._make()
        shim = list(range(80000, 80032))  # 32 tokens = 2 * BLOCK_SIZE
        query = shim + chunks[1] + chunks[2]
        opt = optimal_lookup_aligned(matcher, query, CHUNK_SIZE, BLOCK_SIZE, chain_walk)

        # Chunk 0 of query is the shim → chain walk stops at 0.
        assert opt.prefix_hits == []
        # chunks[1], chunks[2] appear at cur_st=32, 288 — both shifted from stored.
        assert opt.cb_aligned == []
        assert len(opt.cb_shifted) == 2
        for m in opt.cb_shifted:
            assert m.cur_st % BLOCK_SIZE == 0
            assert m.old_st != m.cur_st


class TestOptimalLookupAlignedTiming:
    """Cost of optimal_lookup_aligned vs the current lookup, with chain-walk
    early-out."""

    @pytest.mark.parametrize(
        "n_chunks,scenario",
        [
            (128, "full_prefix"),
            (128, "no_prefix_shifted"),
            (128, "half_prefix"),
        ],
    )
    def test_timing(self, n_chunks, scenario, capsys):
        matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
        stored: list[int] = []
        seeds = []
        chunks_for_storage: list[tuple[int, list[int]]] = []
        for i in range(n_chunks):
            c = _chunk(i)
            stored.extend(c)
            seeds.append(2000 + i)
            chunks_for_storage.append((i, c))
        _register(matcher, stored, seeds)
        chain_walk = make_chain_walk_storage(chunks_for_storage)

        if scenario == "full_prefix":
            query = list(stored)
        elif scenario == "no_prefix_shifted":
            rotated: list[int] = []
            for i in range(n_chunks):
                rotated.extend(_chunk((i + 1) % n_chunks))
            query = rotated
        elif scenario == "half_prefix":
            half = n_chunks // 2
            query = stored[: half * CHUNK_SIZE]
            for i in range(half, n_chunks):
                query.extend(_chunk((i + 1) % n_chunks))
        else:
            raise ValueError(scenario)

        # Warm up numba JIT for both kernels.
        matcher.match_sub_sequence(query)
        match_strided(matcher, query, CHUNK_SIZE, BLOCK_SIZE)
        chain_walk(query, CHUNK_SIZE)

        n_iter = 50
        t0 = time.perf_counter()
        for _ in range(n_iter):
            current_lookup(matcher, query)
        t_cur = (time.perf_counter() - t0) / n_iter * 1e6

        t0 = time.perf_counter()
        for _ in range(n_iter):
            optimal_lookup_aligned(matcher, query, CHUNK_SIZE, BLOCK_SIZE, chain_walk)
        t_opt = (time.perf_counter() - t0) / n_iter * 1e6

        with capsys.disabled():
            print(
                f"\n  [{scenario:>20s}] N={n_chunks:>4d} chunks  "
                f"CUR={t_cur:8.1f}µs  ALIGNED={t_opt:8.1f}µs  "
                f"speedup={t_cur / t_opt:.1f}x"
            )


# ---------------------------------------------------------------------------
# Content-fingerprint dedup (--enable-dedup-content-fingerprint)
# ---------------------------------------------------------------------------

# Standard
import argparse  # noqa: E402

# First Party
from lmcache.v1.multiprocess.config import (  # noqa: E402
    MPServerConfig,
    add_mp_server_args,
    parse_args_to_mp_server_config,
)


def _content_chunk(seed: int) -> list[int]:
    """Deterministic ``CHUNK_SIZE`` tokens derived from seed; unique per seed."""
    return [seed * CHUNK_SIZE + i + 1 for i in range(CHUNK_SIZE)]


def _register_content(
    matcher: BlendTokenRangeMatcher,
    tokens: list[int],
    chunk_hash_seeds: list[int],
    position_offset: int = 0,
) -> None:
    matcher.on_new_token_hashes(
        tokens,
        [ObjectKey.IntHash2Bytes(s) for s in chunk_hash_seeds],
        position_offset=position_offset,
    )


def _matched_hashes(matcher: BlendTokenRangeMatcher, query: list[int]) -> set[bytes]:
    return {m.hash for m in matcher.match_sub_sequence(query)}


# -- Off by default -----------------------------------------------------------


def test_duplicate_content_registers_twice_by_default():
    """Without the flag, the second registration takes over the slot."""
    matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
    first, second = ObjectKey.IntHash2Bytes(101), ObjectKey.IntHash2Bytes(202)

    _register_content(matcher, _content_chunk(1), [101])
    _register_content(matcher, _content_chunk(1), [202], position_offset=CHUNK_SIZE)

    matches = matcher.match_sub_sequence(_content_chunk(1))
    assert [m.hash for m in matches] == [second]
    assert matches[0].old_st == CHUNK_SIZE

    # The first entry is orphaned: evicting the second loses the text.
    matcher.remove_chunks([second])
    assert matcher.match_sub_sequence(_content_chunk(1)) == []
    assert first not in _matched_hashes(matcher, _content_chunk(1))


def test_evicting_an_older_duplicate_keeps_the_newer_one():
    """Evicting the older copy of a text must not hide the newer copy that
    holds the slot."""
    matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
    first, second = ObjectKey.IntHash2Bytes(101), ObjectKey.IntHash2Bytes(202)

    _register_content(matcher, _content_chunk(1), [101])
    _register_content(matcher, _content_chunk(1), [202], position_offset=CHUNK_SIZE)

    assert matcher.remove_chunks([first]) == 1
    matches = matcher.match_sub_sequence(_content_chunk(1))
    assert [m.hash for m in matches] == [second]
    assert matches[0].old_st == CHUNK_SIZE

    assert matcher.remove_chunks([second]) == 1
    assert matcher.match_sub_sequence(_content_chunk(1)) == []


def test_evicting_a_shadowed_collision_keeps_the_slot_holder():
    """Evicting a chunk whose slot a colliding chunk took over must not hide
    that chunk."""
    matcher = _SmallTableBlendTokenRangeMatcher(chunk_size=1)
    older_token, newer_token = 1, 1 + COMPACT_ID_TEST_TABLE_SIZE
    older, newer = ObjectKey.IntHash2Bytes(101), ObjectKey.IntHash2Bytes(202)
    assert matcher.on_new_token_hashes([older_token], [older]) == 1
    assert matcher.on_new_token_hashes([newer_token], [newer]) == 1
    # The two tokens share a slot: the newer chunk shadows the older one.
    assert matcher.match_sub_sequence([older_token]) == []

    assert matcher.remove_chunks([older]) == 1
    assert _matched_hashes(matcher, [newer_token]) == {newer}


# -- Enabled ------------------------------------------------------------------


def test_duplicate_content_is_skipped_when_enabled():
    """The first registration keeps the slot; the duplicate is not indexed."""
    matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE, dedup_content=True)
    first, second = ObjectKey.IntHash2Bytes(101), ObjectKey.IntHash2Bytes(202)

    _register_content(matcher, _content_chunk(1), [101])
    _register_content(matcher, _content_chunk(1), [202], position_offset=CHUNK_SIZE)

    matches = matcher.match_sub_sequence(_content_chunk(1))
    assert [m.hash for m in matches] == [first]
    assert matches[0].old_st == 0

    # The skipped hash was never indexed, so evicting it changes nothing.
    matcher.remove_chunks([second])
    assert _matched_hashes(matcher, _content_chunk(1)) == {first}


def test_distinct_content_still_registers_when_enabled():
    """Dedup keys on content only — different text is always indexed."""
    matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE, dedup_content=True)
    _register_content(
        matcher,
        _content_chunk(1) + _content_chunk(2) + _content_chunk(3),
        [101, 102, 103],
    )

    assert _matched_hashes(
        matcher, _content_chunk(1) + _content_chunk(2) + _content_chunk(3)
    ) == {
        ObjectKey.IntHash2Bytes(101),
        ObjectKey.IntHash2Bytes(102),
        ObjectKey.IntHash2Bytes(103),
    }


def test_duplicate_content_within_one_batch_is_skipped():
    """In-batch duplicates are invisible to the probe table — dedup anyway."""
    matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE, dedup_content=True)
    first, second = ObjectKey.IntHash2Bytes(101), ObjectKey.IntHash2Bytes(102)

    _register_content(matcher, _content_chunk(1) + _content_chunk(1), [101, 102])

    matches = matcher.match_sub_sequence(_content_chunk(1))
    assert [m.hash for m in matches] == [first]
    assert matches[0].old_st == 0
    matcher.remove_chunks([second])
    assert _matched_hashes(matcher, _content_chunk(1)) == {first}


def test_content_is_reregistered_after_eviction():
    """Evicting the retained entry frees the text for a later registration."""
    matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE, dedup_content=True)
    first, second = ObjectKey.IntHash2Bytes(101), ObjectKey.IntHash2Bytes(202)

    _register_content(matcher, _content_chunk(1), [101])
    matcher.remove_chunks([first])
    assert matcher.match_sub_sequence(_content_chunk(1)) == []

    _register_content(matcher, _content_chunk(1), [202], position_offset=CHUNK_SIZE)
    matches = matcher.match_sub_sequence(_content_chunk(1))
    assert [m.hash for m in matches] == [second]
    assert matches[0].old_st == CHUNK_SIZE


def test_repeated_registration_of_same_hash_is_idempotent():
    """The token-hash dedup path is unchanged by the content dedup."""
    matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE, dedup_content=True)
    _register_content(matcher, _content_chunk(1), [101])
    _register_content(matcher, _content_chunk(1), [101], position_offset=CHUNK_SIZE)

    matches = matcher.match_sub_sequence(_content_chunk(1))
    assert [m.hash for m in matches] == [ObjectKey.IntHash2Bytes(101)]
    assert matches[0].old_st == 0


# -- Compact-ID reuse --------------------------------------------------------


def test_blend_compact_ids_are_reused_after_repeated_removal() -> None:
    """Repeated removals free capacity for new chunks over the table lifetime."""
    matcher = _SmallTableBlendTokenRangeMatcher(chunk_size=1)

    for token_id in range(1, 2 * COMPACT_ID_TEST_TABLE_SIZE + 1):
        token_hash = ObjectKey.IntHash2Bytes(token_id)
        assert matcher.on_new_token_hashes([token_id], [token_hash]) == 1
        matches = matcher.match_sub_sequence([token_id])
        assert [match.hash for match in matches] == [token_hash]

        matcher.remove_chunks([token_hash])
        assert matcher.match_sub_sequence([token_id]) == []

    fresh_hash = ObjectKey.IntHash2Bytes(1000)
    assert matcher.on_new_token_hashes([1000], [fresh_hash], position_offset=17) == 1
    fresh_match = matcher.match_sub_sequence([1000])
    assert [match.hash for match in fresh_match] == [fresh_hash]
    assert fresh_match[0].old_st == 17


def test_blend_compact_id_batch_uses_recycled_and_fresh_ids() -> None:
    """A batch can use one freed ID and one ID beyond the previous high-water mark."""
    matcher = _SmallTableBlendTokenRangeMatcher(chunk_size=1)
    live_tokens = list(range(1, COMPACT_ID_TEST_TABLE_SIZE))
    live_hashes = [ObjectKey.IntHash2Bytes(100 + token_id) for token_id in live_tokens]
    assert matcher.on_new_token_hashes(live_tokens, live_hashes) == len(live_tokens)

    matcher.remove_chunks([live_hashes[0]])

    new_tokens = [COMPACT_ID_TEST_TABLE_SIZE, COMPACT_ID_TEST_TABLE_SIZE + 1]
    new_hashes = [ObjectKey.IntHash2Bytes(200 + token_id) for token_id in new_tokens]
    assert matcher.on_new_token_hashes(new_tokens, new_hashes) == len(new_tokens)

    for token_id, token_hash in zip(new_tokens, new_hashes, strict=True):
        matches = matcher.match_sub_sequence([token_id])
        assert [match.hash for match in matches] == [token_hash]


def test_blend_compact_id_capacity_recovers_after_removal() -> None:
    """A full live table rejects another chunk, then accepts one after removal."""
    matcher = _SmallTableBlendTokenRangeMatcher(chunk_size=1)
    live_tokens = list(range(1, COMPACT_ID_TEST_TABLE_SIZE + 1))
    live_hashes = [ObjectKey.IntHash2Bytes(300 + token_id) for token_id in live_tokens]
    assert matcher.on_new_token_hashes(live_tokens, live_hashes) == len(live_tokens)

    new_token = COMPACT_ID_TEST_TABLE_SIZE + 1
    new_hash = ObjectKey.IntHash2Bytes(400 + new_token)
    assert matcher.on_new_token_hashes([new_token], [new_hash]) == 0
    assert matcher.match_sub_sequence([new_token]) == []

    matcher.remove_chunks([live_hashes[0]])
    assert matcher.on_new_token_hashes([new_token], [new_hash]) == 1
    matches = matcher.match_sub_sequence([new_token])
    assert [match.hash for match in matches] == [new_hash]


def test_blend_duplicate_removal_does_not_duplicate_a_free_id() -> None:
    """Removing one key twice cannot make its compact ID alias two later chunks."""
    matcher = _SmallTableBlendTokenRangeMatcher(chunk_size=1)
    live_tokens = list(range(1, COMPACT_ID_TEST_TABLE_SIZE - 1))
    live_hashes = [ObjectKey.IntHash2Bytes(500 + token_id) for token_id in live_tokens]
    assert matcher.on_new_token_hashes(live_tokens, live_hashes) == len(live_tokens)

    removed_hash = live_hashes[0]
    matcher.remove_chunks([removed_hash])
    matcher.remove_chunks([removed_hash])

    # These tokens occupy the two empty probe slots. A duplicated free ID would
    # make both slots point at the same row, hiding one of the later chunks.
    new_tokens = [COMPACT_ID_TEST_TABLE_SIZE - 1, COMPACT_ID_TEST_TABLE_SIZE]
    new_hashes = [ObjectKey.IntHash2Bytes(600 + token_id) for token_id in new_tokens]
    assert matcher.on_new_token_hashes(new_tokens, new_hashes) == len(new_tokens)
    matcher.remove_chunks([removed_hash])

    for token_id, token_hash in zip(new_tokens, new_hashes, strict=True):
        matches = matcher.match_sub_sequence([token_id])
        assert [match.hash for match in matches] == [token_hash]


def test_blend_oversized_compact_id_batch_is_atomic_and_recoverable() -> None:
    """An oversized batch leaves available IDs and existing matches untouched."""
    matcher = _SmallTableBlendTokenRangeMatcher(chunk_size=1)
    live_tokens = list(range(1, COMPACT_ID_TEST_TABLE_SIZE))
    live_hashes = [ObjectKey.IntHash2Bytes(800 + token_id) for token_id in live_tokens]
    assert matcher.on_new_token_hashes(live_tokens, live_hashes) == len(live_tokens)

    matcher.remove_chunks([live_hashes[0]])

    # Only two IDs are available: one was freed and one remains above the
    # high-water mark. The third token shares a slot with a live token, so a
    # rejected batch must not partially overwrite the table either.
    oversized_tokens = [
        COMPACT_ID_TEST_TABLE_SIZE,
        COMPACT_ID_TEST_TABLE_SIZE + 1,
        COMPACT_ID_TEST_TABLE_SIZE + 2,
    ]
    oversized_hashes = [
        ObjectKey.IntHash2Bytes(900 + token_id) for token_id in oversized_tokens
    ]
    assert matcher.on_new_token_hashes(oversized_tokens, oversized_hashes) == 0
    for token_id in oversized_tokens:
        assert matcher.match_sub_sequence([token_id]) == []
    assert [match.hash for match in matcher.match_sub_sequence([live_tokens[1]])] == [
        live_hashes[1]
    ]

    recovery_tokens = oversized_tokens[:2]
    recovery_hashes = oversized_hashes[:2]
    assert matcher.on_new_token_hashes(recovery_tokens, recovery_hashes) == len(
        recovery_tokens
    )
    for token_id, token_hash in zip(recovery_tokens, recovery_hashes, strict=True):
        matches = matcher.match_sub_sequence([token_id])
        assert [match.hash for match in matches] == [token_hash]


@pytest.mark.parametrize("dedup_content", [False, True])
def test_blend_compact_id_reuse_resets_same_hash_row(
    dedup_content: bool,
) -> None:
    """Re-registration refreshes the reused row's fingerprint and position."""
    matcher = _SmallTableBlendTokenRangeMatcher(
        chunk_size=1, dedup_content=dedup_content
    )
    live_tokens = list(range(1, COMPACT_ID_TEST_TABLE_SIZE + 1))
    live_hashes = [ObjectKey.IntHash2Bytes(700 + token_id) for token_id in live_tokens]
    assert matcher.on_new_token_hashes(live_tokens, live_hashes) == len(live_tokens)

    old_token_id = live_tokens[0]
    token_hash = live_hashes[0]
    matcher.remove_chunks([token_hash])
    assert matcher.match_sub_sequence([old_token_id]) == []

    assert (
        matcher.on_new_token_hashes(
            [old_token_id + COMPACT_ID_TEST_TABLE_SIZE],
            [token_hash],
            position_offset=23,
        )
        == 1
    )
    new_token_id = old_token_id + COMPACT_ID_TEST_TABLE_SIZE
    assert matcher.match_sub_sequence([old_token_id]) == []
    matches = matcher.match_sub_sequence([new_token_id])
    assert [match.hash for match in matches] == [token_hash]
    assert matches[0].old_st == 23


@pytest.mark.parametrize("dedup_content", [False, True])
def test_blend_duplicate_token_hash_within_batch_does_not_leak_compact_id(
    dedup_content: bool,
) -> None:
    """Duplicate token_hashes within one batch must be registered once so no
    compact ID is orphaned and leaked across evictions."""
    matcher = _SmallTableBlendTokenRangeMatcher(
        chunk_size=1, dedup_content=dedup_content
    )

    for token_id in range(1, 2 * COMPACT_ID_TEST_TABLE_SIZE + 1):
        token_hash = ObjectKey.IntHash2Bytes(token_id)
        assert (
            matcher.on_new_token_hashes([token_id, token_id], [token_hash, token_hash])
            == 1
        )
        matches = matcher.match_sub_sequence([token_id])
        assert [match.hash for match in matches] == [token_hash]
        assert matches[0].old_st == 0

        assert matcher.remove_chunks([token_hash]) == 1
        assert matcher.match_sub_sequence([token_id]) == []


@pytest.mark.parametrize("dedup_content", [False, True])
def test_blend_duplicate_token_hash_within_batch_leaves_no_orphaned_slot(
    dedup_content: bool,
) -> None:
    """A duplicate token_hash with different content in the same batch must
    not leave an orphaned compact ID that causes phantom matches after removal
    and re-registration."""
    matcher = _SmallTableBlendTokenRangeMatcher(
        chunk_size=1, dedup_content=dedup_content
    )
    token_hash = ObjectKey.IntHash2Bytes(42)

    assert matcher.on_new_token_hashes([1, 2], [token_hash, token_hash]) == 1
    assert matcher.remove_chunks([token_hash]) == 1
    assert matcher.on_new_token_hashes([3], [token_hash], position_offset=99) == 1

    assert matcher.match_sub_sequence([1]) == []
    assert matcher.match_sub_sequence([2]) == []
    matches = matcher.match_sub_sequence([3])
    assert [match.hash for match in matches] == [token_hash]
    assert matches[0].old_st == 99


# -- Config -------------------------------------------------------------------


def _parse_mp(argv: list[str]) -> MPServerConfig:
    parser = argparse.ArgumentParser()
    add_mp_server_args(parser)
    return parse_args_to_mp_server_config(parser.parse_args(argv))


@pytest.mark.parametrize(
    "argv, fingerprint, kv",
    [
        ([], False, False),
        (["--enable-dedup-content-fingerprint"], True, False),
        (["--enable-dedup-content-kv"], False, True),
        (
            ["--enable-dedup-content-fingerprint", "--enable-dedup-content-kv"],
            True,
            True,
        ),
    ],
)
def test_dedup_content_flags(argv, fingerprint, kv):
    config = _parse_mp(argv)
    assert config.enable_dedup_content_fingerprint is fingerprint
    assert config.enable_dedup_content_kv is kv
    # Read-only alias kept for callers of the old attribute name.
    assert config.enable_dedup_content is fingerprint


def test_deprecated_enable_dedup_content_flag_sets_fingerprint():
    config = _parse_mp(["--enable-dedup-content"])
    assert config.enable_dedup_content_fingerprint is True
    assert config.enable_dedup_content_kv is False


@pytest.mark.parametrize(
    ("ranges", "expected"),
    [
        ([], []),
        # Abutting ranges merge (a shifted document's back-to-back matches).
        ([(100, 356), (356, 612)], [(100, 612)]),
        # Overlapping and unsorted ranges merge; gaps stay separate.
        ([(20, 30), (0, 10), (5, 12)], [(0, 12), (20, 30)]),
        ([(0, 10), (3, 6)], [(0, 10)]),
    ],
)
def test_merge_intervals(ranges, expected):
    results = [CBMatchResult(s, e, s, e, b"") for s, e in ranges]
    assert merge_intervals(results) == expected
    assert _unique_token_coverage(results) == sum(e - s for s, e in expected)


def _ranges(*rs):
    return [CBMatchResult(s, e, s, e, b"") for s, e in rs]


@pytest.mark.parametrize(
    ("ranges", "expected"),
    [
        ([], set()),
        # Shifted doc: back-to-back off-grid matches cover the interior chunks.
        ([(100, 356), (356, 612), (612, 868)], {1, 2}),
        # Grid-aligned match covers exactly its chunk.
        ([(256, 512)], {1}),
        # A match shorter than its chunk span covers nothing.
        ([(100, 356)], set()),
        # A gap inside a chunk leaves it uncovered.
        ([(0, 300), (301, 768)], {0, 2}),
        # Overlapping, unsorted matches merge first.
        ([(400, 768), (0, 500)], {0, 1, 2}),
    ],
)
def test_covered_chunks(ranges, expected):
    assert covered_chunks(_ranges(*ranges), 256) == expected


def test_repeated_chunk_matches_every_copy() -> None:
    """A stored chunk repeated later in the query matches at each copy."""
    matcher = BlendTokenRangeMatcher(chunk_size=CHUNK_SIZE)
    a = _chunk(1)
    _register(matcher, a, [1301])

    matches = matcher.match_sub_sequence(a + list(range(95000, 95032)) + a)

    assert [m.cur_st for m in matches] == [0, CHUNK_SIZE + 32]
