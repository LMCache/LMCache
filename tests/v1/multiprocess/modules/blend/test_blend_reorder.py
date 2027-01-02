# SPDX-License-Identifier: Apache-2.0
"""Reorder planner ("copy one cached prompt"): pure-Python unit tests."""

# Standard
from collections.abc import Sequence
from typing import cast
import random
import time

# Third Party
import numpy as np

# First Party
from lmcache.v1.multiprocess.modules.blend import reorder as br

C = 32  # chunk size for these tests
SYS = list(range(1, C + 1))  # a one-chunk "system prompt"
SEP = [7]
Q = [9] * br.LMIN  # the question: the prompt's last LMIN tokens


def _doc(seed: int, n: int = 40) -> list[int]:
    rng = random.Random(seed)
    return [rng.randrange(1000, 50000) for _ in range(n)]


def _prompt(*docs: list[int], question: list[int] = Q) -> list[int]:
    out = list(SYS)
    for i, d in enumerate(docs):
        out += d + (SEP if i + 1 < len(docs) else [])
    return out + question


def _serve(
    P: list[int], cached: list[list[int]], baseline_chunks: int = 0, **kw
) -> list[int]:
    kw.setdefault("deadline", time.monotonic() + 5)
    perm = br.plan(P, cached, C, baseline_chunks, **kw)
    if perm is None:
        return P
    assert sorted(perm) == list(range(len(P)))
    return [P[i] for i in perm]


def test_copies_cached_prompt_from_token_0():
    a, b, x, y = _doc(1), _doc(2), _doc(3), _doc(4)
    cached = _prompt(a, b, x)
    P = _prompt(y, b, a, question=[8] * br.LMIN)
    served = _serve(P, [cached])
    # [y][b][a] -> [a][b][y]: the start of `cached`, then the rest in order
    assert served[: len(SYS) + 2 * 41] == cached[: len(SYS) + 2 * 41]
    assert served[-br.LMIN :] == P[-br.LMIN :]  # the question stays last


def test_no_move_when_the_first_slot_differs():
    # cached [x][d][x'], new [y][y'][d]: moving d alone cannot extend the
    # exact prefix, so the prompt is served unchanged.
    d, x, x2, y, y2 = (_doc(s) for s in range(10, 15))
    P = _prompt(y, y2, d)
    served = _serve(P, [_prompt(x, d, x2)])
    assert served == P


def test_moves_to_slot_2_when_slot_1_matches():
    d, x, x2, y = (_doc(s) for s in range(20, 24))
    served = _serve(_prompt(x, y, d), [_prompt(x, d, x2)])
    n = len(SYS) + len(x) + 1 + len(d)  # [sys][x][sep][d]
    assert served[:n] == _prompt(x, d, x2)[:n]


def test_identity_cases():
    P = _prompt(_doc(30), _doc(31))
    assert _serve(P, []) == P
    assert _serve(P, [_prompt(_doc(32))]) == P  # nothing in common


def test_the_prompt_end_stays_last():
    # The cached prompt ends with the same text as P (same question, more
    # documents): copying it whole would move P's end into the middle.
    a, b, tail = _doc(35), _doc(36), _doc(37, n=24)
    P = SYS + a + b + tail
    served = _serve(P, [SYS + a + tail])
    assert served[-len(tail) :] == tail


def test_budget_returns_identity():
    a, b = _doc(40), _doc(41)
    P = _prompt(b, a)
    assert _serve(P, [_prompt(a, b)], deadline=time.monotonic() - 1) == P


def test_a_plan_must_gain_a_whole_chunk():
    a, b = _doc(60), _doc(61)
    P, cached = _prompt(b, a), _prompt(a, b, _doc(62))
    served = _serve(P, [cached])
    same = [x == y for x, y in zip(served, cached, strict=False)]
    n = same.index(False) // C  # the whole chunks the plan copies
    assert n > 0
    assert _serve(P, [cached], baseline_chunks=n - 1) == served
    assert _serve(P, [cached], baseline_chunks=n) == P  # a tie keeps P


def test_budget_expiry_keeps_a_finished_plan_only_if_it_gains(monkeypatch):
    a, b, x = _doc(80), _doc(81), _doc(82)
    P = _prompt(b, a)
    good, other = _prompt(a, b), _prompt(x, a)
    real_copy, calls = br._Copier.copy, []

    def copy_then_expire(self, Hn, keep_prefix):
        calls.append(1)
        if len(calls) > 1:
            raise br.PlanBudgetExceeded
        return real_copy(self, Hn, keep_prefix)

    monkeypatch.setattr(br._Copier, "copy", copy_then_expire)
    served = _serve(P, [good, other])  # newest (good) finished first
    assert served[: len(SYS) + len(a)] == good[: len(SYS) + len(a)]
    calls.clear()
    assert _serve(P, [good, other], baseline_chunks=10**6) == P


def test_keep_prefix_never_moves_the_kept_tokens():
    a, b, x, y = _doc(90), _doc(91), _doc(92), _doc(93)
    P = _prompt(x, b, a)
    # copying `cached` would keep [sys][x] and move a before b
    cached = _prompt(x, a, b)
    keep = len(SYS) + len(x)
    served = _serve(P, [cached], keep_prefix=keep)
    assert (
        served[:keep] == P[:keep]
        and served[: keep + 1 + len(a)] == cached[: keep + 1 + len(a)]
    )
    # a candidate that differs inside the kept prefix is never used
    served = _serve(P, [_prompt(y, a, b)], keep_prefix=keep)
    assert served == P


def test_keep_prefix_with_a_repeated_block():
    # P repeats its kept prefix later, followed by the cached prompt's next
    # text: the kept tokens stay in place and the copy continues after them.
    s, x, a, b = SYS + _doc(94), _doc(95), _doc(96), _doc(97)
    P = s + x + s + a + Q
    served = _serve(P, [s + a + b], keep_prefix=len(s))
    assert served[: len(s) + len(a)] == s + a


def test_prompt_store_candidates():
    store = br.PromptStore(max_tokens=6)
    store.record(("m", 1, ""), "r1", [1, 2, 3], [b"h0", b"h1"])
    store.record(("m", 1, ""), "r2", [4, 5, 6], [b"h0", b"g1", b"g2"])
    # a later store of r2 carries decode tokens: its ids stay the prompt's
    store.record(("m", 1, ""), "r2", [4, 5, 6, 7], [b"g3"])
    ns = ("m", 1, "")
    cands, base = store.candidates(ns, [b"g2"], [b"h0", b"h1", b"zz"], top_k=1)
    # r1 holds P's own 2-chunk prefix, r2 owns the hit (and is the newest)
    assert [list(c) for c in cands] == [[4, 5, 6], [1, 2, 3]] and base == 2
    store.record(ns, "r3", [8], [b"h1"])  # 7 tokens > 6: evicts r1 (LRU)
    cands, base = store.candidates(ns, [], [b"h0", b"h1"])
    assert [list(c) for c in cands] == [[8]] and base == 2  # holder r3 is also newest
    assert store.candidates(("other", 1, ""), [b"g2"], []) == ([], 0)


def _reference_plan(
    P: list[int],
    candidates: list[np.ndarray],
    chunk_size: int,
    baseline_chunks: int,
    keep_prefix: int = 0,
) -> list[int] | None:
    """Pure-Python reference planner for differential testing."""

    def longest(H: list[int], k: int, used: list[bool]) -> tuple[int, int] | None:
        if k + br.LMIN > len(H):
            return None
        best: tuple[int, int] | None = None
        for i in range(len(P) - br.LMIN + 1):
            if used[i]:
                continue
            n = min(len(P) - i, len(H) - k)
            if best is not None and n <= best[1]:
                break
            m = 0
            while m < n and not used[i + m] and P[i + m] == H[k + m]:
                m += 1
            if m >= br.LMIN and (best is None or m > best[1]):
                best = (i, m)
        return best

    def glue(
        H: list[int], k: int, used: list[bool], pieces: list[tuple[int, int]]
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
        n_p = len(P)
        for gl in range(1, br.GLUE + 1):
            if k + gl >= len(H):
                break
            cands = [
                i
                for i in range(n_p - gl + 1)
                if not any(used[i : i + gl]) and P[i : i + gl] == H[k : k + gl]
            ]
            cands.sort(
                key=lambda i: (
                    not ((i > 0 and used[i - 1]) or (i + gl < n_p and used[i + gl])),
                    i,
                )
            )
            for i in cands:
                for d in range(gl):
                    used[i + d] = True
                nxt = longest(H, k + gl, used)
                for d in range(gl):
                    used[i + d] = False
                if nxt and i + gl <= max([j for _, j in pieces] + [nxt[0] + nxt[1]]):
                    return (i, i + gl), nxt
        return None

    best_plan: tuple[tuple[int, int, int], list[tuple[int, int]], list[int]] | None = (
        None
    )
    seen: set[tuple[int, ...]] = set()
    for cand in candidates:
        H = cand.tolist()
        hkey = tuple(H)
        if hkey in seen or H[:keep_prefix] != P[:keep_prefix]:
            continue
        seen.add(hkey)
        used = [False] * len(P)
        for idx in range(keep_prefix):
            used[idx] = True
        for idx in range(max(len(P) - br.LMIN, 0), len(P)):
            used[idx] = True
        pieces = [(0, keep_prefix)] if keep_prefix else []
        k = keep_prefix
        while k < len(H):
            piece = longest(H, k, used)
            if piece is None:
                glued = glue(H, k, used, pieces)
                if glued is None:
                    break
                (gi, gj), piece = glued
                pieces.append((gi, gj))
                for idx in range(gi, gj):
                    used[idx] = True
                k += gj - gi
            pi, pm = piece
            pieces.append((pi, pi + pm))
            for idx in range(pi, pi + pm):
                used[idx] = True
            k += pm
        tot = sum(j - i for i, j in pieces)
        score = (tot // chunk_size, tot, -len(pieces))
        if best_plan is None or score > best_plan[0]:
            best_plan = (score, pieces, H)

    if best_plan is None or best_plan[0][0] <= baseline_chunks:
        return None
    (_, k, _), pieces, H = best_plan
    used = [False] * len(P)
    perm: list[int] = []
    for i, j in pieces:
        perm.extend(range(i, j))
        for idx in range(i, j):
            used[idx] = True
    if k < len(H):
        for i in range(max(j for _, j in pieces)):
            if (
                not used[i]
                and P[i] == H[k]
                and ((i > 0 and used[i - 1]) or (i + 1 < len(P) and used[i + 1]))
            ):
                perm.append(i)
                used[i] = True
                break
    perm.extend(i for i, u in enumerate(used) if not u)
    return perm if perm != list(range(len(P))) else None


def test_short_and_empty_prompts_return_none() -> None:
    deadline = time.monotonic() + 5
    assert br.plan([], [[1, 2, 3]], C, 0, deadline) is None
    short = list(range(br.LMIN - 1))
    assert br.plan(short, [short], C, 0, deadline) is None
    full = _prompt(_doc(101), _doc(102))
    assert br.plan(full, [short], C, 0, deadline) is None


def test_multi_token_glue_and_adjacency_priority() -> None:
    # Cached prompt separates docs with a 3-token glue [70, 71, 72].
    # P has [70, 71, 72] both detached (earlier) and adjacent to doc `b` (later);
    # adjacency priority must pick the adjacent copy over the detached one.
    a, b, c = _doc(110, n=32), _doc(111, n=32), _doc(112, n=32)
    glue = [70, 71, 72]
    cached = SYS + a + glue + b + Q
    P = SYS + glue + c + b + glue + a + Q
    cached_arr = np.asarray(cached, dtype=np.uint32)
    perm = br.plan(
        P,
        cast("Sequence[Sequence[int]]", [cached_arr]),
        C,
        0,
        time.monotonic() + 5,
    )
    expected = _reference_plan(P, [cached_arr], C, 0)
    assert perm == expected
    assert perm is not None
    served = [P[i] for i in perm]
    assert (
        served[: len(SYS) + len(a) + len(glue) + len(b)]
        == cached[: len(SYS) + len(a) + len(glue) + len(b)]
    )


def test_plan_matches_pure_python_reference_randomized() -> None:
    # Differential fuzz across shared headers (heavy bucket collisions),
    # 1..3-token glue separators, keep_prefix, uint32 candidates, and ties.
    rng = np.random.default_rng(2027)
    for _ in range(30):
        n_docs = int(rng.integers(3, 9))
        doc_len = int(rng.integers(18, 48))
        hdr = rng.integers(10, 20, size=int(rng.integers(0, 20)), dtype=np.int64)
        docs = [
            np.concatenate([hdr, rng.integers(100, 125, size=doc_len, dtype=np.int64)])
            for _ in range(n_docs)
        ]
        seps = [
            np.array([1], dtype=np.int64),
            np.array([1, 2], dtype=np.int64),
            np.array([1, 2, 3], dtype=np.int64),
        ]
        sys_p = rng.integers(500, 520, size=int(rng.integers(0, 24)), dtype=np.int64)
        cands: list[np.ndarray] = []
        for _ in range(3):
            parts = [sys_p]
            for idx in rng.permutation(n_docs):
                parts.extend([docs[idx], seps[int(rng.integers(0, 3))]])
            parts.append(rng.integers(700, 720, size=20, dtype=np.int64))
            cands.append(np.concatenate(parts).astype(np.uint32))
        # Include a duplicate candidate to exercise deduplication.
        cands.append(cands[0].copy())
        parts_p = [sys_p]
        for idx in rng.permutation(n_docs):
            parts_p.extend([docs[idx], seps[int(rng.integers(0, 3))]])
        parts_p.append(rng.integers(800, 820, size=20, dtype=np.int64))
        P = np.concatenate(parts_p).tolist()
        keep = int(rng.choice([0, len(sys_p)]))

        got = br.plan(
            P,
            cast("Sequence[Sequence[int]]", cands),
            32,
            0,
            time.monotonic() + 10.0,
            keep_prefix=keep,
        )
        expected = _reference_plan(P, cands, 32, 0, keep_prefix=keep)
        assert got == expected


def test_prompt_store_namespaces():
    store = br.PromptStore(max_tokens=10)
    ns, salted = ("m", 1, ""), ("m", 1, "salt")
    store.record(ns, "r1", [1] * 3, [b"a"])
    store.record(ns, "r2", [2] * 3, [b"b"])  # the namespace's newest
    store.record(salted, "r3", [3] * 3, [b"c"])
    assert store.resolve("", 0, "") == ns  # salt must match exactly
    assert store.resolve("", 0, "salt") == salted
    assert store.resolve("m", 2, "") is None and store.resolve("x", 0, "") is None
    store.record(ns, "r1", [1] * 4, [b"d"])  # touch r1: r2 is now the LRU
    store.record(salted, "r4", [4] * 3, [b"e"])  # 12 > 10: evicts r2
    # the namespace stays while it holds a prompt (r1); its newest is gone
    assert store.resolve("", 0, "") == ns
    assert [list(c) for c in store.candidates(ns, [b"a"], [])[0]] == [[1] * 3]
    store.record(salted, "r5", [5] * 6, [b"f"])  # evicts r3, then r1: ns's last
    assert store.resolve("", 0, "") is None
    assert store.candidates(ns, [b"a"], []) == ([], 0)
    assert store._ns == {"salt": {("m", 1): [2, (salted, "r5")]}}  # nothing left
