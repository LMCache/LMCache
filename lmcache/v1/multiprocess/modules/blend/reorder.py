# SPDX-License-Identifier: Apache-2.0
"""CacheBlend reorder planner.

Step 1 rebuilds the longest possible beginning of one cached prompt ``H`` out
of the incoming prompt ``P``'s own tokens.
Step 2 serves that copy followed by the rest of ``P`` in its original order.
The copy is an exact-prefix hit for the KV cache; the planner needs only token
ids (no document boundaries).

Uses Numba-compiled rolling hashes, an O(N) CSR hash bucket index, and
early-exit token matching so large prompts stay within tight planning budgets.
"""

# Standard
from collections import Counter, OrderedDict
from collections.abc import Sequence
import threading
import time

# Third Party
from numba import njit
import numpy as np

# First Party
from lmcache.v1.common.token_hasher import rolling_hash_windows_numba

# Shortest run of P that is copied as one piece. P's last LMIN tokens are never
# copied, so the end of the prompt (the question, the assistant header) stays
# last.
LMIN = 16
# Longest short run (e.g. a separator) copied between two pieces when H has it
# there but P has it elsewhere.
GLUE = 3


class PlanBudgetExceeded(Exception):
    pass


# Window hash: sum of x[j] * _MUL**(LMIN-1-j), mod 2**64.
_MUL = 0x9E3779B97F4A7C15
_MUL_U64 = np.uint64(_MUL)


def _window_hashes(x: np.ndarray) -> np.ndarray:
    """Compute the polynomial hash of every ``LMIN``-token window of ``x``.

    Args:
        x: 1-D integer token array.

    Returns:
        1-D ``uint64`` array of length ``max(len(x) - LMIN + 1, 0)``.
    """
    if len(x) < LMIN:
        return np.empty(0, dtype=np.uint64)
    return rolling_hash_windows_numba(x.astype(np.uint64), LMIN, _MUL_U64)


@njit(cache=True)
def _build_hash_index_numba(
    hashes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.uint64]:
    """Build an O(N) CSR bucket index mapping window hashes to ascending offsets.

    Buckets store window start positions in strictly ascending order, so scans
    over a bucket naturally visit leftmost positions first without sorting.

    Args:
        hashes: 1-D ``uint64`` array of window hashes for prompt ``P``.

    Returns:
        Tuple ``(offsets, entries, mask)`` where bucket ``b = key & mask``
        occupies ``entries[offsets[b] : offsets[b + 1]]``.
    """
    m = hashes.shape[0]
    if m == 0:
        return np.zeros(2, dtype=np.int64), np.empty(0, dtype=np.int64), np.uint64(0)
    num_buckets = 1
    target = m * 2
    while num_buckets < target:
        num_buckets <<= 1
    mask = np.uint64(num_buckets - 1)
    offsets = np.zeros(num_buckets + 1, dtype=np.int64)
    for i in range(m):
        offsets[int(hashes[i] & mask) + 1] += 1
    for b in range(num_buckets):
        offsets[b + 1] += offsets[b]
    cursor = offsets[:-1].copy()
    entries = np.empty(m, dtype=np.int64)
    for i in range(m):
        b = int(hashes[i] & mask)
        pos = cursor[b]
        entries[pos] = i
        cursor[b] = pos + 1
    return offsets, entries, mask


@njit(cache=True)
def _window_hash_at_numba(
    arr: np.ndarray,
    start: int,
    lmin: int,
    mul: np.uint64,
) -> np.uint64:
    """Compute the polynomial hash of ``arr[start : start + lmin]``.

    Args:
        arr: 1-D ``int64`` token array.
        start: Inclusive window start index.
        lmin: Window length in tokens.
        mul: Polynomial hash multiplier.

    Returns:
        64-bit unsigned polynomial window hash.
    """
    h = np.uint64(0)
    for j in range(lmin):
        h = h * mul + np.uint64(arr[start + j])
    return h


@njit(cache=True)
def _longest_in_bucket_numba(
    pn: np.ndarray,
    hn: np.ndarray,
    used: np.ndarray,
    hashes: np.ndarray,
    entries: np.ndarray,
    lo: int,
    hi: int,
    key: np.uint64,
    k: int,
    lmin: int,
) -> tuple[int, int]:
    """Find the longest unused run of ``pn`` matching ``hn[k:]`` in one bucket.

    Args:
        pn: Incoming prompt token array (``int64``).
        hn: Candidate prompt token array (``int64``).
        used: Boolean array marking already-consumed positions of ``pn``.
        hashes: Window hashes of ``pn`` (``uint64``).
        entries: CSR bucket position entries sorted ascending per bucket.
        lo: Inclusive start offset in ``entries`` for this bucket.
        hi: Exclusive end offset in ``entries`` for this bucket.
        key: Full 64-bit hash of ``hn[k : k + lmin]`` for collision filtering.
        k: Starting token offset in ``hn``.
        lmin: Minimum valid piece length.

    Returns:
        ``(best_start, best_len)``, or ``(-1, 0)`` if no valid piece exists.
    """
    pn_len = pn.shape[0]
    rem_h = hn.shape[0] - k
    best_i = -1
    best_m = 0
    for idx in range(lo, hi):
        i = int(entries[idx])
        if hashes[i] != key or used[i]:
            continue
        rem_p = pn_len - i
        n = rem_p if rem_p < rem_h else rem_h
        if best_i >= 0 and n <= best_m:
            break
        m = 0
        while m < n and not used[i + m] and pn[i + m] == hn[k + m]:
            m += 1
        if m >= lmin and (best_i < 0 or m > best_m):
            best_i = i
            best_m = m
    return best_i, best_m


@njit(cache=True)
def _longest_run_numba(
    pn: np.ndarray,
    hn: np.ndarray,
    used: np.ndarray,
    hashes: np.ndarray,
    offsets: np.ndarray,
    entries: np.ndarray,
    mask: np.uint64,
    k: int,
    lmin: int,
    mul: np.uint64,
) -> tuple[int, int]:
    """Find the longest unused run of ``pn`` matching ``hn[k:]``.

    Args:
        pn: Incoming prompt token array (``int64``).
        hn: Candidate prompt token array (``int64``).
        used: Boolean array marking already-consumed positions of ``pn``.
        hashes: Window hashes of ``pn`` (``uint64``).
        offsets: CSR bucket offsets.
        entries: CSR bucket entries.
        mask: Power-of-two bucket index mask.
        k: Starting token offset in ``hn``.
        lmin: Minimum valid piece length.
        mul: Polynomial hash multiplier.

    Returns:
        ``(best_start, best_len)``, or ``(-1, 0)`` if none matches.
    """
    if hashes.shape[0] == 0 or k + lmin > hn.shape[0]:
        return -1, 0
    key = _window_hash_at_numba(hn, k, lmin, mul)
    b = int(key & mask)
    lo = int(offsets[b])
    hi = int(offsets[b + 1])
    if lo == hi:
        return -1, 0
    return _longest_in_bucket_numba(pn, hn, used, hashes, entries, lo, hi, key, k, lmin)


@njit(cache=True)
def _glue_numba(
    pn: np.ndarray,
    hn: np.ndarray,
    used: np.ndarray,
    hashes: np.ndarray,
    offsets: np.ndarray,
    entries: np.ndarray,
    mask: np.uint64,
    k: int,
    max_piece_end: int,
    lmin: int,
    glue_max: int,
    mul: np.uint64,
) -> tuple[int, int, int, int]:
    """Find a glue run of length ``1..glue_max`` followed by a valid piece.

    Checks glue positions adjacent to already-used tokens first, then remaining
    positions in ascending order, preserving exact tie-breaking.

    Args:
        pn: Incoming prompt token array (``int64``).
        hn: Candidate prompt token array (``int64``).
        used: Boolean array marking already-consumed positions of ``pn``.
        hashes: Window hashes of ``pn`` (``uint64``).
        offsets: CSR bucket offsets.
        entries: CSR bucket entries.
        mask: Power-of-two bucket index mask.
        k: Starting token offset in ``hn``.
        max_piece_end: Maximum end index among pieces already selected.
        lmin: Minimum valid piece length.
        glue_max: Maximum glue length in tokens.
        mul: Polynomial hash multiplier.

    Returns:
        ``(glue_start, glue_end, next_start, next_len)``, or
        ``(-1, 0, -1, 0)`` if no valid glue + piece pair exists.
    """
    if hashes.shape[0] == 0:
        return -1, 0, -1, 0
    pn_len = pn.shape[0]
    hn_len = hn.shape[0]
    tok0 = hn[k]
    for gl in range(1, glue_max + 1):
        if k + gl + lmin > hn_len:
            break
        next_key = _window_hash_at_numba(hn, k + gl, lmin, mul)
        nb = int(next_key & mask)
        nlo = int(offsets[nb])
        nhi = int(offsets[nb + 1])
        has_next = False
        for idx in range(nlo, nhi):
            if hashes[entries[idx]] == next_key:
                has_next = True
                break
        if not has_next:
            continue
        limit_i = pn_len - gl + 1
        for pass_idx in range(2):
            for i in range(limit_i):
                if used[i] or pn[i] != tok0:
                    continue
                is_adj = (i > 0 and used[i - 1]) or (i + gl < pn_len and used[i + gl])
                if (pass_idx == 0 and not is_adj) or (pass_idx == 1 and is_adj):
                    continue
                ok = True
                for d in range(1, gl):
                    if used[i + d] or pn[i + d] != hn[k + d]:
                        ok = False
                        break
                if not ok:
                    continue
                for d in range(gl):
                    used[i + d] = True
                nxt_i, nxt_m = _longest_in_bucket_numba(
                    pn, hn, used, hashes, entries, nlo, nhi, next_key, k + gl, lmin
                )
                for d in range(gl):
                    used[i + d] = False
                if nxt_i >= 0:
                    nxt_end = nxt_i + nxt_m
                    end_cap = max_piece_end if max_piece_end > nxt_end else nxt_end
                    if i + gl <= end_cap:
                        return i, i + gl, nxt_i, nxt_m
    return -1, 0, -1, 0


@njit(cache=True)
def _build_perm_numba(
    pn: np.ndarray,
    hn: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    copied_len: int,
) -> tuple[np.ndarray, bool]:
    """Assemble the full token permutation from selected pieces and suffix.

    Args:
        pn: Incoming prompt token array (``int64``).
        hn: Winning candidate prompt token array (``int64``).
        starts: Inclusive start indices of copied pieces in ``pn``.
        ends: Exclusive end indices of copied pieces in ``pn``.
        copied_len: Total number of copied tokens across all pieces.

    Returns:
        ``(perm, changed)`` where ``perm`` is the full permutation array and
        ``changed`` is ``False`` when ``perm`` is the identity permutation.
    """
    n = pn.shape[0]
    used = np.zeros(n, dtype=np.bool_)
    perm = np.empty(n, dtype=np.int64)
    pos = 0
    max_end = 0
    for idx in range(starts.shape[0]):
        i = int(starts[idx])
        j = int(ends[idx])
        if j > max_end:
            max_end = j
        for t in range(i, j):
            perm[pos] = t
            pos += 1
            used[t] = True
    if copied_len < hn.shape[0]:
        target = hn[copied_len]
        for i in range(max_end):
            if (
                not used[i]
                and pn[i] == target
                and ((i > 0 and used[i - 1]) or (i + 1 < n and used[i + 1]))
            ):
                perm[pos] = i
                pos += 1
                used[i] = True
                break
    for i in range(n):
        if not used[i]:
            perm[pos] = i
            pos += 1
    changed = False
    for i in range(n):
        if perm[i] != i:
            changed = True
            break
    return perm, changed


class _Copier:
    """Step 1 for one prompt ``P`` against any number of candidates ``H``."""

    def __init__(self, P: Sequence[int], deadline: float):
        self.deadline = deadline
        self._check()
        self.Pn = np.asarray(P, dtype=np.int64)
        # P's LMIN-token windows indexed in an O(N) CSR hash table; a hash
        # collision is harmless: every run is checked token by token.
        self._hashes = _window_hashes(self.Pn)
        self._offsets, self._entries, self._mask = _build_hash_index_numba(self._hashes)
        self._check()

    def _check(self) -> None:
        if time.monotonic() > self.deadline:
            raise PlanBudgetExceeded

    def copy(self, Hn: np.ndarray, keep_prefix: int) -> list[tuple[int, int]]:
        """Pieces ``(i, j)`` of P that, laid end to end, equal the beginning
        of H. The first piece is P's first ``keep_prefix`` tokens, in place."""
        if Hn.dtype != np.int64:
            Hn = np.asarray(Hn, dtype=np.int64)
        used = np.zeros(len(self.Pn), dtype=np.bool_)
        used[:keep_prefix] = True
        used[max(len(self.Pn) - LMIN, 0) :] = True  # the prompt's end stays last
        pieces = [(0, keep_prefix)] if keep_prefix else []
        max_end = keep_prefix
        k = keep_prefix
        hn_len = len(Hn)
        while k < hn_len:
            self._check()
            i, m = _longest_run_numba(
                self.Pn,
                Hn,
                used,
                self._hashes,
                self._offsets,
                self._entries,
                self._mask,
                k,
                LMIN,
                _MUL_U64,
            )
            if i < 0:
                gi, gj, i, m = _glue_numba(
                    self.Pn,
                    Hn,
                    used,
                    self._hashes,
                    self._offsets,
                    self._entries,
                    self._mask,
                    k,
                    max_end,
                    LMIN,
                    GLUE,
                    _MUL_U64,
                )
                if gi < 0:
                    break
                pieces.append((gi, gj))
                used[gi:gj] = True
                if gj > max_end:
                    max_end = gj
                k += gj - gi
            end_i = i + m
            pieces.append((i, end_i))
            used[i:end_i] = True
            if end_i > max_end:
                max_end = end_i
            k += m
        return pieces


def plan(
    P: Sequence[int],
    candidates: Sequence[Sequence[int]],
    chunk_size: int,
    baseline_chunks: int,
    deadline: float,
    keep_prefix: int = 0,
) -> list[int] | None:
    """Order P so that it starts with the longest copy of one candidate's
    beginning, then the rest of P in its original order.

    Candidates come newest first. The best copies the most whole chunks, then
    the most tokens, with the fewest pieces; ties keep the newest. Only
    candidates that share P's first ``keep_prefix`` tokens are copied, and
    those tokens stay in place. A plan must copy more whole chunks than
    ``baseline_chunks``, the exact prefix P already has; a tie keeps P.

    Returns:
        The order to serve P in (``[P[i] for i in perm]``), or None to keep
        P as it is.
    """
    best: tuple[tuple[int, int, int], list[tuple[int, int]], np.ndarray] | None = None
    try:
        copier = _Copier(P, deadline)
        seen: set[bytes] = set()
        for H in candidates:
            raw = np.asarray(H)  # the store keeps uint32; deduplicate before widening
            key = raw.tobytes()
            if key in seen or not np.array_equal(
                raw[:keep_prefix], copier.Pn[:keep_prefix]
            ):
                continue
            seen.add(key)
            Hn = raw if raw.dtype == np.int64 else raw.astype(np.int64)
            pieces = copier.copy(Hn, keep_prefix)
            k = sum(j - i for i, j in pieces)
            score = (k // chunk_size, k, -len(pieces))
            if best is None or score > best[0]:
                best = (score, pieces, Hn)
    except PlanBudgetExceeded:
        pass  # out of time: a finished plan still counts
    if best is None or best[0][0] <= baseline_chunks:
        return None
    (_, k, _), pieces, Hn = best
    starts = np.fromiter((i for i, _ in pieces), dtype=np.int64, count=len(pieces))
    ends = np.fromiter((j for _, j in pieces), dtype=np.int64, count=len(pieces))
    perm, changed = _build_perm_numba(copier.Pn, Hn, starts, ends, k)
    return perm.tolist() if changed else None


NS = tuple[str, int, str]  # namespace: (model_name, world_size, cache_salt)


class PromptStore:
    """Token ids of stored prompts per namespace, LRU-bounded by their total
    tokens, with an owner map from each chunk's chain hash to the newest
    prompt that recorded it."""

    def __init__(self, max_tokens: int = 1 << 24):
        self._lock = threading.Lock()
        self._max_tokens, self._tokens, self._seq = max_tokens, 0, 0
        # (ns, request_id) -> [seq, token ids, chain hashes]
        self._entries: "OrderedDict[tuple, list]" = OrderedDict()
        self._owner: dict[tuple, tuple] = {}  # (ns, chain hash) -> (ns, request_id)
        # cache_salt -> (model_name, world_size) -> [its number of prompts, its
        # newest (ns, request_id)]; a namespace goes with its last prompt.
        self._ns: dict[str, dict[tuple[str, int], list]] = {}

    def record(
        self,
        ns: NS,
        request_id: str,
        token_ids: Sequence[int],
        chain_hashes: Sequence[bytes],
    ) -> None:
        """Called on every store that committed KV. The first call's
        ``token_ids`` are the prompt (later calls may carry decode tokens);
        ``chain_hashes`` must be the request's chain from chunk 0."""
        key = (ns, request_id)
        with self._lock:
            e = self._entries.get(key)
            if e is None:
                self._seq += 1
                ids = np.asarray(token_ids, dtype=np.uint32)
                e = self._entries[key] = [self._seq, ids, set()]
                self._tokens += len(ids)
                n = self._ns.setdefault(ns[2], {}).setdefault(ns[:2], [0, key])
                n[0] += 1
                n[1] = key
            self._entries.move_to_end(key)
            for h in chain_hashes:
                e[2].add(h)
                self._owner[(ns, h)] = key
            while len(self._entries) > 1 and self._tokens > self._max_tokens:
                old, (_, ids, hashes) = self._entries.popitem(last=False)
                self._tokens -= len(ids)
                for h in hashes:
                    if self._owner.get((old[0], h)) == old:
                        del self._owner[(old[0], h)]
                salt, name = old[0][2], old[0][:2]
                n = self._ns[salt][name]
                n[0] -= 1
                if not n[0]:  # the namespace's last prompt
                    del self._ns[salt][name]
                    if not self._ns[salt]:
                        del self._ns[salt]

    def resolve(self, model_name: str, world_size: int, cache_salt: str) -> NS | None:
        """The one recorded namespace (model_name, world_size, cache_salt) that
        matches the caller: the salt must be equal; an empty model_name or a
        zero world_size match any. None if zero or several match."""
        with self._lock:
            hits = [
                (m, w, cache_salt)
                for m, w in self._ns.get(cache_salt, ())
                if (not model_name or m == model_name)
                and (not world_size or w == world_size)
            ]
        return hits[0] if len(hits) == 1 else None

    def candidates(
        self,
        ns: NS,
        hit_hashes: Sequence[bytes],
        prompt_chain: Sequence[bytes],
        top_k: int = 4,
    ) -> tuple[list[np.ndarray], int]:
        """Candidates for prompt P, newest first: the ``top_k`` prompts owning
        the most fingerprint hits, the prompt holding P's own exact prefix, and
        the newest recorded prompt (its fingerprints may still be draining).
        Also returns P's own exact prefix in chunks (the baseline)."""
        with self._lock:
            votes = Counter(
                self._owner[(ns, h)] for h in hit_hashes if (ns, h) in self._owner
            )
            keys = set(
                sorted(votes, key=lambda x: (-votes[x], -self._entries[x][0]))[:top_k]
            )
            base = 0
            while base < len(prompt_chain) and (ns, prompt_chain[base]) in self._owner:
                base += 1
            if base:
                keys.add(self._owner[(ns, prompt_chain[base - 1])])
            newest = self._ns.get(ns[2], {}).get(ns[:2])
            if newest and newest[1] in self._entries:
                keys.add(newest[1])
            entries = sorted((self._entries[x] for x in keys), key=lambda e: -e[0])
            return [e[1] for e in entries], base
