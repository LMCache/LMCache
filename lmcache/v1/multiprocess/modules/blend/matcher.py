# SPDX-License-Identifier: Apache-2.0
"""Blend fingerprint matcher: token-level probe over chunk poly-hashes."""

# Standard
import threading

# Third Party
import numpy as np

# First Party
from lmcache.v1.common.custom_types import CBMatchResult
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.token_hasher import (
    chunk_hash_windows_numba,
    rolling_hash_windows_numba,
    update_table_id_numba,
)

logger = init_logger(__name__)


class BlendTokenRangeMatcher:
    """Fingerprint matcher: token-level probe (any offset) + full-hash
    collision rejection over a direct-address table of chunk poly-hashes."""

    _TABLE_BITS: int = 20  # 2^20 ~ 1 M entries
    _TABLE_SIZE: int = 1 << _TABLE_BITS
    _BASE: np.uint64 = np.uint64(0x9E3779B97F4A7C15)  # Fibonacci-hashing const

    def __init__(self, chunk_size: int = 256, dedup_content: bool = False) -> None:
        """Initialize with the chunk size (tokens per fingerprint chunk) and
        whether to skip registering already-indexed poly hashes."""
        self.chunk_size = chunk_size
        self._dedup_content = dedup_content
        # poly_chunk_hash -> compact_chunk_id; -1 = empty
        self._table_id = np.full(self._TABLE_SIZE, -1, dtype=np.int64)
        self._mask = np.uint64(self._TABLE_SIZE - 1)
        # compact_chunk_id -> caller token_hash (full bytes); None once evicted
        self._chunk_token_hash: list[bytes | None] = []
        # Evicted IDs are reusable; the parallel lists retain their high-water mark.
        self._free_compact_ids: list[int] = []
        # token_hash -> start position in its registered sequence
        self._token_hash_to_start: dict[bytes, int] = {}
        # compact_chunk_id -> table slot (reverse lookup for eviction)
        self._compact_id_to_slot = np.full(self._TABLE_SIZE, -1, dtype=np.int64)
        # token_hash -> compact_chunk_id (for eviction lookup)
        self._token_hash_to_compact_id: dict[bytes, int] = {}
        self._lock = threading.Lock()
        # compact_chunk_id -> full poly hash, for collision reject.
        self._chunk_poly_hash: list[int] = []

    def on_new_token_hashes(
        self,
        token_ids: list[int],
        token_hashes: list[bytes],
        position_offset: int = 0,
    ) -> int:
        """Index a stored sequence's non-overlapping chunks. Thread-safe.

        Already-indexed token hashes are skipped; under ``dedup_content``,
        already-indexed poly hashes are skipped too (same text behind
        different prefixes is indexed once).
        Reuse removed compact IDs before allocating new rows. A batch that
        exceeds the available capacity is skipped without changing the index.

        Args:
            token_ids: The stored sequence's token IDs.
            token_hashes: Per-chunk content hashes (dedup/eviction key).
            position_offset: Added to each recorded start position.

        Returns:
            Number of chunks newly indexed (0 if all registered, no full
            chunk, or the compact-ID table is full).
        """
        arr = np.array(token_ids, dtype=np.uint64)
        chunk_hashes = chunk_hash_windows_numba(arr, self.chunk_size, self._BASE)
        n = int(chunk_hashes.shape[0])
        if n == 0:
            return 0

        with self._lock:
            new_idxs: list[int] = []
            batch_poly: set[int] = set()
            for i in range(n):
                if token_hashes[i] in self._token_hash_to_compact_id:
                    continue
                if self._dedup_content:
                    poly_hash = int(chunk_hashes[i])
                    if poly_hash in batch_poly or self._poly_hash_registered(poly_hash):
                        continue
                    batch_poly.add(poly_hash)
                new_idxs.append(i)
            if not new_idxs:
                return 0
            n_new = len(new_idxs)
            new_chunk_hashes = chunk_hashes[new_idxs]

            base_id = len(self._chunk_token_hash)
            n_used = base_id - len(self._free_compact_ids)
            if n_used + n_new > self._TABLE_SIZE:
                logger.error(
                    "BlendTokenRangeMatcher compact-ID overflow: %d chunks "
                    "registered, cannot add %d more (limit %d). Skipping.",
                    n_used,
                    n_new,
                    self._TABLE_SIZE,
                )
                return 0
            if n_used + n_new > int(self._TABLE_SIZE * 0.8):
                logger.warning(
                    "BlendTokenRangeMatcher nearing capacity: %d/%d "
                    "compact IDs used. Hash collision rate is rising; "
                    "hit rate will degrade.",
                    n_used + n_new,
                    self._TABLE_SIZE,
                )
            n_reused = min(n_new, len(self._free_compact_ids))
            compact_ids = np.empty(n_new, dtype=np.int64)
            for k in range(n_reused):
                compact_ids[k] = self._free_compact_ids.pop()
            compact_ids[n_reused:] = np.arange(
                base_id, base_id + n_new - n_reused, dtype=np.int64
            )

            update_table_id_numba(new_chunk_hashes, self._table_id, compact_ids)

            for k, orig_i in enumerate(new_idxs):
                th = token_hashes[orig_i]
                cid = int(compact_ids[k])
                poly_hash = int(new_chunk_hashes[k])
                slot = poly_hash & int(self._mask)
                if cid < base_id:
                    self._chunk_token_hash[cid] = th
                    self._chunk_poly_hash[cid] = poly_hash
                else:
                    self._chunk_token_hash.append(th)
                    self._chunk_poly_hash.append(poly_hash)
                self._token_hash_to_start[th] = (
                    position_offset + orig_i * self.chunk_size
                )
                self._compact_id_to_slot[cid] = slot
                self._token_hash_to_compact_id[th] = cid
        return n_new

    def _poly_hash_registered(self, poly_hash: int) -> bool:
        """Whether a live chunk with this poly hash is indexed (bucket-only
        collisions report False). Caller must hold ``self._lock``."""
        cid = int(self._table_id[poly_hash & int(self._mask)])
        if cid < 0:
            return False
        return (
            self._chunk_poly_hash[cid] == poly_hash
            and self._chunk_token_hash[cid] is not None
        )

    def match_sub_sequence(
        self,
        token_ids: list[int],
        shift_align: int = 1,
    ) -> list[CBMatchResult]:
        """Find every registered chunk reused anywhere in a query sequence.

        Vectorized direct-address probe over all token positions, then a
        full poly-hash verify that rejects bucket collisions. Thread-safe.

        Args:
            token_ids: The query token sequence.
            shift_align: Keep only shifts ``cur_st - old_st`` that are
                multiples of it (compressed caches); 1 keeps all.

        Returns:
            One result per non-overlapping occurrence of each reused chunk
            (old_st = stored position); empty if the query is shorter than
            one chunk or nothing matched.
        """
        if len(token_ids) < self.chunk_size:
            return []

        arr = np.array(token_ids, dtype=np.uint64)
        rolling = rolling_hash_windows_numba(arr, self.chunk_size, self._BASE)

        with self._lock:
            if not self._chunk_token_hash:
                return []

            # Vectorized direct-address probe over all positions. The table is
            # sparse (TABLE_SIZE >> registered chunks), so only true matches and
            # a few bucket collisions reach the Python verify loop below.
            cids_at_pos = self._table_id[rolling & self._mask]
            hit_positions = np.nonzero(cids_at_pos >= 0)[0]

            next_free: dict[int, int] = {}  # cid -> end of its last match
            results: list[CBMatchResult] = []
            for pos in hit_positions:
                pos = int(pos)
                cid = int(cids_at_pos[pos])
                if pos < next_free.get(cid, 0):
                    continue
                if int(rolling[pos]) != self._chunk_poly_hash[cid]:
                    continue  # bucket-only collision
                th = self._chunk_token_hash[cid]
                if th is None:
                    continue  # evicted
                old_st = self._token_hash_to_start.get(th)
                if old_st is None:
                    continue
                if shift_align > 1 and (pos - old_st) % shift_align:
                    continue  # off the compression grid for this model
                next_free[cid] = pos + self.chunk_size
                results.append(
                    CBMatchResult(
                        old_st=old_st,
                        old_ed=old_st + self.chunk_size,
                        cur_st=pos,
                        cur_ed=pos + self.chunk_size,
                        hash=th,
                    )
                )
            logger.info(
                "[match_probe] n_tok=%d table_hits=%d matches=%d",
                len(token_ids),
                len(hit_positions),
                len(results),
            )
            return results

    def remove_chunks(self, token_hashes: list[bytes]) -> int:
        """Evict the given chunks and release their compact IDs for reuse.

        A chunk's table slot is cleared only when it still maps to that
        chunk's hash. Thread-safe.

        Args:
            token_hashes: Per-chunk content hashes; unknown ones are skipped.

        Returns:
            Number of chunks removed from the index.
        """
        num_removed = 0
        with self._lock:
            for th in token_hashes:
                cid = self._token_hash_to_compact_id.get(th)
                if cid is None:
                    continue
                slot = int(self._compact_id_to_slot[cid])
                if slot < 0:
                    logger.warning(
                        "compact_id %d has no valid table slot; "
                        "entry may have been evicted twice",
                        cid,
                    )
                    continue
                # Another chunk sharing the slot may hold it now; leave it.
                if int(self._table_id[slot]) == cid:
                    self._table_id[slot] = -1
                self._compact_id_to_slot[cid] = -1
                self._chunk_token_hash[cid] = None
                self._chunk_poly_hash[cid] = 0
                self._token_hash_to_start.pop(th, None)
                del self._token_hash_to_compact_id[th]
                self._free_compact_ids.append(cid)
                num_removed += 1
        return num_removed


def merge_intervals(results: list[CBMatchResult]) -> list[tuple[int, int]]:
    """Union of the results' ``[cur_st, cur_ed)`` ranges as sorted, disjoint
    intervals; overlapping and abutting ranges merge."""
    merged: list[tuple[int, int]] = []
    for st, ed in sorted((r.cur_st, r.cur_ed) for r in results):
        if merged and st <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], ed))
        else:
            merged.append((st, ed))
    return merged


def covered_chunks(results: list[CBMatchResult], chunk_size: int) -> set[int]:
    """Indices of the ``chunk_size``-aligned chunks whose tokens all lie inside
    the union of the results' ranges."""
    return {
        c // chunk_size
        for st, ed in merge_intervals(results)
        for c in range(
            -(-st // chunk_size) * chunk_size, ed - chunk_size + 1, chunk_size
        )
    }


def _unique_token_coverage(results: list[CBMatchResult]) -> int:
    """Total token coverage, merging overlapping ranges (sliding-window probe
    can return overlaps; naive sum would double-count)."""
    return sum(ed - st for st, ed in merge_intervals(results))
