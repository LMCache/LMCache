# SPDX-License-Identifier: Apache-2.0
"""Content fingerprint index over the key directory's token bindings.

Answers the blend-style fragment lookup: which cached chunks does a
request's tokens contain, and where? A strided rolling-hash probe
discovers candidates; each is then verified token-exact.

One content can be held by several chunk hashes (the same text stored
after different prefixes), each claimed by the namespaces that stored it;
a match names one the requester's own namespace claims.

Owns its lock and never calls back into the directory, so the only lock
order is directory → index.

See ``docs/design/v1/mp_coordinator/blend_index.md``.
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass, field
import threading

# Third Party
from numba import njit
import numpy as np

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.mp_coordinator.api import BlendMatch, BlendNamespace

logger = init_logger(__name__)

# Fleet-constant polynomial base. Both sides of the match live here, so
# this never has to agree with anything a server computes; it is fixed so
# stored and probed fingerprints align within a coordinator's lifetime.
POLY_BASE = np.uint64(0x9E3779B97F4A7C15)

# Filter size = smallest power of two >= _TABLE_GROWTH * live contents.
# The load factor is the filter's false-positive rate (a wasted dict
# lookup on a query position), so it is kept low — at one byte per slot
# this costs ~16 bytes per indexed chunk.
_TABLE_GROWTH = 16
_MIN_TABLE_SIZE = 1 << 10


@njit(cache=True)
def _fingerprint_chunk_numba(tokens: np.ndarray, base: np.uint64) -> np.uint64:
    """Compute the 64-bit polynomial fingerprint of one chunk directly in its
    native integer dtype without allocating a uint64 copy or output array."""
    n = tokens.shape[0]
    h = np.uint64(0)
    for i in range(n):
        h = h * base + np.uint64(tokens[i])
    return h


@njit(cache=True)
def _rolling_hash_numba(
    tokens: np.ndarray, chunk_size: int, base: np.uint64
) -> np.ndarray:
    """Compute rolling 64-bit polynomial hashes over all ``chunk_size``-token
    windows directly in the input array's native integer dtype."""
    n = tokens.shape[0]
    out = np.empty(n - chunk_size + 1, dtype=np.uint64)

    power = np.uint64(1)
    for _ in range(chunk_size - 1):
        power = power * base

    h = np.uint64(0)
    for i in range(chunk_size):
        h = h * base + np.uint64(tokens[i])
    out[0] = h

    j = 1
    for i in range(chunk_size, n):
        h = (h - np.uint64(tokens[i - chunk_size]) * power) * base + np.uint64(
            tokens[i]
        )
        out[j] = h
        j += 1

    return out


@njit(cache=True)
def _tokens_equal_numba(
    query: np.ndarray, offset: int, ref: np.ndarray, length: int
) -> bool:
    """Element-wise equality check without slice or boolean-array allocation."""
    for i in range(length):
        if query[offset + i] != ref[i]:
            return False
    return True


def _as_contiguous_int_array(tokens: np.ndarray) -> np.ndarray:
    """Return a C-contiguous 1D integer array without widening native integer
    dtypes to ``uint64``."""
    if (
        isinstance(tokens, np.ndarray)
        and tokens.ndim == 1
        and tokens.dtype.kind in ("i", "u")
    ):
        return tokens if tokens.flags.c_contiguous else np.ascontiguousarray(tokens)
    return np.ascontiguousarray(tokens, dtype=np.uint64)


@dataclass(frozen=True)
class BlendIndexStats:
    """A point-in-time summary of index contents.

    Attributes:
        num_contents: Distinct chunk contents indexed.
        num_chunks: Chunks indexed across those contents.
        num_claims: ``(chunk, namespace)`` pairs across those chunks.
        num_namespaces: Distinct namespaces holding indexed content.
        table_size: Slots in the occupancy filter.
    """

    num_contents: int
    num_chunks: int
    num_claims: int
    num_namespaces: int
    table_size: int


@dataclass
class _Occupant:
    """One chunk hash holding an entry's content.

    Attributes:
        token_offset: The chunk's position in its stored sequence; per
            chunk, since identical content can sit at different offsets.
        namespaces: Every namespace that stored this chunk. The occupant
            is dropped when the last one goes.
    """

    token_offset: int
    namespaces: set[BlendNamespace] = field(default_factory=set)


@dataclass
class _FingerprintEntry:
    """One distinct content: the tokens to verify against, plus every
    chunk holding it. ``token_ids`` is the first indexed chunk's content,
    so a fingerprint collision with different content stays
    undiscoverable rather than being wrongly matched."""

    token_ids: np.ndarray
    # chunk_hash -> occupant, in first-indexed order.
    occupants: dict[bytes, _Occupant] = field(default_factory=dict)


class BlendIndex:
    """Thread-safe content fingerprint index for fragment lookups.

    Mutations arrive through :meth:`add`, :meth:`remove_claim`, and
    :meth:`remove_chunk` (driven by binding lifecycle); reads through
    :meth:`match` and :meth:`stats`.
    """

    def __init__(self, chunk_size: int = 256, probe_stride: int = 1) -> None:
        """Initialize an empty index.

        Args:
            chunk_size: Tokens per indexed chunk, and the match window.
                Content of any other length is not indexable.
            probe_stride: Query positions between probes; ``1`` gives
                full recall.

        Raises:
            ValueError: If ``chunk_size`` or ``probe_stride`` is < 1.
        """
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1 (got {chunk_size})")
        if probe_stride < 1:
            raise ValueError(f"probe_stride must be >= 1 (got {probe_stride})")
        self._chunk_size = chunk_size
        self._probe_stride = probe_stride
        self._lock = threading.Lock()
        # Exact resolution: fingerprint -> content. Authoritative.
        self._fingerprint_table: dict[int, _FingerprintEntry] = {}
        # Occupancy filter: 1 where some fingerprint lands. Deliberately
        # carries no identity, so a bucket shared by two fingerprints
        # simply admits both to the dict lookup instead of hiding one.
        self._slots = np.zeros(_MIN_TABLE_SIZE, dtype=np.uint8)
        self._mask = np.uint64(_MIN_TABLE_SIZE - 1)
        self._slot_mask = _MIN_TABLE_SIZE - 1
        # Bits currently set; a removal leaves its bit behind (a stale bit
        # only costs a dict miss), so rebuild once they outgrow the entries.
        self._bits_set = 0
        # Running totals behind stats(), kept in step with every mutation:
        # a metrics scrape reads them, and walking the table under the lock
        # would stall ingest and lookups for time growing with the index.
        self._num_chunks = 0
        self._num_claims = 0
        self._claims_by_namespace: dict[BlendNamespace, int] = {}

    def add(
        self,
        token_ids: np.ndarray,
        chunk_hash: bytes,
        token_offset: int,
        namespace: BlendNamespace,
    ) -> None:
        """Record that ``namespace`` stores ``chunk_hash`` with this content.

        Idempotent, and additive in the namespace: a second namespace
        joins the existing occupant rather than replacing its claim.
        Content whose length is not ``chunk_size`` is ignored.

        Args:
            token_ids: The chunk's tokens. Held by reference, so the
                caller must not mutate it afterwards.
            chunk_hash: The chunk's ``ObjectKey.chunk_hash``.
            token_offset: The chunk's position in its stored sequence.
            namespace: The namespace the chunk was stored in.
        """
        if token_ids.shape[0] != self._chunk_size:
            logger.warning(
                "Not indexing chunk content of %d tokens: the index matches "
                "a %d-token window, so only full-chunk content is "
                "discoverable (fleet chunk-size disagreement?)",
                token_ids.shape[0],
                self._chunk_size,
            )
            return
        poly = self._fingerprint(token_ids)
        with self._lock:
            entry = self._fingerprint_table.get(poly)
            if entry is None:
                entry = _FingerprintEntry(token_ids=token_ids)
                self._fingerprint_table[poly] = entry
                slot = poly & self._slot_mask
                if not self._slots[slot]:
                    self._slots[slot] = 1
                    self._bits_set += 1
                if _TABLE_GROWTH * len(self._fingerprint_table) > self._slots.shape[0]:
                    self._rebuild_table()
            occupant = entry.occupants.get(chunk_hash)
            if occupant is None:
                entry.occupants[chunk_hash] = _Occupant(
                    token_offset=token_offset, namespaces={namespace}
                )
                self._num_chunks += 1
                self._count_claim(namespace, 1)
                return
            occupant.token_offset = token_offset
            if namespace not in occupant.namespaces:
                occupant.namespaces.add(namespace)
                self._count_claim(namespace, 1)

    def remove_claim(
        self, token_ids: np.ndarray, chunk_hash: bytes, namespace: BlendNamespace
    ) -> None:
        """Drop ``namespace``'s claim on ``chunk_hash``.

        The chunk survives while another namespace still stores it, and
        the content is dropped with its last chunk. Removing an unknown
        claim, chunk, or content is a no-op.

        Args:
            token_ids: The content the chunk was indexed under.
            chunk_hash: The chunk to release.
            namespace: The namespace releasing it.
        """
        if token_ids.shape[0] != self._chunk_size:
            return
        poly = self._fingerprint(token_ids)
        with self._lock:
            entry = self._fingerprint_table.get(poly)
            if entry is None:
                return
            occupant = entry.occupants.get(chunk_hash)
            if occupant is None or namespace not in occupant.namespaces:
                return
            occupant.namespaces.discard(namespace)
            self._count_claim(namespace, -1)
            if occupant.namespaces:
                return
            del entry.occupants[chunk_hash]
            self._num_chunks -= 1
            if entry.occupants:
                return
            del self._fingerprint_table[poly]
            # The bit stays until a rebuild: clearing it here could hide a
            # different fingerprint sharing the bucket.
            if self._bits_set > 2 * len(self._fingerprint_table):
                self._rebuild_table()

    def remove_chunk(self, token_ids: np.ndarray, chunk_hash: bytes) -> None:
        """Drop ``chunk_hash`` and every namespace's claim on it.

        For a re-store under the same hash with different tokens, which
        invalidates every claim at once.

        Args:
            token_ids: The content the chunk was indexed under.
            chunk_hash: The chunk to drop.
        """
        if token_ids.shape[0] != self._chunk_size:
            return
        poly = self._fingerprint(token_ids)
        with self._lock:
            entry = self._fingerprint_table.get(poly)
            if entry is None:
                return
            occupant = entry.occupants.pop(chunk_hash, None)
            if occupant is None:
                return
            self._num_chunks -= 1
            for namespace in occupant.namespaces:
                self._count_claim(namespace, -1)
            if entry.occupants:
                return
            del self._fingerprint_table[poly]
            # The bit stays until a rebuild: clearing it here could hide a
            # different fingerprint sharing the bucket.
            if self._bits_set > 2 * len(self._fingerprint_table):
                self._rebuild_table()

    def match(self, tokens: np.ndarray, namespace: BlendNamespace) -> list[BlendMatch]:
        """Find chunks ``namespace`` can retrieve, contained in ``tokens``.

        Candidates are narrowed to the occupants ``namespace`` stores,
        then verified token-exact. Content held only by other namespaces
        yields nothing, and is rejected before the comparison.

        Args:
            tokens: The query token ids (any dtype castable to
                ``uint64``).
            namespace: The requester's retrieval namespace.

        Returns:
            Matches in ascending ``cur_st`` order, at most one per chunk.
        """
        with self._lock:
            if (
                not self._fingerprint_table
                or namespace not in self._claims_by_namespace
            ):
                return []

        arr = _as_contiguous_int_array(tokens)
        window = self._chunk_size
        if arr.shape[0] < window:
            return []

        stride = self._probe_stride
        rolling = _rolling_hash_numba(arr, window, POLY_BASE)
        probe = rolling if stride == 1 else rolling[::stride]
        matches: list[BlendMatch] = []
        seen: set[bytes] = set()

        with self._lock:
            if (
                not self._fingerprint_table
                or namespace not in self._claims_by_namespace
            ):
                return []
            # One vectorized gather through the occupancy filter, then exact dict
            # resolution on the survivors. A shared bucket admits both
            # fingerprints, so recall stays complete.
            hit_positions = np.nonzero(self._slots[probe & self._mask])[0]
            if hit_positions.size == 0:
                return []
            fingerprint_table = self._fingerprint_table
            arr_dtype = arr.dtype
            for hit_idx, poly in enumerate(probe[hit_positions].tolist()):
                entry = fingerprint_table.get(poly)
                if entry is None:
                    continue  # bucket shared with another fingerprint
                matched_chunk: bytes | None = None
                matched_offset = 0
                for chunk_hash, occupant in entry.occupants.items():
                    if chunk_hash in seen or namespace not in occupant.namespaces:
                        continue
                    matched_chunk = chunk_hash
                    matched_offset = occupant.token_offset
                    break
                if matched_chunk is None:
                    continue
                # Verifying only here spares foreign content the comparison.
                cur_st = int(hit_positions[hit_idx]) * stride
                if (
                    arr_dtype == entry.token_ids.dtype
                    and entry.token_ids.ndim == 1
                    and entry.token_ids.dtype.kind in ("i", "u")
                ):
                    if not _tokens_equal_numba(arr, cur_st, entry.token_ids, window):
                        continue  # fingerprint collision: content differs
                elif not np.array_equal(arr[cur_st : cur_st + window], entry.token_ids):
                    continue
                seen.add(matched_chunk)
                matches.append(
                    BlendMatch(
                        chunk_hash=matched_chunk,
                        old_st=matched_offset,
                        cur_st=cur_st,
                    )
                )
        return matches

    def stats(self) -> BlendIndexStats:
        """Return a point-in-time summary of index contents.

        Reads running totals, so its cost does not grow with the index:
        a metrics scrape calls it while ingest and lookups wait on the
        same lock.

        Returns:
            Distinct contents, chunks, namespace claims, distinct
            namespaces, and the table size.
        """
        with self._lock:
            return BlendIndexStats(
                num_contents=len(self._fingerprint_table),
                num_chunks=self._num_chunks,
                num_claims=self._num_claims,
                num_namespaces=len(self._claims_by_namespace),
                table_size=int(self._slots.shape[0]),
            )

    # -- Internals -------------------------------------------------------------

    def _fingerprint(self, token_ids: np.ndarray) -> int:
        """Return the 64-bit polynomial fingerprint of one chunk's content."""
        arr = _as_contiguous_int_array(token_ids)
        return int(_fingerprint_chunk_numba(arr, POLY_BASE))

    def _count_claim(self, namespace: BlendNamespace, delta: int) -> None:
        """Adjust ``namespace``'s claim count, forgetting it at zero so
        ``num_namespaces`` counts only namespaces still holding content.
        Call with the lock held."""
        self._num_claims += delta
        count = self._claims_by_namespace.get(namespace, 0) + delta
        if count:
            self._claims_by_namespace[namespace] = count
        else:
            del self._claims_by_namespace[namespace]

    def _rebuild_table(self) -> None:
        """Resize the occupancy filter and rebuild it from live contents,
        clearing bits left behind by removals. Call with the lock held."""
        size = _MIN_TABLE_SIZE
        while size < _TABLE_GROWTH * len(self._fingerprint_table):
            size <<= 1
        self._slots = np.zeros(size, dtype=np.uint8)
        self._mask = np.uint64(size - 1)
        self._slot_mask = size - 1
        if self._fingerprint_table:
            polys = np.fromiter(
                self._fingerprint_table.keys(),
                dtype=np.uint64,
                count=len(self._fingerprint_table),
            )
            self._slots[polys & self._mask] = 1
        self._bits_set = int(np.count_nonzero(self._slots))
