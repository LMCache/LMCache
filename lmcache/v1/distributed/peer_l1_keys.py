# SPDX-License-Identifier: Apache-2.0
"""One peer's L1 chunk hashes, as last read from that peer.

Also the 64-bit hash and the answer of the ``P2PReadL1Keys`` RPC, which both
sides use.

The P2P controller keeps the copy current by polling the peer's
:class:`~lmcache.v1.distributed.l1_key_log.L1KeyLog` over the P2P RPC
channel; the peer's adapter reads it so the prefetch controller can skip a
lookup that cannot hit. A skipped peer that does hold a key loses that hit,
so the copy is used only while it is complete and fresh.
"""

# Standard
from dataclasses import dataclass
import hashlib
import time

# Third Party
import numpy as np

# First Party
from lmcache.v1.distributed.api import ObjectKey


def l1_key_hash(chunk_hash: bytes) -> int:
    """Return the 64-bit hash a server lists its L1 chunks by.

    Chunk hashes are re-hashed because their algorithm is configurable and
    not every one yields uniform bytes. Two chunk hashes that collide only
    make a peer look like it may hold a key: the server counts objects per
    64-bit hash, so a collision never removes a hash that is still held.

    Args:
        chunk_hash: A key's chunk hash.

    Returns:
        The hash, in ``[0, 2**64)``.
    """
    return int.from_bytes(hashlib.blake2b(chunk_hash, digest_size=8).digest(), "little")


def hashes_to_bytes(hashes: np.ndarray) -> bytes:
    """Encode hashes as little-endian uint64s, as the RPC carries them.

    Args:
        hashes: Values from :func:`l1_key_hash`, as ``uint64``.

    Returns:
        Eight bytes per hash.
    """
    return hashes.astype("<u8", copy=False).tobytes()


def hashes_from_bytes(raw: bytes) -> np.ndarray:
    """Decode :func:`hashes_to_bytes` output.

    Args:
        raw: Eight bytes per hash.

    Returns:
        The hashes, as ``uint64``.

    Raises:
        ValueError: If ``raw`` is not whole uint64s.
    """
    if len(raw) % 8:
        raise ValueError(f"L1 key hashes are {len(raw)} bytes, not whole uint64s")
    return np.frombuffer(raw, dtype="<u8").astype(np.uint64)


@dataclass(frozen=True)
class L1KeysAnswer:
    """A server's answer to a peer's ``P2PReadL1Keys`` poll.

    Attributes:
        served: ``False`` when the server serves no L1 key log; every other
            field is then empty.
        instance_id: The answering server, so that a reused address cannot
            hand one peer another's set.
        epoch: The log's epoch; a restarted server has a new one.
        seq: The number of hash changes the answer brings the poller up to.
        snapshot: Whether ``added`` holds every hash held (rather than the
            changes since the poller's ``seq``).
        added: Hashes held that the poller's copy lacks (see
            :func:`hashes_to_bytes`).
        removed: Hashes no longer held; empty with a snapshot.
    """

    served: bool
    instance_id: str
    epoch: int
    seq: int
    snapshot: bool
    added: bytes
    removed: bytes


# The prefetch controller asks every peer's adapter about the same key list;
# hashing it once keeps the per-peer cost one vectorized search. Holding the
# list keeps its id from being reused, and the copy catches a list changed in
# place (comparing it is a C loop that short-cuts on identical elements).
_last_hashed: tuple[list[ObjectKey], list[ObjectKey], np.ndarray] | None = None


def _hashes_of(keys: list[ObjectKey]) -> np.ndarray:
    global _last_hashed
    last = _last_hashed
    if last is not None and last[0] is keys and last[1] == keys:
        return last[2]
    # TP ranks and object groups repeat a chunk hash; hash each once. Sorted,
    # the searches walk each peer's array in order (about 2x faster at 512).
    hashes = np.sort(
        np.array(
            [l1_key_hash(h) for h in {key.chunk_hash for key in keys}],
            dtype=np.uint64,
        )
    )
    _last_hashed = (keys, list(keys), hashes)
    return hashes


def _contains(held: np.ndarray, hashes: np.ndarray) -> np.ndarray:
    """Return, for each of ``hashes``, whether sorted ``held`` contains it."""
    if not len(held):
        return np.zeros(len(hashes), dtype=bool)
    idx = np.minimum(np.searchsorted(held, hashes), len(held) - 1)
    return held[idx] == hashes


class PeerL1Keys:
    """The chunk hashes one peer holds in L1, shared by two threads.

    The controller's poll thread applies each answer to a sorted ``uint64``
    array; an answer that changes it builds a new array and replaces ``view``
    whole, so the prefetch thread, which only reads ``view``, sees a complete
    set and the time of the poll that confirmed it.

    A ``view`` of ``None`` (no set yet, or the last poll failed) asks the
    peer every time, and so does a set older than ``max_age``: a peer that
    stops answering must not keep a set in use.

    Args:
        max_age: Seconds after the poll time that a set is still used.

    Attributes:
        view: The sorted hashes (see :func:`l1_key_hash`) and the
            ``time.monotonic()`` when the poll that confirmed them was sent,
            or ``None``.
    """

    def __init__(self, max_age: float) -> None:
        self.view: tuple[np.ndarray, float] | None = None
        self._max_age = max_age
        # The peer log's (epoch, seq) the view matches; -1 asks for a snapshot.
        self._epoch = -1
        self._seq = 0

    @property
    def cursor(self) -> tuple[int, int]:
        """The ``(epoch, since)`` the next poll asks from."""
        return self._epoch, self._seq

    def apply(
        self, answer: L1KeysAnswer, cursor: tuple[int, int], polled_at: float
    ) -> None:
        """Apply one served answer and publish the new view.

        Args:
            answer: The peer's answer, with ``served`` set.
            cursor: The :attr:`cursor` the poll was sent with.
            polled_at: ``time.monotonic()`` when the poll was sent.

        Raises:
            ValueError: If the copy moved since the poll was sent, a change
                list goes back in ``seq`` (a snapshot replaces the copy
                whatever its ``seq``), holds changes for another epoch
                or without a set to apply them to, or is malformed. The set
                is dropped first.
        """
        try:
            self._apply(answer, cursor, polled_at)
        except ValueError:
            self.drop()
            raise

    def drop(self) -> None:
        """Stop using the set; the next poll asks for a snapshot."""
        self.view = None
        self._epoch = -1
        self._seq = 0

    def excludes_all(self, keys: list[ObjectKey]) -> bool:
        """Return whether the peer certainly holds none of ``keys``.

        Args:
            keys: The keys a lookup would ask the peer for. Passing the same
                list to every peer hashes it once.

        Returns:
            ``True`` only when the set is present, at most ``max_age`` old,
            and holds none of the keys' chunk hashes.
        """
        view = self.view
        if view is None:
            return False
        held = _contains(view[0], _hashes_of(keys)).any()
        # Checked after the search, so a set that aged out while it ran is
        # not used.
        return not held and time.monotonic() - view[1] <= self._max_age

    def _apply(
        self, answer: L1KeysAnswer, cursor: tuple[int, int], polled_at: float
    ) -> None:
        if cursor != self.cursor:
            raise ValueError(f"the copy moved from {cursor} to {self.cursor}")
        added = hashes_from_bytes(answer.added)
        removed = hashes_from_bytes(answer.removed)
        if answer.snapshot:
            held = np.unique(added)
        else:
            view = self.view
            if view is None or answer.epoch != self._epoch:
                raise ValueError(
                    f"changes for epoch {answer.epoch}, holding {self._epoch}"
                )
            if answer.seq < self._seq:
                raise ValueError(f"changes up to seq {answer.seq}, holding {self._seq}")
            held = view[0]
            # Most polls bring no change: keep the array rather than copy it.
            if len(removed):
                idx = np.searchsorted(held, removed)
                held = np.delete(held, idx[_contains(held, removed)])
            if len(added):
                added = np.unique(added)
                added = added[~_contains(held, added)]
                held = np.insert(held, np.searchsorted(held, added), added)
        self.view = (held, polled_at)
        self._epoch, self._seq = answer.epoch, answer.seq
