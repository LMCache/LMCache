# SPDX-License-Identifier: Apache-2.0
"""This server's L1 chunk hashes, as an exact change log its P2P peers poll.

Peers read it through the ``P2PReadL1Keys`` RPC and skip lookups that cannot
hit here (see :class:`~lmcache.v1.distributed.peer_l1_keys.PeerL1Keys`).
"""

# Standard
from collections import deque
from dataclasses import dataclass
from itertools import islice
import secrets
import threading

# Third Party
import numpy as np

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1ManagerListener
from lmcache.v1.distributed.peer_l1_keys import l1_key_hash

# About a minute of changes at 1e3 per second; a peer further behind gets a
# snapshot.
_LOG_CAPACITY = 65536


@dataclass(frozen=True)
class L1KeyRead:
    """One answer to :meth:`L1KeyLog.read`.

    Attributes:
        epoch: The log's epoch; a restarted server has a new one.
        seq: The number of hash changes the answer brings the reader up to.
        snapshot: Every hash held, when the reader cannot catch up from
            changes; ``None`` otherwise.
        added: Hashes held now that changed since the reader's ``since``;
            a hash removed and added again is listed although the reader
            may already hold it (empty with a snapshot).
        removed: Hashes no longer held (empty with a snapshot).
    """

    epoch: int
    seq: int
    snapshot: np.ndarray | None
    added: np.ndarray
    removed: np.ndarray


class L1KeyLog(L1ManagerListener):
    """The chunk hashes of the objects resident in one L1 manager.

    Registered as a listener, it sees every change to the resident set: the
    L1 manager calls listeners inside its critical section, in order, and
    never drops a call (unlike the observability event bus). Several objects
    (TP ranks, object groups) share a chunk hash, so a hash is held while
    any of them is resident, and only its first arrival and last departure
    are logged.

    Objects stored as temporary through ``finish_write`` are not reported to
    listeners and so are not listed; L1 frees them after one read.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._epoch = secrets.randbits(63)
        # A set, not a dict to each key's hash: 42 rather than 188 bytes per
        # object; a departure hashes the key again (~0.3 us).
        self._resident: set[ObjectKey] = set()
        self._holders: dict[int, int] = {}
        # Hash changes, oldest first: h for an arrival, ~h for a departure.
        self._log: deque[int] = deque(maxlen=_LOG_CAPACITY)
        self._seq = 0

    def read(self, epoch: int, since: int) -> L1KeyRead:
        """Return what changed since a reader's ``(epoch, since)``.

        Args:
            epoch: The epoch of the reader's copy, or any other value to ask
                for a snapshot.
            since: The ``seq`` of the reader's copy.

        Returns:
            The changes since ``since``, each hash once with its latest
            state, or a snapshot when the epoch differs, ``since`` is out of
            the log, or the changes would outnumber the hashes held.
        """
        # Only copy under the lock: listeners wait on it inside L1's critical
        # section. list() of a dict or a deque slice runs in C.
        with self._lock:
            behind = self._seq - since
            if (
                epoch != self._epoch
                or not 0 <= behind <= len(self._log)
                or behind > len(self._holders)
            ):
                held = list(self._holders)
                changes = None
            else:
                changes = list(islice(reversed(self._log), behind))
            seq = self._seq
        empty = np.empty(0, dtype=np.uint64)
        if changes is None:
            return L1KeyRead(
                self._epoch, seq, np.array(held, dtype=np.uint64), empty, empty
            )
        latest: dict[int, bool] = {}
        for change in changes:  # newest first: the first sighting wins
            h = change if change >= 0 else ~change
            if h not in latest:
                latest[h] = change >= 0
        added = np.array(
            [h for h, is_held in latest.items() if is_held], dtype=np.uint64
        )
        removed = np.array(
            [h for h, is_held in latest.items() if not is_held], dtype=np.uint64
        )
        return L1KeyRead(self._epoch, seq, None, added, removed)

    def on_l1_keys_write_finished(self, keys: list[ObjectKey]) -> None:
        """Record ``keys`` as resident."""
        self._add(keys)

    def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]) -> None:
        """Record ``keys`` as resident."""
        self._add(keys)

    def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]) -> None:
        """Record ``keys`` as gone; keys never resident are ignored."""
        if not keys:
            return
        hashes = [l1_key_hash(key.chunk_hash) for key in keys]
        with self._lock:
            for key, h in zip(keys, hashes, strict=True):
                if key not in self._resident:
                    continue
                self._resident.discard(key)
                count = self._holders[h] - 1
                if count:
                    self._holders[h] = count
                    continue
                del self._holders[h]
                self._log.append(~h)
                self._seq += 1

    def on_l1_keys_reserved_read(self, keys: list[ObjectKey]) -> None:
        """Ignore: reads do not change residency."""

    def on_l1_keys_read_finished(self, keys: list[ObjectKey]) -> None:
        """Ignore: reads do not change residency."""

    def on_l1_keys_reserved_write(self, keys: list[ObjectKey]) -> None:
        """Ignore: a reserved key is not resident until its write finishes."""

    def on_l1_keys_accessed(self, keys: list[ObjectKey]) -> None:
        """Ignore: access does not change residency."""

    def _add(self, keys: list[ObjectKey]) -> None:
        if not keys:
            return
        hashes = [l1_key_hash(key.chunk_hash) for key in keys]
        with self._lock:
            for key, h in zip(keys, hashes, strict=True):
                if key in self._resident:
                    continue
                self._resident.add(key)
                count = self._holders.get(h, 0)
                self._holders[h] = count + 1
                if not count:
                    self._log.append(h)
                    self._seq += 1
