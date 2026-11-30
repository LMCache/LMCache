# SPDX-License-Identifier: Apache-2.0
"""Blend-owned sparse reservations and content-dedup coverage."""

# Standard
from dataclasses import dataclass
import threading

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import ObjectKey


@dataclass
class SparseReadLocks:
    """One sparse lookup's reservation across every worker rank.

    ``per_hash`` maps each matched chunk hash to its read-locked object keys.
    ``owners`` locates those keys in multi-L1 deployments.
    """

    key: IPCCacheServerKey
    per_hash: dict[bytes, list[ObjectKey]]
    owners: dict[ObjectKey, int] | None


class BlendRequestState:
    """Thread-safe feature state owned by BlendModule and bounded by sessions.

    A retrieve takes each reservation once. Owners remain available for
    other TP ranks and follow-up retrieves until session destruction.
    """

    def __init__(self) -> None:
        self._locks: dict[str, SparseReadLocks] = {}
        self._owners: dict[str, dict[ObjectKey, int] | None] = {}
        self._cached_chunks: dict[str, set[int]] = {}
        self._lock = threading.Lock()

    def replace_locks(self, locks: SparseReadLocks) -> SparseReadLocks | None:
        """Install a sparse reservation and return its superseded reservation.

        Args:
            locks: New reservation; caller transfers ownership of its containers.

        Returns:
            Previous reservation for the caller to release, if any.
        """
        with self._lock:
            rid = locks.key.request_id
            previous = self._locks.get(rid)
            self._locks[rid] = locks
            self._owners[rid] = dict(locks.owners) if locks.owners is not None else None
            return previous

    def take_locks(self, request_id: str) -> SparseReadLocks | None:
        """Transfer the reservation to one retrieve without dropping TP owners.

        Args:
            request_id: Request whose reservation to consume.

        Returns:
            Reservation, or None if already taken or never installed.
        """
        with self._lock:
            return self._locks.pop(request_id, None)

    def get_owners(self, request_id: str) -> dict[ObjectKey, int] | None:
        """Snapshot retained owners for a subsequent worker's retrieve.

        Args:
            request_id: Request to inspect.

        Returns:
            Owner copy, or None when no sparse reservation was recorded.
        """
        with self._lock:
            owners = self._owners.get(request_id)
            return dict(owners) if owners is not None else None

    def set_cached_chunks(self, request_id: str, chunks: set[int]) -> None:
        """Record chunk indices whose content a lookup verified loadable.

        Args:
            request_id: Request whose later store may skip cached content.
            chunks: Fully cached chunk indices in request token order.
        """
        with self._lock:
            self._cached_chunks[request_id] = set(chunks)

    def get_cached_chunks(self, request_id: str) -> set[int]:
        """Snapshot chunk indices a store can skip, empty for an unknown request.

        Args:
            request_id: Request to inspect.

        Returns:
            Independent set of cached indices.
        """
        with self._lock:
            return set(self._cached_chunks.get(request_id, ()))

    def remove(self, request_id: str) -> SparseReadLocks | None:
        """Remove all request state and transfer any unretrieved reservation.

        Args:
            request_id: Finished or expired request.

        Returns:
            Unconsumed reservation for the caller to release, if any.
        """
        with self._lock:
            self._owners.pop(request_id, None)
            self._cached_chunks.pop(request_id, None)
            return self._locks.pop(request_id, None)
