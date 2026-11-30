# SPDX-License-Identifier: Apache-2.0
"""Lookup-owned request state, separate from token/hash sessions."""

# Standard
from dataclasses import dataclass, field, replace
import threading

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.distributed.api import ObjectKey


@dataclass
class LookupLockState:
    """Most recent lookup's key, hit length, locked groups and retained L1 owners.

    ``hit_chunks == -1`` means no result has been consumed. An empty
    ``locked_gids`` retains the resolver's legacy all-groups convention.
    The key has no worker ID, including for store-only requests.
    """

    key: IPCCacheServerKey
    hit_chunks: int = -1
    locked_gids: tuple[int, ...] = ()
    owners: dict[ObjectKey, int] = field(default_factory=dict)


class LookupLockLedger:
    """Thread-safe lookup records, removed when their token session ends.

    Removing a record does not decrement storage read locks; abandoned
    prefetch locks retain the existing controller/TTL cleanup behavior.
    """

    def __init__(self) -> None:
        self._states: dict[str, LookupLockState] = {}
        self._lock = threading.Lock()

    def ensure(self, key: IPCCacheServerKey) -> None:
        """Remember a store-only request's key without resetting a lookup.

        Args:
            key: Request key; its worker ID is stripped for end-session touch.
        """
        with self._lock:
            if key.request_id not in self._states:
                self._states[key.request_id] = LookupLockState(
                    key.no_worker_id_version()
                )

    def begin_lookup(self, key: IPCCacheServerKey) -> None:
        """Start a lookup, replacing any previously consumed result.

        Args:
            key: Scheduler lookup key, including its range and request ID.
        """
        with self._lock:
            self._states[key.request_id] = LookupLockState(key.no_worker_id_version())

    def record_prefetch_result(
        self,
        request_id: str,
        hit_chunks: int,
        locked_gids: tuple[int, ...],
        l1_owners: dict[ObjectKey, int],
    ) -> None:
        """Publish the consumed result unless the request has already ended.

        Args:
            request_id: Request whose prefetch completed.
            hit_chunks: Model-wide hit length in full chunks.
            locked_gids: Object groups the prefetch read-locked.
            l1_owners: Retained owners, including any unfull chunk's keys.
        """
        with self._lock:
            state = self._states.get(request_id)
            if state is not None:
                state.hit_chunks = hit_chunks
                state.locked_gids = locked_gids
                state.owners = dict(l1_owners)

    def lock_state(self, request_id: str) -> LookupLockState | None:
        """Snapshot lookup ownership without exposing mutable ledger state.

        Args:
            request_id: Request to inspect.

        Returns:
            Independent snapshot, or None if the request has no record.
        """
        with self._lock:
            state = self._states.get(request_id)
            return (
                replace(state, owners=dict(state.owners)) if state is not None else None
            )

    def release(self, request_id: str) -> LookupLockState | None:
        """Remove bookkeeping without releasing storage read locks.

        Args:
            request_id: Finished or expired request.

        Returns:
            Removed record, or None if it was already removed.
        """
        with self._lock:
            return self._states.pop(request_id, None)
