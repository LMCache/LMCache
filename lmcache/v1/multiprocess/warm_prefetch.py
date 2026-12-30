# SPDX-License-Identifier: Apache-2.0
"""Warm-prefetch job table for the MP server.

A *warm* prefetch loads a caller-supplied set of keys from L2 into L1 and leaves
them resident, retained, and unpinned, so a subsequent real lookup hits L1. It
loads every requested key not already in L1, and pins nothing -- there is no
downstream reader to pin for.

The table tracks in-flight warm prefetches: ``submit`` starts one and returns an
opaque request id; ``poll`` reports its status (pending, then completed) and
drops it once the load finishes. Status is observed reactively by the caller --
there is no background polling -- and these calls do not block. Submits and polls
sweep a bounded batch of jobs idle for more than ten minutes, including
their unclaimed controller results. This does not interrupt loads or evict warmed keys.
"""

# Standard
from collections import OrderedDict
from dataclasses import dataclass
from time import monotonic
import threading
import uuid

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    GroupedObjectKeys,
    PrefetchHandle,
    PrefetchLockMode,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.storage_manager import StorageManager

logger = init_logger(__name__)

# Job states reported by :meth:`WarmPrefetchJobs.poll`.
PENDING = "pending"
COMPLETED = "completed"
UNKNOWN = "unknown"

# Match the coordinator's default abandonment interval, but keep jobs alive
# while a client is polling them, even if the load takes longer.
_IDLE_SECONDS = 600.0
# Reclaim faster than one new job per submit, but bound the work after a burst.
_SWEEP_BATCH = 8


@dataclass(frozen=True)
class WarmStatus:
    """Outcome of a status poll.

    Attributes:
        state: ``"pending"`` (load still running), ``"completed"`` (loaded), or
            ``"unknown"`` (no such request id -- already completed-and-consumed,
            expired, or never submitted).
        found_keys: Keys loaded into L1 (only meaningful when ``completed``).
        total_keys: Keys originally requested (only meaningful when
            ``completed``).
    """

    state: str
    found_keys: int = 0
    total_keys: int = 0


class WarmPrefetchJobs:
    """Thread-safe table of in-flight warm-prefetch jobs (``request_id ->
    handle``).

    ``submit`` starts a no-lock retain prefetch and returns an opaque request
    id; ``poll`` reports progress and, on completion, drops the job
    (exactly-once: a subsequent poll for the same id returns ``UNKNOWN``).
    Since the warm holds no read lock, there is nothing to release on
    completion.
    """

    def __init__(self) -> None:
        """Initialize an empty table."""
        self._lock = threading.Lock()
        self._jobs: OrderedDict[str, tuple[float, PrefetchHandle]] = OrderedDict()

    def submit(
        self,
        storage_manager: StorageManager,
        key_groups: list[GroupedObjectKeys],
    ) -> str:
        """Start a no-lock retain prefetch and register its handle.

        Args:
            storage_manager: The MP server's storage manager.
            key_groups: The keys to load from L2 into L1, one row per
                ``(object group, kv rank)`` with that group's memory layout.

        Returns:
            An opaque request id to pass to :meth:`poll`.
        """
        handle = storage_manager.submit_prefetch_task(
            PrefetchTaskSpec(
                key_groups=key_groups,
                fetching_policy="full",
                lock_mode=PrefetchLockMode.NO_LOCK,
            )
        )
        request_id = uuid.uuid4().hex
        self._track_job(storage_manager, request_id, handle)
        return request_id

    def poll(
        self,
        storage_manager: StorageManager,
        request_id: str,
    ) -> WarmStatus:
        """Report a job's status; drop it once the load completes.

        Args:
            storage_manager: The MP server's storage manager.
            request_id: The id returned by :meth:`submit`.

        Returns:
            A :class:`WarmStatus`. The first poll that observes completion drops
            the job (and pops the controller's result bookkeeping), so later
            polls for the same id return ``UNKNOWN``. An id idle for more than
            ten minutes also returns ``UNKNOWN``.
        """
        handle = self._track_job(storage_manager, request_id)
        if handle is None:
            return WarmStatus(state=UNKNOWN)

        result = storage_manager.query_prefetch_status(handle)
        if result is None:
            return WarmStatus(state=PENDING)

        with self._lock:
            self._jobs.pop(request_id, None)
        found_keys = sum(row.popcount() for row in result.hit_cells)
        logger.info(
            "Warm prefetch %s completed: %d/%d keys loaded into L1",
            request_id,
            found_keys,
            handle.total_requested_keys,
        )
        return WarmStatus(
            state=COMPLETED,
            found_keys=found_keys,
            total_keys=handle.total_requested_keys,
        )

    def _track_job(
        self,
        storage_manager: StorageManager,
        request_id: str,
        submitted: PrefetchHandle | None = None,
    ) -> PrefetchHandle | None:
        """Register a submission or refresh a live poll, sweeping idle jobs."""
        active = submitted
        expired = []
        with self._lock:
            now = monotonic()
            cutoff = now - _IDLE_SECONDS
            for _ in range(_SWEEP_BATCH):
                if not self._jobs or next(iter(self._jobs.values()))[0] >= cutoff:
                    break
                _, (_, handle) = self._jobs.popitem(last=False)
                expired.append(handle)

            # A poll can name an expired job beyond this batch.
            if submitted is None and request_id in self._jobs:
                last_seen, handle = self._jobs.pop(request_id)
                if last_seen < cutoff:
                    expired.append(handle)
                else:
                    active = handle
            if active is not None:
                self._jobs[request_id] = (now, active)

        # Do not nest the job lock with the controller's result lock.
        # NO_LOCK jobs have no reader to release, even after completion.
        for handle in expired:
            storage_manager.abandon_prefetch_task(handle)
        return active
