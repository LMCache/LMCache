# SPDX-License-Identifier: Apache-2.0
"""Warm-prefetch job table for the MP server.

A *warm* prefetch loads a caller-supplied set of keys from L2 into L1 and leaves
them resident, retained, and unpinned, so a subsequent real lookup hits L1. It
loads every requested key not already in L1, and pins nothing -- there is no
downstream reader to pin for.

The table tracks in-flight warm prefetches: ``submit`` starts one -- one or
more storage-manager tasks, such as one per world size -- and returns an
opaque request id; ``poll`` reports its status (pending, then completed) and
drops it once the load finishes. Status is observed reactively by the caller --
there is no background polling -- and these calls do not block. A job whose
status is never polled to completion simply lingers until a later cleanup drops
it; since nothing is pinned, no L1 is held.
"""

# Standard
from dataclasses import dataclass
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


@dataclass(frozen=True)
class WarmStatus:
    """Outcome of a status poll.

    Attributes:
        state: ``"pending"`` (load still running), ``"completed"`` (loaded), or
            ``"unknown"`` (no such request id -- already completed-and-consumed,
            or never submitted).
        found_keys: Keys loaded into L1 (only meaningful when ``completed``).
        total_keys: Keys originally requested (only meaningful when
            ``completed``).
    """

    state: str
    found_keys: int = 0
    total_keys: int = 0


@dataclass
class _WarmJob:
    """One request id's storage-manager tasks and what the finished ones
    found."""

    pending: list[PrefetchHandle]
    found_keys: int = 0
    total_keys: int = 0


class WarmPrefetchJobs:
    """Thread-safe table of in-flight warm-prefetch jobs (``request_id ->
    storage-manager tasks``).

    ``submit`` starts a no-lock retain prefetch and returns an opaque request
    id; ``poll`` reports progress and, on completion, drops the job
    (exactly-once: a subsequent poll for the same id returns ``UNKNOWN``).
    Since the warm holds no read lock, there is nothing to release on
    completion.
    """

    def __init__(self) -> None:
        """Initialize an empty table."""
        self._lock = threading.Lock()
        self._jobs: dict[str, _WarmJob] = {}

    def submit(
        self,
        storage_manager: StorageManager,
        tasks: list[list[GroupedObjectKeys]],
    ) -> str:
        """Start no-lock retain prefetches and register them under one id.

        Args:
            storage_manager: The MP server's storage manager.
            tasks: One storage-manager task each. A task's rows are the keys
                to load from L2 into L1, one row per ``(object group, kv
                rank)`` with that group's memory layout; rows of different
                parallel setups go in separate tasks, since a task's L2
                lookup takes one layout per object group.

        Returns:
            An opaque request id to pass to :meth:`poll`.
        """
        # Every spec is built before any is submitted, so a malformed task
        # leaves no earlier one running unregistered.
        specs = [
            PrefetchTaskSpec(
                key_groups=key_groups,
                fetching_policy="full",
                lock_mode=PrefetchLockMode.NO_LOCK,
            )
            for key_groups in tasks
        ]
        handles = [storage_manager.submit_prefetch_task(spec) for spec in specs]
        request_id = uuid.uuid4().hex
        with self._lock:
            self._jobs[request_id] = _WarmJob(pending=handles)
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
            polls for the same id return ``UNKNOWN``.
        """
        # Held across the status queries: the controller hands a finished
        # task's result out once, so two polls of one id must not both
        # count it. The queries do not block.
        with self._lock:
            job = self._jobs.get(request_id)
            if job is None:
                return WarmStatus(state=UNKNOWN)
            still_pending = []
            for handle in job.pending:
                result = storage_manager.query_prefetch_status(handle)
                if result is None:
                    still_pending.append(handle)
                    continue
                job.found_keys += sum(row.popcount() for row in result.hit_cells)
                job.total_keys += handle.total_requested_keys
            job.pending = still_pending
            if still_pending:
                return WarmStatus(state=PENDING)
            del self._jobs[request_id]
        logger.info(
            "Warm prefetch %s completed: %d/%d keys loaded into L1",
            request_id,
            job.found_keys,
            job.total_keys,
        )
        return WarmStatus(
            state=COMPLETED,
            found_keys=job.found_keys,
            total_keys=job.total_keys,
        )
