# SPDX-License-Identifier: Apache-2.0
"""A view of the storage manager that completes lookups across TP sizes.

:class:`HeteroKVView` has the storage manager's prefetch interface. A lookup
at one TP size that misses chunks stored by engines of another TP size gets
them as if it had hit them itself, while the storage manager stays unaware
of the difference. :mod:`tp_reshard` decides which source keys to ask for and
how to read them; it moves no bytes: the result's ``read_plan`` tells the
retrieve which source objects to read.
"""

# Standard
from collections.abc import Callable
from dataclasses import dataclass, replace
import threading
import time

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    ObjectKey,
    PrefetchHandle,
    PrefetchLockMode,
    PrefetchResult,
    PrefetchTaskSpec,
    ReadPlan,
)
from lmcache.v1.distributed.bitmap_ops.fold import fold_unfold_grouped
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    has_local_host_bytes,
)
from lmcache.v1.multiprocess.tp_reshard import HeteroTPPlan, HeteroTPPlanner

logger = init_logger(__name__)

# Longest a waiter sleeps on one stage before it checks the lookup again:
# another caller may take that stage's result and move the lookup on.
_WAIT_SLICE_S = 0.05


@dataclass
class _Lookup:
    """A prefetch with a plan, between its stages.

    Attributes:
        plan: Its cross-TP plan.
        handle: Its own prefetch at the spec's TP size.
        lock: Serializes moving it to its next stage.
        first: The own prefetch's result, once taken.
        cross_spec: The cross-TP prefetch's spec, once submitted.
        cross_handle: The cross-TP prefetch, once submitted.
        result: The answer, once known.
        abandoned: Set when the prefetch was abandoned; it moves no further.
    """

    plan: HeteroTPPlan
    handle: PrefetchHandle
    lock: threading.Lock
    first: PrefetchResult | None = None
    cross_spec: PrefetchTaskSpec | None = None
    cross_handle: PrefetchHandle | None = None
    result: PrefetchResult | None = None
    abandoned: bool = False


class HeteroKVView:
    """The storage manager's prefetch interface, completing hits across TP.

    Same contract as :meth:`StorageManager.submit_prefetch_task`,
    :meth:`StorageManager.query_prefetch_status`,
    :meth:`StorageManager.wait_prefetch_status` and (with the locks handed
    to a callback) :meth:`StorageManager.abandon_prefetch_task`, so a caller
    swaps it in for the storage manager without other changes. A prefetch
    that has a plan (see :meth:`plan`) runs in two stages, moved on by the
    caller's queries and waits: once its own prefetch is done, the chunks it
    missed are prefetched in the source form and appended with a read plan,
    so its result reads as if the spec had hit them itself. No thread waits
    for a stage. Any other prefetch goes straight to the storage manager.

    Args:
        storage_manager: Storage manager serving the prefetches.
        registry: Layout registry holding the KV head count engines report.
        source_world_size: TP size other engines of the same model store
            with; ``None`` makes this view a plain pass-through.
    """

    def __init__(
        self,
        storage_manager: StorageManager,
        registry: LayoutDescRegistry,
        source_world_size: int | None,
    ) -> None:
        self._sm = storage_manager
        self._tp = HeteroTPPlanner(registry, source_world_size)
        # Prefetches with a plan by request id, until their result is taken.
        self._running: dict[int, _Lookup] = {}
        self._running_lock = threading.Lock()

    def plan(self, spec: PrefetchTaskSpec) -> HeteroTPPlan | None:
        """Build the plan that completes a prefetch's hit, or ``None``.

        Only a locked prefix prefetch of at least one chunk can have one: the
        merge appends cross-TP chunks to a prefix hit and leaves them
        read-locked like it. The TP plan then decides; see
        :meth:`HeteroTPPlanner.plan`.

        Args:
            spec: The prefetch's spec.

        Returns:
            The plan, or ``None`` if the prefetch is served as is.
        """
        if (
            spec.fetching_policy != "prefix"
            or spec.lock_mode != PrefetchLockMode.LOCK
            or spec.group_size == 0
        ):
            return None
        return self._tp.plan(spec)

    def submit_prefetch_task(
        self, spec: PrefetchTaskSpec, external_request_id: str = ""
    ) -> PrefetchHandle:
        """Prefetch objects into L1 asynchronously, completing the hit across TP.

        Args:
            spec: The request (see :class:`PrefetchTaskSpec`).
            external_request_id: Caller id for end-to-end log tracing.

        Returns:
            Handle to query or wait on through this view. A qualifying
            prefetch's result belongs to the view: querying the handle on
            the storage manager directly would steal it.
        """
        plan = self.plan(spec)
        handle = self._sm.submit_prefetch_task(spec, external_request_id)
        if plan is not None:
            with self._running_lock:
                self._running[handle.prefetch_request_id] = _Lookup(
                    plan, handle, threading.Lock()
                )
        return handle

    def query_prefetch_status(self, handle: PrefetchHandle) -> PrefetchResult | None:
        """Query the status of a prefetch submitted through this view.

        A qualifying prefetch moves to its next stage here when its current
        one is done.

        Args:
            handle: The prefetch.

        Returns:
            The prefetch's result once it has finished, with every hit chunk
            read-locked; None while it is still in progress. A qualifying
            prefetch is in progress until its cross-TP prefetch finishes.

        Note:
            Each result is returned once; later calls for the same handle
            return None.
        """
        lookup = self._lookup(handle)
        if lookup is None:
            return self._sm.query_prefetch_status(handle)
        with lookup.lock:
            self._advance(lookup)
            if lookup.result is None:
                return None
            with self._running_lock:
                if self._running.get(handle.prefetch_request_id) is not lookup:
                    return None
                del self._running[handle.prefetch_request_id]
            return lookup.result

    def wait_prefetch_status(self, handle: PrefetchHandle, timeout: float) -> bool:
        """Block until a prefetch submitted through this view has a result.

        A qualifying prefetch moves through its stages while this waits.

        Args:
            handle: The prefetch.
            timeout: Maximum number of seconds to wait.

        Returns:
            True if a result is available within the timeout, False if the
            wait timed out.
        """
        lookup = self._lookup(handle)
        if lookup is None:
            return self._sm.wait_prefetch_status(handle, timeout)
        deadline = time.monotonic() + timeout
        while True:
            with lookup.lock:
                self._advance(lookup)
                if lookup.result is not None:
                    return True
                if lookup.abandoned:
                    return False
                stage = lookup.cross_handle or lookup.handle
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._sm.wait_prefetch_status(stage, min(remaining, _WAIT_SLICE_S))

    def abandon_prefetch_task(
        self,
        handle: PrefetchHandle,
        release: Callable[[dict[ObjectKey, int], ReadPlan], None],
    ) -> None:
        """Give up a prefetch submitted through this view whose status nobody
        will query.

        Like :meth:`StorageManager.abandon_prefetch_task`, but the locks the
        caller must release are handed to ``release`` with the read plan of
        the keys they serve, since a qualifying prefetch's locks are released
        by its plan. A stage still in progress releases its own locks, as on
        the storage manager; the cross-TP stage's locks, which no plan serves
        yet, the view releases itself.

        Args:
            handle: The prefetch.
            release: Called with the read locks the caller must release (key
                to the id of the L1 manager holding it) and their read plan;
                not called when there are none.
        """
        with self._running_lock:
            lookup = self._running.pop(handle.prefetch_request_id, None)
        if lookup is None:
            l1_owners = self._sm.abandon_prefetch_task(handle)
            if l1_owners:
                release(l1_owners, {})
            return
        # A query or wait that found the lookup before the pop may still
        # take its lock: the flag stops it from taking the own stage's
        # result or submitting a cross-TP stage nobody would abandon.
        with lookup.lock:
            lookup.abandoned = True
            if lookup.result is not None:
                held, read_plan = lookup.result.l1_owners, lookup.result.read_plan
            elif lookup.first is None:
                held, read_plan = self._sm.abandon_prefetch_task(handle), {}
            else:
                assert lookup.cross_spec is not None
                assert lookup.cross_handle is not None
                self._release_cross_tp(
                    lookup.cross_spec,
                    self._sm.abandon_prefetch_task(lookup.cross_handle),
                )
                held, read_plan = lookup.first.l1_owners, {}
            l1_owners = self._sm.unexpired_read_locks(handle, held)
        if l1_owners:
            release(l1_owners, read_plan)

    def _lookup(self, handle: PrefetchHandle) -> _Lookup | None:
        """The running prefetch with a plan for ``handle``, if any."""
        with self._running_lock:
            return self._running.get(handle.prefetch_request_id)

    def _advance(self, lookup: _Lookup) -> None:
        """Move ``lookup`` past every stage that is done, without blocking.

        Called with ``lookup.lock`` held. A failure of the cross-TP stage
        answers with the same-TP hit, whose locks are still held.
        """
        if lookup.result is not None or lookup.abandoned:
            return
        handle = lookup.handle
        if lookup.first is None:
            first = self._sm.query_prefetch_status(handle)
            if first is None:
                return
            lookup.first = first
            start, _ = fold_unfold_grouped(first.hit_cells, handle.sliding_windows)
            if start == lookup.plan.num_chunks:
                lookup.result = first
                return
            try:
                lookup.cross_spec = lookup.plan.cross_tp_spec(start, first.hit_cells)
                lookup.cross_handle = self._sm.submit_prefetch_task(
                    lookup.cross_spec, handle.external_request_id
                )
            except Exception:
                logger.exception(
                    "Cross-TP prefetch failed for request %s; answering with "
                    "the same-TP hit",
                    handle.external_request_id,
                )
                lookup.result = first
                return
        assert lookup.cross_spec is not None and lookup.cross_handle is not None
        cross = self._sm.query_prefetch_status(lookup.cross_handle)
        if cross is None:
            return
        spec = lookup.cross_spec
        # The storage manager hands this result out once: whatever fails
        # below, the lookup answers and no source lock is left behind.
        try:
            found, _ = fold_unfold_grouped(
                cross.hit_cells, lookup.cross_handle.sliding_windows
            )
            found = self._readable_prefix(spec, cross.l1_owners, found)
            # Locks past the hit, including chunks the retrieve would refuse,
            # are held by no result: released below.
            unheld = {
                key: cross.l1_owners[key]
                for row in spec.key_groups
                for key in row.keys[found:]
                if key in cross.l1_owners
            }
            result = lookup.first
            if found:
                held = {k: v for k, v in cross.l1_owners.items() if k not in unheld}
                result = lookup.plan.merge(
                    lookup.first, found, replace(cross, l1_owners=held)
                )
        except Exception:
            logger.exception(
                "Cross-TP stage failed for request %s; answering with the same-TP hit",
                handle.external_request_id,
            )
            lookup.result = lookup.first
            # The source locks are this view's to release until a result
            # holds them.
            self._release_cross_tp(spec, cross.l1_owners)
            return
        lookup.result = result
        if unheld:
            self._release_cross_tp(spec, unheld)

    def _readable_prefix(
        self, spec: PrefetchTaskSpec, l1_owners: dict[ObjectKey, int], found: int
    ) -> int:
        """Count the leading found chunks whose source objects the retrieve
        reads: every locked object in an L1 with local host bytes
        (:func:`has_local_host_bytes`), the rule the assembled engine
        applies.

        Args:
            spec: The cross-TP prefetch's spec.
            l1_owners: Its locks, as key to the id of the L1 manager holding
                it.
            found: Leading chunks it hit.

        Returns:
            How many of the first ``found`` chunks can be read.
        """
        for chunk in range(found):
            for row in spec.key_groups:
                owner = l1_owners.get(row.keys[chunk])
                if owner is not None and not has_local_host_bytes(
                    self._sm.get_l1_memory_tags(owner)
                ):
                    return chunk
        return found

    def _release_cross_tp(
        self, spec: PrefetchTaskSpec, l1_owners: dict[ObjectKey, int]
    ) -> None:
        """Release the read locks a cross-TP prefetch holds and no result
        does: each key the count its row reserved.

        Args:
            spec: The cross-TP prefetch's spec.
            l1_owners: Its locks, as key to the id of the L1 manager holding
                it.
        """
        for row in spec.key_groups:
            keys = [k for k in row.keys if k in l1_owners]
            if keys:
                self._sm.finish_read_prefetched(
                    keys, read_locks=row.num_kv_readers, l1_owners=l1_owners
                )
