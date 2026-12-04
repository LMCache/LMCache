# SPDX-License-Identifier: Apache-2.0
"""A view of the storage manager that serves heterogeneous engines.

Engines that share a cache need not store KV the same way: today they may
differ in TP size. :class:`HeteroKVView` has the storage manager's prefetch
interface, so a caller asks for objects in its own form and gets a result as
if they were stored that way, while the storage manager stays unaware of the
difference. How one form is translated into another (which keys to ask for
instead, and how to read the hit in the asking form) is a plan;
:mod:`tp_reshard` provides the TP plan. A plan moves no bytes: the result's
``read_plan`` tells the retrieve which source objects to read.
"""

# Standard
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import wait as wait_futures
from typing import Callable, cast
import threading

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
from lmcache.v1.multiprocess.tp_reshard import HeteroTPPlan, HeteroTPPlanner

logger = init_logger(__name__)

# Concurrent heterogeneous prefetches. Each holds a thread while it waits for
# its prefetches, so this bounds the prefetches in flight, not CPU use.
_LOOKUP_WORKERS = 32


class HeteroKVView:
    """The storage manager's prefetch interface, across heterogeneous engines.

    Same contract as :meth:`StorageManager.submit_prefetch_task`,
    :meth:`StorageManager.query_prefetch_status` and
    :meth:`StorageManager.wait_prefetch_status`, so a caller swaps it in for
    the storage manager without other changes. A prefetch that has a plan
    (see :meth:`plan`) finishes in the background: once its own prefetch is
    done, the chunks it missed are prefetched in the source form and
    appended with a read plan, so its result reads as if the spec had hit
    them itself. Any other prefetch goes straight to the storage manager.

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
        # Threads start on first use, so a server that never needs a plan
        # pays nothing.
        self._lookups = ThreadPoolExecutor(
            max_workers=_LOOKUP_WORKERS, thread_name_prefix="hetero-kv-lookup"
        )
        # Background prefetches by request id; each owns its handle's result.
        self._running: dict[int, Future[PrefetchResult]] = {}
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
                self._running[handle.prefetch_request_id] = self._lookups.submit(
                    self._complete, plan, handle
                )
        return handle

    def query_prefetch_status(self, handle: PrefetchHandle) -> PrefetchResult | None:
        """Query the status of a prefetch submitted through this view.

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
        with self._running_lock:
            future = self._running.get(handle.prefetch_request_id)
            if future is None:
                return self._sm.query_prefetch_status(handle)
            if not future.done():
                return None
            del self._running[handle.prefetch_request_id]
        return future.result()

    def wait_prefetch_status(self, handle: PrefetchHandle, timeout: float) -> bool:
        """Block until a prefetch submitted through this view has a result.

        Args:
            handle: The prefetch.
            timeout: Maximum number of seconds to wait.

        Returns:
            True if a result is available within the timeout, False if the
            wait timed out.
        """
        with self._running_lock:
            future = self._running.get(handle.prefetch_request_id)
        if future is None:
            return self._sm.wait_prefetch_status(handle, timeout)
        return bool(wait_futures([future], timeout).done)

    def abandon_prefetch_task(
        self,
        handle: PrefetchHandle,
        release: Callable[[dict[ObjectKey, int], ReadPlan], None],
    ) -> None:
        """Give up a prefetch submitted through this view whose status nobody
        will query.

        Like :meth:`StorageManager.abandon_prefetch_task`, but the locks are
        handed to ``release`` instead of returned: a qualifying prefetch may
        still be finishing in the background, and its locks are known only
        then.

        Args:
            handle: The prefetch.
            release: Called once with the read locks the caller must
                release (key to the id of the L1 manager holding it) and the
                read plan of the keys they serve; not called when there are
                none. It runs now, or on a lookup thread once the prefetch
                finishes.
        """
        with self._running_lock:
            future = self._running.pop(handle.prefetch_request_id, None)
        if future is None:
            l1_owners = self._sm.abandon_prefetch_task(handle)
            if l1_owners:
                release(l1_owners, {})
            return

        def release_result(done: Future[PrefetchResult]) -> None:
            result = done.result()
            l1_owners = self._sm.unexpired_read_locks(handle, result.l1_owners)
            if l1_owners:
                release(l1_owners, result.read_plan)

        future.add_done_callback(release_result)

    def close(self) -> None:
        """Stop the lookup threads after every submitted lookup finishes.

        Must run while the storage manager still serves prefetches: a running
        lookup waits for its own.
        """
        self._lookups.shutdown(wait=True)

    def _complete(self, plan: HeteroTPPlan, handle: PrefetchHandle) -> PrefetchResult:
        """Wait for the spec's own prefetch, then fill its miss from the source TP.

        Args:
            plan: The prefetch's cross-TP plan.
            handle: Handle of the spec's own prefetch.

        Returns:
            Its result, with the cross-TP chunks appended; it never raises.
        """
        first = self._wait(handle)
        start, _ = fold_unfold_grouped(first.hit_cells, handle.sliding_windows)
        if start == plan.num_chunks:
            return first
        try:
            spec = plan.cross_tp_spec(start)
            cross_handle = self._sm.submit_prefetch_task(
                spec, handle.external_request_id
            )
            cross = self._wait(cross_handle)
            found, _ = fold_unfold_grouped(
                cross.hit_cells, cross_handle.sliding_windows
            )
            if found == 0:
                return first
            try:
                return plan.merge(first, found, cross)
            except Exception:
                # The source locks are this call's to release until a
                # result holds them.
                for row in spec.key_groups:
                    self._sm.finish_read_prefetched(
                        row.keys[:found],
                        read_locks=row.num_kv_readers,
                        l1_owners=cross.l1_owners,
                    )
                raise
        except Exception:
            # The spec's own locks are still held, so its hit stays a valid
            # answer.
            logger.exception(
                "Cross-TP prefetch failed for request %s; answering with the "
                "same-TP hit",
                handle.external_request_id,
            )
            return first

    def _wait(self, handle: PrefetchHandle) -> PrefetchResult:
        """Block until a storage manager prefetch finishes and take its result.

        Args:
            handle: The prefetch.

        Returns:
            Its result.
        """
        # A prefetch always publishes a result; the timeout only bounds each
        # wait on the condition variable.
        while not self._sm.wait_prefetch_status(handle, 1.0):
            pass
        return cast(PrefetchResult, self._sm.query_prefetch_status(handle))
