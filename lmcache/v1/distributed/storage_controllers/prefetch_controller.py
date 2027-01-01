# SPDX-License-Identifier: Apache-2.0
"""
Prefetch Controller: asynchronously prefetches data from L2 adapters into L1.

A prefetch request names its objects as a grid: one row per key group (an
object group on one kv rank) and one column per chunk. The controller locks
what L1 already holds, asks every live L2 adapter what it holds, lets the
prefetch policy decide which cells to serve from L1 and which to load from
L2, reserves L1 staging buffers for the loads, and admits each adapter's
loaded objects into L1 as its load task completes. The result is one bitmap
per key group marking the cells resident in L1 when the request finished.

Every lock the controller holds on behalf of a request is recorded in the
request's key states, and every phase leaves those states consistent, so
releasing a request at any point is a walk over its maps.
"""

# Standard
from collections import Counter, defaultdict, deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal
import enum
import itertools
import math
import select
import threading
import time

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.frozen_interface import frozen_interface
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.utils import get_size_bytes
from lmcache.v1.distributed.api import (
    FetchingPolicy,
    GroupedObjectKeys,
    L1ManagerId,
    MemoryResidency,
    MemoryTags,
    ObjectKey,
    PrefetchLockMode,
    PrefetchPriority,
    PrefetchResult,
    PrefetchTaskSpec,
)
from lmcache.v1.distributed.bitmap_ops.fold import all_grouped, fold_unfold_grouped
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.internal_api import L1ManagerInterface, L1ManagerListener
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.storage_controller import StorageControllerInterface
from lmcache.v1.distributed.storage_controllers.adapter_lifecycle import (
    AddAdapterOp,
    RemoveAdapterOp,
)
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    PrefetchPolicy,
    _merged_or_zeros,
)
from lmcache.v1.distributed.storage_controllers.utils import (
    Bitmap2D,
    L1ManagerDescriptor,
    L2AdapterDescriptor,
    MapState,
    resolve_l1_affinity,
)
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import get_event_bus
from lmcache.v1.mp_observability.otel_init import register_gauge
from lmcache.v1.platform import (
    consume_fd,
    create_event_notifier,
)

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.memory_management import MemoryObj

logger = init_logger(__name__)

# Poll timeout in milliseconds for the prefetch loop
PREFETCH_LOOP_POLL_TIMEOUT_MS = 500

PrefetchRequestId = int

# Helper functions


def _get_prefetch_write_tag(request_id: PrefetchRequestId) -> str:
    """Return the L1 write tag of one prefetch request.

    Args:
        request_id: The prefetch request id.

    Returns:
        The tag for the request's L1 write reservations.

    Note:
        Tags are per request, so concurrent requests loading the same key
        do not contend for its L1 reservation.
    """
    return f"prefetch:{request_id}"


def _get_max_load_bytes(key_groups: list[GroupedObjectKeys]) -> int:
    """Return the L1 staging bytes a request needs if every cell is loaded
    from L2.
    Counts at most ``sliding_window_size`` cells of a windowed row in separate
    object groups case.

    Args:
        key_groups: The request's rows.

    Returns:
        The summed object size of every key in every row.
    """
    return sum(
        (
            min(len(group.keys), group.sliding_window_size)
            if group.sliding_window_size > 0
            else len(group.keys)
        )
        * get_size_bytes(group.layout_desc.shapes, group.layout_desc.dtypes)
        for group in key_groups
    )


def _gather_keys(
    key_groups: list[GroupedObjectKeys],
    bitmaps: Bitmap2D,
) -> list[ObjectKey]:
    """Gather the keys from a grouped list to a flat list based on the
    given bitmap grid.

    Args:
        key_groups: The grouped object keys.
        bitmaps: The grid indicating which keys to gather. Row i corresponds
            to the key group at index i and is as wide as that group's keys.

    Returns:
        A flat list of object keys that are selected by the bitmaps.

    Raises:
        ValueError: If the length of bitmaps does not match the length of
            key_groups, or if any bitmap's length does not match the number
            of keys in the corresponding key group.
    """
    return [
        key for _group, keys in _gather_keys_by_row(key_groups, bitmaps) for key in keys
    ]


def _gather_keys_by_chunk(
    key_groups: list[GroupedObjectKeys],
    bitmaps: Bitmap2D,
) -> list[ObjectKey]:
    """Gather selected keys in chunk order for eviction recency.

    Use the original bitmap positions so sparse or sliding-window rows
    stay aligned. Prefix-preserving eviction gives earlier input keys
    higher recency, so each chunk must precede the next across all rows.

    Args:
        key_groups: The request's chunk-ordered key rows.
        bitmaps: Selection grid with the same rows and widths as key_groups.

    Returns:
        Selected keys in increasing chunk order, preserving the input row
        order within each chunk.
    """
    _, num_chunks = bitmaps.size()
    keys_by_chunk: list[list[ObjectKey]] = [[] for _ in range(num_chunks)]
    for group, bitmap in zip(key_groups, bitmaps, strict=True):
        for chunk_idx in bitmap.get_indices_list():
            keys_by_chunk[chunk_idx].append(group.keys[chunk_idx])
    return [key for chunk_keys in keys_by_chunk for key in chunk_keys]


def _gather_keys_by_row(
    key_groups: list[GroupedObjectKeys],
    bitmaps: Bitmap2D,
) -> list[tuple[GroupedObjectKeys, list[ObjectKey]]]:
    """Gather the selected keys of each row with the row they came from.

    The L1 manager takes one read-lock count per call and the count is a
    property of the row (``GroupedObjectKeys.num_kv_readers``), so lock
    sites walk rows rather than a flat key list.

    Args:
        key_groups: The grouped object keys.
        bitmaps: The grid indicating which keys to gather. Row i corresponds
            to the key group at index i and is as wide as that group's keys.

    Returns:
        One ``(row, keys)`` pair per key group, in row order; ``keys`` is
        empty for a row the grid selects nothing from.

    Raises:
        ValueError: If the length of bitmaps does not match the length of
            key_groups, or if any bitmap's length does not match the number
            of keys in the corresponding key group.
    """
    if len(key_groups) != len(bitmaps):
        raise ValueError(
            f"Length of bitmaps {len(bitmaps)} does not match length of "
            f"key_groups {len(key_groups)}"
        )
    rows = []
    for group, bitmap in zip(key_groups, bitmaps, strict=False):
        if len(bitmap) != len(group.keys):
            raise ValueError(
                f"Bitmap length {len(bitmap)} does not match number of keys "
                f"in group {len(group.keys)}"
            )
        rows.append((group, bitmap.gather(group.keys)))
    return rows


def _scatter_bitmaps(
    global_indices: Bitmap2D,
    local_bitmap: Bitmap,
) -> Bitmap2D:
    """Scatter the 1s in the local bitmap back to a global bitmap
    based on their origin position in the global indices.

    Args:
        global_indices: The global grid of the keys in the local bitmap.
            The i-th 1 in the global grid (row-major) corresponds to the
            i-th bit in the local bitmap.
        local_bitmap: The local bitmap result to scatter.

    Returns:
        The global bitmap after scattering the 1s from the local bitmap.

    Raises:
        ValueError: If the length of local_bitmap does not match the total
            number of 1s in global_indices.

    Example:
        global bitmap: [[0, 1, 0, 1, 0], [1, 0, 0, 1, 0]] (4 1s in total)
        local bitmap: [1, 0, 1, 0] (4 bits)
        return value: [[0, 1, 0, 0, 0], [1, 0, 0, 0, 0]] (0 and 2 are set to 1)
    """
    rows, cols = global_indices.size()
    if rows == 0:
        return Bitmap2D([])

    selected_indices: list[int] = []
    for i, row in enumerate(global_indices):
        offset = i * cols
        selected_indices.extend([i + offset for i in row.get_indices_list()])

    if len(selected_indices) != len(local_bitmap):
        raise ValueError(
            "Length of local_bitmap does not match the total number "
            "of 1s in global_indices"
        )

    indices_to_scatter = local_bitmap.gather(selected_indices)

    ret = Bitmap2D.zeros(rows, cols)
    for idx in indices_to_scatter:
        row = idx // cols
        col = idx % cols
        ret[row].set(col)

    return ret


def _scatter_bitmaps_full_global(
    local_bitmap: Bitmap,
    num_rows: int,
    num_cols: int,
) -> Bitmap2D:
    """Scatter the local bitmap to global assuming the original global bitmap
    is full.

    Args:
        local_bitmap: The local bitmap result to scatter.
        num_rows: The number of rows in the global bitmap.
        num_cols: The number of columns in the global bitmap.

    Returns:
        The global bitmaps after scattering the 1s from the local bitmap.

    Raises:
        ValueError: If the length of local_bitmap does not match the total
        number of bits in the global bitmap (num_rows * num_cols).
    """
    if len(local_bitmap) != num_rows * num_cols:
        raise ValueError(
            "Length of local_bitmap does not match the total number "
            "of bits in the global bitmap"
        )

    ret = Bitmap2D.zeros(num_rows, num_cols)
    for idx in local_bitmap.get_indices_list():
        row = idx // num_cols
        col = idx % num_cols
        ret[row].set(col)

    return ret


def _reserve_l1_cells(
    l1_manager: L1ManagerInterface,
    key_groups: list[GroupedObjectKeys],
    cells: Bitmap2D,
    retain: dict[ObjectKey, bool],
    tag: str,
    allow_resident: bool,
) -> tuple[Bitmap2D, dict[ObjectKey, "MemoryObj"], int]:
    """Reserve a staging buffer in one L1 manager for every cell in ``cells``.

    Each row is reserved with its own key group's layout.

    Args:
        l1_manager: The manager to reserve in.
        key_groups: The request's rows; row ``i`` of ``cells`` selects keys
            from ``key_groups[i]``.
        cells: The cells to reserve.
        retain: Whether each key in ``cells`` stays resident after the
            reader is done.
        tag: The writer tag for the reservations.
        allow_resident: Also stage keys already resident in ``l1_manager``;
            admission then read-locks the resident copy. Pass ``True`` only
            for an L1 the request may read, as the lock pass covers only
            those: a resident key there landed after the lock pass.

    Returns:
        The tuple of (L1 reserve result, reserved objects, failed count).
        The failed count is the number of cells that were not reserved for
        any reason.
    """
    success = cells.zeros_like()
    objs: dict[ObjectKey, "MemoryObj"] = {}
    failed_count = 0
    oom_keys: list[ObjectKey] = []
    contended_keys: list[ObjectKey] = []
    for row_id, (group, row) in enumerate(zip(key_groups, cells, strict=True)):
        cols = row.get_indices_list()
        if not cols:
            continue
        keys = row.gather(group.keys)
        results = l1_manager.reserve_write(
            keys=keys,
            is_temporary=[not retain[key] for key in keys],
            layout_desc=group.layout_desc,
            tag=tag,
            allow_resident=allow_resident,
        )
        for col, key in zip(cols, keys, strict=True):
            error, mem_obj = results[key]
            if error != L1Error.SUCCESS or mem_obj is None:
                failed_count += 1
                if error == L1Error.OUT_OF_MEMORY:
                    oom_keys.append(key)
                elif error == L1Error.KEY_NOT_WRITABLE:
                    contended_keys.append(key)
                logger.debug(
                    "reserve_write failed for %s in row %d: %s", key, row_id, error
                )
                continue
            success[row_id].set(col)
            objs[key] = mem_obj

    event_bus = get_event_bus()
    if oom_keys:
        logger.warning(
            "%s: %d L1 reservations failed with out-of-memory; "
            "L1 may be under memory pressure",
            tag,
            len(oom_keys),
        )
        event_bus.publish(
            Event(
                event_type=EventType.L2_PREFETCH_FAILED,
                metadata={"reason": "l1_oom", "keys": oom_keys},
            )
        )
    if contended_keys:
        # The key is resident in an L1 this request may not read, so it can
        # neither be reused nor loaded there again; the caller drops it.
        event_bus.publish(
            Event(
                event_type=EventType.L2_PREFETCH_FAILED,
                metadata={"reason": "l1_contended", "keys": contended_keys},
            )
        )
    return success, objs, failed_count


def _tags_allowed(tags: MemoryTags, allowed: frozenset[MemoryTags] | None) -> bool:
    """Return whether ``tags`` pass an allowed-tags filter.

    Args:
        tags: The memory tags of an L1 manager or L2 adapter.
        allowed: The allowed memory tags; ``None`` allows everything.

    Returns:
        ``True`` if ``allowed`` is ``None`` or contains ``tags``.
    """
    return allowed is None or tags in allowed


def _build_request(
    request_id: PrefetchRequestId,
    spec: PrefetchTaskSpec,
) -> "InFlightPrefetchRequest":
    """Create the in-flight request for ``spec`` in the lookup phase."""
    return InFlightPrefetchRequest(
        request_id=request_id,
        key_groups=spec.key_groups,
        fetching_policy=spec.fetching_policy,
        lock_mode=spec.lock_mode,
        deadline_at=spec.deadline_at,
        allowed_l1_memory_tags=spec.allowed_l1_memory_tags,
        allowed_l2_memory_tags=spec.allowed_l2_memory_tags,
        on_lookup_finished=spec.on_lookup_finished,
        on_prefetch_finished=spec.on_prefetch_finished,
    )


def _needs_l2_lookup(
    key_groups: list[GroupedObjectKeys],
    l1_locked_keys: MapState,
    fetching_policy: FetchingPolicy,
) -> bool:
    """Return whether to look up L2, i.e. L1 alone does not serve the whole request.

    Under ``"prefix"``, L1 alone serves it when the cells L1 holds fold to a
    hit over every chunk; under ``"full"`` and ``"whole_chunk"``, when L1
    holds every cell. L1 hits are always planned from L1, so L2 cannot add to
    such a request.
    """
    l1_found = _merged_or_zeros(l1_locked_keys, key_groups)
    num_chunks = len(key_groups[0].keys)
    if fetching_policy == "full" or fetching_policy == "whole_chunk":
        return l1_found.popcount() < len(key_groups) * num_chunks
    hit_length, _retain = fold_unfold_grouped(
        l1_found.to_list(), [group.sliding_window_size for group in key_groups]
    )
    return hit_length < num_chunks


# Class definitions


@dataclass
class PrefetchKeyState:
    """Tracks the states of the keys in a prefetch task"""

    # Keys that read-locked in L1 (i.e. finished prefetch)
    # Mapping from l1 manager index to the global bitmap
    l1_locked_keys: MapState = field(default_factory=MapState)

    # Keys that read-locked in L2 (i.e. finished L2 lookup and lock)
    # Mapping from l2 adapter index to the global bitmap
    l2_locked_keys: MapState = field(default_factory=MapState)

    # Keys that are write-locked in L1 (for L2 to load)
    # Mapping from l1 manager index to the global bitmap
    l1_reserved_keys: MapState = field(default_factory=MapState)


class PrefetchPhase(enum.Enum):
    LOOKUP = enum.auto()
    PLAN_AND_LOAD = enum.auto()


class CallerState(enum.Enum):
    """Caller-facing lifecycle of a prefetch result."""

    ACTIVE = enum.auto()
    PUBLISHED = enum.auto()
    PUBLISHED_TIMEOUT = enum.auto()


class ResourceState(enum.Enum):
    """Lifecycle of the locks and buffers held by a prefetch request."""

    ACTIVE = enum.auto()
    DRAINING = enum.auto()
    RETIRED = enum.auto()


@dataclass
class InFlightPrefetchRequest:
    """Tracks a single prefetch request across its lifecycle phases."""

    # Basic (immutable fields)
    request_id: PrefetchRequestId
    key_groups: list[GroupedObjectKeys]

    # Policy related fields (immutable)
    fetching_policy: FetchingPolicy
    lock_mode: PrefetchLockMode

    # Memory tags of the L1 managers whose hits count and of the L2 adapters
    # to use; None allows all (immutable)
    allowed_l1_memory_tags: frozenset[MemoryTags] | None
    allowed_l2_memory_tags: frozenset[MemoryTags] | None

    # The spec's completion callbacks, each called at most once.
    # Takes the found cells, one bitmap per key group. Cleared once called.
    on_lookup_finished: Callable[[list[Bitmap]], None] | None = None
    # Takes the hit cells, one bitmap per key group, and the L1 owners.
    on_prefetch_finished: (
        Callable[[list[Bitmap], dict[ObjectKey, L1ManagerId]], None] | None
    ) = None

    # The locked and reserved keys during the prefetch lifecycle.
    key_states: PrefetchKeyState = field(default_factory=PrefetchKeyState)

    # In flight L2 operations: L2 adapter idx -> L2 task ID
    inflight_lookup_tasks: dict[int, L2TaskId] = field(default_factory=dict)
    inflight_load_tasks: dict[int, L2TaskId] = field(default_factory=dict)

    # Set when an error ended the request while loads were still in flight; it
    # is released once they have reported.
    aborting: bool = False

    # L2 adapter idx -> L1 bytes reserved for that adapter's in-flight load.
    # Entries are removed as load results arrive.
    load_bytes_by_adapter: dict[int, int] = field(default_factory=dict)

    # Cells loaded from L2 so far, one row per key group; empty until the
    # first load result is admitted.
    l2_loaded_cells: Bitmap2D = field(default_factory=lambda: Bitmap2D([]))

    # Snapshot of hits found by the L1 lock pass and L2 lookups.
    found_cells: Bitmap2D = field(init=False)

    caller_state: CallerState = CallerState.ACTIVE
    resource_state: ResourceState = ResourceState.ACTIVE

    # Absolute monotonic deadline, or None when unarmed.
    deadline_at: float | None = None

    # private fields
    _flattened_keys: list[ObjectKey] = field(init=False, repr=False)
    _max_load_bytes: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        # Populate the flattened key list
        if self.key_groups:
            self._flattened_keys = list(
                itertools.chain.from_iterable(group.keys for group in self.key_groups)
            )
        else:
            raise ValueError("key_groups must be provided and cannot be empty")
        self._max_load_bytes = _get_max_load_bytes(self.key_groups)
        self.found_cells = Bitmap2D.zeros(
            len(self.key_groups), len(self.key_groups[0].keys)
        )

    def get_flattened_keys(self) -> list[ObjectKey]:
        """Return a flattened list of all keys in the request"""
        return self._flattened_keys

    def get_max_load_bytes(self) -> int:
        """Return the L1 staging bytes the request needs if every cell is
        loaded from L2."""
        return self._max_load_bytes

    @property
    def phase(self) -> PrefetchPhase:
        """The request's phase: lookup while any L2 lookup task is
        outstanding, plan-and-load afterwards."""
        if self.inflight_lookup_tasks:
            return PrefetchPhase.LOOKUP
        return PrefetchPhase.PLAN_AND_LOAD

    def all_lookups_done(self) -> bool:
        """Return whether every submitted L2 lookup task has reported."""
        return not self.inflight_lookup_tasks

    def all_loads_done(self) -> bool:
        """Return whether every submitted L2 load task has reported."""
        return not self.inflight_load_tasks


class _AdmissionWakeListener(L1ManagerListener):
    """Wake blocked prefetches after L1 readers, writers or eviction free capacity."""

    def __init__(self, wake: Callable[[], None]) -> None:
        self._wake = wake

    def on_l1_keys_read_finished(self, keys: list[ObjectKey]) -> None:
        if keys:
            self._wake()

    def on_l1_keys_deleted_by_manager(self, keys: list[ObjectKey]) -> None:
        if keys:
            self._wake()

    def on_l1_keys_write_finished(self, keys: list[ObjectKey]) -> None:
        if keys:
            self._wake()

    def on_l1_keys_reserved_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_reserved_write(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_finish_write_and_reserve_read(self, keys: list[ObjectKey]) -> None:
        pass

    def on_l1_keys_accessed(self, keys: list[ObjectKey]) -> None:
        pass


@frozen_interface
class PrefetchController(StorageControllerInterface):
    """
    Asynchronously prefetches data from L2 adapters into L1 memory.

    The controller:
    1. Accepts prefetch requests via submit_prefetch_request (thread-safe).
       An L1-only request (no allowed or no attached L2 adapter) is served on
       the calling thread and is complete when the call returns.
    2. Read-locks the keys resident in the allowed L1 managers and submits
       lookup-and-lock tasks to every live, allowed L2 adapter, unless L1
       alone serves the request; that request finishes here. Once every
       lookup has reported, calls the spec's ``on_lookup_finished``.
    3. Plans which cells to serve from L1 and which to load from L2, and
       releases every lock outside the plan.
    4. Reserves L1 staging buffers for the L2 plan; on reservation failures
       it drops the affected L2 locks and re-plans on what is reserved.
    5. Submits one load task per L2 adapter.
    6. As each load task completes, admits the loaded objects into L1 as
       read-locked, deletes the buffers of failed loads, and returns that
       adapter's L2 locks.
    7. Folds the L1 locked cells into the final hit, releases the rest,
       publishes one bitmap per key group via query_prefetch_result, and
       calls the spec's ``on_prefetch_finished``.

    Args:
        l1_managers: The L1 manager instances.
        l1_manager_descriptors: Descriptors for each L1 manager (same order).
        l2_adapters: List of L2 adapter instances.
        adapter_descriptors: Descriptors for each L2 adapter (same order).
        policy: The prefetch policy for load plan and retention decisions.
        inflight_watermark: Fraction of an L1 manager's capacity, in
            ``(0, 1]``, that prefetch may hold before new requests wait:
            buffers being staged, lookups not yet planned, and loaded
            objects still read-locked for a request that has not consumed
            them.
        l2_load_timeout: Read-locked prefetch budget in seconds, including
            queueing and lookup. None disables it; NO_LOCK is exempt.
        clock: Monotonic clock used for deadlines; injectable for tests.
    """

    # Singleton dispatch for the in-flight load gauges: tests may construct
    # multiple controllers but the OTel SDK only honors the first gauge
    # registration, so the callbacks read from the most recently built
    # instance via ``_gauge_target``.
    _gauges_registered: bool = False
    _gauge_target: "PrefetchController | None" = None

    def __init__(
        self,
        l1_managers: list[L1ManagerInterface],
        l1_manager_descriptors: list[L1ManagerDescriptor],
        l2_adapters: list[L2AdapterInterface],
        adapter_descriptors: list[L2AdapterDescriptor],
        policy: PrefetchPolicy,
        inflight_watermark: float = 0.5,
        l2_load_timeout: float | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._l1_managers: dict[int, L1ManagerInterface] = {
            desc.index: mgr
            for desc, mgr in zip(l1_manager_descriptors, l1_managers, strict=True)
        }
        self._l1_manager_descriptors: dict[int, L1ManagerDescriptor] = {
            desc.index: desc for desc in l1_manager_descriptors
        }

        self._l2_adapters: dict[int, L2AdapterInterface] = {
            desc.index: adapter
            for desc, adapter in zip(adapter_descriptors, l2_adapters, strict=True)
        }
        self._adapter_descriptors: dict[int, L2AdapterDescriptor] = {
            desc.index: desc for desc in adapter_descriptors
        }
        self._policy = policy
        self._l2_affinity = {
            d.index: resolve_l1_affinity(d.config, self._l1_managers)
            for d in adapter_descriptors
        }

        self._inflight_watermark = inflight_watermark
        if l2_load_timeout is not None and not (
            math.isfinite(l2_load_timeout) and l2_load_timeout > 0
        ):
            raise ValueError(
                "l2_load_timeout must be a finite positive number of seconds "
                f"or None to disable (got {l2_load_timeout})"
            )
        self._l2_load_timeout = l2_load_timeout
        self._clock = clock
        # In-flight read-locked requests with an active caller deadline.
        self._armed: dict[PrefetchRequestId, float] = {}
        self._status_deadline_timeouts = 0

        # Adapters being removed: adapter id -> event set once detached.
        self._draining: dict[int, threading.Event] = {}

        # Control-plane queue for runtime add/remove, used by the internal
        # loop thread
        self._adapter_ops_lock = threading.Lock()
        self._pending_adapter_ops: list[AddAdapterOp | RemoveAdapterOp] = []
        self._adapter_ctrl_efd = create_event_notifier()

        # In-flight request tracking (background thread only)
        self._in_flight_requests: dict[PrefetchRequestId, InFlightPrefetchRequest] = {}
        self._pending_queue: deque[tuple[PrefetchRequestId, PrefetchTaskSpec]] = deque()
        # HIGH-priority requests: none of the NORMAL ones starts while one waits.
        self._high_priority_queue: deque[tuple[PrefetchRequestId, PrefetchTaskSpec]] = (
            deque()
        )

        # Thread-safe submission queue (external -> background)
        self._submission_lock = threading.Lock()
        self._submission_queue: list[tuple[PrefetchRequestId, PrefetchTaskSpec]] = []
        self._next_request_id: PrefetchRequestId = 0
        self._submission_efd = create_event_notifier()

        # Thread-safe prefetch results (background -> external). Completion
        # callbacks run under this lock, so none starts after an abandon has
        # returned. It is reentrant so a callback may query or abandon.
        self._prefetch_results_lock = threading.RLock()
        self._completed_results: dict[PrefetchRequestId, PrefetchResult] = {}
        # Requests whose result is not yet published and is still wanted by a
        # caller (not abandoned).  Guarded by the results lock.
        self._requests_awaiting_result: set[PrefetchRequestId] = set()

        # Map eventfds to adapter indices for quick lookup in poll.
        # Relies on the L2AdapterInterface contract that every adapter
        # returns distinct fds for store/lookup/load, and no two adapters
        # share an fd.  See the docstrings in L2AdapterInterface.
        self._lookup_efd_to_adapter: dict[int, int] = {}
        self._load_efd_to_adapter: dict[int, int] = {}
        for adapter_id, adapter in self._l2_adapters.items():
            self._lookup_efd_to_adapter[adapter.get_lookup_and_lock_event_fd()] = (
                adapter_id
            )
            self._load_efd_to_adapter[adapter.get_load_event_fd()] = adapter_id

        self._event_bus = get_event_bus()

        PrefetchController._gauge_target = self
        if not PrefetchController._gauges_registered:
            PrefetchController._gauges_registered = True
            register_gauge(
                "lmcache.l2_prefetch",
                "lmcache_mp.num_inflight_l2_loads",
                "L2 -> L1 prefetch load tasks currently executing, per adapter",
                lambda: (
                    PrefetchController._gauge_target._get_inflight_loads_observations()
                    if PrefetchController._gauge_target is not None
                    else []
                ),
            )
            register_gauge(
                "lmcache.l2_prefetch",
                "lmcache_mp.inflight_load_memory_usage_bytes",
                "L1 bytes reserved by in-flight L2 -> L1 prefetch loads, per adapter",
                lambda: (
                    PrefetchController._gauge_target._get_inflight_load_bytes_observations()
                    if PrefetchController._gauge_target is not None
                    else []
                ),
            )
            register_gauge(
                "lmcache.l2_prefetch",
                "lmcache_mp.l2_prefetch_adapters",
                (
                    "Count of L2 adapters attached to the prefetch controller, "
                    "tagged by ``state`` (active or draining)."
                ),
                lambda: (
                    PrefetchController._gauge_target._get_adapter_state_observations()
                    if PrefetchController._gauge_target is not None
                    else []
                ),
            )

        self._admission_listener = _AdmissionWakeListener(self._wake_pending_admission)
        self._stop_flag = threading.Event()
        self._thread = threading.Thread(
            target=self._prefetch_loop,
            daemon=True,
        )

    # =========================================================================
    # External API (thread-safe)
    # =========================================================================

    def submit_prefetch_request(
        self,
        spec: PrefetchTaskSpec,
    ) -> PrefetchRequestId:
        """
        Submit a prefetch request.

        Thread-safe. Can be called from any thread.

        Args:
            spec: The prefetch request inputs (see :class:`PrefetchTaskSpec`).

        Returns:
            A request ID for tracking via query_prefetch_result.

        Note:
            When the spec allows no L2 adapter (an empty
            ``allowed_l2_memory_tags``), or no L2 adapter is attached, the
            request is served from L1 on the calling thread and its result
            is queryable via query_prefetch_result once this returns. The
            spec's completion callbacks then run on the calling thread,
            before this returns. Otherwise they run on the controller's
            thread.
        """
        use_l2 = spec.allowed_l2_memory_tags != frozenset() and bool(self._l2_adapters)
        with self._submission_lock:
            request_id = self._next_request_id
            self._next_request_id += 1
            with self._prefetch_results_lock:
                self._requests_awaiting_result.add(request_id)
            if use_l2:
                timeout = (
                    self._l2_load_timeout
                    if spec.lock_mode is PrefetchLockMode.LOCK
                    else None
                )
                deadline_at = None if timeout is None else self._clock() + timeout
                spec = replace(spec, deadline_at=deadline_at)
                self._submission_queue.append((request_id, spec))

        if not use_l2:
            request = _build_request(request_id, spec)
            self._lock_l1_keys(request)
            self._report_lookup_finished(request)
            self._finish_request(request)
            return request_id

        self._submission_efd.notify()
        return request_id

    def query_prefetch_result(
        self, request_id: PrefetchRequestId
    ) -> PrefetchResult | None:
        """
        Query the result of a prefetch request.

        Thread-safe. Returns the result if the request has completed, None
        if still in progress. Each result can only be retrieved once
        (subsequent calls return None).

        Args:
            request_id: The request ID from submit_prefetch_request.

        Returns:
            The hit cells, one row per key group, with the number of them
            served from L1 and loaded from L2. None if not yet complete or
            already retrieved.
        """
        with self._prefetch_results_lock:
            return self._completed_results.pop(request_id, None)

    def abandon_prefetch_request(
        self, request_id: PrefetchRequestId
    ) -> dict[ObjectKey, L1ManagerId]:
        """
        Give up a prefetch request whose result nobody will retrieve.

        Thread-safe. A finished request loses its result; one in progress
        releases every lock it holds when it finishes and publishes no
        result; one already retrieved is left unchanged. Once this returns,
        no completion callback of the request is called.

        Args:
            request_id: The request ID from submit_prefetch_request.

        Returns:
            The read locks the caller now holds and must release, as key to
            the id of the L1 manager holding it; empty when there are none.
        """
        with self._prefetch_results_lock:
            self._requests_awaiting_result.discard(request_id)
            result = self._completed_results.pop(request_id, None)
        return result.l1_owners if result is not None else {}

    def report_status(self) -> dict:
        """Return a status dict for the prefetch controller."""
        is_healthy = self._thread.is_alive()
        with self._submission_lock:
            submission_queue_size = len(self._submission_queue)
        with self._prefetch_results_lock:
            completed_results_count = len(self._completed_results)
        # Snapshot the loop-owned table; reading a copy is safe from here.
        in_flight = list(self._in_flight_requests.copy().values())
        lookup_phase_count = sum(
            1 for request in in_flight if request.phase == PrefetchPhase.LOOKUP
        )
        draining_request_count = sum(
            1
            for request in in_flight
            if request.resource_state is ResourceState.DRAINING
        )
        return {
            "is_healthy": is_healthy,
            "thread_alive": is_healthy,
            "inflight_watermark": self._inflight_watermark,
            "submission_queue_size": submission_queue_size,
            "pending_queue_size": len(self._pending_queue),
            "high_priority_queue_size": len(self._high_priority_queue),
            "in_flight_request_count": len(in_flight),
            "lookup_phase_count": lookup_phase_count,
            "load_phase_count": len(in_flight) - lookup_phase_count,
            "completed_results_count": completed_results_count,
            "num_l2_adapters": len(self._l2_adapters),
            "num_active_adapters": len(self._l2_adapters) - len(self._draining),
            "num_draining_adapters": len(self._draining),
            "deadline_timeout_count": self._status_deadline_timeouts,
            "draining_request_count": draining_request_count,
        }

    def _get_adapter_state_observations(
        self,
    ) -> list[tuple[int | float, dict[str, object]]]:
        """Return ``(count, {"state": ...})`` pairs for active and draining
        adapters.

        Note:
            Reads only ``len()`` of two dicts, which is safe from the OTel
            reader thread without locking.
        """
        num_draining = len(self._draining)
        return [
            (len(self._l2_adapters) - num_draining, {"state": "active"}),
            (num_draining, {"state": "draining"}),
        ]

    def _snapshot_inflight_loads(self) -> dict[int, tuple[int, int]]:
        """Return ``{adapter_idx: (task_count, reserved_bytes)}`` for the L2
        load tasks currently executing.

        Note:
            Uses ``dict.copy()`` snapshots so the OTel reader thread can call
            this concurrently with the prefetch loop without locking.
        """
        counts: dict[int, int] = defaultdict(int)
        bytes_by_adapter: dict[int, int] = defaultdict(int)
        for request in self._in_flight_requests.copy().values():
            for idx, reserved in request.load_bytes_by_adapter.copy().items():
                counts[idx] += 1
                bytes_by_adapter[idx] += reserved
        return {idx: (counts[idx], bytes_by_adapter[idx]) for idx in counts}

    def _get_inflight_loads_observations(
        self,
    ) -> list[tuple[int | float, dict[str, object]]]:
        """Return per-adapter ``(task_count, attributes)`` pairs for the
        in-flight L2 load tasks."""
        observations: list[tuple[int | float, dict[str, object]]] = []
        for idx, (count, _) in self._snapshot_inflight_loads().items():
            desc = self._adapter_descriptors.get(idx)
            if desc is None:
                continue
            observations.append(
                (count, {"l2_name": desc.type_name, "adapter_index": idx})
            )
        return observations

    def _get_inflight_load_bytes_observations(
        self,
    ) -> list[tuple[int | float, dict[str, object]]]:
        """Return per-adapter ``(reserved_bytes, attributes)`` pairs for the
        L1 bytes held by in-flight L2 load tasks."""
        observations: list[tuple[int | float, dict[str, object]]] = []
        for idx, (_, reserved_bytes) in self._snapshot_inflight_loads().items():
            desc = self._adapter_descriptors.get(idx)
            if desc is None:
                continue
            observations.append(
                (reserved_bytes, {"l2_name": desc.type_name, "adapter_index": idx})
            )
        return observations

    # =========================================================================
    # Lifecycle
    # =========================================================================

    def _wake_pending_admission(self) -> None:
        # A blocked head stays in the queue until admitted. New requests wake
        # the loop themselves, so a release with empty queues needs no syscall.
        if self._high_priority_queue or self._pending_queue:
            self._submission_efd.notify()

    def start(self) -> None:
        """Start the background prefetch loop thread."""
        logger.info("Starting PrefetchController...")
        # Roll back registrations if a later manager or thread startup fails.
        with ExitStack() as rollback:
            for manager in self._l1_managers.values():
                manager.register_listener(self._admission_listener)
                rollback.callback(manager.unregister_listener, self._admission_listener)
            self._thread.start()
            rollback.pop_all()

    def stop(self) -> None:
        """
        Signal the loop to stop and wait for the thread to join.

        Cleans up any in-flight requests (releases L1 write locks,
        L2 locks) before returning.
        """
        self._stop_flag.set()
        self._submission_efd.notify()
        self._thread.join()
        for manager in self._l1_managers.values():
            manager.unregister_listener(self._admission_listener)
        self._cleanup_in_flight_requests()
        self._submission_efd.close()
        self._adapter_ctrl_efd.close()

    def add_adapter(
        self,
        adapter_id: int,
        adapter: L2AdapterInterface,
        descriptor: L2AdapterDescriptor,
    ) -> None:
        """Blocking function to add a new adapter into the prefetch
        controller with the specified adapter ID and descriptor.

        Args:
            adapter_id: Stable id assigned by the StorageManager.
            adapter: The adapter instance to attach.
            descriptor: The adapter's descriptor (``descriptor.index`` must
                equal ``adapter_id``).

        Raises:
            ValueError: If no L1 manager has the memory tags the adapter
                wants.
            RuntimeError: If the background loop did not apply the op in
                time (e.g. the loop is not running).
        """
        # Raise on the caller's thread rather than in the loop thread.
        resolve_l1_affinity(descriptor.config, self._l1_managers)
        op = AddAdapterOp(
            adapter_id=adapter_id,
            adapter=adapter,
            descriptor=descriptor,
            done=threading.Event(),
        )
        with self._adapter_ops_lock:
            self._pending_adapter_ops.append(op)
        self._adapter_ctrl_efd.notify()
        if not op.done.wait(timeout=PREFETCH_LOOP_POLL_TIMEOUT_MS / 1000 + 5.0):
            raise RuntimeError(
                f"PrefetchController did not attach adapter {adapter_id} in time"
            )

    def request_remove_adapter(self, adapter_id: int) -> threading.Event:
        """Non-blocking function to request the removal of a L2 adapter
        specified by the adapter ID.

        New lookups stop routing to the adapter immediately; in-flight
        requests are allowed to complete.

        Args:
            adapter_id: Stable id of the adapter to drain.

        Returns:
            An Event signaled when the adapter is fully drained.
        """
        op = RemoveAdapterOp(adapter_id=adapter_id, done=threading.Event())
        with self._adapter_ops_lock:
            self._pending_adapter_ops.append(op)
        self._adapter_ctrl_efd.notify()
        return op.done

    # =========================================================================
    # Background main loop
    # =========================================================================

    def _prefetch_loop(self) -> None:
        """
        Main event-driven loop running in a background thread.

        Uses select.poll() to wait on:
        - The submission eventfd (new prefetch requests).
        - Each L2 adapter's lookup eventfd (completed lookups).
        - Each L2 adapter's load eventfd (completed loads).
        """
        poller = select.poll()
        submission_fd = self._submission_efd.fileno()
        poller.register(submission_fd, select.POLLIN)
        poller.register(self._adapter_ctrl_efd.fileno(), select.POLLIN)
        for efd in self._lookup_efd_to_adapter:
            poller.register(efd, select.POLLIN)
        for efd in self._load_efd_to_adapter:
            poller.register(efd, select.POLLIN)

        while not self._stop_flag.is_set():
            # First, apply runtime add/remove of the L2 adapters.
            self._apply_pending_adapter_ops(poller)

            ready = poller.poll(self._next_poll_timeout_ms())

            signaled_adapters: dict[PrefetchPhase, set[int]] = {
                phase: set() for phase in PrefetchPhase
            }
            for fd, events in ready:
                if not (events & select.POLLIN):
                    continue

                try:
                    consume_fd(fd)
                except (OSError, BlockingIOError):
                    pass

                try:
                    if fd == submission_fd:
                        self._drain_submission_queue()
                    elif fd in self._lookup_efd_to_adapter:
                        signaled_adapters[PrefetchPhase.LOOKUP].add(
                            self._lookup_efd_to_adapter[fd]
                        )
                    elif fd in self._load_efd_to_adapter:
                        signaled_adapters[PrefetchPhase.PLAN_AND_LOAD].add(
                            self._load_efd_to_adapter[fd]
                        )
                except Exception:
                    logger.exception(
                        "Unexpected error in prefetch loop while processing fd %d",
                        fd,
                    )

            if any(signaled_adapters.values()):
                for request in list(self._in_flight_requests.values()):
                    try:
                        self._advance_request(request, signaled_adapters)
                    except Exception:
                        logger.exception(
                            "Unexpected error advancing in-flight prefetch request "
                            "%d; aborting it",
                            request.request_id,
                        )
                        self._abort_request(request)

            # Signaled completions take precedence over deadline expiry.
            try:
                if self._l2_load_timeout is not None:
                    self._expire_due_requests(self._clock())
            except Exception:
                logger.exception(
                    "Unexpected error expiring deadline-due prefetch requests"
                )

            try:
                self._start_pending_requests()
            except Exception:
                logger.exception(
                    "Unexpected error in prefetch loop while starting pending requests"
                )

            # Finalize any draining adapter no longer have any in-flight
            # requests.
            self._finalize_drained_adapters(poller)

    def _advance_request(
        self,
        request: InFlightPrefetchRequest,
        signaled_adapters: dict[PrefetchPhase, set[int]],
    ) -> None:
        """State-transition dispatcher by phase: poll signaled adapters for
        the request's current phase via the per-phase helper, then trigger
        the phase transition when done."""
        # Consuming the last lookup changes the derived phase.
        phase = request.phase
        phase_adapters = signaled_adapters[phase]
        if not phase_adapters:
            return
        if request.aborting:
            self._abort_request(request)
            return
        draining = request.resource_state is ResourceState.DRAINING
        if phase == PrefetchPhase.LOOKUP:
            self._poll_lookup_results(request, phase_adapters)
            if draining:
                if request.all_lookups_done():
                    self._finish_drain(request)
                return
            if request.all_lookups_done():
                if request.deadline_at is not None:
                    now = self._clock()
                    if request.deadline_at <= now:
                        self._enter_drain_only(request, now, phase)
                        self._finish_drain(request)
                        return
                self._report_lookup_finished(request)
                self._transition_to_load_phase(request)
        elif phase == PrefetchPhase.PLAN_AND_LOAD:
            self._poll_load_results(request, phase_adapters)
            if draining:
                if request.all_loads_done():
                    self._finish_drain(request)
                return

        # A request leaves the load phase once no load task is outstanding,
        # whether the plan was empty or every adapter has been admitted.
        if request.phase == PrefetchPhase.PLAN_AND_LOAD and request.all_loads_done():
            self._finish_request(request)
            self._retire_request(request)

    # =========================================================================
    # Dynamic adapter add/remove ops
    # =========================================================================

    def _apply_pending_adapter_ops(self, poller: "select.poll") -> None:
        """Apply queued add/remove ops on the prefetch loop thread."""
        with self._adapter_ops_lock:
            ops = self._pending_adapter_ops
            self._pending_adapter_ops = []
        for op in ops:
            if isinstance(op, AddAdapterOp):
                self._l2_affinity[op.adapter_id] = resolve_l1_affinity(
                    op.descriptor.config, self._l1_managers
                )
                self._l2_adapters[op.adapter_id] = op.adapter
                self._adapter_descriptors[op.adapter_id] = op.descriptor
                lookup_efd = op.adapter.get_lookup_and_lock_event_fd()
                load_efd = op.adapter.get_load_event_fd()
                self._lookup_efd_to_adapter[lookup_efd] = op.adapter_id
                self._load_efd_to_adapter[load_efd] = op.adapter_id
                poller.register(lookup_efd, select.POLLIN)
                poller.register(load_efd, select.POLLIN)
                logger.info("PrefetchController attached adapter %d", op.adapter_id)
                op.done.set()
            elif isinstance(op, RemoveAdapterOp):
                if op.adapter_id not in self._l2_adapters:
                    op.done.set()
                    continue
                # Mark draining; new lookups skip it. The adapter stays
                # registered so in-flight requests can still complete.
                self._draining[op.adapter_id] = op.done
                logger.info(
                    "PrefetchController draining adapter %d (no new lookups routed)",
                    op.adapter_id,
                )

    def _adapter_in_use(self, adapter_id: int) -> bool:
        """True if any in-flight request still references ``adapter_id``.

        Note:
            Membership in ``l2_locked_keys`` keeps an adapter attached until
            the request has returned its L2 read locks; the entry is removed
            when the adapter's load result is admitted.
        """
        for request in self._in_flight_requests.values():
            if (
                adapter_id in request.inflight_lookup_tasks
                or adapter_id in request.inflight_load_tasks
                or adapter_id in request.key_states.l2_locked_keys
            ):
                return True
        return False

    def _finalize_drained_adapters(self, poller: "select.poll") -> None:
        """Detach draining adapters no longer referenced by any request."""
        for adapter_id in list(self._draining):
            if self._adapter_in_use(adapter_id):
                continue
            adapter = self._l2_adapters.pop(adapter_id)
            self._adapter_descriptors.pop(adapter_id, None)
            self._l2_affinity.pop(adapter_id, None)
            lookup_efd = adapter.get_lookup_and_lock_event_fd()
            load_efd = adapter.get_load_event_fd()
            self._lookup_efd_to_adapter.pop(lookup_efd, None)
            self._load_efd_to_adapter.pop(load_efd, None)
            for efd in (lookup_efd, load_efd):
                try:
                    poller.unregister(efd)
                except (KeyError, OSError):
                    pass
            done = self._draining.pop(adapter_id)
            logger.info("PrefetchController detached adapter %d", adapter_id)
            done.set()

    # =========================================================================
    # Submission phase
    # =========================================================================

    def _drain_submission_queue(self) -> None:
        """Move items from the thread-safe submission queue to the pending
        and high-priority queues."""
        with self._submission_lock:
            items = self._submission_queue
            self._submission_queue = []
        for item in items:
            if item[1].priority == PrefetchPriority.HIGH:
                self._high_priority_queue.append(item)
            else:
                self._pending_queue.append(item)

    def _start_pending_requests(self) -> None:
        """Start queued requests while L1 can admit them (see
        ``_can_admit_new_prefetch``): ``HIGH`` priority first, in arrival
        order, then ``NORMAL`` ones, none of which starts while a ``HIGH`` one
        waits. Account for outstanding lookups once per non-empty pass.
        """
        queue = self._high_priority_queue or self._pending_queue
        if not queue:
            return

        # Only the loop thread advances existing requests, between passes.
        lookup_bytes = sum(
            request.get_max_load_bytes()
            for request in self._in_flight_requests.values()
            if request.phase == PrefetchPhase.LOOKUP
        )
        while self._can_admit_new_prefetch(queue[0][1], lookup_bytes):
            request_id, spec = queue.popleft()
            try:
                if spec.deadline_at is not None and spec.deadline_at <= self._clock():
                    self._expire_queued_request(request_id, spec)
                else:
                    self._start_lookup_phase(request_id, spec)
            except Exception:
                logger.exception("Failed starting prefetch request %d", request_id)
                request = self._in_flight_requests.get(request_id)
                if request is not None:
                    self._abort_request(request)

            queue = self._high_priority_queue or self._pending_queue
            if not queue:
                return
            request = self._in_flight_requests.get(request_id)
            if request is not None and request.phase == PrefetchPhase.LOOKUP:
                lookup_bytes += request.get_max_load_bytes()

    def _can_admit_new_prefetch(
        self, spec: PrefetchTaskSpec, lookup_bytes: int
    ) -> bool:
        """Return whether the pending request ``spec`` may start now.

        The request can be admitted when both of the following conditions
        are met:

        1. staging bytes + lookup bytes + prefetch-locked bytes + request bytes
           <= ``inflight_watermark`` * capacity.
        2. free bytes - lookup bytes >= request bytes.

        With no request in flight and no prefetch-locked bytes, ``spec`` is admitted
        regardless, so a request that can never fit does not block the
        queue.

        Args:
            spec: The request at the head of the pending queue.
            lookup_bytes: Worst-case load bytes for all outstanding lookups.

        Returns:
            True if ``spec`` may start.
        """
        request_bytes = _get_max_load_bytes(spec.key_groups)
        target_l1_indices = {
            self._get_load_l1(adapter_idx, spec.lock_mode)
            for adapter_idx in self._l2_adapters
            if adapter_idx not in self._draining
        }
        idle = not self._in_flight_requests
        for l1_idx in target_l1_indices:
            l1_manager = self._l1_managers[l1_idx]
            used_bytes, total_bytes = l1_manager.get_memory_usage()
            if total_bytes == 0:
                continue  # a shadow L1: views cost no local bytes
            locked_bytes = max(
                0, l1_manager.get_prefetch_locked_bytes() - spec.held_bytes
            )
            if idle and locked_bytes == 0:
                continue  # nothing of prefetch's to wait for in this L1
            held_bytes = (
                l1_manager.get_staging_memory_usage() + lookup_bytes + locked_bytes
            )
            if held_bytes + request_bytes > self._inflight_watermark * total_bytes:
                return False
            if total_bytes - used_bytes - lookup_bytes < request_bytes:
                return False
        return True

    # =========================================================================
    # Lookup phase
    # =========================================================================

    def _start_lookup_phase(
        self,
        request_id: PrefetchRequestId,
        spec: PrefetchTaskSpec,
    ) -> None:
        """Create an in-flight request and start its L2 lookup phase."""
        request = _build_request(request_id, spec)
        self._in_flight_requests[request_id] = request
        if spec.deadline_at is not None:
            self._armed[request_id] = spec.deadline_at
        flattened_keys = request.get_flattened_keys()
        self._lock_l1_keys(request)

        # Submit lookup requests to the eligible L2 adapters.
        active_adapters = {
            adapter_idx: adapter
            for adapter_idx, adapter in self._l2_adapters.items()
            if self._is_l2_eligible(request, adapter_idx)
        }

        # No eligible L2 adapter, or no L2 result could change the plan: serve
        # from L1 alone, on this thread. The request was registered before
        # locking so a failed start can be aborted; retire it here like
        # _advance_request does.
        if not active_adapters or not _needs_l2_lookup(
            request.key_groups,
            request.key_states.l1_locked_keys,
            request.fetching_policy,
        ):
            self._report_lookup_finished(request)
            self._finish_request(request)
            self._retire_request(request)
            return

        # TODO(ApostaC): Here, we submit the full keys to L2 adapters.
        # In the future, we can do `All keys - L1 hit keys` to reduce the
        # L2 lookup overhead.
        # However, for P2P case, this will require the storage manager to
        # support unequal length of key groups. We left this as future refactor
        # TODOs.
        for adapter_idx, adapter in active_adapters.items():
            task_id = adapter.submit_lookup_and_lock_2d_task(request.key_groups)
            request.inflight_lookup_tasks[adapter_idx] = task_id

        self._event_bus.publish(
            Event(
                event_type=EventType.L2_PREFETCH_LOOKUP_SUBMITTED,
                metadata={
                    "request_id": request_id,
                    "key_count": len(flattened_keys),
                    "adapter_count": len(request.inflight_lookup_tasks),
                    "key_count_per_salt": Counter(k.cache_salt for k in flattened_keys),
                },
            )
        )

    def _lock_l1_keys(self, request: InFlightPrefetchRequest) -> None:
        """Read-lock every key of the request that is resident in an allowed
        L1 manager and record the hits in ``l1_locked_keys`` and
        ``found_cells``.

        Args:
            request: The request whose keys are looked up.

        Note:
            Locks are taken regardless of the lock mode; under ``NO_LOCK``
            they are released when the request finishes.
        """
        flattened_keys = request.get_flattened_keys()
        num_rows = len(request.key_groups)
        num_cols = len(request.key_groups[0].keys)
        completed = False
        try:
            for l1_idx, l1_manager in self._l1_managers.items():
                if not _tags_allowed(
                    l1_manager.get_memory_tags(), request.allowed_l1_memory_tags
                ):
                    continue
                result = {
                    key: reserved
                    for row in request.key_groups
                    for key, reserved in l1_manager.reserve_read(
                        row.keys, row.num_kv_readers
                    ).items()
                }
                res_bitmap = Bitmap(len(flattened_keys))
                locked_keys: list[ObjectKey] = []
                for i, key in enumerate(flattened_keys):
                    error, _obj = result[key]
                    if error != L1Error.SUCCESS:
                        continue
                    res_bitmap.set(i)
                    locked_keys.append(key)
                # Hits stay pinned for the request until it is consumed, like
                # loads from L2, so they count against the watermark too.
                if locked_keys:
                    l1_manager.track_prefetch_locked(locked_keys)
                l1_found_bitmap = _scatter_bitmaps_full_global(
                    res_bitmap, num_rows, num_cols
                )
                request.key_states.l1_locked_keys[l1_idx] = l1_found_bitmap
                request.found_cells += l1_found_bitmap
            completed = True
        finally:
            if not completed:
                self._release_all_locks(request)

    def _plan_load(
        self,
        request: InFlightPrefetchRequest,
        active_l2_descs: dict[int, L2AdapterDescriptor],
        *,
        preserve_l2_locks: bool = False,
    ) -> MapState:
        """Plan on the current locked maps, release every lock outside the
        plan, and set the locked maps to the plan.

        Args:
            request: The request to plan; its locked maps are the input.
            active_l2_descs: The L2 adapters the plan may load from. An empty
                dict plans on L1 alone.
            preserve_l2_locks: Exclude pending loads from the plan and keep
                their L2 locks for drain cleanup.

        Returns:
            The L2 cells the plan dropped, per adapter, with their L2 locks
            already returned.
        """
        states = request.key_states
        l2_candidates = MapState() if preserve_l2_locks else states.l2_locked_keys
        load_plan = self._policy.plan_load(
            key_groups=request.key_groups,
            l1_locked_keys=states.l1_locked_keys,
            l2_locked_keys=l2_candidates,
            l1_manager_descs=self._l1_manager_descriptors,
            l2_adapter_descs=active_l2_descs,
            fetching_policy=request.fetching_policy,
        )

        l1_dropped = states.l1_locked_keys - load_plan.l1_planned_keys
        l2_dropped = l2_candidates - load_plan.l2_planned_keys
        for l1_idx, cells in l1_dropped.items():
            for row, keys in _gather_keys_by_row(request.key_groups, cells):
                if keys:
                    self._l1_managers[l1_idx].finish_read(keys, row.num_kv_readers)
        for l2_idx, cells in l2_dropped.items():
            keys = _gather_keys(request.key_groups, cells)
            if keys:
                self._l2_adapters[l2_idx].submit_unlock(keys)

        states.l1_locked_keys = load_plan.l1_planned_keys.copy()
        if not preserve_l2_locks:
            states.l2_locked_keys = load_plan.l2_planned_keys.copy()
        return l2_dropped

    def _poll_lookup_results(
        self,
        request: InFlightPrefetchRequest,
        signaled_adapters: set[int],
    ) -> None:
        """Query pending lookup-and-lock results from signaled adapters
        and update the inflight lookup status and the lookup result
        (l2 locked key states and ``found_cells``).

        Args:
            request: The in-flight prefetch request to poll.
            signaled_adapters: Set of adapter indices that have signaled
                completion of lookup tasks.
        """
        for adapter_idx in list(request.inflight_lookup_tasks):
            if adapter_idx not in signaled_adapters:
                continue

            task_id = request.inflight_lookup_tasks[adapter_idx]
            result = self._l2_adapters[adapter_idx].query_lookup_and_lock_2d_result(
                task_id, request.key_groups
            )
            if result is None:
                continue

            l2_found_bitmap = Bitmap2D(result)
            if request.resource_state is ResourceState.DRAINING:
                keys = _gather_keys(request.key_groups, l2_found_bitmap)
                if keys:
                    self._l2_adapters[adapter_idx].submit_unlock(keys)
            else:
                request.key_states.l2_locked_keys[adapter_idx] = l2_found_bitmap
                request.found_cells += l2_found_bitmap

            # Remove the completed lookup task from inflight_lookup_tasks
            del request.inflight_lookup_tasks[adapter_idx]

    # =========================================================================
    # Load phase
    # =========================================================================
    def _transition_to_load_phase(self, request: InFlightPrefetchRequest) -> None:
        """Plan the loads, reserve their L1 buffers, and submit the load
        tasks.

        On return the locked maps equal the plan, the reserved map equals the
        L2 plan, and one load task is in flight per adapter in it. With an
        empty L2 plan no task is submitted and the request is ready to
        finish.
        """
        states = request.key_states

        # Step 1 and 2: plan on the lookup results and release what the plan
        # leaves out. Only eligible L2 adapters are planned.
        active_l2_descs = {
            l2_idx: desc
            for l2_idx, desc in self._adapter_descriptors.items()
            if self._is_l2_eligible(request, l2_idx)
        }
        self._plan_load(request, active_l2_descs)

        # Step 3: reserve L1 write buffers for the planned L2 keys
        # with L1-L2 affinity.
        tag = _get_prefetch_write_tag(request.request_id)
        l1_reserved_keys = MapState()
        reserved_objs: dict[ObjectKey, "MemoryObj"] = {}
        num_failed_reservations = 0

        cells_by_l1, retain = self._build_l1_allocation_plans(request)
        for l1_idx, cells in cells_by_l1.items():
            l1_manager = self._l1_managers[l1_idx]
            # A key that landed in a readable L1 after the lock pass is staged
            # anyway and admission read-locks the resident copy, so it stays a
            # hit; in an L1 the request may not read it stays a miss.
            success, objs, l1_failed_count = _reserve_l1_cells(
                l1_manager,
                request.key_groups,
                cells,
                retain,
                tag,
                allow_resident=_tags_allowed(
                    l1_manager.get_memory_tags(), request.allowed_l1_memory_tags
                ),
            )
            l1_reserved_keys[l1_idx] = success
            reserved_objs.update(objs)
            num_failed_reservations += l1_failed_count
        states.l1_reserved_keys = l1_reserved_keys

        # Steps 4 and 5 only matter when some reservation failed; otherwise the
        # L2 plan is fully reserved and the replan would return the same plan.
        if num_failed_reservations > 0:
            # Step 4: drop the L2 locks whose L1 reservation failed.
            l2_locked_keys_new = MapState()
            for l2_idx, bitmap2d in states.l2_locked_keys.items():
                l1_idx = self._get_load_l1(l2_idx, request.lock_mode)
                l2_locked_keys_new[l2_idx] = bitmap2d & l1_reserved_keys[l1_idx]

            l2_keys_to_unlock = states.l2_locked_keys - l2_locked_keys_new
            for l2_idx, bitmap2d in l2_keys_to_unlock.items():
                keys = _gather_keys(request.key_groups, bitmap2d)
                if keys:
                    self._l2_adapters[l2_idx].submit_unlock(keys)
            states.l2_locked_keys = l2_locked_keys_new

            # Step 5: re-plan on what is actually reserved. An L2 cell dropped
            #         by the replan also owns a staging buffer in its affinity
            #         L1 manager, which is deleted here.
            l2_dropped = self._plan_load(request, active_l2_descs)
            for l2_idx, bitmaps in l2_dropped.items():
                keys = _gather_keys(request.key_groups, bitmaps)
                if not keys:
                    continue
                l1_idx = self._get_load_l1(l2_idx, request.lock_mode)
                self._l1_managers[l1_idx].finish_write_and_delete(keys, tag=tag)
                for key in keys:
                    reserved_objs.pop(key, None)
                states.l1_reserved_keys[l1_idx] -= bitmaps

        # Step 6: submit the load tasks to L2 adapters
        self._submit_load_tasks(request, reserved_objs)

    def _submit_load_tasks(
        self,
        request: InFlightPrefetchRequest,
        reserved_objs: dict[ObjectKey, "MemoryObj"],
    ) -> None:
        """Submit one load task per adapter in the request's L2 plan.

        Records the reserved bytes per adapter and publishes one
        ``L2_LOAD_TASK_SUBMITTED`` event per adapter plus one
        ``L2_PREFETCH_LOAD_SUBMITTED`` event for the batch.

        Args:
            request: The in-flight request being loaded.
            reserved_objs: The L1 staging buffer of every planned key.
        """
        plan_keys: list[ObjectKey] = []
        for l2_idx, cells in request.key_states.l2_locked_keys.items():
            keys = _gather_keys(request.key_groups, cells)
            if not keys:
                continue
            objects = [reserved_objs[key] for key in keys]
            task_id = self._l2_adapters[l2_idx].submit_load_task(keys, objects)
            request.inflight_load_tasks[l2_idx] = task_id
            plan_keys.extend(keys)

            # Groups may differ in object size, so sum per object.
            total_bytes = sum(obj.get_size() for obj in objects)
            request.load_bytes_by_adapter[l2_idx] = total_bytes
            self._event_bus.publish(
                Event(
                    event_type=EventType.L2_LOAD_TASK_SUBMITTED,
                    metadata={
                        "request_id": request.request_id,
                        "adapter_index": l2_idx,
                        "task_id": task_id,
                        "l2_name": self._adapter_descriptors[l2_idx].type_name,
                        "key_count": len(keys),
                        "total_bytes": total_bytes,
                    },
                )
            )

        if not plan_keys:
            return
        self._event_bus.publish(
            Event(
                event_type=EventType.L2_PREFETCH_LOAD_SUBMITTED,
                metadata={
                    "request_id": request.request_id,
                    "key_count": len(plan_keys),
                    "adapter_count": len(request.inflight_load_tasks),
                    "key_count_per_salt": Counter(k.cache_salt for k in plan_keys),
                },
            )
        )
        logger.debug(
            "Prefetch request %d: submitted load tasks to %d adapters for %d keys",
            request.request_id,
            len(request.inflight_load_tasks),
            len(plan_keys),
        )

    def _build_l1_allocation_plans(
        self, request: InFlightPrefetchRequest
    ) -> tuple[dict[int, Bitmap2D], dict[ObjectKey, bool]]:
        """Group the request's L2 load plan by the L1 manager that will
        receive each adapter's keys, deciding retention along the way.

        Args:
            request: The in-flight request whose L2 plan is grouped.

        Returns:
            A tuple of allocation plan and retention plan. More specifically:
            - L1 Manager index -> the bitmap indicating which key to reserve write
            - Object key -> whether the key need to retain in L1 after L1-L0 retrieve

        Note:
            Under ``NO_LOCK`` every key is retained; otherwise the policy
            decides per (L1 manager, L2 adapter) pair.
        """
        cells_by_l1: dict[int, Bitmap2D] = {}
        retain: dict[ObjectKey, bool] = {}
        for l2_idx, planned in request.key_states.l2_locked_keys.items():
            l1_idx = self._get_load_l1(l2_idx, request.lock_mode)
            keys = _gather_keys(request.key_groups, planned)
            if request.lock_mode == PrefetchLockMode.NO_LOCK:
                retention = [True] * len(keys)
            else:
                retention = self._policy.plan_l1_retention(
                    keys,
                    self._l1_manager_descriptors[l1_idx],
                    self._adapter_descriptors[l2_idx],
                )
            retain.update(zip(keys, retention, strict=True))
            if l1_idx in cells_by_l1:
                cells_by_l1[l1_idx] += planned
            else:
                cells_by_l1[l1_idx] = planned.copy()
        return cells_by_l1, retain

    def _is_l2_eligible(self, request: InFlightPrefetchRequest, l2_idx: int) -> bool:
        """Return whether ``request`` may look up and load from an L2 adapter.

        Args:
            request: The in-flight request.
            l2_idx: The index of an attached L2 adapter.

        Returns:
            ``True`` if the adapter is not draining, its memory tags are
            allowed by the request, and it is not a borrower under ``NO_LOCK``.
        """
        if (
            request.lock_mode == PrefetchLockMode.NO_LOCK
            and self._l1_managers[self._l2_affinity[l2_idx]].get_memory_tags().residency
            is MemoryResidency.SHADOW
        ):
            # A borrowed view cannot outlive the locks NO_LOCK releases.
            return False
        return l2_idx not in self._draining and _tags_allowed(
            self._l2_adapters[l2_idx].get_memory_tags(),
            request.allowed_l2_memory_tags,
        )

    def _get_l2_affinity_manager(self, l2_adapter_idx: int) -> int:
        """Get the L1 manager index that has affinity with the given L2 adapter index.

        Args:
            l2_adapter_idx: The index of the L2 adapter.

        Returns:
            The index of the L1 manager that has affinity with the given L2 adapter
            index.
        """
        return self._l2_affinity[l2_adapter_idx]

    def _get_load_l1(self, l2_adapter_idx: int, lock_mode: PrefetchLockMode) -> int:
        """Get the L1 manager index a request loads into from an L2 adapter.

        Args:
            l2_adapter_idx: The index of the L2 adapter.
            lock_mode: The request's lock mode.

        Returns:
            Under ``LOCK``, a configured shadow L1 the adapter can borrow into;
            else the L1 manager that has affinity with the adapter.
        """
        if lock_mode == PrefetchLockMode.LOCK:
            config = self._adapter_descriptors[l2_adapter_idx].config
            borrowed = config.get_borrowed_l1_memory_tags()
            for l1_idx, manager in self._l1_managers.items():
                if manager.get_memory_tags() in borrowed:
                    return l1_idx
        return self._get_l2_affinity_manager(l2_adapter_idx)

    def _poll_load_results(
        self,
        request: InFlightPrefetchRequest,
        signaled_adapters: set[int],
    ) -> None:
        """Query pending load results from signaled adapters and admit each
        finished adapter's load into L1.

        For the finished loads, we will update the L1 object states accordingly.
        - Successfully loaded objects: become read-locked, or only resident if
          the caller already got its deadline fallback.
        - Failed objects: delete the staging buffers.

        Args:
            request: The in-flight prefetch request to poll.
            signaled_adapters: Set of adapter indices that have signaled
                completion of load tasks.
        """
        states = request.key_states
        tag = _get_prefetch_write_tag(request.request_id)
        for adapter_idx in list(request.inflight_load_tasks):
            if adapter_idx not in signaled_adapters:
                continue
            task_id = request.inflight_load_tasks[adapter_idx]
            result = self._take_load_result(request, adapter_idx)
            if result is None:
                continue

            # The load task was submitted with the keys of ``planned`` in
            # row-major order, so ``result`` is a flat bitmap over them.
            planned = states.l2_locked_keys[adapter_idx]
            loaded = _scatter_bitmaps(planned, result)
            failed = planned - loaded
            l1_idx = self._get_load_l1(adapter_idx, request.lock_mode)
            l1_manager = self._l1_managers[l1_idx]

            loaded_keys = _gather_keys(request.key_groups, loaded)
            failed_keys = _gather_keys(request.key_groups, failed)

            # Update L1 key status
            if request.resource_state is ResourceState.DRAINING:
                if loaded_keys:
                    l1_manager.finish_prefetch(loaded_keys, tag=tag)
            else:
                for row, keys in _gather_keys_by_row(request.key_groups, loaded):
                    if keys:
                        l1_manager.finish_write_and_reserve_read(
                            keys, read_locks=row.num_kv_readers, tag=tag
                        )
                # Loads count against the watermark until their reader is done.
                if loaded_keys:
                    l1_manager.track_prefetch_locked(loaded_keys)
            if failed_keys:
                l1_manager.finish_write_and_delete(failed_keys, tag=tag)

            # Unlock L2
            self._l2_adapters[adapter_idx].submit_unlock(
                _gather_keys(request.key_groups, planned)
            )

            # Update the key states and the inflight load tasks
            if request.resource_state is ResourceState.ACTIVE:
                if l1_idx in states.l1_locked_keys:
                    states.l1_locked_keys[l1_idx] += loaded
                else:
                    states.l1_locked_keys[l1_idx] = loaded
                if len(request.l2_loaded_cells) == 0:
                    request.l2_loaded_cells = loaded.copy()
                else:
                    request.l2_loaded_cells += loaded
            states.l1_reserved_keys[l1_idx] -= planned
            del states.l2_locked_keys[adapter_idx]

            self._event_bus.publish(
                Event(
                    event_type=EventType.L2_LOAD_TASK_COMPLETED,
                    metadata={
                        "request_id": request.request_id,
                        "adapter_index": adapter_idx,
                        "task_id": task_id,
                        "l2_name": self._adapter_descriptors[adapter_idx].type_name,
                    },
                )
            )
            self._event_bus.publish(
                Event(
                    event_type=EventType.L2_PREFETCH_LOAD_COMPLETED,
                    metadata={
                        "request_id": request.request_id,
                        "loaded_count": len(loaded_keys),
                        "failed_count": len(failed_keys),
                        "key_count_per_salt": Counter(
                            k.cache_salt for k in loaded_keys
                        ),
                    },
                )
            )
            if failed_keys:
                # Reserved in L1 for this adapter but absent from its load
                # result. Serde failures will get their own reason once
                # adapters can report them.
                self._event_bus.publish(
                    Event(
                        event_type=EventType.L2_PREFETCH_FAILED,
                        metadata={"reason": "not_found", "keys": failed_keys},
                    )
                )

    # =========================================================================
    # Completion and cleanup
    # =========================================================================

    def _finish_request(
        self, request: InFlightPrefetchRequest, *, timed_out: bool = False
    ) -> int:
        """Publish usable hits once, release excluded locks, and refresh LRU.

        Plan again using the L1 locks. On timeout, outstanding L2 loads
        keep their locks and staging buffers until they finish.
        Return the retained chunk count for deadline metrics.
        """
        if request.caller_state is not CallerState.ACTIVE:
            return 0

        states = request.key_states
        self._plan_load(request, {}, preserve_l2_locks=timed_out)
        hit_cells = _merged_or_zeros(states.l1_locked_keys, request.key_groups)

        for l1_idx, locked in states.l1_locked_keys.items():
            if request.lock_mode == PrefetchLockMode.NO_LOCK:
                for row, keys in _gather_keys_by_row(request.key_groups, locked):
                    if keys:
                        self._l1_managers[l1_idx].finish_read(
                            keys, read_locks=row.num_kv_readers
                        )

            # Notify the eviction module
            hit_keys = _gather_keys_by_chunk(request.key_groups, locked)
            if hit_keys:
                self._l1_managers[l1_idx].touch_keys(hit_keys)

        if len(request.l2_loaded_cells) > 0:
            l2_hit_cells = hit_cells & request.l2_loaded_cells
        else:
            l2_hit_cells = hit_cells.zeros_like()
        l1_hit_cells = hit_cells - l2_hit_cells

        self._publish_result(
            request,
            PrefetchResult(
                hit_cells=hit_cells.to_list(),
                l1_hit_cells=l1_hit_cells.to_list(),
                l2_hit_cells=l2_hit_cells.to_list(),
                found_cells=request.found_cells.to_list(),
                l1_owners={
                    key: self._l1_managers[idx].l1_manager_id
                    for idx, locked in states.l1_locked_keys.items()
                    for key in _gather_keys(request.key_groups, locked)
                }
                if request.lock_mode == PrefetchLockMode.LOCK
                else {},
            ),
            timed_out=timed_out,
        )
        logger.debug(
            "Prefetch request %d %s: %d hit cells (%d from L1, %d from L2)",
            request.request_id,
            "timed out" if timed_out else "completed",
            hit_cells.popcount(),
            l1_hit_cells.popcount(),
            l2_hit_cells.popcount(),
        )
        if not timed_out:
            return 0
        if request.fetching_policy == "prefix":
            windows = [group.sliding_window_size for group in request.key_groups]
            hit_length, _ = fold_unfold_grouped(hit_cells.to_list(), windows)
            return hit_length
        return all_grouped(hit_cells.to_list())[0].popcount()

    def _publish_result(
        self,
        request: InFlightPrefetchRequest,
        result: PrefetchResult,
        *,
        timed_out: bool,
    ) -> None:
        """Disarm the deadline and publish the result if it is still wanted."""
        if request.caller_state is not CallerState.ACTIVE:
            return
        request.caller_state = (
            CallerState.PUBLISHED_TIMEOUT if timed_out else CallerState.PUBLISHED
        )
        self._armed.pop(request.request_id, None)
        with self._prefetch_results_lock:
            abandoned = request.request_id not in self._requests_awaiting_result
            if not abandoned:
                self._requests_awaiting_result.remove(request.request_id)
                self._completed_results[request.request_id] = result
                # After the result is stored, so the callback may query it.
                if request.on_prefetch_finished is not None:
                    self._call_completion_callback(
                        request,
                        request.on_prefetch_finished,
                        result.hit_cells,
                        result.l1_owners,
                    )
        # Under NO_LOCK the hit keeps no lock, and its map still names the
        # keys _finish_request already released.
        if abandoned and request.lock_mode == PrefetchLockMode.LOCK:
            self._release_l1_read_locks(request)

    def _take_load_result(
        self, request: InFlightPrefetchRequest, adapter_idx: int
    ) -> Bitmap | None:
        """Query one load in flight and drop it from the request once it ended.

        An adapter reports a load once, so the task is dropped before the
        caller uses the result, and also if the query raises.

        Args:
            request: The request the load belongs to.
            adapter_idx: The L2 adapter the load was submitted to.

        Returns:
            The load's result, or None while it is still running.
        """
        task_id = request.inflight_load_tasks[adapter_idx]
        ended = True
        try:
            result = self._l2_adapters[adapter_idx].query_load_result(task_id)
            ended = result is not None
            return result
        finally:
            if ended:
                del request.inflight_load_tasks[adapter_idx]
                request.load_bytes_by_adapter.pop(adapter_idx, None)

    def _discard_ended_loads(self, request: InFlightPrefetchRequest) -> None:
        """Drop the loads of an aborting request that have ended.

        Queries every load rather than the signaled ones: the error may have
        cut short the pass that consumed a load's only signal.

        Args:
            request: The aborting request.
        """
        for adapter_idx in list(request.inflight_load_tasks):
            try:
                self._take_load_result(request, adapter_idx)
            except Exception:
                logger.exception(
                    "Load of aborted prefetch request %d on adapter %d failed",
                    request.request_id,
                    adapter_idx,
                )

    def _abort_request(self, request: InFlightPrefetchRequest) -> None:
        """Give up on a request after an error: return everything it holds,
        report a miss for every cell, and drop it from the in-flight table.

        A load still in flight can write its staging buffers until it
        reports or its query fails, so with any left the request only starts
        aborting, and ``_advance_request`` calls this again as they end.

        A lookup not reported yet is reported as having found nothing, so
        each completion callback is still called once."""
        self._discard_ended_loads(request)
        if request.inflight_load_tasks:
            request.aborting = True
            return
        self._release_all_locks(
            request,
            release_l1_read_locks=(
                request.resource_state is not ResourceState.DRAINING
            ),
        )
        self._publish_miss(request, timed_out=False)
        self._retire_request(request)

    def _publish_miss(
        self, request: InFlightPrefetchRequest, *, timed_out: bool
    ) -> None:
        """Publish a miss for every cell unless a result is already out."""
        empty = Bitmap2D.zeros(len(request.key_groups), len(request.key_groups[0].keys))
        if request.on_lookup_finished is not None:
            request.found_cells = empty.zeros_like()
            self._report_lookup_finished(request)
        self._publish_result(
            request,
            PrefetchResult(
                hit_cells=empty.to_list(),
                l1_hit_cells=empty.zeros_like().to_list(),
                l2_hit_cells=empty.zeros_like().to_list(),
            ),
            timed_out=timed_out,
        )

    def _report_lookup_finished(self, request: InFlightPrefetchRequest) -> None:
        """Call the request's ``on_lookup_finished`` with the cells found,
        unless it was already called or the request was abandoned.

        Args:
            request: The request whose lookups have all reported.
        """
        callback = request.on_lookup_finished
        if callback is None:
            return
        request.on_lookup_finished = None
        with self._prefetch_results_lock:
            if request.request_id in self._requests_awaiting_result:
                self._call_completion_callback(
                    request, callback, request.found_cells.copy().to_list()
                )

    def _call_completion_callback(
        self,
        request: InFlightPrefetchRequest,
        callback: Callable[..., None],
        *args: object,
    ) -> None:
        """Call one of the request's completion callbacks, logging what it
        raises: the callback is the caller's code, and its failure must not
        abort the request or the prefetch loop.

        Args:
            request: The request the callback belongs to.
            callback: The completion callback to call.
            *args: The callback's arguments.
        """
        try:
            callback(*args)
        except Exception:
            logger.exception(
                "Completion callback of prefetch request %d raised",
                request.request_id,
            )

    def _retire_request(self, request: InFlightPrefetchRequest) -> None:
        """Remove a finished request from in-flight tracking once."""
        if request.resource_state is ResourceState.RETIRED:
            return
        request.resource_state = ResourceState.RETIRED
        self._armed.pop(request.request_id, None)
        self._in_flight_requests.pop(request.request_id, None)

    def _release_all_locks(
        self,
        request: InFlightPrefetchRequest,
        *,
        release_l1_read_locks: bool = True,
    ) -> None:
        """Return every lock and buffer the request's key states record.

        L2 read locks are returned, reserved L1 staging buffers are deleted,
        and L1 read locks are released. Outstanding lookup tasks are left to
        complete on their own; so are loads, but only at shutdown.

        Set release_l1_read_locks=False to preserve published caller locks.
        """
        states = request.key_states
        tag = _get_prefetch_write_tag(request.request_id)
        for l2_idx, cells in states.l2_locked_keys.items():
            keys = _gather_keys(request.key_groups, cells)
            if keys and l2_idx in self._l2_adapters:
                self._l2_adapters[l2_idx].submit_unlock(keys)
        for l1_idx, cells in states.l1_reserved_keys.items():
            keys = _gather_keys(request.key_groups, cells)
            if keys:
                self._l1_managers[l1_idx].finish_write_and_delete(keys, tag=tag)
        if release_l1_read_locks:
            self._release_l1_read_locks(request)
        request.key_states = PrefetchKeyState()

    def _release_l1_read_locks(self, request: InFlightPrefetchRequest) -> None:
        for l1_idx, cells in request.key_states.l1_locked_keys.items():
            for row, keys in _gather_keys_by_row(request.key_groups, cells):
                if keys:
                    self._l1_managers[l1_idx].finish_read(
                        keys, read_locks=row.num_kv_readers
                    )
        request.key_states.l1_locked_keys = MapState()

    def _next_poll_timeout_ms(self) -> int:
        """Return the poll interval bounded by the nearest armed deadline.

        Skip unarmed queued entries. The disabled path never reads the clock.
        """
        if self._l2_load_timeout is None:
            return PREFETCH_LOOP_POLL_TIMEOUT_MS

        nearest = min(self._armed.values()) if self._armed else None
        for queue in (self._high_priority_queue, self._pending_queue):
            for _, spec in queue:
                if spec.deadline_at is None:
                    continue
                if nearest is None or spec.deadline_at < nearest:
                    nearest = spec.deadline_at
                break
        if nearest is None:
            return PREFETCH_LOOP_POLL_TIMEOUT_MS

        remaining_ms = (nearest - self._clock()) * 1000.0
        if remaining_ms <= 0:
            return 0
        return math.ceil(min(float(PREFETCH_LOOP_POLL_TIMEOUT_MS), remaining_ms))

    def _expire_due_requests(self, now: float) -> None:
        """Publish due fallbacks, retaining resources still owned by L2 I/O."""
        if self._l2_load_timeout is None:
            return

        for request_id, deadline_at in list(self._armed.items()):
            if deadline_at > now:
                continue
            request = self._in_flight_requests.get(request_id)
            if request is None or request.caller_state is not CallerState.ACTIVE:
                self._armed.pop(request_id, None)
                continue
            self._enter_drain_only(request, now, request.phase)
            if not request.inflight_lookup_tasks and not request.inflight_load_tasks:
                self._finish_drain(request)

        # Armed deadlines are ordered within each queue.
        for queue in (self._high_priority_queue, self._pending_queue):
            exempt: list[tuple[PrefetchRequestId, PrefetchTaskSpec]] = []
            while queue:
                request_id, spec = queue[0]
                if spec.deadline_at is None:
                    exempt.append(queue.popleft())
                elif spec.deadline_at <= now:
                    queue.popleft()
                    self._expire_queued_request(request_id, spec)
                else:
                    break
            queue.extendleft(reversed(exempt))

    def _expire_queued_request(
        self,
        request_id: PrefetchRequestId,
        spec: PrefetchTaskSpec,
    ) -> None:
        """Publish an expired queued request's L1 hits without starting L2 I/O."""
        request = _build_request(request_id, spec)
        flattened_keys = request.get_flattened_keys()
        self._event_bus.publish(
            Event(
                event_type=EventType.L2_PREFETCH_LOOKUP_SUBMITTED,
                metadata={
                    "request_id": request_id,
                    "key_count": len(flattened_keys),
                    "adapter_count": 0,
                    "key_count_per_salt": Counter(
                        key.cache_salt for key in flattened_keys
                    ),
                },
            )
        )
        self._finish_timeout(request, "queued", self._clock())
        request.resource_state = ResourceState.RETIRED

    def _finish_timeout(
        self,
        request: InFlightPrefetchRequest,
        phase: Literal["queued", "lookup", "load"],
        now: float,
    ) -> None:
        """Publish the fallback, leaving pending I/O alone.

        The fallback is a miss if it fails or the request is aborting.
        """
        retained_chunks = 0
        try:
            if phase == "queued":
                self._lock_l1_keys(request)
            self._report_lookup_finished(request)
            if not request.aborting:
                retained_chunks = self._finish_request(request, timed_out=True)
        except Exception:
            logger.exception(
                "Prefetch %d failed during %s fallback", request.request_id, phase
            )
        if request.caller_state is CallerState.ACTIVE:
            self._release_l1_read_locks(request)
            self._publish_miss(request, timed_out=True)

        self._status_deadline_timeouts += 1
        budget = self._l2_load_timeout
        elapsed = (
            now - (request.deadline_at - budget)
            if request.deadline_at is not None and budget is not None
            else budget
        )
        total_chunks = len(request.key_groups[0].keys)
        self._event_bus.publish(
            Event(
                event_type=EventType.L2_PREFETCH_DEADLINE,
                metadata={
                    "request_id": request.request_id,
                    "phase": phase,
                    "budget_seconds": budget,
                    "elapsed_seconds": elapsed,
                    "retained_chunks": retained_chunks,
                    "missed_chunks": max(0, total_chunks - retained_chunks),
                },
            )
        )

    def _enter_drain_only(
        self, request: InFlightPrefetchRequest, now: float, phase: PrefetchPhase
    ) -> None:
        """Publish a timeout fallback while preserving outstanding I/O.

        Pending loads keep staging buffers and L2 locks until completion.
        Lookup locks are released as each result arrives.
        """
        if (
            request.caller_state is not CallerState.ACTIVE
            or request.resource_state is not ResourceState.ACTIVE
        ):
            return

        if phase is PrefetchPhase.LOOKUP:
            for adapter_idx, cells in request.key_states.l2_locked_keys.items():
                keys = _gather_keys(request.key_groups, cells)
                if keys:
                    self._l2_adapters[adapter_idx].submit_unlock(keys)
            request.key_states.l2_locked_keys = MapState()

        self._finish_timeout(
            request, "lookup" if phase is PrefetchPhase.LOOKUP else "load", now
        )
        request.resource_state = ResourceState.DRAINING

    def _finish_drain(self, request: InFlightPrefetchRequest) -> None:
        """Retire completed drain work without releasing caller-owned locks."""
        if request.resource_state is not ResourceState.DRAINING:
            return
        if request.inflight_lookup_tasks or request.inflight_load_tasks:
            return
        self._retire_request(request)

    def _cleanup_in_flight_requests(self) -> None:
        """Release resources for any in-flight requests during shutdown."""
        for request in list(self._in_flight_requests.values()):
            logger.warning(
                "Cleaning up in-flight prefetch request %d (%d keys).",
                request.request_id,
                len(request.get_flattened_keys()),
            )
            self._release_all_locks(
                request,
                release_l1_read_locks=(
                    request.resource_state is not ResourceState.DRAINING
                ),
            )
            self._retire_request(request)
        self._armed.clear()
