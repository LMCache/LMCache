# SPDX-License-Identifier: Apache-2.0
"""Synchronous continuation restore for an engine-owned block pool."""

# Standard
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from dataclasses import asdict, dataclass
from typing import Any, Protocol
import hashlib
import json
import threading

# First Party
from lmcache.integration.vllm.experimental.prefix_integrity import (
    PIAReport,
    RestoreCost,
)
from lmcache.v1.common.continuation import (
    Boundary,
    Checkpoint,
    Component,
    RestoreMiss,
)


class Reservation(Protocol):
    """Own exclusive staging blocks and stable live snapshots until exit."""

    def read(self) -> tuple[Mapping[bytes, bytes], Mapping[Component, memoryview]]:
        """Fetch missing bytes and return completed read-only resident snapshots."""
        ...

    def stage(
        self, payload: Mapping[Component, bytes]
    ) -> Mapping[Component, memoryview]:
        """Install off-index and return synchronized destination readbacks."""
        ...

    def publish(self) -> None:
        """Commit under the engine lock. Undo partial publication on failure."""
        ...


def layout_digest(checkpoint: Checkpoint, retained: frozenset[Component]) -> str:
    """Identify layout, sizes and residency independently of the prompt."""
    inventory = [
        (asdict(part), size, part in retained)
        for part, (size, _) in zip(
            checkpoint.boundary.components, checkpoint.fingerprints, strict=True
        )
    ]
    return hashlib.sha256(
        json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _meets_profile(
    costs: tuple[RestoreCost, ...],
    checkpoint: Checkpoint,
    retained: frozenset[Component],
    queue_us: int,
) -> bool:
    """Compare queue-adjusted cost only within a qualified prefill history."""
    boundary = checkpoint.boundary
    if not boundary.prefill or type(queue_us) is not int or queue_us < 0:
        return False
    layout = layout_digest(checkpoint, retained)
    size = sum(
        n
        for part, (n, _) in zip(
            boundary.components, checkpoint.fingerprints, strict=True
        )
        if part not in retained
    )
    return any(
        cost.execution == boundary.execution
        and cost.tokens == boundary.tokens
        and cost.prefill == boundary.prefill
        and cost.layout == layout
        and cost.fetch_bytes == size
        and 10 * (cost.restore_us + queue_us) < 9 * cost.recompute_us
        for cost in costs
    )


class AdaptiveRestore:
    """Serialize writers for one pool and fence cancelled transactions."""

    def __init__(
        self,
        report: PIAReport,
        *,
        world_size: int,
        workers: ThreadPoolExecutor | None = None,
    ):
        self._costs = (
            report.calibration
            if report.requires_continuation
            and type(world_size) is int
            and world_size == 1
            else ()
        )
        self._workers = workers
        self._gate = threading.Lock()
        self._busy = threading.Lock()
        self._epoch = 0

    def cancel(self) -> None:
        """Fence the current operation before releasing or replacing its blocks."""
        with self._gate:
            self._epoch += 1

    def try_restore(
        self,
        expected: Boundary,
        checkpoint: Checkpoint,
        retained: frozenset[Component],
        reserve: Callable[[], AbstractContextManager[Reservation]],
        *,
        queue_us: int = 0,
    ) -> bool:
        """Try one verified single-rank hit. Return False for a safe miss.

        The caller derives expected state from a trusted index and the active
        request. Hold the engine's block-table lock across reserve and release.
        Context exit must discard uncommitted state. Unexpected engine failures
        propagate to prevent reuse after a failed cleanup.
        """
        if (
            not self._costs
            or expected != checkpoint.boundary
            or not retained
            or not retained < set(expected.components)
            or any(part.rank != 0 for part in expected.components)
            or len(expected.components) != len(checkpoint.fingerprints)
        ):
            return False
        with self._gate:
            if not self._busy.acquire(blocking=False):
                return False
            epoch = self._epoch
        entered = False
        try:
            if not _meets_profile(self._costs, checkpoint, retained, queue_us):
                return False
            needed = set(expected.components) - retained
            with reserve() as transaction:
                entered = True
                try:
                    raw, live = transaction.read()
                    live = dict(live)
                    if live.keys() != retained:
                        return False
                    payload = checkpoint.restore_missing(
                        expected, raw, pinned=live, workers=self._workers
                    )
                    checked = dict(transaction.stage(payload))
                    if checked.keys() != needed or any(
                        checked[p].cast("B").tobytes() != data
                        for p, data in payload.items()
                    ):
                        return False
                except (OSError, RestoreMiss):
                    return False
                with self._gate:
                    if epoch != self._epoch:
                        return False
                    transaction.publish()
                return True
        except RestoreMiss:
            if entered:
                raise
            return False
        finally:
            self._busy.release()


class BlockReservation:
    """Reserve vLLM blocks for a synchronous restore before local lookup.

    Use one instance per attempt on the pool's owning scheduler thread.
    The caller must exclude other users of the pool, including reset, and
    supply the current request, retained blocks and required group ranges.
    Each range is (first token, block size), ending at the common hit.
    The writer must finish all device operations before it returns or raises.
    No published block may be used until the reservation has been released.
    """

    def __init__(
        self,
        pool: Any,
        request: Any,
        tokens: int,
        live: list[Any],
        ranges: Mapping[int, tuple[int, int]],
        reader: Callable[
            [], tuple[Mapping[bytes, bytes], Mapping[Component, memoryview]]
        ],
        writer: Callable[
            [Mapping[Component, bytes], Mapping[int, list[Any]]],
            Mapping[Component, memoryview],
        ],
    ) -> None:
        if not live or len({block.block_id for block in live}) != len(live):
            raise ValueError("Expected distinct live blocks")
        self._pool = pool
        self._request = request
        self._keys = tuple(request.block_hashes)
        self._tokens = tokens
        self._live = list(live)
        self._hashes = tuple(b.block_hash for b in live)
        self._ranges = dict(ranges)
        if not ranges or any(
            not 0 <= start < tokens or size <= 0 or start % size or tokens % size
            for start, size in self._ranges.values()
        ):
            raise ValueError("Invalid restore block range")
        self._reader = reader
        self._writer = writer
        self._blocks: dict[int, list[Any]] = {}
        self._done = False
        self._used = False

    @contextmanager
    def reserve(self) -> Iterator["BlockReservation"]:
        """Pin the retained blocks and roll back any failed group publication."""
        if self._used:
            raise RuntimeError("Reservation already consumed")
        self._used = True
        if getattr(self._pool, "enable_kv_cache_events", False):
            raise RestoreMiss("Cannot retract externally published events")
        if not self._keys or tuple(self._request.block_hashes) != self._keys:
            raise RestoreMiss("Request changed before reservation")
        if any(
            h is None or b.block_hash != h or b.ref_cnt
            for b, h in zip(self._live, self._hashes, strict=True)
        ):
            raise RestoreMiss("Resident block is stale or busy")
        self._pool.touch(self._live)
        try:
            n = sum(
                (self._tokens - start) // size for start, size in self._ranges.values()
            )
            if n > self._pool.get_num_free_blocks():
                raise RestoreMiss("Insufficient staging blocks")
            blocks = self._pool.get_new_blocks(n)
            try:
                offset = 0
                for gid, (start, size) in self._ranges.items():
                    end = offset + (self._tokens - start) // size
                    self._blocks[gid] = blocks[offset:end]
                    offset = end
                yield self
            finally:
                if not self._done:
                    self._pool.evict_blocks({b.block_id for b in blocks})
                self._pool.free_blocks(blocks)
                self._blocks.clear()
        finally:
            self._pool.free_blocks(self._live)

    def read(self) -> tuple[Mapping[bytes, bytes], Mapping[Component, memoryview]]:
        """Snapshot the pinned groups while fetching the others."""
        return self._reader()

    def stage(
        self, payload: Mapping[Component, bytes]
    ) -> Mapping[Component, memoryview]:
        """Write into reserved blocks and return completed readbacks."""
        return self._writer(payload, self._blocks)

    def publish(self) -> None:
        """Index every staged group under the original request hashes."""
        if not self._blocks or self._done:
            raise RuntimeError("No pending publication")
        if tuple(self._request.block_hashes) != self._keys:
            raise RuntimeError("Request changed during reservation")
        for gid, (start, size) in self._ranges.items():
            skip = start // size
            self._pool.cache_full_blocks(
                self._request,
                [self._pool.null_block] * skip + self._blocks[gid],
                skip,
                self._tokens // size,
                size,
                gid,
            )
        self._done = True


def resolve_lookup(
    manager: Any,
    restored: bool,
    lookup: Callable[[], tuple[Any, int, int]],
) -> tuple[Any, int, int]:
    """Finish a selected restore on the vLLM three-field local lookup API.

    A zero common hit can still carry a nonzero sparse checkpoint boundary.
    On a rejected hybrid restore, bypass that lookup entirely so scheduling
    matches a cold prefill. Never invoke this for an unrelated request.
    """
    if not restored:
        return manager.empty_kv_cache_blocks, 0, 0
    return lookup()


@dataclass(frozen=True)
class _Plan:
    expected: Boundary
    checkpoint: Checkpoint
    retained: frozenset[Component]
    reserve: Callable[[], AbstractContextManager[Reservation]]
    queue_us: int = 0


@contextmanager
def _bind_lookup(
    manager: Any,
    report: PIAReport,
    select: Callable[[Any], _Plan | None],
    *,
    world_size: int,
) -> Iterator[AdaptiveRestore]:
    """Bind one scheduler thread and restore its lookup on exit.

    Only selected, eligible requests may stage. Return a cold tuple for
    an inexact or rejected restore or a selector raising RestoreMiss.
    Never bind a parallel or nested owner.
    """
    if type(world_size) is not int or world_size != 1:
        raise ValueError("Require an exclusive single-rank scheduler")
    original = manager.get_computed_blocks
    if getattr(original, "_continuation_owner", False):
        raise RuntimeError("Scheduler already bound")
    overridden = "get_computed_blocks" in vars(manager)
    owner = threading.current_thread()
    connector = AdaptiveRestore(report, world_size=world_size)

    def lookup(
        request: Any, max_cache_hit_length: int | None = None
    ) -> tuple[Any, int, int]:
        if threading.current_thread() is not owner:
            raise RuntimeError("Lookup outside scheduler thread")
        if not manager.prefix_cache_lookup_enabled(request):
            return original(request, max_cache_hit_length)
        try:
            plan = select(request)
        except RestoreMiss:
            return manager.empty_kv_cache_blocks, 0, 0
        if plan is None:
            return original(request, max_cache_hit_length)
        limit = request.get_max_cache_hit_length()
        if max_cache_hit_length is not None:
            limit = min(limit, max_cache_hit_length)
        hit = plan.expected.tokens
        restored = hit <= limit and connector.try_restore(
            plan.expected,
            plan.checkpoint,
            plan.retained,
            plan.reserve,
            queue_us=plan.queue_us,
        )
        blocks, tokens, boundary = resolve_lookup(
            manager, restored, lambda: original(request, hit)
        )
        if tokens != hit:
            return manager.empty_kv_cache_blocks, 0, 0
        return blocks, tokens, boundary

    vars(lookup)["_continuation_owner"] = True
    manager.get_computed_blocks = lookup
    try:
        yield connector
    finally:
        connector.cancel()
        if overridden:
            manager.get_computed_blocks = original
        else:
            del manager.get_computed_blocks
