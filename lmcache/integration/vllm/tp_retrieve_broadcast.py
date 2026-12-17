# SPDX-License-Identifier: Apache-2.0
"""Copy retrieved KV from one tensor-parallel rank to the ranks that replicate it.

For MLA models every TP rank holds the same KV, so the server keeps one copy
of each KV object per TP group (``EngineGroupInfo.tp_replicas``) and one H2D
copy per TP group is enough on a retrieve as well. With the broadcast enabled,
TP rank 0 of a server's tensor-parallel group (the *root*) sends the normal
RETRIEVE, whose response arrives once the server's H2D copy has landed on the
root. Every other rank (a *peer*) sends a lock-only RETRIEVE
(``RetrieveMode.LOCK_ONLY``): no host read and no H2D, only the release of
the read locks that its lookup reserved.

Both kinds of rank then meet in :meth:`TPRetrieveBroadcast.drain`, which the
worker adapter runs at the start of ``get_finished`` on every rank: the root
reports the state of its retrieves and broadcasts the KV of the finished ones.
vLLM calls ``get_finished`` once per engine step, whether or not the step runs
a forward pass, so every rank takes part in the same broadcasts and reports a
retrieve in the step that resolved it. Loads are asynchronous, so the engine
runs a request's forward only after its worker reported the load, which
happens no earlier than the drain that filled the blocks.

The broadcast runs on a communication group of its own rather than on vLLM's
tensor-parallel group: the ranks are the same, but the group has a separate
communicator. vLLM issues the collectives of the model on the tensor-parallel
group's communicator, inside CUDA graphs as well, and a communicator requires
the same order of collectives on every rank. A broadcast issued between two
steps on that communicator could therefore meet a collective that another
rank replays from a graph, and the two ranks would wait for each other. The
worker adapter creates the dedicated group with :func:`create_broadcast_group`
when the KV caches are registered.

A drain runs in every engine step while the ranks hold a retrieve. It
exchanges its header through device tensors, so a peer synchronizes its host
thread with the device twice per drain. The worker adapter enables the
broadcast only for layouts whose KV groups are all replicated plain
full-attention KV.
"""

# Standard
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Protocol
import math
import threading
import zlib

# Third Party
import torch

# First Party
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.common.logging import init_logger
from lmcache.v1.transport.errors import REQUEST_FAILURES
from lmcache.v1.transport.futures import MessagingFuture

logger = init_logger(__name__)

_Unit = tuple[int, torch.Tensor, int]
"""One broadcast unit: a layer, block IDs on the KV device, and a byte count."""

_MAX_SLICE_BYTES = 64 * 1024 * 1024
"""Largest block-row slice exchanged per broadcast."""

_PRELUDE_FIELDS = 3
"""Values broadcast before the rest of a drain's header."""

_ENTRY_FIELDS = 3
"""Header values broadcast per retrieve: status, request ID CRC, unit count."""

_PENDING = 0
"""The root's retrieve has not finished copying its KV."""

_READY = 1
"""The root's retrieve finished copying its KV."""

_FAILED = 2
"""The root's retrieve failed."""

_RESULT_TIMEOUT = 60.0
"""Seconds to wait for the response of a retrieve that is complete."""


class BroadcastGroup(Protocol):
    """The dedicated communication group over which the broadcast runs."""

    @property
    def world_size(self) -> int:
        """Number of ranks in the group."""
        ...

    def broadcast(self, input_: torch.Tensor, src: int = 0) -> torch.Tensor:
        """Copy ``input_`` from local rank ``src`` into every rank, in place.

        Non-source ranks pass a tensor of the source's shape and dtype on the
        group's device; its contents are overwritten.
        """
        ...


class _SiblingGroup:
    """The ranks of vLLM's tensor-parallel group on a communicator of their own.

    vLLM keeps the collectives of the model on the communicator of the
    tensor-parallel group. A process group with the same ranks but another
    communicator lets the broadcast run between two steps without taking part
    in the order of those collectives.
    """

    def __init__(
        self, ranks: Sequence[int], group: "torch.distributed.ProcessGroup"
    ) -> None:
        self._ranks = list(ranks)
        self._group = group

    @property
    def world_size(self) -> int:
        return len(self._ranks)

    def broadcast(self, input_: torch.Tensor, src: int = 0) -> torch.Tensor:
        # torch.distributed names the source rank of a broadcast by its global
        # rank, whatever group the broadcast runs on.
        torch.distributed.broadcast(input_, src=self._ranks[src], group=self._group)
        return input_


def create_broadcast_group() -> BroadcastGroup | None:
    """Create the dedicated communication group of the TP retrieve broadcast.

    The group has the ranks of vLLM's tensor-parallel group and a communicator
    of its own. Creating a process group is a collective call over the whole
    engine: every rank has to call this function, in the same order as its
    other process group creations.

    Returns:
        The group, or ``None`` when vLLM is not installed or its distributed
        state has not been initialized.
    """
    try:
        # Third Party
        from vllm.distributed import get_tp_group
    except ImportError:
        return None
    try:
        tp_group = get_tp_group()
    except AssertionError:
        return None
    return _SiblingGroup(
        tp_group.ranks,
        tp_group.make_sibling_device_group(group_desc="lmcache_tp_retrieve_broadcast"),
    )


def tp_broadcast_layout_issue(
    kv_caches: Sequence[torch.Tensor],
    engine_group_infos: Sequence[EngineGroupInfo],
) -> str | None:
    """Return why the broadcast cannot address these KV tensors, else ``None``.

    The broadcast copies whole block rows of a group with the layout of the
    group's first layer, so every layer of a group must share that layout.

    Args:
        kv_caches: The registered KV tensors, indexed by layer.
        engine_group_infos: The registered LMCache KV groups, in protocol order.

    Returns:
        A human-readable reason, or ``None`` when every group names registered
        tensors of at least three dimensions with non-empty block rows, all
        layers of a group share one layout, and a group that declares its block
        size matches the tensors.
    """
    if not engine_group_infos:
        return "no engine group metadata"
    for group in engine_group_infos:
        if not group.layer_indices:
            return f"engine group {group.engine_group_id} has no layers"
        first: torch.Tensor | None = None
        for layer in group.layer_indices:
            if layer < 0 or layer >= len(kv_caches):
                return f"layer {layer} is outside the registered KV caches"
            tensor = kv_caches[layer]
            if tensor.dim() < 3:
                return f"KV tensor {layer} has {tensor.dim()} dimensions"
            if math.prod(tensor.shape[1:]) == 0:
                return f"KV tensor {layer} has empty block rows"
            if group.tokens_per_block > 0 and tensor.shape[1] != group.tokens_per_block:
                return f"KV tensor {layer} has {tensor.shape[1]} tokens per block"
            if first is None:
                first = tensor
            elif tensor.shape[1:] != first.shape[1:] or tensor.dtype != first.dtype:
                return f"KV tensors {first.shape} and {tensor.shape} differ in layout"
    return None


@dataclass(frozen=True)
class ResolvedRetrieve:
    """Outcome of a retrieve that the broadcast resolved on this rank."""

    request_id: str
    """The request whose KV was retrieved."""

    ok: bool
    """Whether this rank holds the retrieved KV."""

    error_block_ids: list[int]
    """Blocks the engine must invalidate when ``ok`` is false."""


@dataclass
class _PendingRetrieve:
    """A retrieve registered on this rank and not resolved yet."""

    request_id: str
    block_ids_per_group: list[list[int]]
    skip_first_n_tokens: int
    error_block_ids: list[int]
    crc: int
    """CRC of the request ID, which pairs a peer's retrieve with the root's."""

    future: MessagingFuture[bool] | None = None
    """The root: the RETRIEVE that copies the KV. A peer: its lock-only
    RETRIEVE, ``None`` when it could not be submitted."""


class TPRetrieveBroadcast:
    """Per-rank state of the TP retrieve broadcast.

    The worker adapter registers every retrieve with :meth:`add` on each rank
    before submitting it, so the root and its peers hold the same retrieves
    and reach :meth:`drain` with the same schedule.
    """

    def __init__(
        self,
        group: BroadcastGroup,
        kv_caches: Sequence[torch.Tensor],
        engine_group_infos: Sequence[EngineGroupInfo],
        *,
        is_root: bool,
        max_slice_bytes: int = _MAX_SLICE_BYTES,
    ) -> None:
        """Store the KV layout this rank's broadcast works on.

        Args:
            group: The broadcast's dedicated communication group, whose ranks
                are those of vLLM's tensor-parallel group. Its local rank 0
                must be the root.
            kv_caches: The registered KV tensors, indexed by layer.
            engine_group_infos: The registered LMCache KV groups, in protocol
                order.
            is_root: Whether this rank sends the RETRIEVE that copies the KV.
            max_slice_bytes: Largest block-row slice exchanged per broadcast.

        Raises:
            ValueError: If :func:`tp_broadcast_layout_issue` reports a problem.
        """
        issue = tp_broadcast_layout_issue(kv_caches, engine_group_infos)
        if issue is not None:
            raise ValueError(issue)
        self._group = group
        self._layers = list(kv_caches)
        self._engine_group_infos = tuple(engine_group_infos)
        self._is_root = is_root
        self._max_slice_bytes = max_slice_bytes
        self._device = self._layers[self._engine_group_infos[0].layer_indices[0]].device
        self._lock = threading.Lock()
        # Guarded by ``_lock``. vLLM registers retrieves and calls
        # ``get_finished``, which drains the broadcast, on the thread that
        # runs the model. Its optional polling path would call
        # ``get_finished`` from a background thread instead, so the state
        # that both paths touch stays behind the lock.
        self._pending: dict[str, _PendingRetrieve] = {}
        self._finished: list[ResolvedRetrieve] = []
        self._active = False

    @property
    def is_root(self) -> bool:
        """Whether this rank sends the RETRIEVE that copies the KV."""
        return self._is_root

    def holds(self, request_id: str) -> bool:
        """Whether the broadcast, rather than ``retrieve_futures``, reports a retrieve.

        Args:
            request_id: The request to look up.

        Returns:
            ``True`` while the retrieve waits for a drain or for the worker
            adapter to collect its outcome.
        """
        with self._lock:
            if request_id in self._pending:
                return True
            return any(item.request_id == request_id for item in self._finished)

    def add(
        self,
        request_id: str,
        block_ids_per_group: list[list[int]],
        skip_first_n_tokens: int,
        error_block_ids: list[int],
    ) -> None:
        """Register a retrieve that this rank is about to submit.

        Every rank of the tensor-parallel group must call this for the same
        retrieves before draining again. A retrieve registered twice replaces
        its earlier registration.

        Args:
            request_id: The request whose KV is retrieved.
            block_ids_per_group: Destination block IDs per LMCache KV group,
                in protocol order.
            skip_first_n_tokens: Tokens at the start of the range that the
                engine already holds; their blocks stay untouched.
            error_block_ids: Blocks to report when the retrieve fails.

        Raises:
            ValueError: If ``block_ids_per_group`` does not have one list per
                KV group or names a negative block ID.
        """
        entry = _PendingRetrieve(
            request_id=request_id,
            block_ids_per_group=block_ids_per_group,
            skip_first_n_tokens=skip_first_n_tokens,
            error_block_ids=list(error_block_ids),
            crc=zlib.crc32(request_id.encode()),
        )
        # Fail here, on every rank alike, rather than in the middle of a drain.
        for group, block_ids in zip(
            self._engine_group_infos, block_ids_per_group, strict=True
        ):
            self._skip(entry, group, block_ids)
        with self._lock:
            self._pending[request_id] = entry
            self._active = True

    def attach_future(
        self, request_id: str, future: MessagingFuture[bool] | None
    ) -> None:
        """Record the future of a registered retrieve's request.

        Args:
            request_id: The request registered with :meth:`add`.
            future: The future that the RETRIEVE returned. ``None`` when the
                request was not sent.
        """
        with self._lock:
            entry = self._pending.get(request_id)
            if entry is None:
                logger.warning(
                    "Retrieve of request_id=%s was not registered before its "
                    "future was attached",
                    request_id,
                )
                return
            entry.future = future

    def drain(self, root_healthy: bool) -> None:
        """Exchange the KV of every retrieve whose copy finished on the root.

        The worker adapter calls this once per engine step on every rank of the
        tensor-parallel group. It does nothing until a retrieve is registered
        on this rank, and again once the root has resolved all of them.

        Args:
            root_healthy: On the root, whether its worker adapter is healthy.
                An unhealthy root stops waiting for retrieves that have not
                completed. Peers pass their own state; the root decides.

        Raises:
            Exception: Whatever the communication group raises, which leaves
                the group unusable like any failed collective.
        """
        with self._lock:
            if not self._active:
                return
            entries = list(self._pending.values())
        if self._is_root:
            self._drain_root(entries, root_healthy)
        else:
            self._drain_peer()

    def take_finished(self) -> list[ResolvedRetrieve]:
        """Return the retrieves resolved since the last call and forget them."""
        with self._lock:
            finished = self._finished
            self._finished = []
            return finished

    def _drain_root(self, entries: list[_PendingRetrieve], root_healthy: bool) -> None:
        """Broadcast the state of the root's retrieves and the KV of the ready ones.

        Args:
            entries: The root's pending retrieves, oldest first.
            root_healthy: Whether the root's worker adapter is healthy.
        """
        statuses: list[int] = []
        retrieves: list[tuple[_PendingRetrieve, list[_Unit]]] = []
        for entry in entries:
            status = self._root_status(entry, root_healthy)
            statuses.append(status)
            retrieves.append(
                (entry, list(self._plan_units(entry)) if status == _READY else [])
            )
        unit_sizes = [[nbytes for _, _, nbytes in units] for _, units in retrieves]
        last = int(all(status != _PENDING for status in statuses))
        prelude = torch.tensor(
            [len(entries), last, sum(len(sizes) for sizes in unit_sizes)],
            dtype=torch.int64,
            device=self._device,
        )
        self._group.broadcast(prelude, src=0)
        header = torch.tensor(
            [
                *statuses,
                *(entry.crc for entry in entries),
                *(len(sizes) for sizes in unit_sizes),
                *(size for sizes in unit_sizes for size in sizes),
            ],
            dtype=torch.int64,
            device=self._device,
        )
        self._group.broadcast(header, src=0)
        for _, units in retrieves:
            for layer, idx, _ in units:
                payload = (
                    self._layers[layer]
                    .index_select(0, idx)
                    .reshape(-1)
                    .view(torch.uint8)
                )
                self._group.broadcast(payload, src=0)
        with self._lock:
            for entry, status in zip(entries, statuses, strict=True):
                if status == _PENDING:
                    continue
                del self._pending[entry.request_id]
                self._finished.append(
                    ResolvedRetrieve(
                        entry.request_id, status == _READY, entry.error_block_ids
                    )
                )
            if not self._pending:
                self._active = False

    def _drain_peer(self) -> None:
        """Receive the root's header, then its KV into this rank's blocks."""
        prelude = torch.empty(_PRELUDE_FIELDS, dtype=torch.int64, device=self._device)
        self._group.broadcast(prelude, src=0)
        n_entries, last, n_units = prelude.tolist()
        header = torch.empty(
            _ENTRY_FIELDS * n_entries + n_units, dtype=torch.int64, device=self._device
        )
        self._group.broadcast(header, src=0)
        values = header.tolist()
        statuses = values[:n_entries]
        counts = values[2 * n_entries : _ENTRY_FIELDS * n_entries]
        sizes = values[_ENTRY_FIELDS * n_entries :]
        matches = self._match(statuses, values[n_entries : 2 * n_entries])

        outcomes: list[ResolvedRetrieve] = []
        scratch: torch.Tensor | None = None
        offset = 0
        for status, count, match in zip(statuses, counts, matches, strict=True):
            unit_sizes = sizes[offset : offset + count]
            offset += count
            units = (
                list(self._plan_units(match))
                if status == _READY and match is not None
                else []
            )
            # This rank's KV comes from the root's copy, so the retrieve
            # succeeds as soon as the root's KV fits this rank's blocks.
            ok = status == _READY and [nbytes for _, _, nbytes in units] == unit_sizes
            if ok:
                for (layer, idx, _), nbytes in zip(units, unit_sizes, strict=True):
                    leaf = self._layers[layer]
                    buffer = torch.empty(nbytes, dtype=torch.uint8, device=leaf.device)
                    self._group.broadcast(buffer, src=0)
                    leaf.index_copy_(
                        0,
                        idx,
                        buffer.view(leaf.dtype).view(idx.shape[0], *leaf.shape[1:]),
                    )
            else:
                for nbytes in unit_sizes:
                    if scratch is None or scratch.numel() < nbytes:
                        scratch = torch.empty(
                            nbytes, dtype=torch.uint8, device=self._device
                        )
                    self._group.broadcast(scratch[:nbytes], src=0)
            if match is not None:
                self._warn_locks_held(match)
                outcomes.append(
                    ResolvedRetrieve(match.request_id, ok, match.error_block_ids)
                )
        with self._lock:
            self._finished.extend(outcomes)
            if last:
                # The root resolved everything it held. What this rank still
                # holds was never answered and is reported as failed.
                self._active = False
                for entry in self._pending.values():
                    self._finished.append(
                        ResolvedRetrieve(entry.request_id, False, entry.error_block_ids)
                    )
                self._pending.clear()

    def _match(
        self, statuses: Sequence[int], crcs: Sequence[int]
    ) -> list[_PendingRetrieve | None]:
        """Pair the root's resolved retrieves with this rank's pending ones.

        Args:
            statuses: The root's status of each of its retrieves.
            crcs: The CRC of each of the root's request IDs.

        Returns:
            One item per root retrieve: this rank's retrieve with the same
            request ID, removed from the pending ones, or ``None`` when the
            root's retrieve is still pending or this rank holds no match.
        """
        matches: list[_PendingRetrieve | None] = []
        with self._lock:
            for status, crc in zip(statuses, crcs, strict=True):
                matches.append(None if status == _PENDING else self._pop_match(crc))
        return matches

    def _pop_match(self, crc: int) -> _PendingRetrieve | None:
        """Remove and return this rank's pending retrieve with CRC ``crc``."""
        request_id = next(
            (key for key, entry in self._pending.items() if entry.crc == crc), None
        )
        if request_id is None:
            return None
        return self._pending.pop(request_id)

    def _warn_locks_held(self, entry: _PendingRetrieve) -> None:
        """Log a lock-only retrieve that kept its read locks, when known to."""
        # A response that has not arrived yet says nothing, and waiting for it
        # would stall every rank of the group.
        future = entry.future
        try:
            held = future is None or (
                future.query() and not future.result(timeout=_RESULT_TIMEOUT)
            )
        except REQUEST_FAILURES:
            held = True
        if held:
            logger.warning(
                "The lookup of request_id=%s keeps its read locks on the LMCache "
                "server",
                entry.request_id,
            )

    def _root_status(self, entry: _PendingRetrieve, root_healthy: bool) -> int:
        """Return the state on this rank of the retrieve that copies ``entry``'s KV."""
        future = entry.future
        if future is None:
            return _FAILED
        try:
            if not future.query():
                return _PENDING if root_healthy else _FAILED
            return _READY if future.result(timeout=_RESULT_TIMEOUT) else _FAILED
        except REQUEST_FAILURES as exc:
            logger.warning(
                "Retrieve of request_id=%s failed on the broadcast root: %s",
                entry.request_id,
                exc,
            )
            return _FAILED

    def _plan_units(self, entry: _PendingRetrieve) -> Iterator[_Unit]:
        """Yield every unit that fills ``entry``'s blocks on this rank.

        A unit is one slice of at most ``max_slice_bytes`` of block rows of one
        layer, in group order, row order, then layer order.
        """
        for group, block_ids in zip(
            self._engine_group_infos, entry.block_ids_per_group, strict=True
        ):
            block_ids = self._skip(entry, group, block_ids)
            if not block_ids:
                continue
            first = self._layers[group.layer_indices[0]]
            row_bytes = math.prod(first.shape[1:]) * first.element_size()
            rows_per_slice = max(1, self._max_slice_bytes // row_bytes)
            ids = torch.tensor(block_ids, dtype=torch.int64, device=first.device)
            for row_start in range(0, ids.shape[0], rows_per_slice):
                rows = min(rows_per_slice, ids.shape[0] - row_start)
                idx = ids[row_start : row_start + rows]
                for layer in group.layer_indices:
                    yield layer, idx, rows * row_bytes

    def _skip(
        self, entry: _PendingRetrieve, group: EngineGroupInfo, block_ids: list[int]
    ) -> list[int]:
        """Return the block IDs of ``group`` that the retrieve fills.

        The block holding the first token after the skipped range is copied
        whole: its skipped part already holds the same KV on every rank.

        Raises:
            ValueError: If ``block_ids`` names a negative block ID.
        """
        if not block_ids:
            return []
        if min(block_ids) < 0:
            raise ValueError(
                f"Retrieve of request_id={entry.request_id} names a negative block ID"
            )
        tokens_per_block = (
            group.tokens_per_block or self._layers[group.layer_indices[0]].shape[1]
        )
        return block_ids[entry.skip_first_n_tokens // tokens_per_block :]
