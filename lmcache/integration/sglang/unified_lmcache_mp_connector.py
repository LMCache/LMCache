# SPDX-License-Identifier: Apache-2.0
"""LMCache multiprocess connector used by SGLang's unified radix cache.

This module deliberately talks to LMCache's engine-neutral MP protocol.  It
does not use LMCache's legacy SGLang integration and it never constructs an
in-process LMCache engine.  The registered SGLang GPU KV tensors remain owned
by SGLang; the selected transfer context moves their KV data.
"""

# Future
from __future__ import annotations

# Standard
from collections import deque
from concurrent.futures import Future
from math import lcm
from typing import TYPE_CHECKING, Any, Optional, Sequence
import hashlib
import json
import logging
import threading
import uuid

# Third Party
import torch
import torch.distributed as dist

# First Party
from lmcache.integration.sglang.lmcache_mp_metadata import (
    LMCacheLoadOperation,
    LMCacheLookupOperation,
    LMCacheStoreOperation,
    SGLangKVComponentGroup,
)
from lmcache.v1.client.heartbeat import HeartbeatThread, probe_worker_registration
from lmcache.v1.client.worker_transfer import EngineDrivenTransferContext
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.engine_dtype import (
    KV_DTYPE_TAG_NAME,
    kv_dtype_tag_code,
)
from lmcache.v1.common.token_codec import TOKEN_STRIDE, pack_token_ids

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.client.worker_transfer import TransferContext
    from lmcache.v1.transport.futures import MessagingFuture

logger = logging.getLogger(__name__)

_DEFAULT_MQ_TIMEOUT_SECONDS = 300.0
_DEFAULT_HEARTBEAT_INTERVAL_SECONDS = 10.0


def pack_token_prefix(token_ids: Sequence[int], end: int) -> bytes:
    """Encode a token prefix for the SGLang connector's lookup and store APIs.

    Args:
        token_ids: The token IDs backing the prefix.
        end: Exclusive token index, using Python slice semantics.

    Returns:
        The packed token prefix accepted by the SGLang connector.

    Raises:
        OverflowError: If a selected token ID does not fit in the wire format.
    """
    return pack_token_ids(token_ids, end=end)


def _token_count(token_ids: Sequence[int] | bytes) -> int:
    """Count tokens in an unpacked sequence or a packed prefix.

    Args:
        token_ids: Token IDs or their big-endian uint32 wire representation.

    Returns:
        The number of tokens in the prefix.

    Raises:
        ValueError: If a packed buffer ends with an incomplete token.
    """
    if isinstance(token_ids, bytes):
        count, remainder = divmod(len(token_ids), TOKEN_STRIDE)
        if remainder:
            raise ValueError("Packed SGLang tokens must contain whole uint32 words")
        return count
    return len(token_ids)


_Transfer = LMCacheLoadOperation | LMCacheStoreOperation


class _PPProgress:
    """Keep synchronous PP rendezvous off SGLang's output relay path.

    The scheduler calls two completion polls per turn (load, store). Keep
    their votes in order and only consume votes older than the pipeline.
    PP0 sends admission decisions downstream without waiting for a reply.
    """

    def __init__(self, group: dist.ProcessGroup, rank: int, window: int):
        self.rank = rank
        self.window = window
        self.ranks = dist.get_process_group_ranks(group)
        if window < len(self.ranks) or self.ranks[rank] != dist.get_rank():
            raise ValueError("Invalid LMCache pipeline window or PP rank order")
        self.group = dist.new_group(
            ranks=self.ranks, backend="gloo", use_local_synchronization=True
        )
        self.sends: deque[list[tuple[Any, torch.Tensor]]] = deque([[]])
        self.pending: list[tuple[int, Future[int]]] = []
        self.votes: deque[
            tuple[Any, torch.Tensor, list[_Transfer], list[tuple[int, Future[int]]]]
        ] = deque()

    def forward(self, tensor: torch.Tensor) -> None:
        """Relay one decision on a separate Gloo group, keeping send buffers alive."""
        if self.rank:
            dist.recv(tensor, src=self.ranks[self.rank - 1], group=self.group)
        if self.rank + 1 < len(self.ranks):
            data = tensor.clone()
            work = dist.isend(data, dst=self.ranks[self.rank + 1], group=self.group)
            self.sends[-1].append((work, data))

    def poll(self, values: torch.Tensor, operations: list[_Transfer]) -> bool:
        """Publish local votes. Return whether an earlier poll saw a reconnect."""
        while len(self.sends) > 2 * self.window:
            for send, _ in self.sends.popleft():
                send.wait()
        self.sends.append([])
        reset = False
        if len(self.votes) >= 2 * self.window:
            work, previous, snapshot, decisions = self.votes.popleft()
            work.wait()
            keep, *states = previous.tolist()
            reset = not keep
            for (_, decision), value in zip(
                decisions, states[len(snapshot) :], strict=True
            ):
                decision.set_result(value)
            for operation, state in zip(snapshot, states[: len(snapshot)], strict=True):
                if state and operation.pp_success is None:
                    operation.pp_success = state == 2
        work = dist.all_reduce(
            values, op=dist.ReduceOp.MIN, group=self.group, async_op=True
        )
        self.votes.append((work, values, operations, self.pending))
        self.pending = []
        return reset


class _ImmediateFuture:
    """Minimal future used to preserve TP operation order on local failure."""

    def __init__(self, result: bool) -> None:
        self._result = result

    def query(self) -> bool:
        return True

    def result(self, timeout: Optional[float] = None) -> bool:
        del timeout
        return self._result

    def wait_on_stream(self, stream: Any, timeout: Optional[float] = None) -> bool:
        del stream
        return self.result(timeout)

    def retain_reference(self, value: object) -> None:
        del value


#: Identity tags are capped at 256 characters; a longer list is digested.
_MAX_DTYPE_TAG_LEN = 256
_DTYPE_TAG_DIGEST_PREFIX = "sha256:"


def _groups_kv_dtype_tag(groups: Sequence[Any]) -> str:
    """Return the per-group dtype signature for the identity tag.

    Groups are separated by ``;`` and tensors by ``,`` in registration order.
    A signature over ``_MAX_DTYPE_TAG_LEN`` becomes its SHA-256 digest.
    """
    group_codes: list[list[str]] = [
        [kv_dtype_tag_code(tensor.dtype) for tensor in group.kv_tensors]
        for group in groups
    ]
    readable = ";".join(",".join(codes) for codes in group_codes)
    if len(readable) <= _MAX_DTYPE_TAG_LEN:
        return readable
    payload = json.dumps(group_codes, ensure_ascii=False, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return f"{_DTYPE_TAG_DIGEST_PREFIX}{digest}"


class UnifiedLMCacheMPConnector:
    """Asynchronous device-IPC connector to a standalone LMCache server."""

    _pp_progress: _PPProgress | None = None

    def __init__(
        self,
        *,
        config_file: Optional[str],
        model_config: Any,
        tp_size: int,
        tp_rank: int,
        tp_group: Optional[dist.ProcessGroup],
        pp_size: int = 1,
        pp_rank: int = 0,
        pp_group: Optional[dist.ProcessGroup] = None,
        page_size: int,
        token_to_kv_pool_allocator: Any,
        req_to_token_pool: Any,
        tree_components: tuple[Any, ...],
        mamba_component: Any,
        sliding_window_size: Optional[int],
    ) -> None:
        try:
            # First Party
            from lmcache.v1.client.client_config import load_mp_client_config
            from lmcache.v1.client.transport.factory import (
                RequestClientFactory,
            )
        except ImportError as exc:
            raise ImportError(
                "LMCacheUnifiedRadixCache requires the `lmcache` package and "
                "a running LMCache multiprocess server."
            ) from exc

        # First Party
        from lmcache.integration.sglang.unified_kv_adapter import (
            SGLangUnifiedKVAdapter,
        )

        self._sglang_kv_adapter = SGLangUnifiedKVAdapter(
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            req_to_token_pool=req_to_token_pool,
            tree_components=tree_components,
            mamba_component=mamba_component,
            page_size=page_size,
            sliding_window_size=sliding_window_size,
        )
        kv_groups = self._sglang_kv_adapter.resolve_registered_groups()
        mla_enabled = self._sglang_kv_adapter.is_mla_enabled(model_config)

        if not kv_groups or any(not group.kv_tensors for group in kv_groups):
            raise ValueError("LMCache KV group registration cannot be empty")
        kv_tensors = [tensor for group in kv_groups for tensor in group.kv_tensors]
        if any(t.device != kv_tensors[0].device for t in kv_tensors):
            raise ValueError("All LMCache-registered KV tensors must share one device")
        if any(t.dim() < 2 for t in kv_tensors):
            raise NotImplementedError(
                "LMCache MP requires tensors with a leading block/slot axis"
            )
        if any(not tensor.is_contiguous() for tensor in kv_tensors):
            raise NotImplementedError(
                "LMCache MP currently requires contiguous SGLang NHD/MLA tensors"
            )

        resolved_groups: list[SGLangKVComponentGroup] = []
        for group in kv_groups:
            tokens_per_block = group.tokens_per_block or page_size
            slots_per_block = group.slots_per_block or page_size
            if tokens_per_block <= 0 or slots_per_block <= 0:
                raise ValueError(
                    f"LMCache group {group.name!r} has invalid block geometry: "
                    f"{tokens_per_block=}, {slots_per_block=}"
                )
            if tokens_per_block % slots_per_block:
                raise ValueError(
                    f"LMCache group {group.name!r} tokens_per_block "
                    f"{tokens_per_block} must be a multiple of slots_per_block "
                    f"{slots_per_block}"
                )
            tensor_rows_per_block = group.tensor_rows_per_block or (
                slots_per_block,
            ) * len(group.kv_tensors)
            if len(tensor_rows_per_block) != len(group.kv_tensors):
                raise ValueError(
                    f"LMCache group {group.name!r} has "
                    f"{len(group.kv_tensors)} tensors but "
                    f"{len(tensor_rows_per_block)} tensor row geometries"
                )
            for tensor, rows_per_block in zip(
                group.kv_tensors, tensor_rows_per_block, strict=True
            ):
                if rows_per_block <= 0 or tensor.shape[0] % rows_per_block:
                    raise ValueError(
                        f"LMCache group {group.name!r} tensor rows "
                        f"{tensor.shape[0]} are not divisible by "
                        f"tensor_rows_per_block={rows_per_block}"
                    )
            resolved_groups.append(
                SGLangKVComponentGroup(
                    name=group.name,
                    kv_tensors=group.kv_tensors,
                    sliding_window_size=group.sliding_window_size,
                    tokens_per_block=tokens_per_block,
                    slots_per_block=slots_per_block,
                    tensor_rows_per_block=tuple(tensor_rows_per_block),
                    recurrent_state=group.recurrent_state,
                )
            )

        self.mla_enabled = bool(mla_enabled)

        # Preserve token-native attention as [NB, BS, NH, HS] and token-native
        # MLA as [NB, BS, HS]. Page-native sidecars and recurrent state use an
        # explicit single-plane opaque view [NB, 1, 1, elements].
        wire_groups: list[SGLangKVComponentGroup] = []
        for group in resolved_groups:
            wire_tensors = tuple(
                self._to_wire_block_tensor(
                    tensor,
                    rows_per_block,
                    preserve_head_geometry=(
                        not self.mla_enabled
                        and not group.recurrent_state
                        and tensor.dim() == 3
                    ),
                    preserve_mla_geometry=(
                        self.mla_enabled
                        and not group.recurrent_state
                        and tensor.dim() == 3
                    ),
                )
                for tensor, rows_per_block in zip(
                    group.kv_tensors,
                    group.tensor_rows_per_block,
                    strict=True,
                )
            )
            wire_block_counts = {tensor.shape[0] for tensor in wire_tensors}
            if len(wire_block_counts) != 1:
                raise ValueError(
                    f"LMCache group {group.name!r} tensors expose different "
                    f"block counts: {sorted(wire_block_counts)}"
                )
            wire_groups.append(
                SGLangKVComponentGroup(
                    name=group.name,
                    kv_tensors=wire_tensors,
                    sliding_window_size=group.sliding_window_size,
                    tokens_per_block=group.tokens_per_block,
                    slots_per_block=group.slots_per_block,
                    tensor_rows_per_block=(1,) * len(group.kv_tensors),
                    recurrent_state=group.recurrent_state,
                )
            )
        kv_tensors = [tensor for group in wire_groups for tensor in group.kv_tensors]

        config = load_mp_client_config(config_file_path=config_file)
        if not config.mp_host:
            raise ValueError(
                "LMCache MP config must define mp_host; pass "
                "--lmcache-config-file or LMCACHE_CONFIG_FILE"
            )
        host = str(config.mp_host)
        if "://" not in host:
            host = f"grpc://{host}"
        self.server_url = f"{host.rstrip(':')}:{config.mp_port}"
        self._mq_timeout = float(
            config.get_extra_config_value(
                "lmcache.mp.mq_timeout", _DEFAULT_MQ_TIMEOUT_SECONDS
            )
        )
        self._heartbeat_interval = float(
            config.get_extra_config_value(
                "lmcache.mp.heartbeat_interval",
                _DEFAULT_HEARTBEAT_INTERVAL_SECONDS,
            )
        )
        self._mp_transfer_mode = config.get_extra_config_value(
            "lmcache.mp.mp_transfer_mode", None
        )
        self._client_minimum_chunk_size: int | None = config.get_extra_config_value(
            "lmcache.mp.chunk_size", None
        )

        self.model_name = model_config.model_path
        self._model_revision: str | None = model_config.revision
        (
            self.tp_size,
            self.tp_rank,
            self.pp_size,
            self.pp_rank,
            self.kv_world_size,
            self.kv_worker_id,
        ) = self._resolve_parallel_geometry(tp_size, tp_rank, pp_size, pp_rank)
        self.tp_group = tp_group
        self.pp_group = pp_group
        if self.tp_size > 1:
            if self.tp_group is None:
                raise ValueError("LMCache TP>1 requires a CPU TP process group")
            group_size = dist.get_world_size(group=self.tp_group)
            if group_size != self.tp_size:
                raise ValueError(
                    "LMCache MP TP synchronization group has the wrong size: "
                    f"got {group_size=}, expected {self.tp_size}"
                )
        if self.pp_size > 1:
            if self.pp_group is None:
                raise ValueError("LMCache PP>1 requires a CPU PP process group")
            group_size = dist.get_world_size(group=self.pp_group)
            if group_size != self.pp_size:
                raise ValueError(
                    "LMCache MP PP synchronization group has the wrong size: "
                    f"got {group_size=}, expected {self.pp_size}"
                )
        self._lookup_leader = self.tp_rank == 0 and self.pp_rank == 0
        self.page_size = int(page_size)
        self.device = kv_tensors[0].device
        self.instance_id = uuid.uuid4().int & ((1 << 63) - 1)
        self._kv_caches = {f"kv_{i}": tensor for i, tensor in enumerate(kv_tensors)}
        # One entry per registered group: groups can disagree on dtype.
        self._kv_dtype_tag = _groups_kv_dtype_tag(wire_groups)
        self._kv_groups = tuple(wire_groups)
        (
            self._engine_group_info_specs,
            self._kernel_group_to_engine_group,
        ) = self._build_engine_group_info_specs()
        # A pipeline stage can have no recurrent layers. Agree on the lookup
        # status tensor shape across the mesh when sharing the leader ID.
        lookup_config = torch.tensor(
            [
                self.instance_id if self.is_lookup_leader else 0,
                int(any(group.recurrent_state for group in self._kv_groups)),
            ],
            dtype=torch.int64,
            device="cpu",
        )
        self._parallel_all_reduce(lookup_config, dist.ReduceOp.MAX)
        leader_id, has_recurrent_groups = lookup_config.tolist()
        self._engine_id = f"sglang-{leader_id}"
        self._report_full_prefetch_hits = bool(has_recurrent_groups)
        self._req_client = RequestClientFactory.create(self.server_url)
        self._transfer_ctx: Optional["TransferContext"] = None
        self._transfer_ctx_lock = threading.Lock()
        self._registered = False
        self._is_kv_writer = True
        self._closed = False
        self._health_event = threading.Event()
        self._health_event.set()
        self._lookups: dict[str, LMCacheLookupOperation] = {}
        self._active_sessions: set[str] = set()
        self._store_submitted_tokens: dict[str, int] = {}
        self._control_futures: list[Any] = []
        self._heartbeat: Optional[HeartbeatThread] = None
        self._heartbeat_lock = threading.Lock()
        self._needs_store_progress_reset = False

        self.chunk_size = self._get_chunk_size()
        if self.chunk_size <= 0 or any(
            self.chunk_size % group.tokens_per_block for group in self._kv_groups
        ):
            raise ValueError(
                f"LMCache chunk size {self.chunk_size} must be a positive "
                "multiple of every SGLang group tokens_per_block"
            )
        # Engine-driven currently accepts one transfer group and needs its
        # physical block count. LMCache-driven derives per-group counts from
        # EngineGroupInfo and ignores this compatibility argument.
        self.blocks_in_chunk = self.chunk_size // self._kv_groups[0].tokens_per_block
        self.register_kv_cache()
        logger.info("UnifiedLMCacheMPConnector initialized succeed.")

    def enable_pp_progress(self, window: int) -> None:
        """Only enable when the cache adapter supports deferred load admission."""
        if self.pp_size > 1 and self._pp_progress is None:
            assert self.pp_group is not None
            self._pp_progress = _PPProgress(self.pp_group, self.pp_rank, window)

    def defer_pp_min(self, value: int) -> Future[int]:
        """Reduce a decision in the next poll without blocking the PP relay."""
        assert self._pp_progress is not None
        decision: Future[int] = Future()
        self._pp_progress.pending.append((value, decision))
        return decision

    @staticmethod
    def _resolve_parallel_geometry(
        tp_size: int, tp_rank: int, pp_size: int, pp_rank: int
    ) -> tuple[int, int, int, int, int, int]:
        tp_size = int(tp_size)
        tp_rank = int(tp_rank)
        pp_size = int(pp_size)
        pp_rank = int(pp_rank)
        if tp_size <= 0 or not 0 <= tp_rank < tp_size:
            raise ValueError(f"Invalid LMCache TP topology: {tp_size=}, {tp_rank=}")
        if pp_size <= 0 or not 0 <= pp_rank < pp_size:
            raise ValueError(f"Invalid LMCache PP topology: {pp_size=}, {pp_rank=}")
        return (
            tp_size,
            tp_rank,
            pp_size,
            pp_rank,
            tp_size * pp_size,
            pp_rank * tp_size + tp_rank,
        )

    @staticmethod
    def _to_wire_block_tensor(
        tensor: torch.Tensor,
        slots_per_block: int,
        *,
        preserve_head_geometry: bool = False,
        preserve_mla_geometry: bool = False,
    ) -> torch.Tensor:
        """Create a zero-copy block view for one SGLang component."""
        if tensor.shape[0] % slots_per_block:
            raise ValueError(
                f"Tensor rows {tensor.shape[0]} are not divisible by "
                f"slots_per_block={slots_per_block}"
            )
        num_blocks = tensor.shape[0] // slots_per_block
        if preserve_head_geometry:
            return tensor.view(num_blocks, slots_per_block, *tensor.shape[1:])
        if preserve_mla_geometry:
            return tensor.view(num_blocks, slots_per_block, -1)
        # TODO(chunxiaozheng): maybe we can optimize it?
        return tensor.view(num_blocks, 1, 1, -1)

    def _build_engine_group_info_specs(
        self,
    ) -> tuple[list[dict[str, Any]], tuple[int, ...]]:
        """Build kernel-group metadata while preserving component address spaces."""
        specs: list[dict[str, Any]] = []
        tensor_offset = 0
        for engine_group_id, group in enumerate(self._kv_groups):
            # LMCache creates one copy-kernel group per physical identity.
            buckets: dict[tuple[Any, ...], list[int]] = {}
            for local_idx, tensor in enumerate(group.kv_tensors):
                identity = (*tensor.shape[1:], tensor.dtype)
                buckets.setdefault(identity, []).append(tensor_offset + local_idx)
            for indices in buckets.values():
                specs.append(
                    {
                        "engine_group_id": engine_group_id,
                        "layer_indices": tuple(indices),
                        "tokens_per_block": group.tokens_per_block,
                        "sw_size_tokens": group.sliding_window_size,
                        "recurrent_state": group.recurrent_state,
                        # MLA latent KV is identical on every TP rank, so the
                        # server keeps one object per TP group of it; recurrent
                        # state is sharded and stays per rank.
                        "tp_replicas": (
                            self.tp_size
                            if self.mla_enabled and not group.recurrent_state
                            else 1
                        ),
                    }
                )
            tensor_offset += len(group.kv_tensors)
        return specs, tuple(spec["engine_group_id"] for spec in specs)

    def _get_chunk_size(self) -> int:
        server_minimum = self._req_client.get_chunk_size().result(
            timeout=self._mq_timeout
        )
        if server_minimum <= 0:
            raise ValueError(
                "LMCache server minimum chunk size must be positive, got "
                f"{server_minimum}"
            )
        client_minimum = self._client_minimum_chunk_size
        if client_minimum is not None and client_minimum <= 0:
            raise ValueError(
                "LMCache client minimum chunk size must be positive, got "
                f"{client_minimum}"
            )
        alignment = lcm(*(group.tokens_per_block for group in self._kv_groups))
        base = (
            server_minimum
            if client_minimum is None
            else max(server_minimum, client_minimum)
        )
        return ((base + alignment - 1) // alignment) * alignment

    @property
    def is_lookup_leader(self) -> bool:
        return self._lookup_leader

    @property
    def is_kv_writer(self) -> bool:
        """Whether this rank is the keyed rank of a registered group."""
        return self._is_kv_writer

    @property
    def operation_timeout(self) -> float:
        return self._mq_timeout

    @property
    def is_healthy(self) -> bool:
        """Whether the most recent LMCache server health check succeeded."""
        return self._health_event.is_set()

    @staticmethod
    def build_cache_salt(cache_salt: Optional[str], extra_key: Optional[str]) -> str:
        """Combine SGLang's salt and extra key into one LMCache namespace."""
        if not extra_key:
            return cache_salt or ""
        payload = f"{cache_salt or ''}\0{extra_key}".encode()
        return hashlib.sha256(payload).hexdigest()

    def aligned_swa_window_size(self) -> int:
        return self._sglang_kv_adapter.aligned_swa_window_size()

    def reset_mamba_checkpoint_metadata(self, indices: torch.Tensor) -> None:
        self._sglang_kv_adapter.reset_mamba_checkpoint_metadata(indices)

    def device_indices_by_group(
        self,
        full_indices: torch.Tensor,
        *,
        mamba_value: Optional[torch.Tensor] = None,
        mamba_transfer_tokens: Optional[int] = None,
    ) -> list[torch.Tensor]:
        return self._sglang_kv_adapter.device_indices_by_group(
            full_indices,
            mamba_value=mamba_value,
            mamba_transfer_tokens=mamba_transfer_tokens,
        )

    def parallel_all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp) -> None:
        """Reduce synchronously for adapters without deferred PP admission."""
        self._parallel_all_reduce(tensor, op)

    def _pipeline_ready_counts(
        self, groups: Sequence[Sequence[_Transfer]]
    ) -> tuple[int, ...]:
        assert self._pp_progress is not None
        operations = [op for group in groups for op in group]
        with self._heartbeat_lock:
            keep = not self._needs_store_progress_reset
            self._needs_store_progress_reset = False
        # MIN encodes pending (0), failed (1), succeeded (2). A failure
        # cannot release a source lock while a peer is still writing.
        states = [int(keep)]
        for op in operations:
            try:
                if op.result is not None:
                    states.append(1 + int(op.result))
                elif op.query():
                    states.append(1 + int(bool(op.future.result(timeout=0))))
                else:
                    states.append(0)
            except Exception:
                logger.exception("Failed PP cache transfer for %s", op.request_id)
                states.append(1)
        states.extend(value for value, _ in self._pp_progress.pending)
        values = torch.tensor(states, dtype=torch.int64, device="cpu")
        if self.tp_size > 1:
            dist.all_reduce(values, op=dist.ReduceOp.MIN, group=self.tp_group)
        if self._pp_progress.poll(values, operations):
            self._store_submitted_tokens.clear()
        counts = []
        for group in groups:
            count = 0
            for op in group:
                if op.pp_success is None:
                    break
                count += 1
            counts.append(count)
        return tuple(counts)

    def ready_prefix_count(
        self, operations: Sequence[LMCacheLoadOperation | LMCacheStoreOperation]
    ) -> int:
        """Return the cross-rank count of ready leading operations."""
        return self.ready_prefix_counts(operations)[0]

    def ready_prefix_counts(
        self, *operation_groups: Sequence[LMCacheLoadOperation | LMCacheStoreOperation]
    ) -> tuple[int, ...]:
        """Agree on the ready prefix of each operation group in one collective.

        Every rank supplies groups in the same order. Each count stops at the
        first unready operation in its group. Communicate a store progress
        reset in the same reduction, even when all groups are empty.
        """
        if self._pp_progress is not None:
            return self._pipeline_ready_counts(operation_groups)
        counts = []
        for operations in operation_groups:
            count = 0
            for operation in operations:
                try:
                    ready = operation.query()
                except Exception:
                    logger.exception(
                        "LMCache operation readiness polling failed for %s",
                        operation.request_id,
                    )
                    ready = True
                if not ready:
                    break
                count += 1
            counts.append(count)
        with self._heartbeat_lock:
            keep_store_progress = not self._needs_store_progress_reset
            self._needs_store_progress_reset = False
        tensor = torch.tensor(
            [*counts, int(keep_store_progress)], dtype=torch.int64, device="cpu"
        )
        self._parallel_all_reduce(tensor, dist.ReduceOp.MIN)
        counts = tensor.tolist()
        if not counts.pop():
            self._store_submitted_tokens.clear()
        return tuple(counts)

    def _sync_leader_int(self, value: int) -> int:
        tensor = torch.tensor([value], dtype=torch.int64, device="cpu")
        self._parallel_all_reduce(tensor, dist.ReduceOp.MAX)
        return int(tensor.item())

    def _sync_success(self, success: bool) -> bool:
        tensor = torch.tensor([int(success)], dtype=torch.int32, device="cpu")
        self._parallel_all_reduce(tensor, dist.ReduceOp.MIN)
        return bool(tensor.item())

    def _parallel_all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp) -> None:
        """Reduce over the Cartesian TP x PP scheduler mesh.

        TP groups contain one pipeline stage; PP groups contain the same TP
        rank from every stage. Reducing over both dimensions gives every
        scheduler the same lookup/readiness/failure result without requiring
        an additional global process group.
        """
        if self.tp_size > 1:
            dist.all_reduce(tensor, op=op, group=self.tp_group)
        if self.pp_size > 1:
            dist.all_reduce(tensor, op=op, group=self.pp_group)

    def register_kv_cache(self) -> None:
        """Register SGLang KV tensors on every rank before starting heartbeats.

        Initial registration synchronizes over the scheduler's TP and PP groups.
        The process groups' timeouts bound the wait for a missing rank.

        Raises:
            RuntimeError: A rank failed to register, synchronization failed, or
                this connector was already registered or closed.
        """
        if self._registered:
            raise RuntimeError("LMCache KV tensors are already registered")

        registration_error: Exception | None = None
        try:
            if not self._register_transfer_context():
                raise RuntimeError("LMCache connector closed during KV registration")
            self._registered = True
        except Exception as exc:
            registration_error = exc

        try:
            # An IPC import on a peer can hold the LMCache server's GIL long
            # enough to starve heartbeats during startup.
            if not self._sync_success(registration_error is None):
                if registration_error is not None:
                    raise registration_error
                raise RuntimeError("LMCache KV registration failed on another rank")
        except Exception:
            self.close()
            raise

        self._ensure_heartbeat_started()

    def _register_transfer_context(self) -> bool:
        """Build, register, and publish a replacement transfer context."""
        # First Party
        from lmcache.v1.client.worker_transfer import create_transfer_context
        from lmcache.v1.common.custom_types import EngineType
        from lmcache.v1.common.group_view import EngineGroupInfo, is_kv_writer

        transfer_ctx = create_transfer_context(
            self._kv_caches,
            instance_id=self.instance_id,
            req_client=self._req_client,
            mode=self._mp_transfer_mode,
        )
        engine_group_infos = [
            EngineGroupInfo(**spec) for spec in self._engine_group_info_specs
        ]
        self._is_kv_writer = is_kv_writer(engine_group_infos, self.kv_worker_id)
        try:
            transfer_ctx.register(
                self._kv_caches,
                self.model_name,
                self.kv_world_size,
                self.blocks_in_chunk,
                self._mq_timeout,
                engine_group_infos=engine_group_infos,
                engine_type=EngineType.SGLANG,
                lmcache_chunk_tokens=self.chunk_size,
                engine_id=self._engine_id,
            )
        except Exception:
            try:
                future = transfer_ctx.unregister()
                if future is not None:
                    future.result(timeout=self._mq_timeout)
            except Exception:
                logger.warning(
                    "Failed to roll back LMCache KV registration", exc_info=True
                )
            transfer_ctx.close()
            raise

        old_ctx: Optional["TransferContext"] = None
        with self._transfer_ctx_lock:
            published = not self._closed
            if published:
                old_ctx = self._transfer_ctx
                self._transfer_ctx = transfer_ctx
        if not published:
            try:
                future = transfer_ctx.unregister()
                if future is not None:
                    future.result(timeout=self._mq_timeout)
            except Exception:
                logger.warning(
                    "Failed to unregister discarded LMCache transfer context",
                    exc_info=True,
                )
            transfer_ctx.close()
            return False
        if old_ctx is not None:
            try:
                old_ctx.close()
            except Exception:
                logger.exception("Failed to close displaced LMCache transfer context")
        return True

    def _ensure_heartbeat_started(self) -> None:
        """Start health checks once after registration or on cache I/O."""
        if self._heartbeat is not None:
            return

        with self._heartbeat_lock:
            if self._heartbeat is not None or self._closed:
                return
            heartbeat = HeartbeatThread(
                req_client=self._req_client,
                health_event=self._health_event,
                interval=self._heartbeat_interval,
                instance_id=self.instance_id,
                name="sglang-lmcache-heartbeat",
            )
            heartbeat.register_probe_callback(self._probe_registration)
            heartbeat.register_recover_callback(
                self._reregister_kv_cache_after_recovery
            )
            heartbeat.register_healthy_callback(self._mark_healthy)
            self._heartbeat = heartbeat
            heartbeat.start()

    def _probe_registration(self) -> bool | None:
        """Check the registration used by the active transfer context."""
        with self._transfer_ctx_lock:
            context = self._transfer_ctx
        registration_type = (
            "register_kv_cache_engine_driven_context"
            if isinstance(context, EngineDrivenTransferContext)
            else "register_kv_cache"
        )
        return probe_worker_registration(
            self._req_client,
            self._heartbeat_interval,
            self.instance_id,
            registration_type,
        )

    def _reregister_kv_cache_after_recovery(self) -> bool:
        """Re-register KV tensors and request a store progress reset."""
        heartbeat = self._heartbeat
        if (
            self._closed
            or not self._registered
            or heartbeat is None
            or heartbeat.stop_requested
        ):
            return False
        try:
            registered = self._register_transfer_context()
        except Exception:
            logger.exception(
                "Failed to re-register SGLang KV tensors after LMCache recovery"
            )
            return False
        if not registered:
            return False
        # A restarted server has no record of the previously stored prefixes.
        # Reset store progress together to keep collective calls aligned.
        with self._heartbeat_lock:
            self._needs_store_progress_reset = True
        logger.warning("Re-registered SGLang KV tensors after LMCache recovery")
        return True

    def _mark_healthy(self) -> bool:
        """Publish health only while this connector and heartbeat are live."""
        with self._heartbeat_lock:
            heartbeat = self._heartbeat
            if self._closed or heartbeat is None or heartbeat.stop_requested:
                return False
            self._health_event.set()
            return True

    def _create_key(
        self,
        operation: LMCacheLookupOperation,
        *,
        start: int,
        end: int,
        worker_id: Optional[int],
        request_configs: Optional[dict[str, Any]] = None,
    ) -> IPCCacheServerKey:
        """Build the RPC key for a token range of the full prefix."""
        if self._model_revision:
            request_configs = {
                **(request_configs or {}),
                "lmcache.tag.revision": self._model_revision,
            }
        dtype_tag = getattr(self, "_kv_dtype_tag", "")
        if dtype_tag:
            request_configs = {
                **(request_configs or {}),
                KV_DTYPE_TAG_NAME: dtype_tag,
            }
        token_ids = operation.token_ids
        return IPCCacheServerKey(
            model_name=self.model_name,
            world_size=self.kv_world_size,
            worker_id=worker_id,
            token_bytes=(
                token_ids if isinstance(token_ids, bytes) else pack_token_ids(token_ids)
            ),
            start=start,
            end=end,
            request_id=operation.request_id,
            cache_salt=operation.cache_salt,
            request_configs=request_configs,
        )

    def submit_lookup(
        self,
        request_id: str,
        token_ids: Sequence[int] | bytes,
        *,
        local_hit_tokens: int,
        cache_salt: str,
    ) -> LMCacheLookupOperation:
        """Submit a lookup and retain the prefix for retrieve and lock release.

        With pipeline parallelism, submission must return before SGLang
        forwards the request. Polling shares the leader's result, including
        a miss if submission failed.

        Args:
            request_id: Request that owns the lookup.
            token_ids: Full prefix as token IDs or big-endian uint32 bytes.
                Unpacked token IDs are copied before being retained.
            local_hit_tokens: Tokens already present in the SGLang cache.
            cache_salt: Salt used to namespace cache keys.

        Returns:
            The lookup to poll for the aligned hit length.

        Raises:
            ValueError: If a packed buffer ends with an incomplete token.
        """
        self._ensure_heartbeat_started()

        aligned_end = _token_count(token_ids) // self.chunk_size * self.chunk_size
        operation = LMCacheLookupOperation(
            request_id=request_id,
            token_ids=token_ids if isinstance(token_ids, bytes) else list(token_ids),
            local_hit_tokens=int(local_hit_tokens),
            cache_salt=cache_salt,
        )
        if aligned_end == 0 or (
            self.kv_world_size == 1 and operation.local_hit_tokens >= aligned_end
        ):
            operation.total_hit_tokens = 0
            return operation

        self._lookups[request_id] = operation
        submitted = True
        if self.is_lookup_leader and not self.is_healthy:
            submitted = False
        elif self.is_lookup_leader:
            try:
                key = self._create_key(
                    operation,
                    start=0,
                    end=aligned_end,
                    worker_id=None,
                    # SGLang's prefix-cache hit, for the server's KV load policy.
                    request_configs={
                        "lmcache.hint.engine_computed_tokens": (
                            operation.local_hit_tokens
                        )
                    },
                )
                operation.submission_future = self._req_client.lookup(
                    key, self.kv_world_size, self._engine_id
                )
            except Exception:
                logger.exception("LMCache lookup submission failed for %s", request_id)
                submitted = False
        if self.pp_size > 1:
            # Downstream stages are waiting for this request. Only the leader
            # needs to send END_SESSION if it is cancelled before the first poll.
            if self.is_lookup_leader and submitted:
                self._active_sessions.add(request_id)
        elif self._sync_success(submitted):
            self._active_sessions.add(request_id)
        else:
            operation.total_hit_tokens = 0
        return operation

    def poll_lookup(self, operation: LMCacheLookupOperation) -> Optional[int]:
        """Return total hit tokens, or ``None`` while lookup+prefetch runs.

        With recurrent state on any stage, also record advisory FULL coverage
        on the completed operation on every rank.
        """
        if operation.total_hit_tokens is not None:
            return operation.total_hit_tokens
        result = full_result = -1
        # LOOKUP is leader-owned, so its status reduction also carries health.
        if self.is_lookup_leader and not self.is_healthy:
            result = 0
        elif self.is_lookup_leader:
            try:
                if operation.submission_future is None:
                    result = 0
                elif not operation.submission_future.query():
                    result = -1
                elif operation.completion_future is None:
                    operation.submission_future.result(timeout=0)
                    operation.completion_future = (
                        self._req_client.query_prefetch_status(operation.request_id)
                    )
                    result = -1
                elif not operation.completion_future.query():
                    result = -1
                else:
                    status = operation.completion_future.result(timeout=0)
                    # A later scheduler pass polls again while the server
                    # reports no restorable boundary.
                    operation.completion_future = None
                    if status.restorable_hit_tokens is not None:
                        result = status.restorable_hit_tokens
                    if status.full_hit_tokens is not None:
                        full_result = status.full_hit_tokens
            except Exception:
                logger.exception(
                    "LMCache lookup completion failed for %s", operation.request_id
                )
                result = 0

        if self._pp_progress is not None or self._report_full_prefetch_hits:
            hit_counts = torch.tensor(
                [result, full_result], dtype=torch.int64, device="cpu"
            )
            if self._pp_progress is None:
                self._parallel_all_reduce(hit_counts, dist.ReduceOp.MAX)
            else:
                if self.tp_size > 1:
                    dist.all_reduce(
                        hit_counts, op=dist.ReduceOp.MAX, group=self.tp_group
                    )
                self._pp_progress.forward(hit_counts)
            result, full_result = hit_counts.tolist()
        else:
            result = self._sync_leader_int(result)
        if result < 0:
            return None
        aligned_end = (
            _token_count(operation.token_ids) // self.chunk_size * self.chunk_size
        )
        operation.total_hit_tokens = min(max(result, 0), aligned_end)
        if self._report_full_prefetch_hits:
            operation.full_hit_tokens = min(max(result, full_result), aligned_end)
        operation.locks_held = operation.total_hit_tokens > 0
        previous_store_end = self._store_submitted_tokens.get(operation.request_id, 0)
        if operation.total_hit_tokens > previous_store_end:
            # The lookup proves this aligned prefix already exists in LMCache;
            # later stores for this request only need to cover its suffix.
            self._store_submitted_tokens[operation.request_id] = (
                operation.total_hit_tokens
            )
        return operation.total_hit_tokens

    def _slots_to_blocks(
        self,
        slots: torch.Tensor,
        *,
        slots_per_block: Optional[int] = None,
        allow_dummy_page: bool = False,
    ) -> list[int]:
        slots_per_block = slots_per_block or self.page_size
        if slots.numel() == 0:
            return []
        if slots.numel() % slots_per_block:
            raise ValueError("LMCache slots must contain complete SGLang pages")
        pages = (
            slots.detach()
            .to(dtype=torch.int64, device="cpu")
            .reshape(-1, slots_per_block)
        )
        starts = pages[:, 0]
        expected = starts[:, None] + torch.arange(slots_per_block, dtype=torch.int64)
        dummy_pages = torch.all(pages == 0, dim=1) if allow_dummy_page else None
        valid_pages = torch.all(pages == expected, dim=1)
        if dummy_pages is not None:
            valid_pages |= dummy_pages
        if torch.any(starts % slots_per_block) or not bool(torch.all(valid_pages)):
            raise ValueError("LMCache slots must be page-aligned contiguous pages")
        return (starts // slots_per_block).tolist()

    def _normalize_group_indices(
        self, device_indices: list[torch.Tensor] | torch.Tensor
    ) -> list[torch.Tensor]:
        if isinstance(device_indices, torch.Tensor):
            device_indices = [device_indices]
        if len(device_indices) != len(self._kv_groups):
            raise ValueError(
                f"Expected {len(self._kv_groups)} LMCache block-id groups, "
                f"got {len(device_indices)}"
            )
        for group, indices in zip(self._kv_groups, device_indices, strict=True):
            if indices.numel() % group.slots_per_block:
                raise ValueError(
                    f"LMCache group {group.name!r} indices do not contain "
                    "complete physical blocks"
                )
        return device_indices

    def _expand_engine_group_block_ids(
        self, engine_group_block_ids: list[list[int]]
    ) -> list[list[int]]:
        """Expand component block IDs to LMCache's physical kernel-group order."""
        return [
            list(engine_group_block_ids[engine_group_id])
            for engine_group_id in self._kernel_group_to_engine_group
        ]

    def _block_ids_for_transfer(
        self,
        device_indices: list[torch.Tensor] | torch.Tensor,
        *,
        allow_dummy_page: bool,
    ) -> list[list[int]]:
        per_engine_group = [
            self._slots_to_blocks(
                indices,
                slots_per_block=group.slots_per_block,
                allow_dummy_page=allow_dummy_page,
            )
            for group, indices in zip(
                self._kv_groups,
                self._normalize_group_indices(device_indices),
                strict=True,
            )
        ]
        return self._expand_engine_group_block_ids(per_engine_group)

    def _track_control_future(self, future: Any) -> None:
        # Keep fire-and-forget control RPCs alive and bound the local list.
        self._control_futures = [f for f in self._control_futures if not f.query()]
        self._control_futures.append(future)

    def _flush_control_futures(self) -> None:
        for future in self._control_futures:
            try:
                future.result(timeout=self._mq_timeout)
            except Exception:
                logger.warning(
                    "LMCache control RPC failed during shutdown", exc_info=True
                )
        self._control_futures.clear()

    def failed_pp_load(
        self, lookup: LMCacheLookupOperation, indices: torch.Tensor
    ) -> LMCacheLoadOperation:
        """Keep a failed submission in the same completion round as its peers."""
        return LMCacheLoadOperation(
            request_id=lookup.request_id,
            token_ids=lookup.token_ids,
            start=lookup.lock_start,
            end=lookup.total_hit_tokens or 0,
            local_hit_tokens=lookup.local_hit_tokens,
            device_indices=indices,
            future=_ImmediateFuture(False),
            lookup=lookup,
        )

    def submit_load(
        self,
        operation: LMCacheLookupOperation,
        device_indices: list[torch.Tensor] | torch.Tensor,
        *,
        local_hit_tokens: int,
        owned_device_indices: Optional[torch.Tensor] = None,
        producer_stream: Any = None,
    ) -> LMCacheLoadOperation:
        self._ensure_heartbeat_started()

        if operation.total_hit_tokens is None or not operation.locks_held:
            raise RuntimeError("LMCache load requires a completed, locked lookup")
        total_hit = operation.total_hit_tokens
        start = local_hit_tokens // self.chunk_size * self.chunk_size
        prefix_pad = local_hit_tokens - start
        group_indices = self._normalize_group_indices(device_indices)
        if not self.is_healthy:
            operation.locks_held = False
            self._cleanup_lookup_result(operation)
            return LMCacheLoadOperation(
                request_id=operation.request_id,
                token_ids=operation.token_ids,
                start=start,
                end=total_hit,
                local_hit_tokens=local_hit_tokens,
                device_indices=(
                    group_indices[0]
                    if owned_device_indices is None
                    else owned_device_indices
                ),
                future=_ImmediateFuture(False),
                lookup=operation,
            )

        fresh_tokens = total_hit - local_hit_tokens
        transfer_tokens = total_hit - start
        for group, indices in zip(self._kv_groups, group_indices, strict=True):
            group_covered_tokens = (
                int(indices.numel()) * group.tokens_per_block // group.slots_per_block
            )
            expected_tokens = transfer_tokens if group.recurrent_state else fresh_tokens
            if group_covered_tokens != expected_tokens:
                raise ValueError(
                    f"LMCache load group {group.name!r} indices cover "
                    f"{group_covered_tokens} tokens, expected {expected_tokens}"
                )
        if any(
            prefix_pad % group.tokens_per_block
            for group in self._kv_groups
            if not group.recurrent_state
        ):
            raise ValueError(
                "LMCache local hit must align to every group tokens_per_block"
            )
        fresh_blocks = [
            self._slots_to_blocks(
                indices,
                slots_per_block=group.slots_per_block,
                allow_dummy_page=True,
            )
            for group, indices in zip(self._kv_groups, group_indices, strict=True)
        ]
        engine_group_block_ids = [
            (
                blocks
                if group.recurrent_state
                else [0] * (prefix_pad // group.tokens_per_block) + blocks
            )
            for group, blocks in zip(self._kv_groups, fresh_blocks, strict=True)
        ]
        block_ids = self._expand_engine_group_block_ids(engine_group_block_ids)
        key = self._create_key(
            operation, start=start, end=total_hit, worker_id=self.kv_worker_id
        )
        if operation.lock_start != start:
            logger.warning(
                "LMCache lookup lock boundary %d does not "
                "match retrieve start %d for %s",
                operation.lock_start,
                start,
                operation.request_id,
            )
        future: MessagingFuture[Any] | _ImmediateFuture
        try:
            transfer_ctx = self._transfer_ctx
            if transfer_ctx is None:
                raise RuntimeError("LMCache KV tensors are not registered")
            event = self._create_recorded_event(transfer_ctx, producer_stream)
            future = transfer_ctx.submit_retrieve(
                operation.request_id,
                key,
                self._kv_caches,
                block_ids,
                event,
                self.blocks_in_chunk,
                skip_first_n_tokens=prefix_pad,
            )
        except Exception:
            # Every TP x PP rank must enqueue one operation in the same order. A
            # ready-false future lets completion consensus fail the operation
            # after successful peers finish their already-submitted retrieve.
            logger.exception(
                "LMCache retrieve submission failed for %s",
                operation.request_id,
            )
            future = _ImmediateFuture(False)
            event = None
        if event is not None:
            future.retain_reference(event)
        return LMCacheLoadOperation(
            request_id=operation.request_id,
            token_ids=operation.token_ids,
            start=start,
            end=total_hit,
            local_hit_tokens=local_hit_tokens,
            device_indices=(
                group_indices[0]
                if owned_device_indices is None
                else owned_device_indices
            ),
            future=future,
            lookup=operation,
        )

    def prepare_load_on_stream(
        self, operation: LMCacheLoadOperation, stream: Any
    ) -> bool:
        """Order a consumer stream after an asynchronous retrieve.

        Args:
            operation: Retrieve operation returned by :meth:`submit_load`.
            stream: SGLang forward stream that consumes the loaded KV cache.

        Returns:
            ``True`` when every TP/PP rank successfully submitted its retrieve;
            otherwise ``False``.

        Notes:
            LMCache-driven retrieval imports the server's completion event and
            orders it on ``stream`` without a CPU device synchronization.
            Engine-driven retrieval completes its worker-side scatter before
            returning its plain future. On a cross-rank failure, successful
            ranks synchronize local work before destination slots are released.
        """
        local_success = False
        try:
            local_success = bool(
                operation.future.wait_on_stream(stream, timeout=self._mq_timeout)
            )
        except Exception:
            logger.exception(
                "LMCache retrieve preparation failed for %s", operation.request_id
            )

        success = self._sync_success(local_success)
        if success:
            return True

        # Another rank may have failed after this rank successfully enqueued
        # H2D. Wait locally before SGLang returns these destination slots to its
        # allocator; otherwise LMCache could still be writing reused memory.
        try:
            operation.future.result(timeout=self._mq_timeout)
        except Exception:
            # TODO: Distinguish a terminal retrieve failure from a drain timeout.
            # A timed-out remote operation may still write to the destination
            # slots, so the connector/SGLang interface must retain the operation
            # and its allocations until completion or confirmed cancellation.
            logger.exception(
                "Failed to drain LMCache retrieve for %s", operation.request_id
            )
        operation.lookup.locks_held = False
        operation.result = False
        self._cleanup_lookup_result(operation.lookup)
        return False

    def complete_load(
        self, operation: LMCacheLoadOperation, *, synchronize: bool = True
    ) -> bool:
        if operation.result is not None:
            return operation.result
        success = False
        try:
            success = bool(operation.future.result(timeout=0))
        except Exception:
            logger.exception("LMCache retrieve failed for %s", operation.request_id)
        if synchronize:
            success = (
                operation.pp_success
                if operation.pp_success is not None
                else self._sync_success(success)
            )
        operation.lookup.locks_held = False
        operation.result = success
        self._cleanup_lookup_result(operation.lookup)
        return success

    def _store_group_blocks_are_valid(
        self, group: SGLangKVComponentGroup, blocks: list[int]
    ) -> bool:
        """Validate null blocks after applying LMCache's per-chunk SWA cut."""
        if group.recurrent_state:
            return True
        if group.sliding_window_size < 0:
            return 0 not in blocks

        blocks_per_chunk = self.chunk_size // group.tokens_per_block
        kept_blocks_per_chunk = (
            min(self.chunk_size, group.sliding_window_size) // group.tokens_per_block
        )
        if kept_blocks_per_chunk <= 0:
            return False

        for chunk_start in range(0, len(blocks), blocks_per_chunk):
            chunk = blocks[chunk_start : chunk_start + blocks_per_chunk]
            kept = chunk[-kept_blocks_per_chunk:]
            # An all-null historical SWA chunk is intentionally absent and the
            # separated LMCache object group will skip it. A partly missing
            # retained window would copy the null page together with real KV.
            if any(kept) and 0 in kept:
                return False
        return True

    def get_store_start(self, request_id: str, end: int) -> int:
        """Return the aligned LMCache suffix start for this request."""
        aligned_end = end // self.chunk_size * self.chunk_size
        start = min(self._store_submitted_tokens.get(request_id, 0), aligned_end)
        return start // self.chunk_size * self.chunk_size

    def submit_store(
        self,
        request_id: str,
        token_ids: Sequence[int] | bytes,
        device_indices: list[torch.Tensor] | torch.Tensor,
        *,
        device_indices_start: int,
        cache_salt: str,
    ) -> Optional[LMCacheStoreOperation]:
        """Submit the next chunk-aligned KV range for a request.

        Args:
            request_id: Request whose KV cache is being stored.
            token_ids: Full prefix as token IDs or big-endian uint32 bytes.
            device_indices: Device slots for each KV group, or one tensor for
                a single group.
            device_indices_start: Chunk-aligned token offset of the slots.
            cache_salt: Salt used to namespace cache keys.

        Returns:
            The operation to complete, or None if no range can be submitted.

        Raises:
            ValueError: If the packed prefix has an incomplete token or the
                store offset and device indices do not cover the store range.
        """
        self._ensure_heartbeat_started()

        aligned_end = _token_count(token_ids) // self.chunk_size * self.chunk_size
        start = self.get_store_start(request_id, aligned_end)
        if aligned_end <= start:
            return None
        lookup = LMCacheLookupOperation(
            request_id=request_id,
            token_ids=token_ids if isinstance(token_ids, bytes) else list(token_ids),
            local_hit_tokens=0,
            cache_salt=cache_salt,
        )
        if (
            device_indices_start < 0
            or device_indices_start > start
            or device_indices_start % self.chunk_size
        ):
            raise ValueError(
                "LMCache store device_indices_start must be chunk-aligned and "
                f"within [0, start]: request_id={request_id!r}, "
                f"device_indices_start={device_indices_start}, start={start}, "
                f"end={aligned_end}"
            )
        group_indices = self._normalize_group_indices(device_indices)
        store_group_indices = []
        for group, indices in zip(self._kv_groups, group_indices, strict=True):
            group_covered_tokens = (
                int(indices.numel()) * group.tokens_per_block // group.slots_per_block
            )
            required_tokens = aligned_end - device_indices_start
            if group_covered_tokens < required_tokens:
                raise ValueError(
                    f"LMCache store group {group.name!r} has insufficient "
                    f"indices: request_id={request_id!r}, start={start}, "
                    f"end={aligned_end}, indices_start={device_indices_start}, "
                    f"coverage={group_covered_tokens}, required={required_tokens}"
                )
            start_slot = (
                (start - device_indices_start)
                * group.slots_per_block
                // group.tokens_per_block
            )
            end_slot = (
                (aligned_end - device_indices_start)
                * group.slots_per_block
                // group.tokens_per_block
            )
            store_group_indices.append(indices[start_slot:end_slot])
        engine_group_blocks = [
            self._slots_to_blocks(
                indices,
                slots_per_block=group.slots_per_block,
                allow_dummy_page=True,
            )
            for group, indices in zip(self._kv_groups, store_group_indices, strict=True)
        ]
        # Slot/page zero is SGLang's padding sink. FULL attention must always
        # be complete. SWA may legitimately have all-null historical chunks;
        # with --separate-object-groups LMCache skips those chunks and stores
        # the independently complete FULL prefix. Fold local health into the
        # same admission collective instead of adding a health-only reduction.
        locally_healthy = self.is_healthy
        can_submit = locally_healthy and all(
            self._store_group_blocks_are_valid(group, blocks)
            for group, blocks in zip(self._kv_groups, engine_group_blocks, strict=True)
        )
        if self._pp_progress is None and not self._sync_success(can_submit):
            if locally_healthy and not can_submit:
                logger.debug(
                    "LMCache store deferred for %s: transfer range contains an "
                    "incomplete retained component page",
                    request_id,
                )
            return None
        submitted = False
        event = None
        future: MessagingFuture[Any] | _ImmediateFuture
        if not can_submit:
            future = _ImmediateFuture(False)
        elif self.is_kv_writer:
            try:
                transfer_ctx = self._transfer_ctx
                if transfer_ctx is None:
                    raise RuntimeError("LMCache KV tensors are not registered")
                blocks = self._expand_engine_group_block_ids(engine_group_blocks)
                key = self._create_key(
                    lookup, start=start, end=aligned_end, worker_id=self.kv_worker_id
                )
                event = transfer_ctx.create_recorded_event()
                future = transfer_ctx.submit_store(
                    request_id,
                    key,
                    self._kv_caches,
                    blocks,
                    event,
                    self.blocks_in_chunk,
                )
                submitted = True
            except Exception:
                logger.exception("LMCache store submission failed for %s", request_id)
                future = _ImmediateFuture(False)
                event = None
        else:
            # Every scheduler rank must retain a pending operation and enter
            # complete_store() in identical order. The ready-success placeholder
            # lets ranks whose groups another rank writes join the completion
            # collectives without a duplicate STORE.
            future = _ImmediateFuture(True)
        # Any writer can create a session. In windowed mode leave cleanup
        # armed until all stages report completion, including local failures.
        if self._pp_progress is not None or self._sync_leader_int(int(submitted)) > 0:
            self._active_sessions.add(request_id)
        if event is not None:
            future.retain_reference(event)
        self._store_submitted_tokens[request_id] = aligned_end
        return LMCacheStoreOperation(request_id, start, aligned_end, future)

    def failed_pp_store(
        self, request_id: str, start: int, end: int
    ) -> LMCacheStoreOperation:
        """Match peers that submitted a STORE when local preparation raised."""
        self._active_sessions.add(request_id)
        self._store_submitted_tokens[request_id] = end
        return LMCacheStoreOperation(request_id, start, end, _ImmediateFuture(False))

    def complete_store(
        self, operation: LMCacheStoreOperation, *, synchronize: bool = True
    ) -> bool:
        """Collect a store result and keep failed ranges eligible for retry.

        Args:
            operation: Submitted store whose future is ready to collect.
            synchronize: Whether to reduce success across TP and PP ranks.

        Returns:
            Whether the store succeeded. On failure, the next store starts no
            later than this range, even if later stores have been submitted.
            Repeated completion calls return the cached result.
        """
        if operation.result is not None:
            return operation.result
        success = False
        try:
            success = bool(operation.future.result(timeout=0))
        except Exception:
            logger.exception("LMCache store failed for %s", operation.request_id)
        if synchronize and operation.pp_success is not None:
            operation.result = operation.pp_success
        else:
            operation.result = self._sync_success(success) if synchronize else success
        if (
            not operation.result
            and self._store_submitted_tokens.get(operation.request_id, 0)
            > operation.start
        ):
            # Later submissions do not cover this failed range. Preserve the
            # earliest retry boundary even when several stores are pending.
            self._store_submitted_tokens[operation.request_id] = operation.start
        return operation.result

    def _cleanup_lookup_result(self, operation: LMCacheLookupOperation) -> None:
        """Forget client-side lookup state without releasing server read locks.

        A successful retrieve releases the locks it consumed from the LMCache
        server's H2D completion callback.  At that point only the local lookup
        bookkeeping must be removed.
        """
        if self._lookups.get(operation.request_id) is operation:
            self._lookups.pop(operation.request_id, None)

    def free_lookup_locks(self, request_id: str, start: int, end: int) -> None:
        """Release one lookup-locked prefix range before retrieve submission."""
        operation = self._lookups.get(request_id)
        if operation is None or not operation.locks_held:
            return
        if operation.total_hit_tokens is None:
            raise RuntimeError(f"LMCache lookup for {request_id} is not complete")
        if start != operation.lock_start:
            raise RuntimeError(
                f"LMCache lookup lock boundary {operation.lock_start} does not "
                f"match release start {start} for {request_id}"
            )
        end = min(end, operation.total_hit_tokens)
        if start >= end:
            return

        # The server releases an unfull chunk at any unaligned end, and this
        # lookup's chunk-aligned hit locked none: send whole chunks only. The
        # chunk holding ``end`` stays locked for the retrieve.
        release_end = end // self.chunk_size * self.chunk_size
        if self.is_lookup_leader and start < release_end:
            key = self._create_key(
                operation, start=start, end=release_end, worker_id=None
            )
            self._track_control_future(
                self._req_client.free_lookup_locks(key, self.kv_world_size)
            )
        operation.lock_start = end
        if end == operation.total_hit_tokens:
            operation.locks_held = False
            self._lookups.pop(request_id, None)

    def end_session(self, request_id: str) -> None:
        # A local lookup object can represent an aligned-empty lookup for
        # which no LOOKUP RPC was sent. Only _active_sessions proves that a
        # LOOKUP or STORE reached the server and requires END_SESSION.
        was_active = request_id in self._active_sessions
        self._lookups.pop(request_id, None)
        if was_active and self.is_lookup_leader:
            self._track_control_future(self._req_client.end_session(request_id))
        self._active_sessions.discard(request_id)

    def finish_request(self, request_id: str) -> None:
        self.end_session(request_id)
        self._store_submitted_tokens.pop(request_id, None)

    def end_all_sessions(self) -> None:
        """End active sessions and discard local lookups on every rank."""
        for request_id in list(self._active_sessions):
            self.end_session(request_id)
        # PP followers can hold lookups without owning a server session.
        self._lookups.clear()
        self._store_submitted_tokens.clear()

    def clear(self) -> bool:
        self._ensure_heartbeat_started()
        success = True
        try:
            if self.is_lookup_leader:
                if not self.is_healthy:
                    success = False
                else:
                    self._req_client.clear().result(timeout=self._mq_timeout)
        except Exception:
            logger.exception("Failed to clear LMCache MP storage")
            success = False
        return self._sync_success(success)

    def close(self) -> None:
        with self._heartbeat_lock:
            if self._closed:
                return
            self._closed = True
            self._health_event.clear()
            heartbeat = self._heartbeat
            self._heartbeat = None
        if heartbeat is not None:
            heartbeat.stop_and_wait()
        self.end_all_sessions()
        self._flush_control_futures()
        with self._transfer_ctx_lock:
            transfer_ctx = self._transfer_ctx
            self._transfer_ctx = None
            registered = self._registered
            self._registered = False
        if registered:
            if transfer_ctx is not None:
                try:
                    future = transfer_ctx.unregister()
                    if future is not None:
                        future.result(timeout=self._mq_timeout)
                except Exception:
                    logger.warning(
                        "Failed to unregister LMCache KV tensors", exc_info=True
                    )
        if transfer_ctx is not None:
            transfer_ctx.close()
        self._req_client.close()

    def _create_recorded_event(
        self, transfer_ctx: "TransferContext", stream: Any = None
    ) -> Any:
        """Create a context-owned event on an optional SGLang producer stream."""
        if stream is None:
            return transfer_ctx.create_recorded_event()
        device_module = torch.get_device_module(self.device)
        with device_module.stream(stream):
            return transfer_ctx.create_recorded_event()
