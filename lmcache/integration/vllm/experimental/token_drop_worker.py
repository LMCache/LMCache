# SPDX-License-Identifier: Apache-2.0
"""Worker-local query forwarding and paged-KV compaction for token dropping."""

# Standard
from collections.abc import Mapping
from typing import Literal, cast

# Third Party
from vllm.forward_context import ForwardContext
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata
import torch

try:
    # Third Party
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner
except ModuleNotFoundError as exc:
    if exc.name != "vllm.v1.worker.gpu_model_runner":
        raise
    # Newer vLLM releases removed the classic runner. Keep the worker module
    # importable for its algorithm tests without enabling unsupported serving.
    GPUModelRunner = None  # type: ignore[assignment,misc]

# First Party
from lmcache.integration.vllm.experimental.token_drop import (
    LMCacheMPTokenDropRequestState,
    TokenDropAlgorithm,
    TokenDropSpec,
    build_token_drop_algorithm,
)
from lmcache.integration.vllm.experimental.token_drop_adapter import (
    TokenDropQueryHooks,
    install_token_drop_worker_adapter,
)
from lmcache.integration.vllm.experimental.token_drop_kv import (
    KVReadView,
    PagedKVSequenceView,
)
from lmcache.v1.common.logging import init_logger
from lmcache.v1.platform.stream import current_stream, synchronize_stream

logger = init_logger(__name__)


class TokenDropWorker:
    """Forward request-local Q and apply algorithm-selected KV compaction."""

    def __init__(self) -> None:
        """Initialize request-local algorithms and empty borrowed step state."""
        self._request_algorithms: dict[str, TokenDropAlgorithm] = {}
        # A plugin may mutate its Q history before a recoverable pre-write error.
        # Disable compaction until reset or finish, but keep decoding.
        self._failed_requests: set[str] = set()
        # Borrowed native tensors and their validated geometry, reset on registration.
        self._kv_caches: dict[str, torch.Tensor] = {}
        self._layer_names: list[str] = []
        self._block_size = 0
        self._kv_caches_validated = False

        # Current scheduled rows and physical lengths; cleared after each step.
        self._request_ids: list[str] = []
        self._request_rows: list[int] = []
        self._seq_lens: list[int] | None = None
        self._block_table: torch.Tensor | None = None
        self._compact_now: list[bool] | None = None

        # GPU gather indices, per-request slices, and layer observations for this step.
        self._query_observation_indices: torch.Tensor | None = None
        self._query_observation_slices: list[tuple[str, int, int]] = []
        self._observed_queries: dict[str, torch.Tensor] = {}

        self._query_hooks = TokenDropQueryHooks()

    def finish_requests(self, request_ids: set[str]) -> set[str]:
        """Release completed request algorithms and quarantine state.

        Args:
            request_ids: IDs reported finished by the native worker.

        Returns:
            IDs for which this worker previously owned an algorithm instance.
        """
        completed = request_ids & self._request_algorithms.keys()
        self.drop_requests(request_ids)
        return completed

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        # Registration is shared with normal LMCache serving. Validate the
        # token-drop runtime requirements only after a request opts in.
        """Borrow the native paged K/V tensors in layer order.

        Args:
            kv_caches: Layer name to native KV cache tensor. The worker
                retains references, not copies. Cache layout is validated
                when the first token-dropping request opts in.
        """
        self._kv_caches = dict(kv_caches)
        self._layer_names = list(kv_caches)
        self._block_size = 0
        self._kv_caches_validated = False

    def install_addressing_hooks(self) -> None:
        """Install native worker hooks after KV cache registration.

        Raises:
            RuntimeError: The classic V1 GPU runner or pinned version is unavailable.
        """
        if GPUModelRunner is None:
            raise RuntimeError("Token dropping requires classic GPU model runner (V1)")
        install_token_drop_worker_adapter(GPUModelRunner)

    def drop_requests(self, request_ids: set[str]) -> None:
        """Discard request-local state on finish, preemption or reuse.

        Args:
            request_ids: Requests whose algorithm and failure quarantine
                are no longer valid.
        """
        for request_id in request_ids:
            self._request_algorithms.pop(request_id, None)
            self._failed_requests.discard(request_id)

    def prepare_forward(
        self,
        forward_context: ForwardContext,
        request_states: list[LMCacheMPTokenDropRequestState],
    ) -> None:
        # No previous step's backend hook may survive into a new batch.
        """Prepare the current batch and install Q hooks if observation is needed.

        Args:
            forward_context: Native attention metadata and layer instances.
            request_states: Scheduled token-dropping rows and physical frontiers,
                not pending or normal requests.

        Raises:
            ValueError: Invalid KV layout, metadata or algorithm observation count.
            RuntimeError: Unsupported pinned vLLM version or hook installation failure.
                Preparation failure removes hooks and clears step-local state.
        """
        self._query_hooks.remove()
        self._clear_step()
        request_states = [
            state
            for state in request_states
            if state.request_id not in self._failed_requests
        ]
        if not request_states:
            return

        prepared = False
        try:
            self._ensure_kv_caches_compatible()
            query_lens = [int(state.num_new_tokens) for state in request_states]
            physical_seq_lens = [state.resident_kv_tokens for state in request_states]
            algorithms = [self._algorithm_from_state(state) for state in request_states]
            observe_counts: list[int] = []
            compact_now: list[bool] = []
            for state, algorithm, physical_len in zip(
                request_states, algorithms, physical_seq_lens, strict=True
            ):
                phase: Literal["prefill", "decode"] = state.phase
                decoded_before = int(state.num_decoded_tokens)
                requested = algorithm.should_observe_token_queries(
                    phase, decoded_before
                )
                if type(requested) is not int or requested < 0:
                    raise ValueError("Token-drop invalid Q observation count")
                observe_counts.append(min(requested, int(state.num_new_tokens)))
                compact_now.append(
                    bool(
                        algorithm.should_compact_kv(phase, physical_len, decoded_before)
                    )
                )

            attn_metadata = forward_context.attn_metadata
            # Auto-selected backends must be checked even on token-dropping no-op steps;
            # an idle step without attention metadata stays a no-op.
            if attn_metadata:
                if any(
                    not isinstance(meta, FlashAttentionMetadata)
                    for meta in attn_metadata.values()
                ):
                    raise ValueError("Token dropping requires FlashAttention metadata")

            if not any(observe_counts) and not any(compact_now):
                prepared = True
                return
            if not attn_metadata:
                raise ValueError("Token dropping requires attention metadata")

            representative = cast(
                "FlashAttentionMetadata", next(iter(attn_metadata.values()))
            )
            self._begin_step(
                [state.request_id for state in request_states],
                representative,
                physical_seq_lens=physical_seq_lens,
                request_rows=[int(state.worker_row) for state in request_states],
                observe_counts=observe_counts,
                compact_now=compact_now,
                num_new_tokens=query_lens,
            )
            # Only install after all preparation that can fail is complete.
            if any(observe_counts):
                self._query_hooks.install(
                    self._layer_names,
                    forward_context.no_compile_layers,
                    self.capture_query,
                )
            prepared = True
        finally:
            if not prepared:
                self._query_hooks.remove()
                self._clear_step()

    def capture_query(self, layer_name: str, query: torch.Tensor) -> None:
        """Gather unpadded post-RoPE Q rows from a selected layer.

        Args:
            layer_name: Registered KV layer identifier.
            query: Current forward's query tensor, shaped [tokens, q_heads, dim]
                or [tokens, q_heads * dim]. No query is retained if this step
                has no observation plan.

        Raises:
            ValueError: Query shape is incompatible with the registered KV head dim.
        """
        if layer_name not in self._kv_caches:
            return
        if self._query_observation_indices is None:
            return

        head_dim = self._kv_caches[layer_name].shape[-1]
        if query.ndim == 2 and query.shape[1] % head_dim == 0:
            query = query.view(query.shape[0], -1, head_dim)
        elif query.ndim != 3 or query.shape[2] != head_dim:
            raise ValueError(
                "Token-drop query must be shaped [tokens, q_heads * head_dim] "
                "or [tokens, q_heads, head_dim]"
            )

        self._observed_queries[layer_name] = query.index_select(
            0,
            self._query_observation_indices,
        )

    def compact(self) -> dict[str, int]:
        """Apply completed selections and always restore step-local hooks.

        Returns:
            Mapping from request ID to absolute resident KV length
            for successful, synchronized compactions. Pre-write recoverable
            errors quarantine the affected request and publish no update.

        Raises:
            RuntimeError: GPU/context failure or a failed destructive write.
                Never treat a post-write failure as a successful no-op.
        """
        try:
            if (
                self._seq_lens is None
                or self._block_table is None
                or self._compact_now is None
            ):
                return {}

            self._flush_query_observations()

            updates: dict[str, int] = {}
            for local_row, (request_id, worker_row, compact_now) in enumerate(
                zip(
                    self._request_ids,
                    self._request_rows,
                    self._compact_now,
                    strict=True,
                )
            ):
                if not compact_now:
                    continue

                kept_len = self._compact_request(
                    worker_row,
                    self._seq_lens[local_row],
                    self._request_algorithms[request_id],
                )
                if kept_len is None:
                    self._disable_compaction(request_id)
                else:
                    updates[request_id] = kept_len

            return updates
        finally:
            self._query_hooks.remove()
            self._clear_step()

    def _algorithm_from_state(
        self, state: LMCacheMPTokenDropRequestState
    ) -> TokenDropAlgorithm:
        """Return the request-local plugin, creating it from its first state."""
        existing = self._request_algorithms.get(state.request_id)
        if existing is not None:
            return existing

        algorithm = build_token_drop_algorithm(
            TokenDropSpec(
                algorithm=state.algorithm,
                config=dict(state.config),
            )
        )
        self._request_algorithms[state.request_id] = algorithm
        return algorithm

    def _ensure_kv_caches_compatible(self) -> None:
        """Validate the borrowed CUDA FlashAttention cache layout once.

        Raises:
            ValueError: No cache, incompatible shape, device, dtype or block size.
        """
        if self._kv_caches_validated:
            return
        if not self._kv_caches:
            raise ValueError("Token dropping requires KV caches")

        block_size = 0
        for kv_cache in self._kv_caches.values():
            if kv_cache.ndim != 5 or kv_cache.shape[1] != 2:
                raise ValueError(
                    "Token dropping requires FlashAttention KV shaped "
                    "[num_blocks, 2, block_size, kv_heads, head_dim]"
                )
            if kv_cache.device.type != "cuda":
                raise ValueError("Token dropping requires CUDA-resident KV cache")
            if kv_cache.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("Token dropping requires FP16 or BF16 KV cache")
            if block_size and kv_cache.shape[2] != block_size:
                raise ValueError("Token dropping requires one shared KV block size")
            block_size = int(kv_cache.shape[2])

        self._block_size = block_size
        self._kv_caches_validated = True

    def _disable_compaction(self, request_id: str) -> None:
        """Quarantine a request until its next reset or finish."""
        self._failed_requests.add(request_id)
        logger.warning(
            "Disabling further token-drop compaction for request %s after a "
            "recoverable pre-write failure",
            request_id,
        )

    def _begin_step(
        self,
        request_ids: list[str],
        attn_metadata: "FlashAttentionMetadata",
        *,
        physical_seq_lens: list[int],
        request_rows: list[int],
        observe_counts: list[int],
        compact_now: list[bool],
        num_new_tokens: list[int],
    ) -> None:
        """Build the borrowed physical addressing and Q observation plan.

        Called by prepare_forward after validating caches and clearing the old step.

        Args:
            request_ids: Token-dropping request IDs in scheduler metadata order.
            attn_metadata: Representative FlashAttention metadata for this step.
            physical_seq_lens: Resident KV length per request after allocation.
            request_rows: Explicit native batch row for each token-dropping request.
            observe_counts: Trailing query rows to capture per token-dropping request.
            compact_now: Per-request selection trigger.
            num_new_tokens: Scheduled query length per token-dropping request.

        Raises:
            ValueError: Unsupported KV layout, cascade attention or invalid
                query segmentation or observation count.
        """
        # The field exists in pinned vLLM and was removed in newer metadata.
        if getattr(attn_metadata, "use_cascade", False):
            raise ValueError("Token dropping MVP does not support cascade attention")

        self._request_ids = list(request_ids)
        self._request_rows = list(request_rows)

        query_start_loc = attn_metadata.query_start_loc
        if self._request_rows and (
            min(self._request_rows) < 0
            or max(self._request_rows) + 1 >= query_start_loc.shape[0]
        ):
            raise ValueError("Token-drop request/query segmentation mismatch")
        self._compact_now = list(compact_now)
        self._prepare_query_observation_plan(
            query_start_loc, observe_counts, num_new_tokens
        )
        self._seq_lens = list(physical_seq_lens)
        self._block_table = attn_metadata.block_table

    def _prepare_query_observation_plan(
        self,
        query_start_loc: torch.Tensor,
        observe_counts: list[int],
        scheduled_tokens: list[int],
    ) -> None:
        """Plan a device-side gather of each request's trailing observed Q tokens.

        Args:
            query_start_loc: Native cumulative query offsets by batch row.
            observe_counts: Requested Q observation count per token-dropping request.
            scheduled_tokens: Scheduled token count per request, in the same order.

        Raises:
            ValueError: Counts are inconsistent with the scheduled tokens or rows.
        """
        active: list[tuple[str, int, int, int]] = []
        for request_id, worker_row, num_new_tokens, count in zip(
            self._request_ids,
            self._request_rows,
            scheduled_tokens,
            observe_counts,
            strict=True,
        ):
            if type(count) is not int or count < 0 or count > num_new_tokens:
                raise ValueError("Token-drop invalid Q capture count")
            if count:
                active.append((request_id, worker_row, int(num_new_tokens), count))

        if not active:
            return

        device = query_start_loc.device
        rows = torch.as_tensor(
            [worker_row for _, worker_row, _, _ in active],
            dtype=torch.long,
            device=device,
        )
        starts = query_start_loc.index_select(0, rows).long()

        index_parts: list[torch.Tensor] = []
        slices: list[tuple[str, int, int]] = []
        offset = 0
        for idx, (request_id, _, num_new_tokens, count) in enumerate(active):
            indices = (
                torch.arange(count, dtype=torch.long, device=device)
                + starts[idx]
                + num_new_tokens
                - count
            )
            index_parts.append(indices)
            slices.append((request_id, offset, offset + count))
            offset += count

        self._query_observation_indices = torch.cat(index_parts)
        self._query_observation_slices = slices

    def _flush_query_observations(self) -> None:
        """Deliver complete per-layer Q observations before compaction.

        Incomplete capture or recoverable plugin errors quarantine affected
        requests before any KV mutation. CUDA synchronization errors propagate.
        """
        if self._query_observation_slices and set(self._observed_queries) != set(
            self._layer_names
        ):
            # No KV writes or algorithm history updates yet. Skip this step
            # rather than letting incomplete Q history corrupt selection.
            logger.warning("Skipping token-drop compaction: incomplete Q capture")
            for request_id, _, _ in self._query_observation_slices:
                self._disable_compaction(request_id)
            assert self._compact_now is not None
            self._compact_now = [False] * len(self._compact_now)
            self._observed_queries.clear()
            return
        if not self._observed_queries:
            return

        for request_id, start, end in self._query_observation_slices:
            try:
                self._request_algorithms[request_id].observe_token_queries(
                    {
                        layer_name: observed[start:end]
                        for layer_name, observed in self._observed_queries.items()
                    }
                )
            except (ValueError, RuntimeError) as exc:
                # No KV writes have occurred yet. A poisoned CUDA stream,
                # however, must not be treated as a recoverable error.
                observed = next(iter(self._observed_queries.values()))
                synchronize_stream(observed.device, current_stream(observed.device))
                assert self._compact_now is not None
                self._compact_now[self._request_ids.index(request_id)] = False
                self._disable_compaction(request_id)
                logger.exception(
                    "Skipping token-drop compaction after Q observation error: %s",
                    exc,
                )
        self._observed_queries.clear()

    def _slots_for_request(self, row: int, seq_len: int) -> torch.Tensor:
        """Map resident positions to slots using the prepared native block row."""
        assert self._block_table is not None
        device = self._kv_caches[self._layer_names[0]].device
        positions = torch.arange(seq_len, device=device)
        block_ids = self._block_table[row, positions // self._block_size].long()
        return block_ids * self._block_size + positions % self._block_size

    def _compact_request(
        self,
        worker_row: int,
        seq_len: int,
        algorithm: TokenDropAlgorithm,
    ) -> int | None:
        """Validate every layer before any destructive GPU KV write.

        Args:
            worker_row: Request row in the native block table.
            seq_len: Current physical resident length.
            algorithm: Request-local selection plugin.

        Returns:
            Retained physical length after synchronized writes, or None if
            selection fails before mutation.

        Raises:
            RuntimeError: CUDA synchronization or destructive write fails.
        """
        slots = self._slots_for_request(worker_row, seq_len)
        views = {
            name: PagedKVSequenceView(self._kv_caches[name], slots)
            for name in self._layer_names
        }
        # Algorithm failures at this stage leave original KV untouched.
        try:
            kept_by_layer = algorithm.select_kept_token_positions(
                {name: KVReadView(view) for name, view in views.items()}
            )
        except (ValueError, RuntimeError) as exc:
            # A poisoned CUDA context cannot safely continue decoding.
            synchronize_stream(slots.device, current_stream(slots.device))
            logger.exception("Skipping token-drop compaction before mutation: %s", exc)
            return None

        if not isinstance(kept_by_layer, Mapping) or set(kept_by_layer) != set(
            self._layer_names
        ):
            logger.warning("Skipping token-drop compaction: invalid layer selection")
            return None

        kept_len: int | None = None
        for name in self._layer_names:
            indices = kept_by_layer[name]
            kv_heads = int(self._kv_caches[name].shape[3])
            if (
                not isinstance(indices, torch.Tensor)
                or indices.ndim != 2
                or indices.shape[1] != kv_heads
                or indices.device != slots.device
                or indices.dtype not in (torch.int32, torch.int64)
            ):
                logger.warning("Skipping token-drop compaction: invalid index tensor")
                return None
            count = int(indices.shape[0])
            if not 0 < count <= seq_len or (kept_len is not None and kept_len != count):
                logger.warning(
                    "Skipping token-drop compaction: mismatched retained count"
                )
                return None
            kept_len = count

            # The explicit GPU check runs before the first in-place write.
            # A CUDA/device failure here is not assumed to be recoverable.
            if not bool(torch.all((indices >= 0) & (indices < seq_len)).item()):
                logger.warning("Skipping token-drop compaction: out-of-range indices")
                return None

        # Preflight .item() above synchronizes the current stream. Writes below
        # are stream-ordered; completion is synchronized after the writes.
        for name, view in views.items():
            view.compact_kv_in_place(kept_by_layer[name])

        # Never publish resident length until all writes are complete/successful.
        # Failure after writes is NOT a no-op: let it propagate to engine recovery.
        synchronize_stream(slots.device, current_stream(slots.device))
        assert kept_len is not None
        return kept_len

    def _clear_step(self) -> None:
        """Release step-local state, preserving request history."""
        self._request_ids = []
        self._request_rows = []
        self._query_observation_indices = None
        self._query_observation_slices = []
        self._observed_queries.clear()
        self._seq_lens = None
        self._block_table = None
        self._compact_now = None
