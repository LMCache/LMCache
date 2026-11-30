# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Standard
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal
import enum
import uuid

# Third Party
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorMetadata,
    KVConnectorWorkerMetadata,
)
from vllm.v1.request import RequestStatus
from vllm.v1.utils import ConstantList

try:
    # Third Party
    from vllm.utils.torch_utils import token_ids_to_tensor
except ImportError:
    # Older vLLM versions do not provide token_ids_to_tensor.
    token_ids_to_tensor = None  # type: ignore[assignment]

# Third Party
import torch

# First Party
from lmcache.integration.vllm.utils import (
    apply_lora_tag,
    apply_mm_hashes_to_token_ids,
    extract_mm_features,
    extract_request_configs_from_request,
)
from lmcache.integration.vllm.vllm_multi_process_adapter import LoadStoreOp
from lmcache.v1.common.group_view import slice_block_ids_per_group
from lmcache.v1.common.recomputed_writeback import RecomputedWriteback, WritebackTicket
from lmcache.v1.common.token_codec import (
    TOKEN_STRIDE,
    num_packed_tokens,
    pack_token_ids,
)

if TYPE_CHECKING:
    # Third Party
    from vllm.v1.request import Request

    # First Party
    from lmcache.integration.vllm.experimental import LMCacheMPQRequestMetadata


def _make_token_ids_tensor(token_ids: Sequence[int]) -> torch.Tensor:
    """Convert token IDs to a tensor without unpacking supported buffers."""
    if token_ids_to_tensor is None:
        return torch.tensor(token_ids)
    return token_ids_to_tensor(token_ids)


class LMCacheMPRequestState(enum.Enum):
    """
    State machine:
    PREFETCHING -- update_state_after_alloc --> WAITING_FOR_LOAD
    WAITING_FOR_LOAD -- process_loading_requests --> READY
    READY -- failed async load --> BYPASS_LMCACHE
    BYPASS_LMCACHE -- update_state_after_alloc --> READY
    """

    PREFETCHING = enum.auto()
    WAITING_FOR_LOAD = enum.auto()
    READY = enum.auto()
    BYPASS_LMCACHE = enum.auto()


@dataclass
class LMCacheMPRequestTracker:
    # NOTE: this class used vLLM data structures, should be part of
    # vLLM integration code

    _request: "Request"

    request_id: str

    # Read-only list to track the token ids
    all_token_ids: ConstantList[int]
    num_prompt_tokens: int

    # Block ids will be updated at update_states_after_alloc and
    # during generation. Keyed by engine_group_idx; non-HMA models use 0.
    allocated_block_ids: dict[int, list[int]] = field(default_factory=dict)

    # Number of scheduled tokens in this request. We keep tracking this to
    # avoid saving tokens whose KV has not been computed yet.
    num_scheduled_tokens: int = 0

    # vLLM's num_computed_tokens + tokens scheduled in the latest step.
    num_engine_computed_tokens: int = 0

    # Number of tokens stored will be initialized when lookup the external
    # hit tokens and will be updated when processing new requests and cached
    # requests. It counts full chunks only, so it stays a multiple of the
    # chunk size; unfull chunks are tracked in ``unfull_chunk_boundaries``.
    num_stored_tokens: int = 0

    # A terminal, validated attention-only delivery failure can rewind engine
    # computation without invalidating the healthy external stored prefix.
    preserved_store_frontier: int = 0

    # Whether a STORE was sent to the workers since this tracker was created.
    store_scheduled: bool = False

    # Staging load operation -- save vllm and lmcache hit tokens during lookup
    num_vllm_hit_tokens: int = 0
    num_lmcache_hit_tokens: int = 0

    # Boundaries (token counts) of the unfull chunks LMCache holds for this
    # request's prompt (stored by it, or found by its lookup), so none is
    # stored twice.
    unfull_chunk_boundaries: set[int] = field(default_factory=set)

    # Whether the request generates nothing past its first token, so no
    # later forward writes its blocks after the prompt-end step.
    ends_at_prompt: bool = False

    # Main state
    state: LMCacheMPRequestState = LMCacheMPRequestState.PREFETCHING

    cache_salt: str = ""
    request_configs: dict[str, Any] | None = None
    max_offload_tokens: int | None = None
    lookup_started_at: float | None = None

    # Prefix tokens the LMCache lookup skipped because vLLM's APC covers them,
    # chunk-aligned; frozen at submit, unlike the per-poll num_vllm_hit_tokens.
    apc_covered_tokens: int = 0

    # Sticky: after a shrink, the request looks up the full prefix from token 0.
    need_full_lookup: bool = False

    # Lock ranges left by abandoned lookups, released with the next FREE.
    pending_free_ranges: list[tuple[int, int]] = field(default_factory=list)

    mm_adjusted_prompt_ids: list[int] = field(default_factory=list)

    # Packed prefix of the logical token sequence, grown in place. A request
    # emits one op per scheduler step, so repacking the whole sequence each
    # time would put the context length back on the scheduler's critical path.
    packed_tokens: bytearray = field(default_factory=bytearray)

    def __init__(self, request: "Request"):
        self._request = request
        self.writeback = RecomputedWriteback()
        self.writeback_generation = uuid.uuid4().hex
        self.request_id = request.request_id
        self.cache_salt: str = request.cache_salt or ""
        self.request_configs = apply_lora_tag(
            extract_request_configs_from_request(request), request.lora_request
        )
        self.max_offload_tokens = (self.request_configs or {}).get(
            "lmcache.max_offload_tokens"
        )
        self.lookup_started_at = None
        self.all_token_ids = request.all_token_ids
        self.num_prompt_tokens = request.num_prompt_tokens
        self.allocated_block_ids = {}
        self.num_engine_computed_tokens = 0
        self.num_stored_tokens = 0
        self.preserved_store_frontier = 0
        self.store_scheduled = False
        self.num_vllm_hit_tokens = 0
        self.num_lmcache_hit_tokens = 0
        self.unfull_chunk_boundaries = set()
        # Pooling requests carry no sampling params and never decode.
        sampling_params = getattr(request, "sampling_params", None)
        self.ends_at_prompt = sampling_params is None or sampling_params.max_tokens == 1
        self.apc_covered_tokens = 0
        self.need_full_lookup = False
        self.pending_free_ranges = []
        self.state = LMCacheMPRequestState.PREFETCHING
        self.packed_tokens = bytearray()
        self.mm_adjusted_prompt_ids = []
        mm_hashes, mm_positions = extract_mm_features(request)
        if mm_hashes and mm_positions:
            prompt_token_ids = request.prompt_token_ids
            assert prompt_token_ids is not None
            prompt_ids = _make_token_ids_tensor(prompt_token_ids)
            apply_mm_hashes_to_token_ids(prompt_ids, mm_hashes, mm_positions)
            self.mm_adjusted_prompt_ids = prompt_ids.tolist()

    ####
    # Check the state of the request
    ####
    def needs_retrieve(self) -> bool:
        """Check whether the current request needs retrieve, will be used
        update_stage_after_alloc"""
        return (
            self.num_lmcache_hit_tokens > self.num_vllm_hit_tokens
            and self.state
            not in (
                LMCacheMPRequestState.READY,
                LMCacheMPRequestState.BYPASS_LMCACHE,
            )
        )

    def is_ready_for_retrieving(self) -> bool:
        """Check whether the current request is ready for retrieving,
        will be used in process_loading_requests"""
        return (
            self.state == LMCacheMPRequestState.WAITING_FOR_LOAD
            and self.needs_retrieve()
        )

    ####
    # Update internal states
    ####
    def increase_num_scheduled_tokens(self, num_new_tokens: int):
        self.num_scheduled_tokens += num_new_tokens

    def update_num_engine_computed_tokens(
        self, num_computed_tokens: int, num_new_tokens: int
    ):
        """Record vLLM's computed-prefix end for the current step."""
        self.num_engine_computed_tokens = num_computed_tokens + num_new_tokens

    def increase_num_stored_tokens(self, num_new_tokens: int):
        """Increase the number of stored tokens for the current request
        This function will be called when processing the cached requests.
        """
        self.num_stored_tokens += num_new_tokens

    def append_block_ids(
        self,
        new_block_ids: tuple[list[int], ...],
        relocation_window: int = 0,
    ) -> None:
        """Append one step's block ids, per engine group.

        An id already in one of the last ``relocation_window`` tracked
        slots is a moved block: that slot is set to 0 before the id is
        appended. The null id 0 is never matched. With
        ``relocation_window=0`` the ids are appended as-is.

        Examples, each starting from tracked ``[10, 11, 12, 13]`` with
        ``relocation_window=2``::

            append [12, 14] -> [10, 11, 0, 13, 12, 14]   # 12 was in the last 2
            append [10, 14] -> [10, 11, 12, 13, 10, 14]  # 10 was not

        Args:
            new_block_ids: Block ids reported this step, one list per engine
                group.
            relocation_window: Number of tail slots checked for a moved
                block; 0 disables the check.
        """
        for engine_group_idx, group_block_ids in enumerate(new_block_ids):
            if not group_block_ids:
                continue
            block_ids = self.allocated_block_ids.setdefault(engine_group_idx, [])
            if relocation_window == 0:
                block_ids.extend(group_block_ids)
                continue
            prev_len = len(block_ids)
            window_start = max(0, prev_len - relocation_window)
            # A relocated block keeps its id: only its slot changes. An id seen
            # again within the window is that block, so null its old slot.
            for block_id in group_block_ids:
                if block_id != 0:
                    for slot in range(window_start, prev_len):
                        if block_ids[slot] == block_id:
                            block_ids[slot] = 0
                            break
                block_ids.append(block_id)

    def replace_block_ids(self, block_ids: tuple[list[int], ...]) -> None:
        """Refresh the engine's authoritative mapping after private KV adoption."""
        self.allocated_block_ids = {gid: list(ids) for gid, ids in enumerate(block_ids)}

    @property
    def internal_replay(self) -> bool:
        """Whether this tracker belongs to private engine replay, never storage."""
        return bool(getattr(self._request, "is_internal_kv_repair", False))

    def num_allocated_blocks(self) -> dict[int, int]:
        return {
            engine_group_idx: len(blocks)
            for engine_group_idx, blocks in self.allocated_block_ids.items()
        }

    def get_token_ids(self, start: int, end: int) -> list[int]:
        """Return token IDs used for LMCache key derivation.

        Multimodal placeholder spans are replaced with values derived from
        their multimodal identifiers. Only the requested range is built.

        Args:
            start: Absolute start position.
            end: Absolute end position (exclusive).

        Returns:
            The key-derivation token IDs in ``[start, end)``.
        """
        num_prompt_tokens = len(self.mm_adjusted_prompt_ids)
        if end <= num_prompt_tokens:
            return self.mm_adjusted_prompt_ids[start:end]
        if start >= num_prompt_tokens:
            return self.all_token_ids[start:end]
        return (
            self.mm_adjusted_prompt_ids[start:]
            + self.all_token_ids[num_prompt_tokens:end]
        )

    def packed_token_ids(self) -> bytes:
        """Return the whole current token sequence, packed.

        Returns:
            Every current token ID in packed form.
        """
        packed_so_far = num_packed_tokens(self.packed_tokens)
        total = len(self.all_token_ids)
        # A tracker outliving a streaming turn cannot assume the sequence
        # only grows: `Scheduler._update_request_as_session` truncates it in
        # place. The boundary token also catches an equally long next turn.
        if packed_so_far and (
            total < packed_so_far
            or self.get_token_ids(packed_so_far - 1, packed_so_far)[0]
            != int.from_bytes(self.packed_tokens[-TOKEN_STRIDE:], "big")
        ):
            self.packed_tokens = bytearray()
            packed_so_far = 0
        if total > packed_so_far:
            self.packed_tokens += self._pack_token_ids(packed_so_far, total)
        return bytes(self.packed_tokens)

    def _pack_token_ids(self, start: int, end: int) -> bytes:
        if self.mm_adjusted_prompt_ids:
            return pack_token_ids(self.get_token_ids(start, end))

        # Old vLLM sequences use the generic path; new vLLM exposes the
        # current prompt-and-decode TokenBuffer through prefill_token_ids.
        token_ids = getattr(self._request, "prefill_token_ids", self.all_token_ids)
        return pack_token_ids(token_ids, start, end)

    ####
    # For debugging
    ####
    def __repr__(self) -> str:
        return (
            f"LMCacheMPRequestTracker(request_id={self.request_id}, "
            f"num_tokens={len(self.all_token_ids)}, "
            f"num_allocated_blocks="
            f"{self.num_allocated_blocks()}, "
            f"num_stored_tokens={self.num_stored_tokens}, "
            f"vllm_hit_tokens={self.num_vllm_hit_tokens}, "
            f"lmcache_hit_tokens={self.num_lmcache_hit_tokens}, "
            f"state={self.state})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    @property
    def committed_tokens(self) -> int:
        """Engine-completed position, excluding the currently planned forward."""
        # Async allocation records an external claim before its delivery is
        # judged. A failed range there has not been regenerated by a forward.
        if self._request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            return 0
        return max(
            0,
            self._request.num_computed_tokens
            - getattr(self._request, "num_in_flight_tokens", 0),
        )


@dataclass
class LMCacheMPRequestMetadata:
    request_id: str
    direction: Literal["STORE", "RETRIEVE"]
    op: LoadStoreOp
    cache_salt: str = ""
    request_configs: dict[str, Any] | None = None
    transfer_generation: int | None = None

    @staticmethod
    def GetWritebackMetadata(
        tracker: LMCacheMPRequestTracker,
        span: tuple[int, int],
        group_tokens_per_block: list[int],
        *,
        group_id: int = 0,
    ) -> tuple["LMCacheMPRequestMetadata", WritebackTicket]:
        """Snapshot committed missing KV for ordinary STORE, preserving the cursor.

        Args:
            tracker: Owner whose completed forward made this range valid.
            span: Exact chunk-aligned token range below the committed boundary.
            group_tokens_per_block: Engine group block geometry.
            group_id: Attention engine group to store; other groups use null
                source blocks and are skipped by ordinary STORE.

        Returns:
            Normal STORE metadata and its revisioned bookkeeping ticket.
        """
        start, end = span
        ticket = tracker.writeback.begin(start, end, group_id=group_id)
        blocks = slice_block_ids_per_group(
            tracker.allocated_block_ids, group_tokens_per_block, start, end
        )
        blocks = [
            ids if gid == group_id else [0] * len(ids) for gid, ids in enumerate(blocks)
        ]
        metadata = LMCacheMPRequestMetadata(
            request_id=tracker.request_id,
            direction="STORE",
            op=LoadStoreOp(
                token_bytes=tracker.packed_token_ids(),
                block_ids=blocks,
                start=start,
                end=end,
            ),
            cache_salt=tracker.cache_salt,
            request_configs={
                **(tracker.request_configs or {}),
                "recomputed_writeback_id": ticket.identity,
            },
        )
        return metadata, ticket

    @staticmethod
    def GetStoreMetadata(
        tracker: LMCacheMPRequestTracker,
        lmcache_tokens_per_chunk: int,
        group_tokens_per_block: list[int],
        *,
        save_decode_cache: bool = False,
    ) -> "LMCacheMPRequestMetadata | None":
        """
        Generate the store metadata for the current request tracker.

        Args:
            tracker: The request tracker to generate the metadata from.
            lmcache_tokens_per_chunk: the number of tokens in a LMCache data chunk
            group_tokens_per_block: per-engine-group tokens covered by one
                paged chunk (one block ID) of that group, i.e. the group's
                KV cache spec ``block_size``. Must each divide
                ``lmcache_tokens_per_chunk`` (hybrid models can mix different
                values); ``0`` marks a scratch group that is never stored.
            save_decode_cache: Whether to store chunks containing generated
                tokens. Defaults to storing only complete chunks within the
                initial prompt, including when decode fills its partial tail.

        Returns:
            Metadata for newly storable chunks, or None when no complete
            permitted chunk is available. Retrieval is unaffected.
        """
        # NOTE: the invariant here is that `num_stored_tokens` should
        # always be a multiple of `lmcache_tokens_per_chunk`
        # TODO: This should be checked every time we update the num_stored_tokens
        #
        # Why computed_tokens uses max(num_vllm_hit_tokens, num_lmcache_hit_tokens):
        #
        # Both values represent a prefix of tokens whose KV data is already
        # available (either from vLLM APC or from LMCache), so they must NOT
        # be summed (that would double-count the overlapping prefix).
        #
        # * num_lmcache_hit_tokens: LMCache-hit tokens are already counted in
        #   num_stored_tokens (set during lookup), so they must be included
        #   here to keep the upper bound consistent.  They are NOT re-stored.
        # * num_vllm_hit_tokens: LMCache stores in units of chunks, so
        #   num_lmcache_hit_tokens is rounded DOWN to the nearest chunk
        #   boundary.  When vLLM APC hits more tokens than that rounded value
        #   (e.g. APC=704 tokens, LMCache=512 tokens after chunk alignment),
        #   using only num_lmcache_hit_tokens would set the upper bound too
        #   low and silently skip the APC-hit tokens that fall between the
        #   two values, causing under-storing.  Taking the max ensures we
        #   always use the tighter (larger) of the two hit counts.
        #
        # Lower bound: vLLM's real computed position. Partial hybrid hits
        # (e.g. DCP) start past the floored vLLM hit.
        computed_tokens = max(
            tracker.num_scheduled_tokens
            + max(tracker.num_vllm_hit_tokens, tracker.num_lmcache_hit_tokens),
            tracker.num_engine_computed_tokens,
        )
        # Each group covers ``len(block_ids) * tokens_per_block`` tokens; the
        # storable prefix is bounded by the least-covered group (e.g.
        # gemma-4 sliding: one 32-token ID covers 2x the tokens of a
        # 16-token full-attention ID).
        allocated_lengths = tracker.num_allocated_blocks()
        allocated_tokens = min(
            (
                allocated_lengths.get(engine_group_idx, 0) * tokens_per_block
                for engine_group_idx, tokens_per_block in enumerate(
                    group_tokens_per_block
                )
                if tokens_per_block > 0
            ),
            default=0,
        )
        min_available_tokens = min(
            len(tracker.all_token_ids),
            allocated_tokens,
            computed_tokens,
        )
        if not save_decode_cache:
            min_available_tokens = min(min_available_tokens, tracker.num_prompt_tokens)
        if tracker.max_offload_tokens is not None:
            min_available_tokens = min(min_available_tokens, tracker.max_offload_tokens)
        num_staging_tokens = min_available_tokens - tracker.num_stored_tokens
        num_chunks = num_staging_tokens // lmcache_tokens_per_chunk

        if num_chunks >= 1:
            start_token_idx = tracker.num_stored_tokens
            end_token_idx = start_token_idx + num_chunks * lmcache_tokens_per_chunk
            block_ids = slice_block_ids_per_group(
                tracker.allocated_block_ids,
                group_tokens_per_block,
                start_token_idx,
                end_token_idx,
            )
            token_bytes = tracker.packed_token_ids()
            op = LoadStoreOp(
                token_bytes=token_bytes,
                block_ids=block_ids,
                start=start_token_idx,
                end=end_token_idx,
            )

            ret = LMCacheMPRequestMetadata(
                request_id=tracker.request_id,
                direction="STORE",
                op=op,
                cache_salt=tracker.cache_salt,
                request_configs=tracker.request_configs,
            )

            # Update the request tracker
            tracker.increase_num_stored_tokens(end_token_idx - start_token_idx)
            return ret

        return None

    @staticmethod
    def GetUnfullChunkStoreMetadata(
        tracker: LMCacheMPRequestTracker,
        lmcache_tokens_per_chunk: int,
        group_tokens_per_block: list[int],
        tail_grid_tokens: int,
        boundary_state_blocks: Mapping[int, Mapping[int, int]],
        boundary_state_groups: Collection[int],
    ) -> list[tuple["LMCacheMPRequestMetadata", list[int]]]:
        """Generate store metadata for the prompt's newly storable unfull chunks.

        Terms: ``C`` is the LMCache chunk size, ``P`` the prompt length, ``g``
        the engine's prefix-cache grid, and ``B`` a boundary (a token count
        a later request can resume from). An unfull chunk covers ``[kC, B)``
        inside the prompt's last chunk, ``kC = floor((P - 1) / C) * C``.

        Two boundaries are stored:

        - Grid, for any request: with boundary-state groups (align-mode
          Mamba), every ``B < P`` the engine offers a boundary-state block for
          this step, in every such group; otherwise ``floor((P - 1) / g) * g``
          once computed.
        - Exact, ``B = P``, for a request that ends at its prompt
          (``tracker.ends_at_prompt``, e.g. a disaggregated prefill) once the
          prompt is computed. Skipped when ``P`` is a multiple of ``C``.

        Notes:
            The stored blocks are never rewritten after ``B``: attention rows
            below ``B`` stay fixed, and a boundary-state block is a copy. So
            the store is safe while the request keeps decoding. A boundary in
            ``tracker.unfull_chunk_boundaries`` (stored or hit already) is
            skipped; each stored boundary is added to it.

        Args:
            tracker: The request tracker to generate the metadata from.
            lmcache_tokens_per_chunk: The number of tokens in an LMCache chunk.
            group_tokens_per_block: Per-engine-group tokens covered by one
                block ID; ``0`` marks a scratch group.
            tail_grid_tokens: The engine's prefix-cache hit granularity, for
                a model without ``boundary_state_groups``.
            boundary_state_blocks: Boundary-state blocks the engine offered
                this step (vLLM's ``boundary_state_offloads``), as
                ``{boundary token: {engine group: block id}}``.
            boundary_state_groups: Engine groups whose state at a grid
                boundary must come from ``boundary_state_blocks``.

        Returns:
            One ``(metadata, boundary-state block IDs it reads)`` pair per newly
            storable unfull chunk, each with ``op.start = kC`` and
            ``op.end`` its boundary.
        """
        num_prompt_tokens = tracker.num_prompt_tokens
        chunk_start = (
            (num_prompt_tokens - 1)
            // lmcache_tokens_per_chunk
            * lmcache_tokens_per_chunk
        )
        computed_tokens = tracker.num_scheduled_tokens + max(
            tracker.num_vllm_hit_tokens, tracker.num_lmcache_hit_tokens
        )
        # Each boundary, with the boundary-state block per boundary-state group
        # it reads (empty: every block comes from the block table).
        boundaries: dict[int, list[int]] = {}
        if boundary_state_groups:
            for boundary, group_blocks in boundary_state_blocks.items():
                if boundary < num_prompt_tokens and all(
                    group in group_blocks for group in boundary_state_groups
                ):
                    boundaries[boundary] = [
                        group_blocks[group] for group in boundary_state_groups
                    ]
        else:
            tail_boundary = (
                (num_prompt_tokens - 1) // tail_grid_tokens * tail_grid_tokens
            )
            if computed_tokens >= tail_boundary:
                boundaries[tail_boundary] = []
        if (
            tracker.ends_at_prompt
            and computed_tokens >= num_prompt_tokens
            # A chunk-aligned prompt length is a full chunk's.
            and num_prompt_tokens % lmcache_tokens_per_chunk != 0
        ):
            boundaries[num_prompt_tokens] = []

        max_boundary = num_prompt_tokens
        if tracker.max_offload_tokens is not None:
            max_boundary = min(max_boundary, tracker.max_offload_tokens)
        stores: list[tuple[LMCacheMPRequestMetadata, list[int]]] = []
        for boundary, boundary_state_block_ids in sorted(boundaries.items()):
            if (
                not chunk_start < boundary <= max_boundary
                or boundary in tracker.unfull_chunk_boundaries
            ):
                continue
            block_ids = slice_block_ids_per_group(
                tracker.allocated_block_ids,
                group_tokens_per_block,
                chunk_start,
                boundary,
                include_unfull_chunk=True,
            )
            if boundary_state_block_ids:
                for group, block_id in zip(
                    boundary_state_groups, boundary_state_block_ids, strict=True
                ):
                    block_ids[group][-1] = block_id
            tracker.unfull_chunk_boundaries.add(boundary)
            stores.append(
                (
                    LMCacheMPRequestMetadata(
                        request_id=tracker.request_id,
                        direction="STORE",
                        op=LoadStoreOp(
                            token_bytes=tracker.packed_token_ids(),
                            block_ids=block_ids,
                            start=chunk_start,
                            end=boundary,
                        ),
                        cache_salt=tracker.cache_salt,
                        request_configs=tracker.request_configs,
                    ),
                    boundary_state_block_ids,
                )
            )
        return stores

    @staticmethod
    def GetRetrieveMetadata(
        tracker: LMCacheMPRequestTracker,
        lmcache_tokens_per_chunk: int,
        group_tokens_per_block: list[int],
    ) -> "LMCacheMPRequestMetadata | None":
        """
        Generate the retrieve metadata for the current request tracker.

        Args:
            tracker: The request tracker to generate the metadata from.
            lmcache_tokens_per_chunk: the number of tokens in a LMCache data chunk
            group_tokens_per_block: per-engine-group tokens covered by one
                paged chunk (one block ID) of that group, i.e. the group's
                KV cache spec ``block_size``. Must each divide
                ``lmcache_tokens_per_chunk`` (hybrid models can mix different
                values); ``0`` marks a scratch group that is never retrieved.

        Note:
            A hit that does not end on a chunk boundary ends with the unfull
            chunk the lookup found; it is retrieved with the full chunks.
        """
        if not tracker.is_ready_for_retrieving():
            return None

        # |---------------------|-----------------|----------------|
        # | num_vllm_hit_tokens |
        # | lmcache chunk 1   | lmcache chunk 2   |
        #                     |  need to retrieve |

        start_token_idx = (
            tracker.num_vllm_hit_tokens
            // lmcache_tokens_per_chunk
            * lmcache_tokens_per_chunk
        )
        end_token_idx = tracker.num_lmcache_hit_tokens
        include_unfull_chunk = end_token_idx % lmcache_tokens_per_chunk != 0
        assert len(tracker.all_token_ids) >= end_token_idx, (
            "The number of tokens should be greater than or equal to the "
            "number of LMCache hit tokens. "
        )
        if end_token_idx > start_token_idx:
            block_ids = slice_block_ids_per_group(
                tracker.allocated_block_ids,
                group_tokens_per_block,
                start_token_idx,
                end_token_idx,
                include_unfull_chunk=include_unfull_chunk,
            )
            token_bytes = tracker.packed_token_ids()

            # Compute how many tokens at the start of the retrieve range
            # overlap with APC-shared blocks. The server must skip writing
            # to these positions to avoid a cross-stream data race: the
            # retrieve writes on the LMCache CUDA stream while concurrent
            # requests may read these APC-shared blocks on the vLLM stream.
            skip_first_n_tokens = tracker.num_vllm_hit_tokens - start_token_idx

            op = LoadStoreOp(
                token_bytes=token_bytes,
                block_ids=block_ids,
                start=start_token_idx,
                end=end_token_idx,
                skip_first_n_tokens=skip_first_n_tokens,
            )

            ret = LMCacheMPRequestMetadata(
                request_id=tracker.request_id,
                direction="RETRIEVE",
                op=op,
                cache_salt=tracker.cache_salt,
                request_configs={
                    **(tracker.request_configs or {}),
                    "recomputed_generation": tracker.writeback_generation,
                },
            )
            return ret

        return None


class LMCacheMPConnectorMetadata(KVConnectorMetadata):
    def __init__(self):
        super().__init__()
        self.requests: list[LMCacheMPRequestMetadata] = []
        self.q_requests: list[LMCacheMPQRequestMetadata] = []
        self.need_flush_before_forward: bool = False
        # Requests whose request_finished returned True since the last step.
        self.delay_free_req_ids: set[str] = set()

    def add_request_metadata(self, request_metadata: LMCacheMPRequestMetadata):
        self.requests.append(request_metadata)

    def add_q_capture_window(self, window: "LMCacheMPQRequestMetadata"):
        self.q_requests.append(window)

    def __len__(self):
        return len(self.requests)

    # For debugging
    def __str__(self):
        request_strs = []
        for req_meta in self.requests:
            request_strs.append(
                f"RequestMetadata(request_id={req_meta.request_id}, "
                f"direction={req_meta.direction}, "
                f"num_blocks={len(req_meta.op.flat_block_ids)}, "
                f"block_ids={req_meta.op.block_ids})"
            )
        return (
            f"need_flush_before_forward={self.need_flush_before_forward}; ["
            + "\n".join(request_strs)
            + "]"
        )

    def __repr__(self):
        return self.__str__()


@dataclass
class LMCacheMPWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker -> Scheduler load contradictions and ordinary STORE outcomes.

    Attributes:
        completed_store_requests: Newly completed stores of this worker, as
            ``{request_id: 1}``. ``aggregate()`` sums the counts across the
            workers of one step; the scheduler-side manager accumulates
            across steps and settles a store only once its count reaches
            ``world_size``.
        failed_store_requests: Requests whose store did not succeed on this
            worker, either with a failed result or dropped while unhealthy.
            Their completion receipts are still counted -- the pinned blocks
            must be unpinned either way -- but the scheduler additionally
            breaks the request's stored-prefix chain so later chunks are not
            stored unreachable. ``aggregate()`` unions the sets: one rank's
            failure breaks the chain even when the other ranks succeeded.
        failed_load_ranges: Exact token ranges and transfer generation whose
            delivery contradicted a previous lookup. Independent of the
            stored-prefix frontier.
        preserved_store_frontiers: Terminally covered external prefixes, keyed
            by request with storage generation and end position. Healthy
            recurrent delivery is required for hybrids. Dirty attention ranges
            remain independent; this does not acknowledge storage persistence.
        writeback_results: Missing-range operation identities mapped to normal
            STORE admission outcomes. These do not acknowledge L2 persistence.
        writeback_rank_results: TP STORE admission outcomes, retaining each
            engine rank so partial completions cannot release shared source pins.
        failed_rank_load_ranges: Request-specific ``(rank, group, start, end,
            storage_generation)`` failures for rank-targeted ordinary STORE.
    """

    completed_store_requests: dict[str, int]
    failed_store_requests: set[str] = field(default_factory=set)
    failed_load_ranges: dict[str, list[tuple[int, int, str]]] = field(
        default_factory=dict
    )
    writeback_results: dict[str, bool] = field(default_factory=dict)
    writeback_rank_results: dict[str, dict[int, bool]] = field(default_factory=dict)
    failed_rank_load_ranges: dict[str, list[tuple[int, int, int, int, str]]] = field(
        default_factory=dict
    )
    failed_group_load_ranges: dict[str, list[tuple[int, int, int, str]]] = field(
        default_factory=dict
    )

    # Request -> (storage-bookkeeping generation, covered external frontier).
    # Sent only after validating complete registered groups and healthy state;
    # dirty attention ranges still override this normal stored-prefix cursor.
    preserved_store_frontiers: dict[str, tuple[str, int]] = field(default_factory=dict)

    def aggregate(
        self, other: "KVConnectorWorkerMetadata"
    ) -> "KVConnectorWorkerMetadata":
        """Merge another worker's report of the same step into this one.

        Args:
            other: The report of another rank, for the same scheduler step.

        Returns:
            A new metadata whose completion counts are summed per request,
            and whose failed-request sets are unioned.
        """
        assert isinstance(other, LMCacheMPWorkerMetadata)
        merged = dict(self.completed_store_requests)
        for k, v in other.completed_store_requests.items():
            merged[k] = merged.get(k, 0) + v
        loads = {rid: list(spans) for rid, spans in self.failed_load_ranges.items()}
        for rid, spans in other.failed_load_ranges.items():
            loads.setdefault(rid, []).extend(spans)
        grouped = {
            rid: list(spans) for rid, spans in self.failed_group_load_ranges.items()
        }
        for rid, spans in other.failed_group_load_ranges.items():
            grouped.setdefault(rid, []).extend(spans)
        frontiers = dict(self.preserved_store_frontiers)
        for rid, (generation, end) in other.preserved_store_frontiers.items():
            previous = frontiers.get(rid)
            if previous is None:
                frontiers[rid] = (generation, end)
            elif previous[0] == generation:
                frontiers[rid] = (generation, min(previous[1], end))
            else:
                frontiers[rid] = ("", 0)
        results = dict(self.writeback_results)
        for identity, success in other.writeback_results.items():
            results[identity] = results.get(identity, True) and success
        rank_results = {
            identity: dict(ranks)
            for identity, ranks in self.writeback_rank_results.items()
        }
        for identity, ranks in other.writeback_rank_results.items():
            merged_ranks = rank_results.setdefault(identity, {})
            for rank, success in ranks.items():
                merged_ranks[rank] = merged_ranks.get(rank, True) and success
        rank_loads = {
            rid: list(spans) for rid, spans in self.failed_rank_load_ranges.items()
        }
        for rid, spans in other.failed_rank_load_ranges.items():
            rank_loads.setdefault(rid, []).extend(spans)
        return LMCacheMPWorkerMetadata(
            failed_load_ranges=loads,
            failed_group_load_ranges=grouped,
            preserved_store_frontiers=frontiers,
            writeback_results=results,
            writeback_rank_results=rank_results,
            failed_rank_load_ranges=rank_loads,
            completed_store_requests=merged,
            failed_store_requests=(
                self.failed_store_requests | other.failed_store_requests
            ),
        )
