# SPDX-License-Identifier: Apache-2.0
"""vLLM integration adaptors for token dropping."""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable
from functools import wraps
from typing import TYPE_CHECKING

# Third Party
import numpy as np
import torch

# First Party
from lmcache.integration.vllm.experimental.token_drop_scheduler import (
    clear_resident_kv_tokens,
    get_resident_kv_tokens,
    set_resident_kv_tokens,
)
from lmcache.integration.vllm.utils import extract_request_configs_from_request

if TYPE_CHECKING:
    # Third Party
    from vllm.sequence import IntermediateTensors
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    # First Party
    from lmcache.integration.vllm.experimental.token_drop import (
        LMCacheMPTokenDropRequestState,
    )


_SUPPORTED_VLLM_VERSION = "0.25.1"


def _check_vllm_version() -> None:
    # Third Party
    from vllm.version import __version__ as vllm_version

    # Strip local version labels (+cpu, +cu130, ...) and keep the release only.
    if vllm_version.split("+", 1)[0] != _SUPPORTED_VLLM_VERSION:
        raise RuntimeError(
            f"Token dropping requires vLLM {_SUPPORTED_VLLM_VERSION}, "
            f"got {vllm_version}"
        )


class _ResidentKVRequestView:
    """Let the allocator read resident KV length without changing the request."""

    def __init__(self, request, resident_kv_length):
        self._request = request
        self._resident_kv_length = resident_kv_length

    @property
    def num_computed_tokens(self):
        return self._resident_kv_length

    def __getattr__(self, name):
        """Read other attributes from the original request."""
        return getattr(self._request, name)


def _allocate_with_resident_frontier(
    original, manager, request, num_new_tokens, *args, **kwargs
):
    request_id = request.request_id
    resident_kv_length = get_resident_kv_tokens(request_id)
    if resident_kv_length is None:
        return original(manager, request, num_new_tokens, *args, **kwargs)
    if request.num_computed_tokens == 0 or "lmcache.token_drop" not in (
        extract_request_configs_from_request(request) or {}
    ):
        # A preempted request must recompute from the logical beginning.
        clear_resident_kv_tokens(request_id)
        return original(manager, request, num_new_tokens, *args, **kwargs)

    # These are vLLM 0.25.1 allocate_slots() options. Prefix/external KV,
    # speculative or encoder tokens, and full-sequence admission need
    # extra allocation handling that token dropping doesn't support in the MVP.
    if (
        args
        or kwargs.get("new_computed_blocks") is not None
        or any(
            kwargs.get(name)
            for name in (
                "num_new_computed_tokens",
                "num_external_computed_tokens",
                "num_lookahead_tokens",
                "num_encoder_tokens",
                "full_sequence_must_fit",
            )
        )
    ):
        raise ValueError("Unsupported token-drop physical allocation mode")

    new_blocks = original(
        manager,
        _ResidentKVRequestView(request, resident_kv_length),
        num_new_tokens,
        *args,
        **kwargs,
    )

    if new_blocks is not None:
        new_resident_kv_length = min(
            resident_kv_length + num_new_tokens, manager.max_model_len
        )
        set_resident_kv_tokens(request_id, new_resident_kv_length)
    return new_blocks


def install_token_drop_allocator_adapter() -> None:
    """Install the resident-frontier allocation hook for vLLM 0.25.1."""
    _check_vllm_version()

    # Third Party
    from vllm.v1.core.kv_cache_manager import KVCacheManager

    original_allocate_slots = KVCacheManager.allocate_slots
    adapter_marker = "_lmcache_token_drop_allocator_adapter"
    if getattr(original_allocate_slots, adapter_marker, False):
        return

    @wraps(original_allocate_slots)
    def wrapped_allocate_slots(self, *args, **kwargs):
        return _allocate_with_resident_frontier(
            original_allocate_slots, self, *args, **kwargs
        )

    # Prevent wrapping the allocator more than once.
    setattr(wrapped_allocate_slots, adapter_marker, True)
    KVCacheManager.allocate_slots = wrapped_allocate_slots


def install_token_drop_prefix_caching_publication_guard() -> None:
    """Prevent token-dropping requests from publishing KV blocks to the prefix cache.

    In-place KV compaction requires private blocks from initial allocation.
    Prefix-cache lookup must be disabled separately before enabling token dropping.
    """
    _check_vllm_version()

    # Third Party
    from vllm.v1.core.block_pool import BlockPool

    # Wrap BlockPool.cache_full_blocks() to skip publication for
    # token-dropping requests.
    original_cache_full_blocks = BlockPool.cache_full_blocks
    guard_marker = "_lmcache_token_drop_prefix_caching_publication_guard"
    if getattr(original_cache_full_blocks, guard_marker, False):
        return

    @wraps(original_cache_full_blocks)
    def cache_full_blocks_with_publication_guard(self, request, *args, **kwargs):
        if "lmcache.token_drop" in (
            extract_request_configs_from_request(request) or {}
        ):
            return
        return original_cache_full_blocks(self, request, *args, **kwargs)

    # Prevent wrapping the prefix-cache publication method more than once.
    setattr(cache_full_blocks_with_publication_guard, guard_marker, True)
    BlockPool.cache_full_blocks = cache_full_blocks_with_publication_guard


def _prepare_resident_kv_mapping(
    runner: GPUModelRunner,
    scheduler_output: SchedulerOutput,
    states: list[LMCacheMPTokenDropRequestState],
) -> tuple[dict[int, tuple[int, list[int]]], torch.Tensor] | None:
    """Update token-dropping block-table rows and prepare physical slot positions.

    Call after native batch reorder and before the block table is copied to
    the GPU. Resident lengths include the tokens scheduled for this step.
    Block IDs come from the scheduler's private allocation. Validate all affected
    rows before modifying the table.

    Args:
        runner: Model runner with its reordered input batch.
        scheduler_output: Current schedule, including per-request token counts.
        states: Scheduled token-dropping states; assign their worker rows in place.

    Returns:
        A mapping from worker row to (resident length, private block IDs) and
        the physical positions in batch order on the runner device. None if
        no rows need remapping.

    Raises:
        RuntimeError: Invalid token-dropping row, resident length or block mapping.
    """
    batch = runner.input_batch
    row_by_request_id = batch.req_id_to_index
    if len({state.request_id for state in states}) != len(states):
        raise RuntimeError("Duplicate request IDs in token-drop batch metadata")
    for state in states:
        if state.request_id not in row_by_request_id:
            raise RuntimeError("Token-drop request missing from worker batch")
        state.worker_row = row_by_request_id[state.request_id]

    table = batch.block_table
    rows_to_remap: dict[int, tuple[int, list[int]]] = {}
    scheduled_counts = scheduler_output.num_scheduled_tokens
    for state in states:
        row = state.worker_row
        num_tokens = scheduled_counts[state.request_id]
        resident_length = int(state.resident_kv_tokens)
        block_ids = state.physical_block_ids
        if block_ids is None:
            expected = int(batch.num_computed_tokens_cpu[row]) + num_tokens
            if resident_length != expected:
                raise RuntimeError(
                    "Token-drop resident KV diverges from logical length "
                    "without authoritative private block IDs"
                )
            continue
        if num_tokens <= 0 or resident_length < num_tokens or not block_ids:
            raise RuntimeError(
                "Invalid scheduled token count, resident KV length or block IDs"
            )
        if len(table.block_tables) != 1:
            raise RuntimeError("Token dropping supports one KV group")
        block_size = table.block_tables[0].block_size
        if len(block_ids) * block_size < resident_length or any(
            block <= 0 for block in block_ids
        ):
            raise RuntimeError(
                "Token-drop physical block mapping is invalid or incomplete"
            )
        rows_to_remap[row] = (resident_length, block_ids)
    if not rows_to_remap:
        return None

    # Normal rows retain their logical positions.
    physical_positions = np.empty(
        scheduler_output.total_num_scheduled_tokens, dtype=np.int64
    )
    token_offset = 0
    for row, request_id in enumerate(batch.req_ids):
        num_tokens = scheduled_counts[request_id]
        start = int(batch.num_computed_tokens_cpu[row])
        if row in rows_to_remap:
            resident_length, _ = rows_to_remap[row]
            start = resident_length - num_tokens
        physical_positions[token_offset : token_offset + num_tokens] = (
            np.arange(num_tokens) + start
        )
        token_offset += num_tokens

    for row, (_, block_ids) in rows_to_remap.items():
        table.add_row((block_ids,), row)
    physical_positions_gpu = torch.from_numpy(physical_positions).to(
        device=runner.positions.device
    )
    return rows_to_remap, physical_positions_gpu


def _execute_model_with_resident_kv(
    original: Callable[
        ..., ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None
    ],
    runner: GPUModelRunner,
    scheduler_output: SchedulerOutput,
    intermediate_tensors: IntermediateTensors | None,
) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
    """Execute a model step with resident KV addressing for token-dropping requests.

    Requires the pinned synchronous V1 runner without speculative decoding.
    Keep token indexing, RoPE, and sampling logical. Use resident lengths
    for attention. Restore temporary hooks even on failure; block-table
    writes are not rolled back.

    Args:
        original: Unbound native execute_model method.
        runner: Model runner.
        scheduler_output: Current schedule.
        intermediate_tensors: Native pipeline input.

    Returns:
        The native execution result.

    Raises:
        RuntimeError: Invalid token-dropping metadata or block mapping.
    """
    states = getattr(
        scheduler_output.kv_connector_metadata, "token_drop_requests", None
    )
    if not states:
        return original(runner, scheduler_output, intermediate_tensors)

    table = runner.input_batch.block_table
    original_commit = table.commit_block_table
    original_mapping = table.compute_slot_mapping
    has_instance_commit = "commit_block_table" in vars(table)
    has_instance_mapping = "compute_slot_mapping" in vars(table)

    def restore_commit() -> None:
        if has_instance_commit:
            table.commit_block_table = original_commit
        elif "commit_block_table" in vars(table):
            delattr(table, "commit_block_table")

    def restore_mapping() -> None:
        if has_instance_mapping:
            table.compute_slot_mapping = original_mapping
        elif "compute_slot_mapping" in vars(table):
            delattr(table, "compute_slot_mapping")

    def commit_block_table_with_resident_kv(num_reqs: int) -> None:
        restore_commit()
        remapping = _prepare_resident_kv_mapping(runner, scheduler_output, states)
        if remapping is not None:
            rows_to_remap, physical_positions_gpu = remapping

            def compute_slot_mapping_with_resident_kv(
                num_reqs: int,
                query_start_loc: torch.Tensor,
                positions: torch.Tensor,
            ) -> None:
                restore_mapping()
                # Keep the native logical positions for token indexing and RoPE.
                original_mapping(num_reqs, query_start_loc, physical_positions_gpu)
                # The native sampling mask is already logical. Replace only
                # the KV-facing lengths before attention metadata is built.
                rows = list(rows_to_remap)
                resident_lengths = [length for length, _ in rows_to_remap.values()]
                runner.seq_lens[rows] = torch.tensor(
                    resident_lengths,
                    dtype=runner.seq_lens.dtype,
                    device=runner.seq_lens.device,
                )
                runner.optimistic_seq_lens_cpu[rows] = torch.tensor(
                    resident_lengths, dtype=runner.optimistic_seq_lens_cpu.dtype
                )

            table.compute_slot_mapping = compute_slot_mapping_with_resident_kv
        original_commit(num_reqs)

    try:
        table.commit_block_table = commit_block_table_with_resident_kv
        return original(runner, scheduler_output, intermediate_tensors)
    finally:
        restore_commit()
        restore_mapping()


def install_token_drop_worker_adapter(runner_cls: type[GPUModelRunner]) -> None:
    """Install the resident KV addressing hook on the runner class.

    Call at startup after validating token-dropping configuration.
    Installation is idempotent. Normal-only batches use native execution.

    Args:
        runner_cls: Native V1 GPU model runner class.

    Raises:
        RuntimeError: Unsupported vLLM version.
    """
    _check_vllm_version()
    original = runner_cls.execute_model
    marker = "_lmcache_token_drop_worker_adapter"
    if getattr(original, marker, False):
        return

    @wraps(original)
    def wrapped_execute_model(
        self: GPUModelRunner,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> ModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        return _execute_model_with_resident_kv(
            original, self, scheduler_output, intermediate_tensors
        )

    setattr(wrapped_execute_model, marker, True)
    runner_cls.execute_model = wrapped_execute_model
