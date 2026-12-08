# SPDX-License-Identifier: Apache-2.0
"""Transfer of a request's trailing unfull chunk."""

# Standard
from itertools import accumulate
from typing import Sequence

# Third Party
import torch

# First Party
from lmcache import device_ops
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import (
    StagingBuffer,
    StepTransfer,
    UnfullChunkBulkyTransfer,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    maybe_execute_unfull_chunk_transfer,
    run_step,
    select_engine,
)
from lmcache.v1.platform.base.cache_context import BaseCacheContext
import lmcache.lmcache_native as lmcache_native


def has_unfull_chunk_lead_block(
    cache_context: BaseCacheContext, kernel_group_id: int
) -> bool:
    """Return whether a kernel group's unfull-chunk objects have a lead block.

    Args:
        cache_context: The cache context containing the KV cache information.
        kernel_group_id: Index of the kernel group.

    Returns:
        True for a sliding-window group whose window is narrower than a chunk.

    Notes:
        Such a group keeps only the last window of blocks per chunk. An
        unfull chunk can end inside a block, and the window of the next token
        then also needs the block before them (the lead block; NIXL keeps the
        same ``cdiv(W, T) + 1`` blocks for P/D).
    """
    return (
        cache_context.kv_layer_groups_manager.get_subchunk_sw_size_tokens(
            kernel_group_id
        )
        < cache_context.lmcache_tokens_per_chunk
    )


def get_unfull_chunk_layout_desc(
    cache_context: BaseCacheContext, object_group_id: int
) -> MemoryLayoutDesc:
    """Return the memory layout of an object group's unfull-chunk objects.

    Args:
        cache_context: The cache context containing the KV cache information.
        object_group_id: Index of the object group whose layout to build.

    Returns:
        The object group's full-chunk layout followed by one single-block
        entry per kernel group with a lead block (see
        :func:`has_unfull_chunk_lead_block`); the full-chunk layout itself
        when there is none.

    Notes:
        Assumes the ``2LTD`` object layout: the token (slot) dimension is the
        second to last of every shape, so a one-block entry replaces it with
        the block's slots. Entries are appended, so every regular region keeps
        its full-chunk offset.
    """
    kv_groups_manager = cache_context.kv_layer_groups_manager
    kernel_group_ids = kv_groups_manager.object_groups[
        object_group_id
    ].kernel_group_indices
    shapes: list[torch.Size] = []
    dtypes: list[torch.dtype] = []
    for kernel_group_id in kernel_group_ids:
        shape, dtype = cache_context.get_kernel_group_shape_dtype(
            cache_context.lmcache_tokens_per_chunk, kernel_group_id
        )
        shapes.append(shape)
        dtypes.append(dtype)
    for index, kernel_group_id in enumerate(kernel_group_ids):
        if has_unfull_chunk_lead_block(cache_context, kernel_group_id):
            slots_per_block = kv_groups_manager.kernel_groups[
                kernel_group_id
            ].slots_per_block
            shapes.append(
                torch.Size((*shapes[index][:-2], slots_per_block, shapes[index][-1]))
            )
            dtypes.append(dtypes[index])
    return MemoryLayoutDesc(shapes=shapes, dtypes=dtypes)


class DeferredBlockIds:
    """An unfull chunk's fitted block ids, copied to the GPU on first use.

    The direct copy reads block ids from host lists only. Staging them on
    the GPU costs a host-to-GPU copy on the transfer's stream, ahead of the
    unfull chunk's data, so the copy is made only when an object takes the
    staged path, and once for all the objects of one unfull chunk.

    Not thread-safe: one transfer's handler owns an instance.
    """

    def __init__(
        self,
        cache_context: BaseCacheContext,
        block_ids_host: list[list[int]],
        *,
        for_retrieve: bool = False,
    ) -> None:
        """
        Args:
            cache_context: The cache context whose block id buffer stages
                the ids.
            block_ids_host: The fitted block ids per kernel group (the lists
                :func:`trim_unfull_chunk_block_ids` fitted in place). Not
                copied: they must not change while the instance is in use.
            for_retrieve: Whether the staged IDs are for an H2D retrieve; when
                True on a dual-stream cache context, stages into the context's
                dedicated retrieve block-ID buffer.
        """
        self._cache_context = cache_context
        self._block_ids_host = block_ids_host
        self._for_retrieve = for_retrieve
        self._staged: list[torch.Tensor] | None = None

    @property
    def host(self) -> list[list[int]]:
        """The fitted block ids as host lists, per kernel group."""
        return self._block_ids_host

    def staged(self) -> list[torch.Tensor]:
        """Return the block ids on the GPU, staging them on the first call.

        Must be called under the transfer's stream: the staging copy is
        queued on the current stream, ahead of whatever reads the ids.

        Returns:
            One GPU tensor of block ids per kernel group (see
            :meth:`BaseCacheContext.stage_block_ids`).
        """
        if self._staged is None:
            if (
                self._for_retrieve
                and getattr(self._cache_context, "has_separate_retrieve_stream", False)
                is True
            ):
                self._staged = self._cache_context.stage_block_ids(
                    self._block_ids_host, for_retrieve=True
                )
            else:
                self._staged = self._cache_context.stage_block_ids(self._block_ids_host)
        return self._staged


def trim_unfull_chunk_block_ids(
    cache_context: BaseCacheContext,
    block_ids: list[list[int]],
    num_tokens: int,
    skip_first_n_tokens: int = 0,
) -> tuple[list[int], list[int]]:
    """Fit an unfull chunk's block id lists to the chunk layout.

    Host work only: nothing is queued on the stream. Wrap the fitted lists
    in a :class:`DeferredBlockIds` to stage them when a copy needs them.

    Args:
        cache_context: The cache context containing the KV cache information.
        block_ids: One block id list per kernel group, covering only the
            unfull chunk. Fitted in place.
        num_tokens: Tokens in the unfull chunk.
        skip_first_n_tokens: Leading tokens of the unfull chunk not to write
            on retrieve: the engine's prefix cache already holds them in
            blocks other requests read. A multiple of every group's block
            size, below ``num_tokens``.

    Returns:
        The number of leading blocks to skip (padding plus blocks below
        ``skip_first_n_tokens``) and the number of lead blocks to copy (0 or
        1), both indexed by kernel group.

    Raises:
        ValueError: If a kernel group has no block id.

    Notes:
        Each list keeps its last ``keep`` blocks (the group's per-chunk
        window in blocks), plus the lead block when one is needed. The copy
        kernel needs exactly that many per object, so a shorter list is
        padded at the front and the padding is skipped
        (``skip_prefix_n_blocks``). Store and retrieve fit lists the same
        way, so block ``i`` maps to the same object slot on both sides.
    """
    kv_groups_manager = cache_context.kv_layer_groups_manager
    skip_blocks: list[int] = []
    lead_blocks: list[int] = []
    for kernel_group_id in range(kv_groups_manager.num_kernel_groups):
        if not block_ids[kernel_group_id]:
            raise ValueError(f"unfull chunk has no block for group {kernel_group_id}")
        window_tokens = kv_groups_manager.get_subchunk_sw_size_tokens(kernel_group_id)
        keep = cache_context.calculate_num_blocks(
            min(cache_context.lmcache_tokens_per_chunk, window_tokens),
            kernel_group_id,
        )
        lead = 0
        if has_unfull_chunk_lead_block(cache_context, kernel_group_id):
            tokens_per_block = kv_groups_manager.kernel_groups[
                kernel_group_id
            ].tokens_per_block
            # The next token attends to [num_tokens - W + 1, num_tokens).
            window_blocks = (
                -(-num_tokens // tokens_per_block)
                - max(0, num_tokens - window_tokens + 1) // tokens_per_block
            )
            lead = int(window_blocks > keep)
        group_block_ids = block_ids[kernel_group_id]
        kept = group_block_ids[-(keep + lead) :]
        engine_held_blocks = cache_context.calculate_num_blocks(
            skip_first_n_tokens, kernel_group_id
        )
        # A lead block the engine already holds is not copied at all.
        if lead and len(group_block_ids) - len(kept) < engine_held_blocks:
            kept, lead = kept[1:], 0
        padding = keep + lead - len(kept)
        block_ids[kernel_group_id] = kept[:1] * padding + kept
        skip_blocks.append(
            padding
            + max(0, engine_held_blocks - (len(group_block_ids) - len(kept)) - lead)
        )
        lead_blocks.append(lead)
    return skip_blocks, lead_blocks


def get_unfull_chunk_staging_buffer(
    cache_context: BaseCacheContext,
    object_group_id: int,
    staging: StagingBuffer | None = None,
) -> torch.Tensor | None:
    """Return the staging region an object group's unfull-chunk object uses.

    Args:
        cache_context: The GPU cache context containing the KV cache information.
        object_group_id: Index of the object group being copied.
        staging: Where the object is staged; default: the cache context.

    Returns:
        The object group's first (batch, object-group) slot when no kernel
        group has a lead block. Otherwise the start of the staging buffer,
        sized to the object; None when the object does not fit there.

    Notes:
        An object with lead-block regions is larger than one slot, so it
        stages at the start of the staging buffer
        (:meth:`BaseCacheContext.get_temp_staging_buffer`), spanning the
        following slots; transfers on the stream run in order, so nothing
        else uses them meanwhile. An engine with staging of its own passes
        it as staging.
    """
    staging = cache_context if staging is None else staging
    kernel_group_ids = cache_context.kv_layer_groups_manager.object_groups[
        object_group_id
    ].kernel_group_indices
    if not any(
        has_unfull_chunk_lead_block(cache_context, kernel_group_id)
        for kernel_group_id in kernel_group_ids
    ):
        return staging.get_temp_object_group_buffer(0, object_group_id)
    layout = get_unfull_chunk_layout_desc(cache_context, object_group_id)
    return staging.get_temp_staging_buffer(
        sum(
            shape.numel() * dtype.itemsize
            for shape, dtype in zip(layout.shapes, layout.dtypes, strict=True)
        )
    )


def _unfull_chunk_regions(
    cache_context: BaseCacheContext, object_group_id: int
) -> tuple[list[tuple[int, int]], dict[int, tuple[int, int]]]:
    """Return where an object group's unfull-chunk object holds each block run.

    Args:
        cache_context: The cache context containing the KV cache information.
        object_group_id: Index of the object group.

    Returns:
        The (offset, bytes) of each kernel group's window region, in the
        object group's kernel group order, and of each lead region, by
        kernel group (see :func:`get_unfull_chunk_layout_desc`).
    """
    kernel_group_ids = cache_context.kv_layer_groups_manager.object_groups[
        object_group_id
    ].kernel_group_indices
    layout = get_unfull_chunk_layout_desc(cache_context, object_group_id)
    sizes = [
        shape.numel() * dtype.itemsize
        for shape, dtype in zip(layout.shapes, layout.dtypes, strict=True)
    ]
    offsets = list(accumulate(sizes, initial=0))
    num_regular = len(kernel_group_ids)
    lead_group_ids = [
        kernel_group_id
        for kernel_group_id in kernel_group_ids
        if has_unfull_chunk_lead_block(cache_context, kernel_group_id)
    ]
    regular_regions = [(offsets[i], sizes[i]) for i in range(num_regular)]
    # Lead regions follow the regular ones, one per group that has one.
    lead_regions = {
        kernel_group_id: (offsets[num_regular + i], sizes[num_regular + i])
        for i, kernel_group_id in enumerate(lead_group_ids)
    }
    return regular_regions, lead_regions


def transfer_unfull_chunk(
    cache_context: BaseCacheContext,
    block_ids: DeferredBlockIds,
    skip_blocks: list[int],
    lead_blocks: list[int],
    memory_obj: MemoryObj,
    object_group_id: int,
    object_buffer: torch.Tensor,
    direction: "lmcache_native.TransferDirection",
) -> int:
    """Copy one object group's unfull-chunk object to or from the GPU.

    Args:
        cache_context: The GPU cache context containing the KV cache information.
        block_ids: The block ids :func:`trim_unfull_chunk_block_ids` fitted,
            shared by all the unfull chunk's objects. They are staged on the
            GPU here, once, when an object takes the staged path.
        skip_blocks: Leading padding blocks per kernel group, from
            :func:`trim_unfull_chunk_block_ids`.
        lead_blocks: Lead blocks per kernel group, from the same call.
        memory_obj: The unfull chunk's object for this object group.
        object_group_id: Index of the object group being copied.
        object_buffer: The object's staging region, from
            :func:`get_unfull_chunk_staging_buffer`.
        direction: H2D (retrieve) or D2H (store).

    Returns:
        The bytes that crossed between the object and the GPU: the copied
        blocks when the engine moved the object by a path of its own, the
        whole object when it was staged.

    Raises:
        NotImplementedError: If an object is owned by a peer.

    Notes:
        The engine ``memory_obj`` selects may move it by a path of its own
        (host memory: the direct copy a full chunk takes), which queues
        nothing but the object's data on the stream; otherwise it is staged
        by that engine.
    """
    engine = select_engine(cache_context, memory_obj)
    regular_regions, lead_regions = _unfull_chunk_regions(
        cache_context, object_group_id
    )
    copied_bytes = maybe_execute_unfull_chunk_transfer(
        engine,
        cache_context,
        UnfullChunkBulkyTransfer(
            memory_obj,
            object_group_id,
            direction,
            block_ids.host,
            skip_blocks,
            lead_blocks,
            regular_regions,
            lead_regions,
        ),
    )
    if copied_bytes is not None:
        return copied_bytes

    def staging_regions(staging: StagingBuffer) -> list[torch.Tensor]:
        # The caller resolved the context's own region already.
        if staging is cache_context:
            return [object_buffer]
        region = get_unfull_chunk_staging_buffer(
            cache_context, object_group_id, staging
        )
        if region is None:
            raise ValueError("The unfull chunk does not fit its staging slots")
        return [region]

    def launch_kernels(staging: StagingBuffer, block_ids: list[torch.Tensor]) -> None:
        _launch_unfull_chunk_kernels(
            cache_context,
            block_ids,
            skip_blocks,
            lead_blocks,
            object_group_id,
            staging_regions(staging)[0],
            direction,
            staging,
        )

    # First staged object of the unfull chunk: the ids go to the GPU here,
    # on the stream ahead of its copies and kernels.
    block_ids_gpu = block_ids.staged()
    run_step(
        engine,
        cache_context,
        StepTransfer(
            [memory_obj], block_ids_gpu, staging_regions, launch_kernels, direction
        ),
    )
    return memory_obj.get_size()


def _launch_unfull_chunk_kernels(
    cache_context: BaseCacheContext,
    block_ids_gpu: list[torch.Tensor],
    skip_blocks: list[int],
    lead_blocks: list[int],
    object_group_id: int,
    object_buffer: torch.Tensor,
    direction: "lmcache_native.TransferDirection",
    staging: StagingBuffer,
) -> None:
    """Launch the unfull chunk's kernels for an object in staging."""
    kernel_group_ids = cache_context.kv_layer_groups_manager.object_groups[
        object_group_id
    ].kernel_group_indices
    regular_regions, lead_regions = _unfull_chunk_regions(
        cache_context, object_group_id
    )
    if lead_regions:
        base_ptr = object_buffer.data_ptr()
        regular_ptrs = [base_ptr + offset for offset, _ in regular_regions]
        lead_ptrs = {
            kernel_group_id: base_ptr + offset
            for kernel_group_id, (offset, _) in lead_regions.items()
        }
    else:
        regular_ptrs = [
            staging.get_temp_kernel_group_buffer(0, kernel_group_id).data_ptr()
            for kernel_group_id in kernel_group_ids
        ]
        lead_ptrs = {}

    for kernel_group_id, regular_ptr in zip(
        kernel_group_ids, regular_ptrs, strict=True
    ):
        group_block_ids = block_ids_gpu[kernel_group_id]
        lead = lead_blocks[kernel_group_id]
        if lead:
            device_ops.multi_layer_block_kv_transfer(
                cache_context.get_kernel_group_kv_pointers(kernel_group_id),
                [lead_ptrs[kernel_group_id]],
                group_block_ids[:lead],
                cache_context.device,
                direction,
                cache_context.get_shape_desc(kernel_group_id),
                cache_context.kv_layer_groups_manager.kernel_groups[
                    kernel_group_id
                ].slots_per_block,
                cache_context.get_engine_kv_format(kernel_group_id),
                0,
            )
        device_ops.multi_layer_block_kv_transfer(
            cache_context.get_kernel_group_kv_pointers(kernel_group_id),
            [regular_ptr],
            group_block_ids[lead:],
            cache_context.device,
            direction,
            cache_context.get_shape_desc(kernel_group_id),
            cache_context.get_slots_per_chunk_in_sw(kernel_group_id),
            cache_context.get_engine_kv_format(kernel_group_id),
            skip_blocks[kernel_group_id],
        )


def split_unfull_chunk_block_ids(
    block_ids: list[list[int]],
    blocks_per_chunk: Sequence[int],
    num_chunks: int,
    has_unfull_chunk: bool,
) -> tuple[list[list[int]], list[list[int]]]:
    """Split a transfer's block IDs into its full chunks' and its unfull chunk's.

    The unfull chunk's block IDs follow the ``num_chunks`` full chunks' in
    every kernel group.

    Args:
        block_ids: Block IDs per kernel group for the whole transfer.
        blocks_per_chunk: Blocks in one full chunk per kernel group.
        num_chunks: Number of full chunks in the transfer.
        has_unfull_chunk: Whether the transfer ends with an unfull chunk.

    Returns:
        ``(full_chunk_block_ids, unfull_chunk_block_ids)``; the second is
        empty when ``has_unfull_chunk`` is False.
    """
    if not has_unfull_chunk:
        return block_ids, []
    full_lengths = [num_chunks * bpc for bpc in blocks_per_chunk]
    return (
        [ids[:n] for ids, n in zip(block_ids, full_lengths, strict=True)],
        [ids[n:] for ids, n in zip(block_ids, full_lengths, strict=True)],
    )
