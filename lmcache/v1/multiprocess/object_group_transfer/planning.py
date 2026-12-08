# SPDX-License-Identifier: Apache-2.0
"""Batching, block-id downsampling and skip arithmetic shared by every copy path."""

# Standard
from itertools import islice
from typing import Generator, Sequence

# Third Party
import torch

# First Party
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.object_group_transfer import StagedBlockIds


class DeferredBlockIds:
    """Block IDs on the host, copied to the GPU on first staged use.

    The direct copy reads block IDs from host lists only. Staging them on
    the GPU costs a host-to-GPU copy on the transfer's stream, ahead of the
    chunk data, so the copy is made only when an object or run takes a
    kernel-staged path, and at most once per transfer.

    Not thread-safe: one transfer's handler owns an instance.
    """

    def __init__(
        self, cache_context: BaseCacheContext, block_ids_host: list[list[int]]
    ) -> None:
        """
        Args:
            cache_context: The cache context whose block id buffer stages
                the ids.
            block_ids_host: Fitted or downsampled host block id lists per
                kernel group. Not copied: they must not change while the
                instance is in use.
        """
        self._cache_context = cache_context
        self._block_ids_host = block_ids_host
        self._staged: list[torch.Tensor] | None = None

    @property
    def host(self) -> list[list[int]]:
        """The block ids as host lists, per kernel group."""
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
            self._staged = self._cache_context.stage_block_ids(self._block_ids_host)
        return self._staged


def resolve_staged_block_ids(
    block_ids: list[torch.Tensor] | StagedBlockIds,
) -> list[torch.Tensor]:
    """Return materialized GPU block-ID tensors, staging on demand if deferred.

    Args:
        block_ids: Already-staged GPU tensors or a deferred provider.

    Returns:
        One GPU tensor of block IDs per kernel group.
    """
    if isinstance(block_ids, list):
        return block_ids
    return block_ids.staged()


def batched_iteration_with_skip(
    lst: Sequence,
    batch_size: int,
    skip_count: int,
) -> Generator[tuple[int, tuple], None, None]:
    """Utility function to iterate over a list in batches with an initial skip.

    Args:
        lst: The list to iterate over.
        batch_size: The size of each batch.
        skip_count: The number of items to skip at the start of the list.

    Yields:
        Tuples of (batch_start_idx, batch) where batch is a tuple of items
        from the list, and batch_start_idx is the "original" index of the first
        item in the batch.

    Raises:
        ValueError: If batch_size is less than 1 or skip_count is negative.

    Note:
        Batch_idx is the index of the batch in the original list, accounting
        for the skipped items. For example, if skip_count is 10 and batch_size
        is 5, the first yielded batch will have batch_start_idx=10.
    """
    if batch_size < 1:
        raise ValueError("batch size must be at least one")
    if skip_count < 0:
        raise ValueError("skip_count must be non-negative")

    it = iter(lst)
    # Skip the initial items
    for _ in range(skip_count):
        next(it, None)
    batch_start_idx = skip_count
    while batch := tuple(islice(it, batch_size)):
        yield batch_start_idx, batch
        batch_start_idx += len(batch)


def downsample_block_ids(
    cache_context: BaseCacheContext,
    block_ids: list[list[int]],
) -> None:
    """Cut the block id lists in place to skip the unneeded blocks in a chunk.

    Host work only: nothing is queued on the stream. Wrap the downsampled
    lists in a :class:`DeferredBlockIds` to stage them when a copy path needs
    GPU block IDs, or call :func:`downsample_and_stage_block_ids` to stage
    eagerly.

    This mainly targets the case where a portion of the blocks are not
    needed for every chunk, such as deepseek v4's swa cache.

    Note that we do NOT do any object-level skipping here.

    Args:
        cache_context: The cache context containing the KV cache information.
        block_ids: The original block id lists, indexed by LMCache KV group
            index. Downsampled in place.

    Example:
        If a model have 2 kernel groups, one is full attention with block size 32,
        one is swa attention with block size 32 and sliding window size 64, and
        LMCache has a chunk size of 128. And there are 2 chunks in total (256 tokens).

        The input will be:
        [
          [1, 2, 3, 4, 5, 6, 7, 8],  # block ids for the full attention group
          [11, 12, 13, 14, 15, 16, 17, 18], # block ids for the swa attention group
        ]

        In-place result:
        [
          [1, 2, 3, 4, 5, 6, 7, 8],  # full attention group still needs all block ids
          [13, 14, 17, 18], # swa attention group only needs the last 2 block per chunk
        ]
    """
    num_kernel_groups = cache_context.kv_layer_groups_manager.num_kernel_groups
    for kernel_group_id in range(num_kernel_groups):
        subchunk_sw_size_tokens = (
            cache_context.kv_layer_groups_manager.get_subchunk_sw_size_tokens(
                kernel_group_id
            )
        )
        tokens_per_chunk = min(
            cache_context.lmcache_tokens_per_chunk, subchunk_sw_size_tokens
        )
        keep_blocks_per_chunk = cache_context.calculate_num_blocks(
            tokens_per_chunk, kernel_group_id
        )
        total_blocks_per_chunk = cache_context.calculate_num_blocks(
            cache_context.lmcache_tokens_per_chunk, kernel_group_id
        )

        new_block_ids = []
        old_block_ids = block_ids[kernel_group_id]
        assert len(old_block_ids) % total_blocks_per_chunk == 0, (
            f"len(block_ids[{kernel_group_id}]) should be a multiple "
            f"of total_blocks_per_chunk ({total_blocks_per_chunk}), but got "
            f"{len(old_block_ids)}"
        )

        for i in range(0, len(old_block_ids), total_blocks_per_chunk):
            chunk_block_ids = old_block_ids[i : i + total_blocks_per_chunk]
            new_block_ids.extend(chunk_block_ids[-keep_blocks_per_chunk:])

        block_ids[kernel_group_id] = new_block_ids


def downsample_and_stage_block_ids(
    cache_context: BaseCacheContext,
    block_ids: list[list[int]],
) -> list[torch.Tensor]:
    """Cut the block id lists to skip the unneeded blocks in a chunk and
    stage them into GPU tensors for later use.

    Args:
        cache_context: The cache context containing the KV cache information.
        block_ids: The original block id lists, indexed by LMCache KV group index.

    Returns:
        The cut block id lists staged on GPU, indexed by LMCache KV group index.

    Note:
        This function has some coupled logic with transfer_kv_per_object_group.
        The caller needs to make sure that the block ids seen by
        transfer_kv_per_object_group are produced by this function or
        :func:`downsample_block_ids`.
    """
    downsample_block_ids(cache_context, block_ids)
    return cache_context.stage_block_ids(block_ids)


def resolve_chunk_range(
    num_chunks: int,
    chunk_range: tuple[int, int] | None,
    num_chunks_to_skip: int,
) -> tuple[int, int]:
    """Return the ``[start, end)`` chunks a copy path moves.

    Args:
        num_chunks: Chunks in the transfer.
        chunk_range: The path's chunks; None means all.
        num_chunks_to_skip: Leading chunks outside the sliding window.

    Returns:
        The first chunk to move and one past the last.
    """
    start, end = (0, num_chunks) if chunk_range is None else chunk_range
    return max(start, num_chunks_to_skip), end
