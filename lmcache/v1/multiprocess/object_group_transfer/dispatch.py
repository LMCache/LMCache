# SPDX-License-Identifier: Apache-2.0
"""Transfer one object group's full chunks: split them by transfer engine
and give each run to its engine's context."""

# Standard
from functools import partial
from typing import Sequence

# Third Party
import torch

# First Party
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import BulkyTransfer
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    maybe_execute_bulky_transfer,
    run_step,
    split_into_runs,
)
from lmcache.v1.multiprocess.object_group_transfer.planning import (
    resolve_staged_block_ids,
)
from lmcache.v1.multiprocess.object_group_transfer.staged_copy import run_staged_loop
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.platform.base.object_group_transfer import StagedBlockIds
import lmcache.lmcache_native as lmcache_native


def transfer_kv_per_object_group(
    cache_context: BaseCacheContext,
    block_ids_gpu: list[torch.Tensor] | StagedBlockIds,
    memory_objs: Sequence[MemoryObj | None],
    object_group_id: int,
    batch_size: int,
    skip_first_n_tokens: int,
    direction: "lmcache_native.TransferDirection",
    *,
    transfer_key: str,
    block_ids_host: Sequence[Sequence[int]] = (),
) -> None:
    """Transfer one object group's chunks, each by the engine its L1 object
    selects. Runs are issued in chunk order on the context's stream.

    An engine's context may move a run by a path of its own; otherwise the
    run is staged one batch at a time.

    Args:
        cache_context: Cache context of the KV cache.
        block_ids_gpu: Block IDs on the GPU per kernel group, or a deferred
            provider staged on first non-direct copy use. The caller prepares
            them with :func:`downsample_block_ids` (wrapped in
            :class:`DeferredBlockIds`) or
            :func:`downsample_and_stage_block_ids`; for each kernel group
            ``i``, ``len(staged[i])`` is ``len(memory_objs)`` times the blocks
            kept per chunk in that group.
        memory_objs: One object per chunk; a None entry raises on retrieve and
            skips its batch on store.
        object_group_id: Object group index.
        batch_size: Chunks per batch.
        skip_first_n_tokens: Leading tokens not written, to leave shared blocks
            alone.
        direction: H2D (retrieve) or D2H (store).
        transfer_key: Operation id for phase timing.
        block_ids_host: Block IDs as host lists; empty forces the kernel path.

    Raises:
        ValueError: If a None entry is found on retrieve.
        NotImplementedError: If an object is owned by a peer.
    """
    for engine, start, end in split_into_runs(cache_context, memory_objs):
        transfer = BulkyTransfer(
            memory_objs,
            object_group_id,
            (start, end),
            skip_first_n_tokens,
            direction,
            batch_size,
            transfer_key,
            block_ids_gpu,
            block_ids_host,
        )
        if maybe_execute_bulky_transfer(engine, cache_context, transfer):
            continue
        run_staged_loop(
            cache_context,
            resolve_staged_block_ids(block_ids_gpu),
            memory_objs,
            object_group_id,
            batch_size,
            skip_first_n_tokens,
            direction,
            run_step=partial(run_step, engine, cache_context),
            chunk_range=(start, end),
        )
