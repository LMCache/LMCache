# SPDX-License-Identifier: Apache-2.0
"""Transfer one object group's full chunks: split them by transfer engine
and give each run to its engine's context."""

# Standard
from functools import partial
from typing import Sequence, cast

# Third Party
import torch

# First Party
from lmcache.v1.common.assembled_chunk import ChunkSource
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import BulkyTransfer
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    maybe_execute_bulky_transfer,
    run_step,
    split_into_runs,
)
from lmcache.v1.multiprocess.object_group_transfer.staged_copy import run_staged_loop
from lmcache.v1.platform.base.cache_context import BaseCacheContext
import lmcache.lmcache_native as lmcache_native


def transfer_kv_per_object_group(
    cache_context: BaseCacheContext,
    block_ids_gpu: list[torch.Tensor],
    memory_objs: Sequence[ChunkSource | None],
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
        block_ids_gpu: Block IDs on the GPU, per kernel group. The caller
            stages them with :func:`downsample_and_stage_block_ids`; for each
            kernel group ``i``, ``len(block_ids_gpu[i])`` is
            ``len(memory_objs)`` times the blocks kept per chunk in that group.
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
    # A context that moves a whole run reads only its own run, whose chunks
    # are all L1 objects; the assembled engine's context moves none.
    l1_objs = cast(Sequence[MemoryObj | None], memory_objs)
    for engine, start, end in split_into_runs(cache_context, memory_objs):
        transfer = BulkyTransfer(
            l1_objs,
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
            block_ids_gpu,
            memory_objs,
            object_group_id,
            batch_size,
            skip_first_n_tokens,
            direction,
            run_step=partial(run_step, engine, cache_context),
            chunk_range=(start, end),
        )
