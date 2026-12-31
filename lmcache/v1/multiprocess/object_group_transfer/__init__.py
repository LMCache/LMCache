# SPDX-License-Identifier: Apache-2.0
"""Object-group KV transfer for the multiprocess server.

Each chunk moves between its L1 object and the paged KV cache through the
transfer engine its object selects. See
``docs/design/v1/multiprocess/lmcache_driven_transfer_copy_paths.md``.
"""

# First Party
from lmcache.v1.multiprocess.object_group_transfer.direct_copy import (
    direct_transfer_supported,
    run_direct_transfer,
)
from lmcache.v1.multiprocess.object_group_transfer.dispatch import (
    transfer_kv_per_object_group,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    retrieve_dma_contexts,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    build_dma_contexts,
    reset_l1_engine_choices,
    use_nic_dma_for_dram_l1,
)
from lmcache.v1.multiprocess.object_group_transfer.planning import (
    batched_iteration_with_skip,
    downsample_and_stage_block_ids,
)
from lmcache.v1.multiprocess.object_group_transfer.unfull_chunk import (
    DeferredBlockIds,
    get_unfull_chunk_layout_desc,
    get_unfull_chunk_staging_buffer,
    has_unfull_chunk_lead_block,
    split_unfull_chunk_block_ids,
    transfer_unfull_chunk,
    trim_unfull_chunk_block_ids,
)

__all__ = [
    "DeferredBlockIds",
    "batched_iteration_with_skip",
    "build_dma_contexts",
    "direct_transfer_supported",
    "downsample_and_stage_block_ids",
    "get_unfull_chunk_layout_desc",
    "get_unfull_chunk_staging_buffer",
    "has_unfull_chunk_lead_block",
    "reset_l1_engine_choices",
    "retrieve_dma_contexts",
    "run_direct_transfer",
    "split_unfull_chunk_block_ids",
    "transfer_kv_per_object_group",
    "transfer_unfull_chunk",
    "trim_unfull_chunk_block_ids",
    "use_nic_dma_for_dram_l1",
]
