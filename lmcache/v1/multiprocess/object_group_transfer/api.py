# SPDX-License-Identifier: Apache-2.0
"""What a transfer is made of.

A bulky transfer is a run of consecutive chunks of one engine, offered to
the engine as a whole. If the engine does not take it, it is split into step
transfers, one per batch: the objects to stage and the kernels of that batch.
"""

# Standard
from dataclasses import dataclass
from typing import Callable, Protocol, Sequence

# Third Party
import torch

# First Party
from lmcache.v1.common.assembled_chunk import ChunkSource
from lmcache.v1.memory_management import MemoryObj
import lmcache.lmcache_native as lmcache_native


class StagingBuffer(Protocol):
    """Where a step is staged; chunk i is in slot i. A cache context is one."""

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        """Flat uint8 region of one object group of chunk batch_idx."""
        ...

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        """One kernel group of chunk batch_idx, shaped for the kernel."""
        ...

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        """The first num_bytes bytes as one flat region; None if too many."""
        ...


@dataclass
class StepTransfer:
    """One transfer step: objects to stage and the kernels of the same batch.

    Attributes:
        memory_objs: Objects to stage, in chunk order; all of one engine.
        block_ids: Block ids for the kernels.
        staging_regions: staging -> one region per object.
        launch_kernels: (staging, block_ids) -> queues the kernels.
        direction: H2D stages before the kernels, D2H after them.
    """

    memory_objs: Sequence[MemoryObj]
    block_ids: list[torch.Tensor]
    staging_regions: Callable[[StagingBuffer], list[torch.Tensor]]
    launch_kernels: Callable[[StagingBuffer, list[torch.Tensor]], None]
    direction: "lmcache_native.TransferDirection"


@dataclass(frozen=True)
class BulkyTransfer:
    """Consecutive chunks of one object group, all of one engine.

    Attributes:
        memory_objs: One chunk of the whole group per entry; the run's
            entries are of the kind its engine moves (L1 objects for GPU DMA,
            assembled chunks for assembled DMA).
        object_group_id: Object group index.
        chunk_range: [start, end) chunks of the run.
        skip_first_n_tokens: Leading tokens not written.
        direction: H2D (retrieve) or D2H (store).
        batch_size: Chunks per batch.
        transfer_key: Operation id for phase timing.
        block_ids_gpu: Staged block ids per kernel group.
        block_ids_host: The same ids on the host; may be empty.
    """

    memory_objs: Sequence[ChunkSource | None]
    object_group_id: int
    chunk_range: tuple[int, int]
    skip_first_n_tokens: int
    direction: "lmcache_native.TransferDirection"
    batch_size: int
    transfer_key: str
    block_ids_gpu: list[torch.Tensor]
    block_ids_host: Sequence[Sequence[int]]
