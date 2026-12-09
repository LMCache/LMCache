# SPDX-License-Identifier: Apache-2.0
"""Shared contracts for object-group transfers.

A bulky transfer is a run of consecutive chunks of one engine, offered to
the engine as a whole. If the engine does not take it, it is split into step
transfers, one per batch: the objects to stage and the kernels of that batch.
An unfull-chunk transfer is a request's trailing unfull chunk, one object,
offered the same way; if the engine does not take it, it is one step.
"""

# Standard
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, Sequence

# Third Party
import torch

# First Party
from lmcache.v1.memory_management import MemoryObj
import lmcache.lmcache_native as lmcache_native


class DMAEngine(Protocol):
    """What every transfer engine implements.

    An engine only moves bytes between objects and staging regions; it
    knows nothing about chunks, block ids or kernels.
    """

    def stage(
        self,
        memory_objs: Sequence[MemoryObj],
        buffers: Sequence[torch.Tensor],
        direction: "lmcache_native.TransferDirection",
    ) -> None:
        """Move objects to or from their staging regions.

        Args:
            memory_objs: Objects of this engine's type.
            buffers: One staging region per object.
            direction: H2D fills the regions, D2H fills the objects.
        """
        ...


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
        memory_objs: One object per chunk of the whole group.
        object_group_id: Object group index.
        chunk_range: [start, end) chunks of the run.
        skip_first_n_tokens: Leading tokens not written.
        direction: H2D (retrieve) or D2H (store).
        batch_size: Chunks per batch.
        transfer_key: Operation id for phase timing.
        block_ids_gpu: Staged block ids per kernel group.
        block_ids_host: The same ids on the host; may be empty.
    """

    memory_objs: Sequence[MemoryObj | None]
    object_group_id: int
    chunk_range: tuple[int, int]
    skip_first_n_tokens: int
    direction: "lmcache_native.TransferDirection"
    batch_size: int
    transfer_key: str
    block_ids_gpu: list[torch.Tensor]
    block_ids_host: Sequence[Sequence[int]]


@dataclass(frozen=True)
class UnfullChunkBulkyTransfer:
    """One object group's unfull-chunk object, offered to its engine whole.

    Attributes:
        memory_obj: The unfull chunk's object for this object group.
        object_group_id: Object group index.
        direction: H2D (retrieve) or D2H (store).
        block_ids_host: The fitted block ids per kernel group: the lead
            block first when there is one, then the window's blocks.
        skip_blocks: Leading window blocks not to copy, per kernel group.
        lead_blocks: Lead blocks to copy (0 or 1), per kernel group.
        regular_regions: (offset, bytes) in the object of each kernel
            group's window region, in the object group's kernel group order.
        lead_regions: (offset, bytes) of the lead region, by kernel group,
            for the kernel groups whose objects have one.
    """

    memory_obj: MemoryObj
    object_group_id: int
    direction: "lmcache_native.TransferDirection"
    block_ids_host: Sequence[Sequence[int]]
    skip_blocks: Sequence[int]
    lead_blocks: Sequence[int]
    regular_regions: Sequence[tuple[int, int]]
    lead_regions: Mapping[int, tuple[int, int]]
