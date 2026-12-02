# SPDX-License-Identifier: Apache-2.0
"""Streams and staging slots a cache context allocates for one DMA."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

# Third Party
import torch

if TYPE_CHECKING:
    # Standard
    from collections.abc import Sequence


@dataclass(frozen=True)
class DMAContextSpec:
    """What a DMA asks a cache context for.

    Attributes:
        streams: Streams of its own; 0 uses the cache context's stream.
        slots: Staging slots of its own; 0 uses the cache context's slots.
    """

    streams: int
    slots: int


class AttachedDMA(Protocol):
    """A DMA's state, held by a cache context until it closes."""

    def close(self) -> None:
        """Drain the DMA's streams and release its registrations."""
        ...


class SlotStaging:
    """Staging slots in one allocation: slot, object group, kernel group."""

    def __init__(
        self,
        kernel_group_views: Sequence[tuple[torch.Size, torch.dtype]],
        object_groups: Sequence[Sequence[int]],
        device: torch.device,
        slots: int,
    ) -> None:
        """
        Args:
            kernel_group_views: Shape and dtype of one chunk, per kernel group.
            object_groups: The kernel groups of each object group, in order.
            device: Device the slots live on.
            slots: Number of slots.
        """
        self._slots = slots
        self._kernel_group_views = list(kernel_group_views)
        # (slot, kernel group) and (slot, object group) -> (offset, bytes).
        self._kernel_group_regions: dict[tuple[int, int], tuple[int, int]] = {}
        self._object_group_regions: dict[tuple[int, int], tuple[int, int]] = {}

        offset = 0
        for slot in range(slots):
            for object_group_idx, kernel_group_indices in enumerate(object_groups):
                start = offset
                for kernel_group_idx in kernel_group_indices:
                    shape, dtype = self._kernel_group_views[kernel_group_idx]
                    size = shape.numel() * dtype.itemsize
                    self._kernel_group_regions[(slot, kernel_group_idx)] = (
                        offset,
                        size,
                    )
                    offset += size
                self._object_group_regions[(slot, object_group_idx)] = (
                    start,
                    offset - start,
                )
        self._buffer = torch.empty(offset, dtype=torch.uint8, device=device)

    @property
    def buffer(self) -> torch.Tensor:
        """The whole allocation, as one flat uint8 tensor."""
        return self._buffer

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        """Return the flat uint8 region of one object group in a slot.

        Raises:
            ValueError: If the slot or the object group does not exist.
        """
        key = (batch_idx, object_group_idx)
        if key not in self._object_group_regions:
            raise ValueError(
                f"Invalid slot {batch_idx} or object group {object_group_idx} "
                f"for a staging of {self._slots} slots"
            )
        offset, size = self._object_group_regions[key]
        return self._buffer[offset : offset + size]

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        """Return one kernel group in a slot, shaped for the kernel.

        Raises:
            ValueError: If the slot or the kernel group does not exist.
        """
        key = (batch_idx, kernel_group_idx)
        if key not in self._kernel_group_regions:
            raise ValueError(
                f"Invalid slot {batch_idx} or kernel group {kernel_group_idx} "
                f"for a staging of {self._slots} slots"
            )
        offset, size = self._kernel_group_regions[key]
        shape, dtype = self._kernel_group_views[kernel_group_idx]
        return self._buffer[offset : offset + size].view(dtype).view(shape)

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        """Return the first num_bytes bytes, or None if there are fewer."""
        if num_bytes > self._buffer.numel():
            return None
        return self._buffer[:num_bytes]
