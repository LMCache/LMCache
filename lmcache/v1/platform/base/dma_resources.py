# SPDX-License-Identifier: Apache-2.0
"""Staging slots a cache context allocates for a DMA that needs its own."""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING

# Third Party
import torch

if TYPE_CHECKING:
    # Standard
    from collections.abc import Sequence


class SlotStaging:
    """Staging slots in one allocation: slot, object group, kernel group."""

    def __init__(
        self,
        kernel_group_views: Sequence[tuple[torch.Size, torch.dtype]],
        object_groups: Sequence[Sequence[int]],
        device: torch.device,
        slots: int,
        alignment: int = 1,
    ) -> None:
        """
        Args:
            kernel_group_views: Shape and dtype of one chunk, per kernel group.
            object_groups: The kernel groups of each object group, in order.
            device: Device the slots live on.
            slots: Number of slots.
            alignment: Each object group of each slot starts on an address
                that is a multiple of this many bytes, and the buffer ends
                on one.
        """
        self._slots = slots
        self._kernel_group_views = list(kernel_group_views)
        # (slot, kernel group) and (slot, object group) -> (offset, bytes).
        self._kernel_group_regions: dict[tuple[int, int], tuple[int, int]] = {}
        self._object_group_regions: dict[tuple[int, int], tuple[int, int]] = {}

        offset = 0
        for slot in range(slots):
            for object_group_idx, kernel_group_indices in enumerate(object_groups):
                offset = -(-offset // alignment) * alignment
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
        size = -(-offset // alignment) * alignment
        # Over-allocated, so an aligned view of size bytes fits.
        storage = torch.empty(size + alignment - 1, dtype=torch.uint8, device=device)
        first = -storage.data_ptr() % alignment
        self._buffer = storage[first : first + size]

    @property
    def buffer(self) -> torch.Tensor:
        """The whole allocation, as one flat uint8 tensor."""
        return self._buffer

    def slot_buffer(self, slot: int) -> torch.Tensor:
        """Return one slot whole: every byte of the buffer is in one slot.

        Args:
            slot: The slot.

        Returns:
            Its flat uint8 range, from its first object group to the next
            slot or the end of the buffer.

        Raises:
            ValueError: If the slot does not exist.
        """
        if not 0 <= slot < self._slots:
            raise ValueError(
                f"Invalid slot {slot} for a staging of {self._slots} slots"
            )
        start = self._object_group_regions[(slot, 0)][0]
        end = (
            self._object_group_regions[(slot + 1, 0)][0]
            if slot + 1 < self._slots
            else self._buffer.numel()
        )
        return self._buffer[start:end]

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
