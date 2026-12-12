# SPDX-License-Identifier: Apache-2.0

# Standard
from typing import List, Optional, Union
import threading

# Third Party
import torch

# First Party
from lmcache.v1.common.utils import _lmcache_nvtx_annotate, get_size_bytes
from lmcache.v1.memory_management import (
    AddressManager,
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
    logger,
)


def _claim_memory_obj(memory_obj: MemoryObj) -> bool:
    """Atomically claim a memory object for freeing exactly once."""
    claim_invalidate = getattr(memory_obj, "claim_invalidate", None)
    if callable(claim_invalidate):
        return bool(claim_invalidate())
    obj_lock = getattr(memory_obj, "lock", None)
    if obj_lock is not None:
        with obj_lock:
            if not memory_obj.is_valid():
                return False
            memory_obj.invalidate()
            return True
    if not memory_obj.is_valid():
        return False
    memory_obj.invalidate()
    return True


class TensorMemoryAllocator(MemoryAllocatorInterface):
    """
    Implements a "explicit list" memory allocator.
    Uses AddressManager for address space management.
    """

    def __init__(
        self,
        tensor: torch.Tensor,
        align_bytes: int = AddressManager.ALIGN_BYTES,
        init_address_space: int | None = None,
        segment_bytes: int | None = None,
    ) -> None:
        """
        Args:
            tensor: The pre-allocated flat tensor to use as the memory pool.
            align_bytes: The alignment requirement for allocations.
            init_address_space: Initial size of the address space. If None,
                use the size of the provided tensor.
            segment_bytes: If set, no object crosses a multiple of this many
                bytes from the start of the tensor. Use it when the tensor's
                memory is registered with the device in ranges of that length.

        Note:
            The `init_address_space` is used for lazy memory allocation.
            We probably want to have a better way to make sure that the
            LazyMemoryAllocator can be decoupled from TensorMemoryAllocator.
        """
        self.buffer = tensor.view(torch.uint8).flatten()

        # Use AddressManager for address space management
        self.address_manager = AddressManager(
            self.buffer.numel() if init_address_space is None else init_address_space,
            align_bytes,
            segment_bytes,
        )

        # For debugging purposes
        self._stats_lock = threading.Lock()
        self.num_active_allocations = 0

    @property
    def total_allocated_size(self) -> int:
        """Return the total currently allocated bytes."""
        return self.address_manager.total_allocated_size

    @_lmcache_nvtx_annotate
    def allocate(
        self,
        shapes: Union[torch.Size, list[torch.Size]],
        dtypes: Union[torch.dtype, list[torch.dtype]],
        fmt: MemoryFormat = MemoryFormat.KV_2LTD,
        allocator_type: Optional[str] = None,
    ) -> Optional[TensorMemoryObj]:
        """Allocate one tensor-backed memory object.

        Args:
            shapes: Logical tensor shape or shapes to allocate.
            dtypes: Logical tensor dtype or dtypes to allocate.
            fmt: Memory format stored in the returned metadata.
            allocator_type: Optional parent allocator identifier.

        Returns:
            A tensor-backed memory object, or ``None`` if no block is available.
        """
        shapes, dtypes = self._adapt_shapes_and_dtypes(shapes, dtypes)

        # Calculate the size of the tensor
        raw_size = get_size_bytes(shapes, dtypes)

        # Allocate from address manager
        try:
            block_start, aligned_size = self.address_manager.allocate(raw_size)
        except RuntimeError:
            # No block found
            return None

        # For debug
        with self._stats_lock:
            self.num_active_allocations += 1

        # Allocate the block
        raw_data = self._get_buffer_slice(block_start, raw_size)
        return TensorMemoryObj(
            raw_data=raw_data,
            metadata=MemoryObjMetadata(
                shapes[0],
                dtypes[0],
                block_start,
                aligned_size,
                1,
                0,
                fmt,
                shapes=shapes,
                dtypes=dtypes,
            ),
            parent_allocator=self,
        )

    def _get_buffer_slice(self, start: int, size: int) -> torch.Tensor:
        """Hook: Get buffer slice. Override for custom buffer access."""
        return self.buffer[start : start + size]

    @_lmcache_nvtx_annotate
    def batched_allocate(
        self,
        shapes: Union[torch.Size, list[torch.Size]],
        dtypes: Union[torch.dtype, list[torch.dtype]],
        batch_size: int,
        fmt: MemoryFormat = MemoryFormat.KV_2LTD,
        allocator_type: Optional[str] = None,
    ) -> Optional[List[TensorMemoryObj]]:
        """Allocate multiple equal-sized tensor-backed memory objects.

        Args:
            shapes: Logical tensor shape or shapes for each allocation.
            dtypes: Logical tensor dtype or dtypes for each allocation.
            batch_size: Number of memory objects to allocate.
            fmt: Memory format stored in each returned object's metadata.
            allocator_type: Optional parent allocator identifier.

        Returns:
            A list of tensor-backed memory objects, or ``None`` if there is
            not enough contiguous free space for the full batch.
        """
        shapes, dtypes = self._adapt_shapes_and_dtypes(shapes, dtypes)

        # Calculate the size of the tensor
        unit_raw_size = get_size_bytes(shapes, dtypes)
        unit_aligned_size = self.address_manager.compute_aligned_size(unit_raw_size)

        try:
            alloc_results = self.address_manager.batched_allocate(
                unit_aligned_size, batch_size
            )
        except RuntimeError:
            return None
        addresses = [addr for addr, _ in alloc_results]
        raw_datas = [
            self._get_buffer_slice(addr, unit_aligned_size) for addr in addresses
        ]

        # For debug
        with self._stats_lock:
            self.num_active_allocations += batch_size

        tensor_mem_objs = []
        for raw_data, address in zip(raw_datas, addresses, strict=True):
            tensor_mem_objs.append(
                TensorMemoryObj(
                    raw_data=raw_data,
                    metadata=MemoryObjMetadata(
                        shapes[0],
                        dtypes[0],
                        address,
                        unit_aligned_size,
                        1,
                        0,
                        fmt,
                        shapes=shapes,
                        dtypes=dtypes,
                    ),
                    parent_allocator=self,
                )
            )

        return tensor_mem_objs

    @_lmcache_nvtx_annotate
    def free(self, memory_obj: MemoryObj, allocator_type: Optional[str] = None) -> None:
        """Free one tensor-backed memory object.

        Args:
            memory_obj: Memory object to release back to the allocator.
            allocator_type: Optional allocator type string.
        """
        if not _claim_memory_obj(memory_obj):
            return

        if (
            self.address_manager.free(memory_obj.meta.address, memory_obj.meta.phy_size)
            is False
        ):
            return

        # For debug
        with self._stats_lock:
            self.num_active_allocations -= 1

    @_lmcache_nvtx_annotate
    def batched_free(
        self,
        memory_objs: List[MemoryObj],
        allocator_type: Optional[str] = None,
        update_stats: bool = True,
    ) -> None:
        """Free multiple tensor-backed memory objects.

        Unlike `batched_allocate`, this function does not
        assume that the memory objs are equal-sized.

        Args:
            memory_objs: Memory objects to release back to the allocator.
            allocator_type: Optional allocator type string.
            update_stats: Deprecated no-op, kept for interface compatibility
                with callers that still pass it; allocator statistics are no
                longer published from this class.
        """
        if not memory_objs:
            return

        # Coalesce adjacent memory objects before freeing to reduce
        # the number of free operations
        coalesced_blocks: list[tuple[int, int, int]] = []  # (address, size, count)
        curr_start: int | None = None
        curr_size = 0
        curr_count = 0

        for memory_obj in sorted(memory_objs, key=lambda x: x.meta.address):
            if not _claim_memory_obj(memory_obj):
                logger.warning("Trying to free an invalidated MemoryObj")
                continue

            if curr_start is None:
                curr_start = memory_obj.meta.address
                curr_size = memory_obj.meta.phy_size
                curr_count = 1
            elif curr_start + curr_size == memory_obj.meta.address:
                # Adjacent block, extend current
                curr_size += memory_obj.meta.phy_size
                curr_count += 1
            else:
                # Non-adjacent, save current and start new
                coalesced_blocks.append((curr_start, curr_size, curr_count))
                curr_start = memory_obj.meta.address
                curr_size = memory_obj.meta.phy_size
                curr_count = 1

        if curr_start is not None:
            coalesced_blocks.append((curr_start, curr_size, curr_count))

        # Free all coalesced blocks
        total_count = 0
        for address, size, count in coalesced_blocks:
            if self.address_manager.free(address, size) is not False:
                total_count += count

        # For debug
        if total_count:
            with self._stats_lock:
                self.num_active_allocations -= total_count

    def memcheck(self) -> bool:
        """Check allocator consistency for debugging.

        Returns:
            True if allocator accounting is internally consistent, otherwise
            False.
        """
        clear = True
        with self._stats_lock:
            active_allocations = self.num_active_allocations
        allocated_size = self.address_manager.total_allocated_size
        total_free_size = self.address_manager.get_free_size()

        logger.info("Checking memory allocator consistency")
        logger.info(" - Total active allocations: %d", active_allocations)
        logger.info(
            " - Total allocated size: %f MB",
            allocated_size / 1048576,
        )
        logger.info(" - Total free size: %f MB", total_free_size / 1048576)

        if active_allocations < 0 or allocated_size < 0:
            logger.error(
                "Memory allocator accounting went negative (active=%d, allocated=%d)",
                active_allocations,
                allocated_size,
            )
            clear = False

        # Verify free-list bounds, non-overlap, coalescing, and non-tautological
        # sum(free_blocks) + total_allocated_size == heap_size atomically.
        if not self.address_manager.check_consistency():
            logger.error("Memory allocator address manager failed consistency check")
            logger.error("This implies a bug in the memory allocator")
            clear = False

        return clear

    def __str__(self) -> str:
        """Return the allocator name."""
        return "TensorMemoryAllocator"
