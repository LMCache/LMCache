# SPDX-License-Identifier: Apache-2.0

# Standard
import mmap
import threading

# Third Party
import torch

# First Party
from lmcache.v1.server_common.memory.allocators.buffer_allocator import BufferAllocator
from lmcache.v1.server_common.memory.allocators.mixed_memory_allocator import (
    MixedMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.tensor_memory_allocator import (
    TensorMemoryAllocator,
)


class PlainMemoryAllocator(MixedMemoryAllocator):
    """A MixedMemoryAllocator over plain anonymous memory that is not
    registered with the device, for an L1 whose transfer engine registers
    and locks the memory itself."""

    def __init__(self, size: int, align_bytes: int) -> None:
        """
        Args:
            size: The size of the arena in bytes, allocated at once.
            align_bytes: The allocation alignment, a power of two.
        """
        # The parent's constructor would allocate a device-registered arena.
        self.numa_mapping = None
        self.use_hugepages = False
        self.align_bytes = align_bytes
        self.shm_name = None
        self.size = size
        # The tensor keeps the mapping alive.
        self.buffer = torch.frombuffer(mmap.mmap(-1, size), dtype=torch.uint8)
        self.pin_allocator = TensorMemoryAllocator(self.buffer, align_bytes=align_bytes)
        self.host_mem_lock = threading.Lock()
        self.buffer_allocator = BufferAllocator("cpu")

    def close(self) -> None:
        """Nothing to release: the mapping goes with the buffer."""
