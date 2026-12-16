# SPDX-License-Identifier: Apache-2.0
# Standard
from contextlib import nullcontext
from typing import List, Optional, Union
import ctypes
import os
import threading

# Third Party
import torch

# First Party
from lmcache import device_ops, torch_dev, torch_device_type
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.system_detection import (
    PIN_CHUNK_BYTES,
    NUMAMapping,
    NumaSizes,
    resolve_numa_sizes,
)
from lmcache.v1.memory_management import (
    AddressManager,
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
)
from lmcache.v1.platform import current_device_spec
from lmcache.v1.platform.numa import alloc_numa_buffer
from lmcache.v1.server_common.memory.allocators.tensor_memory_allocator import (
    TensorMemoryAllocator,
)

logger = init_logger(__name__)

_MLOCK_ONFAULT = 1


# Helper functions
def mlock_on_fault(buffer: torch.Tensor) -> None:
    """Lock ``buffer``'s present pages and every page faulted in later.

    Raises:
        RuntimeError: If mlock2 fails, e.g. without memlock rights.
    """
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mlock2.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    if libc.mlock2(buffer.data_ptr(), buffer.nbytes, _MLOCK_ONFAULT) != 0:
        raise RuntimeError(
            f"mlock of the L1 buffer failed ({os.strerror(ctypes.get_errno())}); "
            "run the server with --ulimit memlock=-1 or CAP_IPC_LOCK."
        )


def get_numa_id(numa_mapping: NUMAMapping) -> int:
    """
    Get the NUMA ID for the current GPU

    Args:
        numa_mapping (NUMAMapping): The NUMA mapping object.

    Returns:
        int: The NUMA ID for the current GPU.

    Raises:
        KeyError: If GPU id is not detected in the numa mapping.
    """
    gpu_id = torch_dev.current_device() if torch_dev.is_available() else 0
    return numa_mapping.gpu_to_numa_mapping[gpu_id]


def align_to(size: int, align_size: int) -> int:
    """
    Align the given size to the nearest multiple of align_size.

    Args:
        size (int): The size to align.
        align_size (int): The alignment size, MUST BE a power of two.

    Returns:
        int: The aligned size.
    """
    return (size + align_size - 1) & (~(align_size - 1))


class _NumaPinError(RuntimeError):
    """The backend refused a range of a NUMA pool."""


# Main class
class LazyMemoryAllocator(MemoryAllocatorInterface):
    """
    Allocates CPU (numa) pinned memory with a initial size and expand
    the size to the required size in the background.

    Background expansion logic:
    - After registering X GB memory, we call sbrk and updates _curr_size
    - Once everything is registered, the background thread stops
    """

    PIN_CHUNK_SIZE = PIN_CHUNK_BYTES
    COMMIT_SIZE = 1 << 30  # Do a commit every 1 GB
    LOG_INTERVAL = 10 << 30  # Log expansion progress every 10 GB

    def __init__(
        self,
        init_size: int,
        final_size: int,
        align_bytes: int = AddressManager.ALIGN_BYTES,
        numa_mapping: NUMAMapping | None = None,
        mlock: bool = False,
        *,
        numa_sizes: NumaSizes | None = None,
    ) -> None:
        """
        Args:
            init_size (int): Initial size of the memory allocation in bytes.
            final_size (int): Final size of the memory allocation in bytes.
            align_bytes (int, optional): Alignment for the underlying allocations.
                Must be a positive power of two. The buffer's base address is
                aligned to this value, not merely the offsets within it.
            numa_mapping: Legacy single-node placement for the current device.
            mlock (bool): Lock the whole buffer before any of it is pinned.
            numa_sizes: Per-node byte quotas or "auto" for a single contiguous
                DRAM pool. Mutually exclusive with numa_mapping.

        Raises:
            ValueError: If alignment, topology or placement options are invalid.
            OSError: If topology discovery or the NUMA mapping fails.
            RuntimeError: If the platform does not support memory pinning, if
                the allocated buffer could not be aligned to ``align_bytes``,
                or if locking or initial NUMA registration fails.
        """
        if align_bytes <= 0 or align_bytes & (align_bytes - 1) != 0:
            raise ValueError("align_bytes must be a positive power of two")

        # Whether using NUMA allocation
        self._use_numa = numa_mapping is not None
        # Expanded address space, including unbound synchronous fallback.
        self._curr_size = align_to(init_size, self.PIN_CHUNK_SIZE)
        # Final size of the allocation, only accessed by the expansion thread
        self._final_size = align_to(final_size, self.PIN_CHUNK_SIZE)
        # Underlying buffer for the memory allocation
        self._buffer: torch.Tensor
        if not current_device_spec.is_pin_supported:
            raise RuntimeError(
                f"Backend '{torch_device_type}' does not support memory "
                "pinning. LazyMemoryAllocator requires pinned memory."
            )

        # List of (ptr, size) for pinned memory chunks
        self._pin_record: list[tuple[int, int]] = []
        self._pinned_prefix = 0

        self._placed = numa_sizes is not None
        if numa_sizes is not None:
            if align_bytes > self.PIN_CHUNK_SIZE:
                raise ValueError("NUMA align_bytes must not exceed the pin chunk size")
            if numa_mapping is not None:
                raise ValueError("numa_mapping and numa_sizes are mutually exclusive")
            if not 0 <= init_size <= final_size or final_size <= 0:
                raise ValueError(
                    "Expected 0 <= init_size <= final_size with a positive pool"
                )
            self._close_lock = threading.Lock()
            self._owner = (
                torch_dev.current_device() if torch_dev.is_available() else None
            )
            quotas = resolve_numa_sizes(
                numa_sizes,
                self._final_size,
                self.PIN_CHUNK_SIZE,
                torch_dev.device_count,
                device_ops.get_gpu_pci_bus_id,
                device_ops.get_numa_cpu_affinity,
                uniform_affinity=(
                    numa_sizes == "auto" and device_ops.has_uniform_numa_affinity()
                ),
            )
            logger.info("L1 NUMA planned bytes by node: %s", quotas)
            self._buffer = alloc_numa_buffer(quotas, align_bytes)
        elif numa_mapping is not None:
            numa_id = get_numa_id(numa_mapping)
            ptr = device_ops.alloc_numa_ptr(self._final_size, numa_id)
            arr_type = ctypes.c_uint8 * self._final_size
            buf = arr_type.from_address(ptr)
            self._buffer = torch.frombuffer(buf, dtype=torch.uint8)
        else:
            # torch.empty() only guarantees 64-byte alignment, but consumers of
            # get_l1_memory_desc() (O_DIRECT, RDMA/GDS) need the buffer base
            # itself aligned to align_bytes.
            backing = torch.empty(
                self._final_size + align_bytes - 1,
                dtype=torch.uint8,
                device="cpu",
                pin_memory=False,
            )
            offset = (-backing.data_ptr()) % align_bytes
            # Slice shares storage with `backing`; no separate reference needed.
            self._buffer = backing[offset : offset + self._final_size]

        # Fail loudly here rather than let a misaligned buffer surface as an
        # O_DIRECT EINVAL somewhere downstream.
        base_ptr = self._buffer.data_ptr()
        if base_ptr % align_bytes != 0:
            raise RuntimeError(
                f"LazyMemoryAllocator buffer base {base_ptr:#x} is not aligned "
                f"to align_bytes={align_bytes} (remainder "
                f"{base_ptr % align_bytes})."
            )

        # On ROCm, mlock of pages that are already pinned makes KFD evict all
        # GPU queues of the process once, so lock before pinning.
        if mlock:
            mlock_on_fault(self._buffer)

        if self._placed:
            try:
                if self._curr_size:
                    self._pin_memory_chunk(0, self._curr_size)
                self._start_allocator(align_bytes)
            except BaseException:
                self._release_placement()
                raise
            return

        # Pin the first `curr_size` bytes (aligned to the internal chunk size)
        self._pin_memory_chunk(0, self._curr_size)
        self._start_allocator(align_bytes)

    def _start_allocator(self, align_bytes: int) -> None:
        # Create the tensor memory allocator
        self._allocator = TensorMemoryAllocator(
            tensor=self._buffer,
            align_bytes=align_bytes,
            init_address_space=self._curr_size,
        )

        # Get the address manager
        # NOTE(ApostaC): this assumes the tensor memory allocator owns the address
        # manager, which creates extra coupling in the code.
        # NOTE(ApostaC): this also assumes that the behavior of the allocation is
        # completely determined by the address manager.
        self._address_manager = self._allocator.address_manager

        # Launch the background expansion thread
        self._stop_expand = threading.Event()
        self._expand_thread = threading.Thread(
            target=self._expand_placed if self._placed else self._expand_worker,
            daemon=True,
            name="lazy-mem-expand-thread",
        )
        self._expand_thread.start()

    # Public methods
    def allocate(
        self,
        shapes: Union[torch.Size, list[torch.Size]],
        dtypes: Union[torch.dtype, list[torch.dtype]],
        fmt: MemoryFormat = MemoryFormat.UNDEFINED,
        allocator_type: Optional[str] = None,
    ) -> Optional[MemoryObj]:
        """Allocate one object from the lazily pinned memory pool.

        Args:
            shapes: Logical tensor shape or shapes to allocate.
            dtypes: Logical tensor dtype or dtypes to allocate.
            fmt: Memory format stored in the returned metadata.
            allocator_type: Optional allocator type string.

        Returns:
            A memory object, or ``None`` if the committed address space is full.
        """
        if self._placed and self._stop_expand.is_set():
            return None
        obj = self._allocator.allocate(shapes, dtypes, fmt, allocator_type)
        # HACK(ApostaC): reset the parent allocator to this lazy allocator
        # There should be a cleaner way to decouple lazy allocator and
        # tensor memory allocator
        if obj is not None:
            obj.parent_allocator = self
        return obj

    def batched_allocate(
        self,
        shapes: Union[torch.Size, list[torch.Size]],
        dtypes: Union[torch.dtype, list[torch.dtype]],
        batch_size: int,
        fmt: MemoryFormat = MemoryFormat.UNDEFINED,
        allocator_type: Optional[str] = None,
    ) -> Optional[List[MemoryObj]]:
        """Allocate a batch of objects from the lazily pinned memory pool.

        Args:
            shapes: Logical tensor shape or shapes to allocate for each object.
            dtypes: Logical tensor dtype or dtypes to allocate for each object.
            batch_size: Number of memory objects to allocate.
            fmt: Memory format stored in the returned metadata.
            allocator_type: Optional allocator type string.

        Returns:
            Memory objects for the batch, or ``None`` if allocation fails.
        """
        # HACK(ApostaC): reset the parent allocator to this lazy allocator
        # There should be a cleaner way to decouple lazy allocator and
        # tensor memory allocator
        if self._placed and self._stop_expand.is_set():
            return None
        ret = self._allocator.batched_allocate(
            shapes, dtypes, batch_size, fmt, allocator_type
        )

        if ret is None:
            return ret

        for obj in ret:
            obj.parent_allocator = self
        return ret

    def free(
        self,
        memory_obj: MemoryObj,
        allocator_type: Optional[str] = None,
    ) -> None:
        """Free one memory object back to the lazy allocator.

        Args:
            memory_obj: The memory object to free.
            allocator_type: Optional allocator type string.
        """
        self._allocator.free(memory_obj, allocator_type)

    def batched_free(
        self,
        memory_objs: List[MemoryObj],
        allocator_type: Optional[str] = None,
        update_stats: bool = True,
    ) -> None:
        """Free a batch of memory objects back to the lazy allocator.

        Args:
            memory_objs: Memory objects to free.
            allocator_type: Optional allocator type string.
            update_stats: Whether to update allocator statistics.
        """
        self._allocator.batched_free(memory_objs, allocator_type, update_stats)

    def close(self) -> None:
        """Stop expansion and release registered memory.

        Raises:
            RuntimeError: A placed range failed to unpin. Retry close to
                release outstanding registrations before dropping the mapping.
        """
        # Stop the background expansion thread
        self._stop_expand.set()
        self._expand_thread.join()
        # Do not expose ranges once deregistration begins.
        self._pinned_prefix = 0

        if self._placed:
            with self._close_lock:
                if self._buffer.numel():
                    self._release_placement()
                    # Drop both references. Existing tensor views still own
                    # their mapping until the last consumer releases them.
                    self._buffer = torch.empty(0, dtype=torch.uint8, device="cpu")
                    self._allocator.buffer = self._buffer
            return

        # Unpin all pinned memory chunks
        for ptr, size in self._pin_record:
            current_device_spec.unpin_memory(ptr)
        self._pin_record.clear()

        # Free the underlying buffer if using NUMA allocation
        if self._use_numa:
            device_ops.free_numa_ptr(self._buffer.data_ptr(), self._final_size)

    def memcheck(self) -> bool:
        """Return whether the delegated tensor allocator is consistent."""
        return self._allocator.memcheck()

    def get_underlying_buffer(self) -> torch.Tensor:
        """Get the underlying buffer tensor for RDMA registrations.

        Raises:
            RuntimeError: The NUMA mapping was already released.
        """
        if self._placed and not self._buffer.numel():
            raise RuntimeError("NUMA L1 is closed")
        return self._buffer

    def get_pinned_prefix_size(self) -> int:
        """Return the committed, gap-free region backed by successful pins."""
        return min(self.get_address_manager().get_heap_size(), self._pinned_prefix)

    def get_address_manager(self) -> AddressManager:
        """
        Get the address manager used by this allocator.
        """
        return self._address_manager

    # Helper functions
    def _release_placement(self) -> None:
        with (
            torch_dev.device(self._owner) if self._owner is not None else nullcontext()
        ):
            if self._owner is not None:
                torch_dev.synchronize(self._owner)
            while self._pin_record:
                ptr, _ = self._pin_record[-1]
                if not current_device_spec.unpin_memory(ptr):
                    raise RuntimeError(f"Failed to unpin NUMA registration at {ptr:#x}")
                self._pin_record.pop()

    def _pin_memory_chunk(self, offset: int, size: int) -> None:
        """
        Pin a chunk of memory.

        Args:
            offset (int): Offset in the buffer to pin.
            size (int): Size of the memory chunk in bytes.
        """
        assert offset & (self.PIN_CHUNK_SIZE - 1) == 0, (
            "Offset must be aligned to PIN_CHUNK_SIZE"
        )
        assert size & (self.PIN_CHUNK_SIZE - 1) == 0, (
            "Size must be aligned to PIN_CHUNK_SIZE"
        )
        assert offset + size <= self._final_size, "Pinning exceeds buffer size"

        ptr = self._buffer.data_ptr() + offset
        # Use flag: cudaHostRegisterMapped (0x02)
        if not current_device_spec.pin_memory(ptr, size, 2):
            if self._placed:
                raise _NumaPinError(
                    f"Failed to pin NUMA range at offset {offset}, size {size}"
                )
            logger.warning(
                "pin_memory failed for chunk at ptr=%#x size=%d; "
                "DMA performance may be degraded",
                ptr,
                size,
            )
        else:
            self._pin_record.append((ptr, size))
            if offset == self._pinned_prefix:
                self._pinned_prefix += size

    def _commit_expansion(self, expand_size: int) -> None:
        """
        Call sbrk in the address manager to commit the expansion.
        """
        self._address_manager.sbrk(expand_size)

    def _log_expansion_progress(self, expanded_since_last_log: int) -> None:
        """
        Log the cumulative expansion progress since the last log.
        """
        percent = 100.0 * self._curr_size / self._final_size
        logger.info(
            "LazyMemoryAllocator: expanded address space by %s MB, "
            "committed %s MB / %s MB (%.1f%%), pinned prefix %s MB",
            expanded_since_last_log >> 20,
            self._curr_size >> 20,
            self._final_size >> 20,
            percent,
            self.get_pinned_prefix_size() >> 20,
        )

    def _expand_placed(self) -> None:
        """Run the existing worker on the pool's device and stop at the first hole."""
        if self._owner is not None and self._curr_size < self._final_size:
            try:
                torch_dev.set_device(self._owner)
            except RuntimeError:
                logger.exception(
                    "Cannot select device %d for NUMA L1 expansion", self._owner
                )
                return
        try:
            self._expand_worker()
        except _NumaPinError:
            # The worker advances _curr_size only after a successful pin.
            pending = self._curr_size - self._address_manager.get_heap_size()
            if pending > 0:
                self._commit_expansion(pending)
            logger.exception("NUMA L1 expansion stopped at %d bytes", self._curr_size)

    def _expand_worker(self) -> None:
        """
        Background worker to expand the pinned memory.
        """
        last_commit_size = self._curr_size
        last_log_size = self._curr_size
        while self._curr_size < self._final_size and not self._stop_expand.is_set():
            # Expand chunk by chunk and commit
            for i in range(self.COMMIT_SIZE // self.PIN_CHUNK_SIZE):
                if self._curr_size >= self._final_size:
                    break
                self._pin_memory_chunk(self._curr_size, self.PIN_CHUNK_SIZE)
                self._curr_size += self.PIN_CHUNK_SIZE

            expand_size = self._curr_size - last_commit_size
            self._commit_expansion(expand_size)
            last_commit_size = self._curr_size

            # Log every LOG_INTERVAL bytes, and always on the final commit.
            expanded_since_last_log = self._curr_size - last_log_size
            if (
                expanded_since_last_log >= self.LOG_INTERVAL
                or self._curr_size >= self._final_size
            ):
                self._log_expansion_progress(expanded_since_last_log)
                last_log_size = self._curr_size
