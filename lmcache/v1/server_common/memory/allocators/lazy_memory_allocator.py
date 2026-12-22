# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import List, Optional, Union
import ctypes
import mmap
import os
import sys
import threading
import weakref

# Third Party
import torch

# First Party
from lmcache import device_ops, torch_dev, torch_device_type
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.system_detection import NUMAMapping
from lmcache.v1.memory_management import (
    AddressManager,
    FreeBlock,
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
)
from lmcache.v1.platform import current_device_spec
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


class _VirtualAddressManager(AddressManager):
    """First-fit over a memfd, with virtual memory aliasing for split objects.

    When no free block holds an object, its pieces are mapped side by side past
    the pool, so the object still reads as one contiguous range. That extra range
    is address space only: all memory comes from the memfd, and only the tensor
    used for slicing spans it. The heap grows via sbrk as usual. All virtual
    mapping state shares the heap lock.
    """

    def __init__(self, init_size: int, capacity: int, align_bytes: int) -> None:
        super().__init__(init_size, align_bytes)
        # Batch rollback and coalesced frees call the locked base methods.
        self._lock = threading.RLock()  # type: ignore[assignment]
        self._capacity = capacity
        # Only reserve the address range, not the physical memory
        # So, address range: 2 * capacity + align_bytes,
        #     physical memory: capacity
        self._virtual_slots = AddressManager(capacity, align_bytes)
        self._live: dict[int, list[tuple[int, int]]] = {}
        self._closed = False
        libc = ctypes.CDLL(None, use_errno=True)
        self._mmap = libc.mmap
        self._mmap.restype = ctypes.c_void_p
        self._mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]
        munmap = libc.munmap
        munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
        span = capacity + self._virtual_slots.get_heap_size()
        size = span + align_bytes
        # Inaccessible until mapped, so the kernel does not count it as used.
        ptr = self._mmap(None, size, 0, mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
        if ptr is None or ptr == ctypes.c_void_p(-1).value:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))
        region = (ctypes.c_uint8 * size).from_address(ptr)
        # torch.frombuffer keeps region alive for all tensor views; the
        # reservation is unmapped when the last of them is gone.
        weakref.finalize(region, munmap, ptr, size)
        backing = torch.frombuffer(region, dtype=torch.uint8)
        offset = -backing.data_ptr() % align_bytes
        self.buffer = backing[offset : offset + span]
        self._base = self.buffer.data_ptr()
        self._fd = os.memfd_create("lmcache-l1")
        os.ftruncate(self._fd, capacity)
        self._map(0, capacity, 0)

    def allocate(self, size: int) -> tuple[int, int]:
        return self.batched_allocate(size, 1)[0]

    def batched_allocate(self, size: int, batch_size: int) -> list[tuple[int, int]]:
        if size <= 0 or batch_size <= 0:
            return super().batched_allocate(size, batch_size)
        aligned_size = self.compute_aligned_size(size)
        with self._lock:
            if self.get_free_size() < aligned_size * batch_size:
                raise RuntimeError("insufficient committed L1 capacity")
            remaining = batch_size
            for block in self._explicit_list:
                remaining -= block.size // aligned_size
                if remaining <= 0:
                    return super().batched_allocate(size, batch_size)

            result: list[tuple[int, int]] = []
            try:
                for _ in range(batch_size):
                    pieces = self._take(aligned_size)
                    if len(pieces) == 1:
                        result.append(pieces[0])
                    else:
                        address = self._register(pieces, aligned_size)
                        result.append((address, aligned_size))
                return result
            except OSError as exc:
                logger.exception("Could not map a fragmented L1 allocation")
                raise RuntimeError("L1 alias mapping failed") from exc
            finally:
                if len(result) != batch_size:
                    for address, nbytes in result:
                        if address < self._capacity:
                            super().free(address, nbytes)
                        else:
                            self._release(address)

    def free(self, address: int, size: int) -> None:
        with self._lock:
            # TensorMemoryObj's destructor can run after the pool is closed.
            if self._closed:
                return
            end = address + size
            if address < self._capacity:
                stop = min(end, self._capacity)
                super().free(address, stop - address)
                address = stop
            while address < end:
                address += self._release(address)

    def close(self) -> None:
        """Unregister all aliases before the original pool is unpinned."""
        with self._lock:
            for address in self._live:
                current_device_spec.unpin_memory(self._base + address)
            self._live.clear()
            self._closed = True
            os.close(self._fd)

    def _take(self, length: int) -> list[tuple[int, int]]:
        # One first-fit block if any holds the object, else the largest blocks.
        for block in self._explicit_list:
            if block.size >= length:
                blocks = [block]
                break
        else:
            blocks = sorted(self._explicit_list, key=lambda b: -b.size)
        pieces = []
        for block in blocks:
            used = min(block.size, length)
            self._explicit_list.remove(block)
            if block.size > used:
                self._explicit_list.add(
                    FreeBlock(block.start + used, block.size - used)
                )
            pieces.append((block.start, used))
            self.total_allocated_size += used
            length -= used
            if not length:
                break
        return pieces

    def _map(self, address: int, length: int, offset: int | None) -> None:
        # MAP_FIXED is safe only within the reservation we own.
        if address < 0 or length <= 0 or address + length > self.buffer.numel():
            raise ValueError("L1 mapping outside reserved span")
        fixed = 0x10  # Linux MAP_FIXED
        if offset is None:
            args = (0, fixed | mmap.MAP_ANONYMOUS | mmap.MAP_PRIVATE, -1, 0)
        else:
            prot = mmap.PROT_READ | mmap.PROT_WRITE
            args = (prot, fixed | mmap.MAP_SHARED, self._fd, offset)
        if self._mmap(self._base + address, length, *args) != self._base + address:
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err))

    def _register(self, pieces: list[tuple[int, int]], length: int) -> int:
        address = None
        try:
            address = self._capacity + self._virtual_slots.allocate(length)[0]
            cursor = address
            for offset, nbytes in pieces:
                self._map(cursor, nbytes, offset)
                cursor += nbytes
            if not current_device_spec.pin_memory(self._base + address, length, 2):
                raise OSError("failed to pin L1 alias")
        except BaseException:
            if address is not None:
                self._unmap(address, length)
            for piece in pieces:
                super().free(*piece)
            raise
        self._live[address] = pieces
        return address

    def _unmap(self, address: int, length: int) -> None:
        self._map(address, length, None)
        self._virtual_slots.free(address - self._capacity, length)

    def _release(self, address: int) -> int:
        # Unregister before the mapping changes.
        pieces = self._live.pop(address)
        length = sum(n for _, n in pieces)
        current_device_spec.unpin_memory(self._base + address)
        self._unmap(address, length)
        for piece in pieces:
            super().free(*piece)
        return length


# Main class
class LazyMemoryAllocator(MemoryAllocatorInterface):
    """
    Allocates CPU (numa) pinned memory with a initial size and expand
    the size to the required size in the background.

    Background expansion logic:
    - After registering X GB memory, we call sbrk and updates _curr_size
    - Once everything is registered, the background thread stops
    """

    # A fixed external registration cannot cover dynamically mapped offsets.
    has_virtual = False
    PIN_CHUNK_SIZE = 1 << 26  # 64 MB pin chunk
    COMMIT_SIZE = 1 << 30  # Do a commit every 1 GB
    LOG_INTERVAL = 10 << 30  # Log expansion progress every 10 GB

    def __init__(
        self,
        init_size: int,
        final_size: int,
        align_bytes: int = AddressManager.ALIGN_BYTES,
        numa_mapping: NUMAMapping | None = None,
        mlock: bool = False,
    ) -> None:
        """
        Args:
            init_size (int): Initial size of the memory allocation in bytes.
            final_size (int): Final size of the memory allocation in bytes.
            align_bytes (int, optional): Alignment for the underlying allocations.
                Must be a positive power of two. The buffer's base address is
                aligned to this value, not merely the offsets within it.
            mlock (bool): Lock the whole buffer before any of it is pinned.

        Raises:
            ValueError: If ``align_bytes`` is not a positive power of two.
            RuntimeError: If the platform does not support memory pinning, if
                the allocated buffer could not be aligned to ``align_bytes``,
                or if ``mlock`` fails.
        """
        if align_bytes <= 0 or align_bytes & (align_bytes - 1) != 0:
            raise ValueError("align_bytes must be a positive power of two")

        # Whether using NUMA allocation
        self._use_numa = numa_mapping is not None
        # Currently pinned size, only accessed by the expansion thread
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

        self._virtual: _VirtualAddressManager | None = None
        if os.environ.get("LMCACHE_FIRST_FIT_VIRTUAL") == "1":
            # Still behind an environment variable because get_l1_memory_desc()
            # returns None, so P2P (and p2p_gdr), nixl_store, nixl_store_dynamic,
            # nixl_native, mooncake_store with L1 registration and valkey with
            # transport=rdma refuse to start.
            if (
                sys.platform != "linux"
                or current_device_spec.backend_name != "cuda"
                or numa_mapping is not None
                or mlock
                or align_bytes % mmap.PAGESIZE
            ):
                raise ValueError(
                    "LMCACHE_FIRST_FIT_VIRTUAL needs Linux, CUDA, page-aligned "
                    "objects, and no NUMA mapping or mlock"
                )
            self._virtual = _VirtualAddressManager(
                self._curr_size, self._final_size, align_bytes
            )
            self.has_virtual = True
            self._buffer = self._virtual.buffer[: self._final_size]
        # Detect numa mapping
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

        # Pin the first `curr_size` bytes (aligned to the internal chunk size)
        self._pin_memory_chunk(0, self._curr_size)

        # Create the tensor memory allocator
        self._allocator = TensorMemoryAllocator(
            tensor=self._buffer,
            align_bytes=align_bytes,
            init_address_space=self._curr_size,
        )
        if self._virtual is not None:
            self._allocator.buffer = self._virtual.buffer
            self._allocator.address_manager = self._virtual

        # Get the address manager
        # NOTE(ApostaC): this assumes the tensor memory allocator owns the address
        # manager, which creates extra coupling in the code.
        # NOTE(ApostaC): this also assumes that the behavior of the allocation is
        # completely determined by the address manager.
        self._address_manager = self._allocator.address_manager

        # Launch the background expansion thread
        self._stop_expand = threading.Event()
        self._expand_thread = threading.Thread(
            target=self._expand_worker, daemon=True, name="lazy-mem-expand-thread"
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
        """Stop background expansion and release pinned or NUMA memory."""
        # Stop the background expansion thread
        self._stop_expand.set()
        self._expand_thread.join()

        if self._virtual is not None:
            self._virtual.close()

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
        """
        Get the underlying buffer tensor. Will be used by RDMA registrations.
        """
        return self._buffer

    def get_address_manager(self) -> AddressManager:
        """
        Get the address manager used by this allocator.
        """
        return self._address_manager

    # Helper functions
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
            logger.warning(
                "pin_memory failed for chunk at ptr=%#x size=%d; "
                "DMA performance may be degraded",
                ptr,
                size,
            )
        else:
            self._pin_record.append((ptr, size))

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
            "LazyMemoryAllocator: Expanded %s MB pinned memory, "
            "now total is %s MB / %s MB (%.1f%%)",
            expanded_since_last_log >> 20,
            self._curr_size >> 20,
            self._final_size >> 20,
            percent,
        )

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
