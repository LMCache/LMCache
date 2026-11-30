# SPDX-License-Identifier: Apache-2.0
"""NUMA-sharded pinned-DRAM allocator for LMCache L1."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import List, Optional, Union
import ctypes
import os
import threading

# Third Party
import torch

# First Party
from lmcache import device_ops, torch_dev, torch_device_type
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.utils import get_size_bytes
from lmcache.v1.memory_allocators.lazy_memory_allocator import (
    LazyMemoryAllocator,
    mlock_on_fault,
)
from lmcache.v1.memory_allocators.numa_shard_planner import (
    discover_process_numa_nodes,
    plan_numa_shards,
    read_numa_memfree_bytes,
)
from lmcache.v1.memory_allocators.tensor_memory_allocator import TensorMemoryAllocator
from lmcache.v1.memory_management import AddressManager, MemoryFormat, MemoryObj

logger = init_logger(__name__)


@dataclass
class _Shard:
    node_id: int
    ptr: int
    size_bytes: int
    buffer: torch.Tensor
    allocator: TensorMemoryAllocator
    released: bool = False


class NumaShardedPinnedAllocator(LazyMemoryAllocator):
    """Opt-in multi-shard pinned host allocator spread across NUMA nodes."""

    def __init__(
        self,
        size_in_bytes: int,
        align_bytes: int = AddressManager.ALIGN_BYTES,
        mlock: bool = False,
    ) -> None:
        """Initialize pinned shards across process-accessible NUMA nodes.

        Args:
            size_in_bytes: Total L1 pool size in bytes across all shards.
            align_bytes: Power-of-two alignment for shard bases and slices.
            mlock: Whether to ``mlock`` each shard buffer (ROCm).

        Raises:
            ValueError: If ``align_bytes`` is not a positive power of two, if
                ``size_in_bytes`` is not positive, or if no accessible NUMA
                node has both CPUs and memory.
            ImportError: If the active device backend's native ops module is
                unavailable.
            RuntimeError: If pinned memory allocation fails, returns a pointer
                not aligned to ``align_bytes``, or buffer wrapping/mlock fails.
        """
        if align_bytes <= 0 or (align_bytes & (align_bytes - 1)) != 0:
            raise ValueError("align_bytes must be a positive power of two")

        device_ops.ensure_native()
        self._owner_dev: int | None = None
        if torch_device_type not in ("", "cpu") and torch_dev.is_available():
            self._owner_dev = int(torch_dev.current_device())
            # Select _owner_dev on the calling thread before native pinned alloc.
            torch_dev.set_device(self._owner_dev)

        self._lock = threading.Lock()
        self._rr_cursor = 0
        self._closed = False
        self._shards: list[_Shard] = []

        nodes = discover_process_numa_nodes()
        node_ids = [n.node_id for n in nodes]
        memfree_before = read_numa_memfree_bytes(node_ids)
        plans = plan_numa_shards(size_in_bytes, align_bytes, nodes, memfree_before)

        has_affinity = hasattr(os, "sched_getaffinity") and hasattr(
            os, "sched_setaffinity"
        )
        orig_affinity = frozenset(os.sched_getaffinity(0)) if has_affinity else None

        acquired: list[tuple[int, int]] = []
        try:
            try:
                for idx, plan in enumerate(plans):
                    if has_affinity and plan.cpus:
                        os.sched_setaffinity(0, plan.cpus)
                    ptr = int(device_ops.alloc_pinned_ptr(plan.size_bytes, 0))
                    if ptr == 0:
                        raise RuntimeError(
                            "Pinned memory allocation returned a null pointer"
                        )
                    acquired.append((plan.node_id, ptr))
                    if ptr % align_bytes != 0:
                        raise RuntimeError(
                            f"Pinned shard base 0x{ptr:x} on NUMA node {plan.node_id} "
                            f"is not aligned to align_bytes={align_bytes}"
                        )
                    arr = (ctypes.c_uint8 * plan.size_bytes).from_address(ptr)
                    buf = torch.frombuffer(arr, dtype=torch.uint8)
                    if mlock:
                        mlock_on_fault(buf)
                    sub_alloc = TensorMemoryAllocator(
                        tensor=buf,
                        align_bytes=align_bytes,
                        init_address_space=plan.size_bytes,
                    )
                    self._shards.append(
                        _Shard(plan.node_id, ptr, plan.size_bytes, buf, sub_alloc)
                    )
                    logger.info(
                        "L1 NUMA shard[%d/%d]: node=%d, size=%.2f GiB, ptr=0x%x",
                        idx + 1,
                        len(plans),
                        plan.node_id,
                        plan.size_bytes / (1 << 30),
                        ptr,
                    )
            finally:
                if orig_affinity is not None:
                    os.sched_setaffinity(0, orig_affinity)
            memfree_after = read_numa_memfree_bytes(node_ids)
        except BaseException:
            self._shards.clear()
            for node_id, ptr in reversed(acquired):
                try:
                    self._free_ptr(ptr)
                except Exception:
                    logger.exception(
                        "Rollback free failed for NUMA node %d (ptr=0x%x)",
                        node_id,
                        ptr,
                    )
            raise

        summary = ", ".join(
            f"node{nid}:{memfree_before.get(nid, 0) / (1 << 30):.1f}->"
            f"{memfree_after.get(nid, 0) / (1 << 30):.1f}GiB"
            for nid in node_ids
        )
        logger.info(
            "Initialized NumaShardedPinnedAllocator: shards=%d, total=%.2f GiB, "
            "MemFree=[%s]",
            len(self._shards),
            sum(s.size_bytes for s in self._shards) / (1 << 30),
            summary,
        )

    def allocate(
        self,
        shapes: Union[torch.Size, list[torch.Size]],
        dtypes: Union[torch.dtype, list[torch.dtype]],
        fmt: MemoryFormat = MemoryFormat.UNDEFINED,
        allocator_type: Optional[str] = None,
    ) -> Optional[MemoryObj]:
        """Allocate one contiguous memory object inside a single NUMA shard.

        Args:
            shapes: Tensor shape or list of shapes.
            dtypes: Tensor dtype or list of dtypes.
            fmt: Memory layout format.
            allocator_type: Optional allocator tag.

        Returns:
            Allocated ``MemoryObj``, or ``None`` if all shards are full.
        """
        with self._lock:
            n = len(self._shards)
            if self._closed or n == 0:
                return None
            start = self._rr_cursor
            for offset in range(n):
                idx = (start + offset) % n
                obj = self._shards[idx].allocator.allocate(
                    shapes, dtypes, fmt, allocator_type
                )
                if obj is not None:
                    self._rr_cursor = (idx + 1) % n
                    obj.parent_allocator = self
                    return obj
            return None

    def batched_allocate(
        self,
        shapes: Union[torch.Size, list[torch.Size]],
        dtypes: Union[torch.dtype, list[torch.dtype]],
        batch_size: int,
        fmt: MemoryFormat = MemoryFormat.UNDEFINED,
        allocator_type: Optional[str] = None,
    ) -> Optional[List[MemoryObj]]:
        """Allocate ``batch_size`` objects, spanning shards atomically on demand.

        Args:
            shapes: Tensor shape or list of shapes per object.
            dtypes: Tensor dtype or list of dtypes per object.
            batch_size: Number of objects to allocate.
            fmt: Memory layout format.
            allocator_type: Optional allocator tag.

        Returns:
            List of ``batch_size`` objects, or ``None`` if total free space is short.
        """
        if batch_size <= 0:
            return []
        with self._lock:
            n = len(self._shards)
            if self._closed or n == 0:
                return None

            norm_shapes = [shapes] if isinstance(shapes, torch.Size) else list(shapes)
            norm_dtypes = [dtypes] if isinstance(dtypes, torch.dtype) else list(dtypes)
            unit_bytes = self._shards[0].allocator.address_manager.compute_aligned_size(
                get_size_bytes(norm_shapes, norm_dtypes)
            )
            start = self._rr_cursor

            for offset in range(n):
                idx = (start + offset) % n
                shard = self._shards[idx]
                if (
                    shard.allocator.address_manager.get_free_size()
                    < unit_bytes * batch_size
                ):
                    continue
                objs = shard.allocator.batched_allocate(
                    shapes, dtypes, batch_size, fmt, allocator_type
                )
                if objs is not None:
                    self._rr_cursor = (idx + 1) % n
                    for obj in objs:
                        obj.parent_allocator = self
                    return objs

            collected: list[tuple[_Shard, MemoryObj]] = []
            for offset in range(n):
                shard = self._shards[(start + offset) % n]
                while len(collected) < batch_size:
                    obj = shard.allocator.allocate(shapes, dtypes, fmt, allocator_type)
                    if obj is None:
                        break
                    obj.parent_allocator = self
                    collected.append((shard, obj))
                if len(collected) == batch_size:
                    self._rr_cursor = (start + 1) % n
                    return [obj for _, obj in collected]

            for shard, obj in collected:
                shard.allocator.free(obj, allocator_type)
            return None

    def free(
        self,
        memory_obj: MemoryObj,
        allocator_type: Optional[str] = None,
    ) -> None:
        """Free one memory object back to its owning NUMA shard.

        Args:
            memory_obj: Object to release.
            allocator_type: Optional allocator tag.
        """
        if not memory_obj.is_valid():
            return
        with self._lock:
            if self._closed or not self._shards:
                return
            self._shard_for_ptr(memory_obj.data_ptr).allocator.free(
                memory_obj, allocator_type
            )

    def batched_free(
        self,
        memory_objs: List[MemoryObj],
        allocator_type: Optional[str] = None,
        update_stats: bool = True,
    ) -> None:
        """Group objects by owning NUMA shard and free each group.

        Args:
            memory_objs: Objects to release.
            allocator_type: Optional allocator tag.
            update_stats: Whether to update inner allocator stats.
        """
        if not memory_objs:
            return
        with self._lock:
            if self._closed or not self._shards:
                return
            by_shard: dict[int, tuple[_Shard, list[MemoryObj]]] = {}
            for obj in memory_objs:
                if not obj.is_valid():
                    continue
                shard = self._shard_for_ptr(obj.data_ptr)
                by_shard.setdefault(shard.ptr, (shard, []))[1].append(obj)
            for shard, group in by_shard.values():
                shard.allocator.batched_free(
                    group, allocator_type, update_stats=update_stats
                )

    def get_memory_usage(self) -> tuple[int, int]:
        """Return ``(used_bytes, total_bytes)`` summed across all NUMA shards."""
        with self._lock:
            total = sum(
                s.allocator.address_manager.get_heap_size() for s in self._shards
            )
            free = sum(
                s.allocator.address_manager.get_free_size() for s in self._shards
            )
            return total - free, total

    def get_underlying_buffer(self) -> torch.Tensor:
        """Raise ``RuntimeError`` because sharded L1 has no single contiguous buffer.

        Raises:
            RuntimeError: Always; shards occupy separate non-contiguous buffers.
        """
        raise RuntimeError(
            "NumaShardedPinnedAllocator spans multiple non-contiguous NUMA "
            "shards and does not expose a single underlying buffer."
        )

    def get_address_manager(self) -> AddressManager:
        """Raise ``RuntimeError`` because each NUMA shard owns its own manager.

        Raises:
            RuntimeError: Always; each shard manages an independent address space.
        """
        raise RuntimeError(
            "NumaShardedPinnedAllocator uses per-shard AddressManager instances "
            "and does not expose a single address manager."
        )

    def memcheck(self) -> bool:
        """Verify address-manager consistency across all NUMA shards."""
        with self._lock:
            return all(s.allocator.memcheck() for s in self._shards)

    def close(self) -> None:
        """Release shards in reverse allocation order, retaining failed frees."""
        with self._lock:
            self._closed = True
            first_exc: BaseException | None = None
            for shard in reversed(self._shards):
                if shard.released:
                    continue
                try:
                    self._free_ptr(shard.ptr)
                    shard.released = True
                except BaseException as exc:
                    logger.exception(
                        "Failed to free NUMA shard on node %d (ptr=0x%x)",
                        shard.node_id,
                        shard.ptr,
                    )
                    if first_exc is None:
                        first_exc = exc
            self._shards = [s for s in self._shards if not s.released]
            if first_exc is not None:
                raise first_exc

    def _free_ptr(self, ptr: int) -> None:
        if self._owner_dev is not None:
            torch_dev.synchronize(self._owner_dev)
            torch_dev.set_device(self._owner_dev)
        device_ops.free_pinned_ptr(ptr)

    def _shard_for_ptr(self, ptr: int) -> _Shard:
        for shard in self._shards:
            if shard.ptr <= ptr < shard.ptr + shard.size_bytes:
                return shard
        raise ValueError(f"MemoryObj ptr=0x{ptr:x} does not belong to any NUMA shard")
