# SPDX-License-Identifier: Apache-2.0
"""Test data construction helpers for L2 adapter benchmarks."""

# Future
from __future__ import annotations

# Standard
import hashlib
import select

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.platform import consume_fd
from lmcache.v1.server_common.memory.memory_management import (
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
)

_KB = 1024


def make_aligned_tensor(
    num_bytes: int, align_bytes: int = 1, use_hugepages: bool = False
) -> torch.Tensor:
    """Create a 1-D uint8 tensor whose data pointer is aligned.

    Args:
        num_bytes: Number of bytes in the returned tensor.
        align_bytes: Required data pointer alignment in bytes.
        use_hugepages: When True, allocate the buffer from the pre-allocated
            2 MiB hugepage pool (via ``_allocate_cpu_memory``) instead of
            regular pinned memory. The returned pointer is already
            hugepage-aligned, which satisfies any ``align_bytes`` that divides
            the page size.

    Returns:
        A 1-D ``torch.uint8`` tensor with ``num_bytes`` elements.

    Raises:
        ValueError: If ``num_bytes`` is negative or ``align_bytes`` is
            not positive.
        RuntimeError: If the allocated tensor cannot be aligned.
    """
    if num_bytes < 0:
        raise ValueError("num_bytes must be non-negative")
    if align_bytes <= 0:
        raise ValueError("align_bytes must be positive")
    if use_hugepages:
        # First Party
        from lmcache.v1.server_common.memory.memory_management import (
            _allocate_cpu_memory,
        )

        return _allocate_cpu_memory(num_bytes, use_hugepages=True).view(-1)
    if align_bytes == 1:
        return torch.empty(num_bytes, dtype=torch.uint8)

    backing = torch.empty(num_bytes + align_bytes - 1, dtype=torch.uint8)
    offset = (-backing.data_ptr()) % align_bytes
    aligned = backing[offset : offset + num_bytes]
    if aligned.data_ptr() % align_bytes != 0:
        raise RuntimeError(
            f"failed to allocate {align_bytes}-byte aligned benchmark buffer"
        )
    return aligned


def make_object_keys(
    num_keys: int, model_name: str = "bench-model", key_offset: int = 0
) -> list[ObjectKey]:
    """Generate *num_keys* unique ``ObjectKey`` instances for benchmarking.

    ``ObjectKey`` is a frozen dataclass with field order:
    (chunk_hash, model_name, kv_rank).

    Each ``chunk_hash`` is a deterministic 32-byte hash of the key index, so
    the same index always yields the same key and hash bytes are uniformly
    distributed like real blake3/sha256 chunk hashes.

    Args:
        num_keys: Number of keys to generate.
        model_name: Model name embedded in each key.
        key_offset: Starting index offset to ensure uniqueness across threads.
    """
    keys: list[ObjectKey] = []
    for i in range(num_keys):
        idx = key_offset + i
        # Hash the index so keys look like real 32-byte chunk hashes. A raw
        # big-endian index starts with zero bytes, which collapses adapters
        # that place files by hash prefix into a single directory.
        chunk_hash = hashlib.blake2b(idx.to_bytes(16, "big"), digest_size=32).digest()
        keys.append(
            ObjectKey(
                chunk_hash=chunk_hash,
                model_name=model_name,
                kv_rank=idx,
            )
        )
    return keys


def make_memory_objects(
    buffer: torch.Tensor,
    num_keys: int,
    data_size: int,
    base_offset: int,
    fill_offset: int = 0,
) -> list[MemoryObj]:
    """Create MemoryObj views backed by a shared L1 benchmark buffer.

    Each returned object is a ``data_size``-byte slice of ``buffer``,
    pre-filled with a distinguishing byte pattern
    ``(key_index + fill_offset) mod 256`` so that ``verify_round_trip``
    can detect cross-key corruption after a store -> load cycle.

    Args:
        buffer: Contiguous benchmark L1 buffer that backs all objects.
        num_keys: Number of memory objects to create.
        data_size: Size of each memory object in bytes.
        base_offset: Byte offset of the first object within ``buffer``.
        fill_offset: Offset added to each key index before generating the
            byte fill pattern.

    Returns:
        ``TensorMemoryObj`` instances whose ``raw_data`` tensors are views
        into ``buffer``.

    Raises:
        ValueError: If the requested object range falls outside ``buffer``.
    """
    flat_buffer = buffer.view(-1)
    objects: list[MemoryObj] = []
    for i in range(num_keys):
        start = base_offset + i * data_size
        end = start + data_size
        if start < 0 or end > flat_buffer.numel():
            raise ValueError(
                f"L1 benchmark buffer too small for object {i}: "
                f"[{start}, {end}) > {flat_buffer.numel()}"
            )
        raw_tensor = flat_buffer[start:end]
        raw_tensor.fill_((i + fill_offset) & 0xFF)
        metadata = MemoryObjMetadata(
            shape=torch.Size([data_size]),
            dtype=torch.uint8,
            address=start,
            phy_size=data_size * raw_tensor.element_size(),
            fmt=MemoryFormat.KV_2LTD,
            ref_count=1,
        )
        objects.append(
            TensorMemoryObj(
                raw_data=raw_tensor,
                metadata=metadata,
                parent_allocator=None,
            )
        )
    return objects


def create_l1_memory_desc(
    buffer: torch.Tensor,
    align_bytes: int = 1,
) -> L1MemoryDesc:
    """Create an L1 memory descriptor for a contiguous test buffer."""
    flat_buffer = buffer.view(-1)
    return L1MemoryDesc(
        ptr=flat_buffer.data_ptr(),
        size=flat_buffer.numel() * flat_buffer.element_size(),
        align_bytes=align_bytes,
    )


def wait_eventfd(efd: int, timeout: float = 60.0) -> bool:
    """Block until the eventfd is signalled or *timeout* seconds elapse.

    Uses ``select.poll`` + ``consume_fd`` for cross-platform compatibility.

    Returns True if the fd was signalled, False on timeout.
    """
    poller = select.poll()
    poller.register(efd, select.POLLIN)
    # poll() expects timeout in milliseconds
    events = poller.poll(timeout * 1000)
    if events:
        consume_fd(efd)
        return True
    return False


def verify_round_trip(keys, store_objects, load_objects, log) -> bool:
    """Verify that loaded data matches what was stored.

    Compares the underlying ``raw_data`` tensors directly (more efficient
    than converting via ``byte_array``).
    """
    mismatches = 0
    for i, (s_obj, l_obj) in enumerate(zip(store_objects, load_objects, strict=True)):
        if not torch.equal(s_obj.raw_data, l_obj.raw_data):
            mismatches += 1
            log(
                f"  [Verify] Key {i}: MISMATCH "
                f"(store {s_obj.get_physical_size()} bytes "
                f"vs load {l_obj.get_physical_size()} bytes)"
            )
    if mismatches == 0:
        log(f"  [Verify] All {len(keys)} keys data verified OK.")
        return True
    log(f"  [Verify] {mismatches}/{len(keys)} keys have data mismatches!")
    return False
