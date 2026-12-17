# SPDX-License-Identifier: Apache-2.0
"""Direct copy path: each chunk moves straight between the pinned host object
and the paged KV buffers through the copy engine, with no staging buffer and
no block transfer kernel. See
``docs/design/v1/multiprocess/lmcache_driven_transfer_copy_paths.md``.
"""

# Standard
from typing import Any, Sequence

# First Party
from lmcache import device_ops
from lmcache.v1.common.attn_window import recalculate_blocks_to_skip
from lmcache.v1.common.logging import init_logger
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.object_group_transfer.api import UnfullChunkBulkyTransfer
from lmcache.v1.multiprocess.object_group_transfer.planning import resolve_chunk_range
from lmcache.v1.platform.base.cache_context import BaseCacheContext
from lmcache.v1.server_common.memory.allocators.lazy_memory_allocator import (
    LazyMemoryAllocator,
)
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)
# Whether the copy engine can run the direct transfer at all: the compiled
# extension exports ``execute_direct_copy_transfer`` (built against CUDA >=
# 12.8 or HIP >= 7.15) and ``cudaMemcpyBatchAsync`` / ``hipMemcpyBatchAsync``
# is usable on this runtime and driver (on ROCm, only when opted in via
# ``LMCACHE_ROCM_ENABLE_BATCH_MEMCPY``). Resolved once -- ``device_ops`` is
# native-bound during ``import lmcache``, before this module is imported.
# ``batch_memcpy_supported`` and ``direct_copy_format_supported`` are
# native-only and exported together with ``execute_direct_copy_transfer``, so
# the ``hasattr`` check guards them.
_HAS_BATCH_MEMCPY_ASYNC: bool = (
    hasattr(device_ops, "execute_direct_copy_transfer")
    and device_ops.batch_memcpy_supported()
)
# Layout and geometry rejections already logged, so a model whose KV cache
# never qualifies logs once instead of once per request.
_direct_copy_logged_rejections: set[str] = set()
# Smallest per-layer paged block the direct path moves. Below it, per-entry
# cost dominates and the staged kernel path wins: on H200 (CUDA 13.0), with
# one tensor per layer, direct was 1.5-4x slower at 4-16 KB blocks and 6-13%
# faster at 32-128 KB; DeepSeek-V4.1's packed 18.7 KB blocks were 1.5x slower.
_DIRECT_COPY_MIN_BLOCK_BYTES = 32 << 10


def batch_memcpy_available() -> bool:
    """Return whether the build and driver support the direct copy."""
    return _HAS_BATCH_MEMCPY_ASYNC


def direct_transfer_supported(
    cache_context: BaseCacheContext,
    object_group_id: int,
    memory_objs: Sequence[MemoryObj | None],
    block_ids_host: Sequence[Sequence[int]],
) -> bool:
    """Whether a set of an object group's chunks can be moved by the copy
    engine.

    The direct path (see :func:`run_direct_transfer`) needs host block ids, a
    non-GDS object set, and, in every kernel group of the object group, a
    token-major layout whose paged block is one contiguous run of at least
    :data:`_DIRECT_COPY_MIN_BLOCK_BYTES` per layer (smaller blocks are faster
    on the kernel path). Callers must also have checked
    :func:`batch_memcpy_available`; this function assumes the native entry
    point exists and only inspects the request.

    A rejection is logged once per layout and geometry, since a model whose
    KV cache never qualifies would otherwise log on every request.

    Args:
        cache_context: The cache context of the registered KV cache.
        object_group_id: Index of the object group being transferred.
        memory_objs: The objects to move, a whole group or one run of it
            (None entries allowed).
        block_ids_host: Downsampled host block ids, indexed by kernel group;
            empty when the caller only has device tensors.

    Returns:
        True when the direct copy path can serve these objects.
    """
    if not block_ids_host:
        return False

    object_group = cache_context.kv_layer_groups_manager.object_groups[object_group_id]
    for kernel_group_id in object_group.kernel_group_indices:
        engine_kv_format = cache_context.get_engine_kv_format(kernel_group_id)
        shape_desc = cache_context.get_shape_desc(kernel_group_id)
        if not device_ops.direct_copy_format_supported(engine_kv_format, shape_desc):
            # Keyed by head count too: a single-head HND layout qualifies, the
            # same layout with several heads does not.
            rejection = f"{engine_kv_format} nh={shape_desc.nh}"
            if rejection not in _direct_copy_logged_rejections:
                _direct_copy_logged_rejections.add(rejection)
                logger.warning(
                    "Layout %s with %d heads per rank in kernel group %d is not "
                    "eligible for the direct copy path (only layouts whose paged "
                    "block is one contiguous token-major run qualify); using the "
                    "block transfer kernel",
                    engine_kv_format,
                    shape_desc.nh,
                    kernel_group_id,
                )
            return False
        block_bytes = (
            shape_desc.bs * shape_desc.nh * shape_desc.hs * shape_desc.element_size
        )
        if block_bytes < _DIRECT_COPY_MIN_BLOCK_BYTES:
            rejection = f"{engine_kv_format} block_bytes={block_bytes}"
            if rejection not in _direct_copy_logged_rejections:
                _direct_copy_logged_rejections.add(rejection)
                logger.info(
                    "Kernel group %d moves %d bytes per layer and block, below "
                    "the direct copy path's %d byte floor; using the block "
                    "transfer kernel",
                    kernel_group_id,
                    block_bytes,
                    _DIRECT_COPY_MIN_BLOCK_BYTES,
                )
            return False
    return True


def _coalesce_nhd_blocks(
    shape: lmcache_native.PageBufferShapeDesc, slots: int, ids: list[int]
) -> tuple[lmcache_native.PageBufferShapeDesc, list[int]]:
    """Represent each contiguous NHD chunk by its first physical block ID.

    The direct copy planner uses bs for copy width and block_stride_elems
    for address calculation (including the distance between K and V).
    Keep the physical stride and nb unchanged. Check the *whole* span here
    because the planner will only see the first ID.
    """
    if shape.bs <= 0:
        return shape, ids
    stride = shape.bs * shape.nh * shape.hs
    count, tail = divmod(slots, shape.bs)
    if (
        tail
        or count <= 1
        or not ids
        or len(ids) % count
        or shape.block_stride_elems not in (0, stride)
    ):
        return shape, ids
    starts = ids[::count]
    for i, start in enumerate(starts):
        if (
            start < 0
            or start + count > shape.nb
            or ids[i * count : (i + 1) * count] != list(range(start, start + count))
        ):
            return shape, ids

    span = lmcache_native.PageBufferShapeDesc()
    span.kv_size, span.nl, span.nb = shape.kv_size, shape.nl, shape.nb
    span.bs, span.nh, span.hs = slots, shape.nh, shape.hs
    span.element_size = shape.element_size
    span.block_stride_elems = stride
    return span, starts


def run_direct_transfer(
    cache_context: BaseCacheContext,
    block_ids_host: Sequence[Sequence[int]],
    memory_objs: Sequence[MemoryObj | None],
    object_group_id: int,
    skip_first_n_tokens: int,
    direction: "lmcache_native.TransferDirection",
    *,
    chunk_range: tuple[int, int] | None = None,
) -> None:
    """Plan and execute one object group's transfer through the copy engine.

    Direct-copy counterpart of :func:`run_object_group_transfer_plan`: the
    same window skip / ``skip_first_n_tokens`` logic, but instead of staging
    each chunk through the GPU temp buffer and launching the block transfer
    kernel, each (kv plane, block) of a chunk is copied straight between the
    pinned host object and the paged buffer (``execute_direct_copy_transfer``,
    single GIL release for the whole group): one 2-D copy over all layers when
    the kernel group's layers sit at a constant pitch (vLLM's block-outermost
    layouts), else one ``cudaMemcpyBatchAsync`` entry per layer.

    Contiguous full NHD chunks can use one copy per plane and layer on H2D.
    The caller must have checked :func:`batch_memcpy_available` and
    :func:`direct_transfer_supported`.

    Args:
        cache_context: The GPU cache context containing the KV cache information.
        block_ids_host: Downsampled host block ids, indexed by kernel group,
            ``blocks_per_window`` entries per chunk.
        memory_objs: The MemoryObj instances to copy. None entries are only
            valid for D2H (the chunk is skipped); H2D raises.
        object_group_id: Index of the object group being copied.
        skip_first_n_tokens: Tokens to skip writing at the start of the range.
        direction: H2D (retrieve) or D2H (store).
        chunk_range: ``[start, end)`` chunks to move; None means all.

    Raises:
        ValueError: If a None entry is found in memory_objs when direction is
            H2D, or if an object has not been allocated.
    """
    lmcache_chunk_size = cache_context.lmcache_tokens_per_chunk
    kv_groups_manager = cache_context.kv_layer_groups_manager
    object_group = kv_groups_manager.object_groups[object_group_id]
    kernel_group_ids = object_group.kernel_group_indices
    is_h2d = direction == lmcache_native.TransferDirection.H2D

    group_specs: list[Any] = []
    blocks_per_chunk_by_kg: list[int] = []
    blocks_per_window_by_kg: list[int] = []
    for kernel_group_id in kernel_group_ids:
        blocks_per_chunk = cache_context.calculate_num_blocks(
            lmcache_chunk_size, kernel_group_id
        )
        tokens_per_window = min(
            lmcache_chunk_size,
            kv_groups_manager.get_subchunk_sw_size_tokens(kernel_group_id),
        )
        blocks_per_window = cache_context.calculate_num_blocks(
            tokens_per_window, kernel_group_id
        )
        blocks_per_chunk_by_kg.append(blocks_per_chunk)
        blocks_per_window_by_kg.append(blocks_per_window)
        shape = cache_context.get_shape_desc(kernel_group_id)
        layout = cache_context.get_engine_kv_format(kernel_group_id)
        slots = cache_context.get_slots_per_chunk_in_sw(kernel_group_id)
        ids = list(block_ids_host[kernel_group_id])
        if (
            is_h2d
            and not skip_first_n_tokens
            and layout == lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS
            and tokens_per_window == slots == lmcache_chunk_size
            and len(ids) == len(memory_objs) * blocks_per_chunk
        ):
            shape, ids = _coalesce_nhd_blocks(shape, slots, ids)
        group_specs.append(
            device_ops.DirectCopyGroupSpec(
                cache_context.get_kernel_group_kv_pointer_list(kernel_group_id),
                shape,
                layout,
                slots,
                cache_context.get_kernel_group_offset_in_object(
                    object_group_id, kernel_group_id
                ),
                ids,
            )
        )

    attn_desc = kv_groups_manager.get_attn_desc()
    num_objects_to_skip = 0
    if not attn_desc.is_full_attention(object_group_id) and is_h2d:
        sw_size_chunks = attn_desc.num_chunks_in_sw[object_group_id]
        num_objects_to_skip = max(0, len(memory_objs) - sw_size_chunks)

    objects: list[Any] = []
    start_chunk, end_chunk = resolve_chunk_range(
        len(memory_objs), chunk_range, num_objects_to_skip
    )
    for chunk_idx in range(start_chunk, end_chunk):
        memory_obj = memory_objs[chunk_idx]
        if memory_obj is None:
            if is_h2d:
                raise ValueError(
                    f"MemoryObj is None for chunk {chunk_idx}, cannot perform H2D copy"
                )
            continue
        if memory_obj.raw_tensor is None:
            raise ValueError(
                "memory_obj.raw_tensor is None; ensure the MemoryObj has been "
                "allocated."
            )
        chunk_start_token = chunk_idx * lmcache_chunk_size
        chunk_end_token = chunk_start_token + lmcache_chunk_size
        effective_start = max(chunk_start_token, skip_first_n_tokens)
        if effective_start >= chunk_end_token:
            continue
        skip_tokens_in_chunk = effective_start - chunk_start_token

        skip_blocks: list[int] = []
        for position, kernel_group_id in enumerate(kernel_group_ids):
            orig_skip_blocks = cache_context.calculate_num_blocks(
                skip_tokens_in_chunk, kernel_group_id
            )
            skip_blocks.append(
                recalculate_blocks_to_skip(
                    blocks_per_chunk_by_kg[position],
                    blocks_per_window_by_kg[position],
                    orig_skip_blocks,
                )
            )
        objects.append(
            device_ops.DirectCopyObject(
                memory_obj.data_ptr,
                memory_obj.meta.address,
                memory_obj.get_size(),
                chunk_idx,
                skip_blocks,
            )
        )

    if not objects:
        return

    device_ops.execute_direct_copy_transfer(
        direction,
        cache_context.device,
        LazyMemoryAllocator.PIN_CHUNK_SIZE,
        group_specs,
        objects,
    )


def run_unfull_chunk_direct_transfer(
    cache_context: BaseCacheContext, transfer: UnfullChunkBulkyTransfer
) -> int:
    """Copy one unfull-chunk object through the copy engine, like a full chunk.

    Direct-copy counterpart of the unfull chunk's staged path: every block
    moves straight between the pinned host object and the paged KV buffers,
    with no staging buffer and no block transfer kernel. Each kernel group's
    window is one group entry at its region's offset, its leading skipped
    blocks as ``skip_prefix_n_blocks``; a lead block is one more entry of one
    block at the lead region's offset. Block ``i`` of a kernel group sits at
    the same bytes of the object as on the staged path.

    The caller must have checked :func:`batch_memcpy_available` and
    :func:`direct_transfer_supported`.

    Args:
        cache_context: The GPU cache context containing the KV cache information.
        transfer: The object and where its blocks sit in it.

    Returns:
        The bytes copied: the window blocks that are not skipped, plus the
        lead blocks. Skipped blocks and an unused lead region are neither
        read nor written.

    Raises:
        ValueError: If the object has not been allocated.
    """
    memory_obj = transfer.memory_obj
    if memory_obj.raw_tensor is None:
        raise ValueError(
            "memory_obj.raw_tensor is None; ensure the MemoryObj has been allocated."
        )
    kv_groups_manager = cache_context.kv_layer_groups_manager
    kernel_group_ids = kv_groups_manager.object_groups[
        transfer.object_group_id
    ].kernel_group_indices

    group_specs: list[Any] = []
    skip_per_spec: list[int] = []
    copied_bytes = 0
    for kernel_group_id, (offset, region_bytes) in zip(
        kernel_group_ids, transfer.regular_regions, strict=True
    ):
        group_block_ids = transfer.block_ids_host[kernel_group_id]
        lead = transfer.lead_blocks[kernel_group_id]
        skip = transfer.skip_blocks[kernel_group_id]
        window_block_ids = list(group_block_ids[lead:])
        pointers = cache_context.get_kernel_group_kv_pointer_list(kernel_group_id)
        shape_desc = cache_context.get_shape_desc(kernel_group_id)
        engine_kv_format = cache_context.get_engine_kv_format(kernel_group_id)
        group_specs.append(
            device_ops.DirectCopyGroupSpec(
                pointers,
                shape_desc,
                engine_kv_format,
                cache_context.get_slots_per_chunk_in_sw(kernel_group_id),
                offset,
                window_block_ids,
            )
        )
        skip_per_spec.append(skip)
        copied_bytes += (
            region_bytes // len(window_block_ids) * (len(window_block_ids) - skip)
        )
        if lead:
            lead_offset, lead_bytes = transfer.lead_regions[kernel_group_id]
            group_specs.append(
                device_ops.DirectCopyGroupSpec(
                    pointers,
                    shape_desc,
                    engine_kv_format,
                    kv_groups_manager.kernel_groups[kernel_group_id].slots_per_block,
                    lead_offset,
                    list(group_block_ids[:lead]),
                )
            )
            skip_per_spec.append(0)
            copied_bytes += lead_bytes

    device_ops.execute_direct_copy_transfer(
        transfer.direction,
        cache_context.device,
        LazyMemoryAllocator.PIN_CHUNK_SIZE,
        group_specs,
        [
            device_ops.DirectCopyObject(
                memory_obj.data_ptr,
                memory_obj.meta.address,
                memory_obj.get_size(),
                0,
                skip_per_spec,
            )
        ],
    )
    return copied_bytes
