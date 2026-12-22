# SPDX-License-Identifier: Apache-2.0
"""GPU test of an unfull chunk's direct copy against its staged copy.

Goes through ``transfer_unfull_chunk`` with a real ``GPUCacheContext`` and
real ``LazyMemoryAllocator`` objects: two sliding-window kernel groups whose
window is narrower than a chunk (so their unfull-chunk objects have a lead
block region) and one full-attention group, all in the single-head HND layout
the direct path accepts. An unfull chunk is stored once by the staged path
and once by the direct path, and each object is loaded by both paths; the
copied bytes and the loaded pages must be bit-identical, with and without a
lead block, with padding blocks, and with a prefix the engine already holds.
One object straddles the allocator's 64 MB pin chunk.
"""

# Standard
import random

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type

pytest.importorskip("cupy", reason="GPU cache context tests require cupy")
pytest.importorskip("lmcache.cuda_ops", reason="Requires lmcache.cuda_ops")

# First Party
from lmcache.v1.common.group_view import EngineGroupInfo  # noqa: E402
from lmcache.v1.memory_management import MemoryObj  # noqa: E402
from lmcache.v1.multiprocess.object_group_transfer import (  # noqa: E402
    DeferredBlockIds,
    build_dma_contexts,
    direct_transfer_supported,
    get_unfull_chunk_layout_desc,
    get_unfull_chunk_staging_buffer,
)
from lmcache.v1.multiprocess.object_group_transfer import (  # noqa: E402
    gpu_dma as gpu_dma_module,
)
from lmcache.v1.multiprocess.object_group_transfer import (  # noqa: E402
    transfer_unfull_chunk,
    trim_unfull_chunk_block_ids,
)
from lmcache.v1.multiprocess.object_group_transfer import (  # noqa: E402
    unfull_chunk as unfull_chunk_module,
)
from lmcache.v1.platform.devices.cuda.cache_context import (  # noqa: E402
    GPUCacheContext,
)
from lmcache.v1.server_common.memory.allocators.lazy_memory_allocator import (  # noqa: E402
    LazyMemoryAllocator,
)
from tests.v1.multiprocess.dma_test_utils import no_l1  # noqa: E402
import lmcache.cuda_ops as cuda_ops  # noqa: E402
import lmcache.lmcache_native as lmcache_native  # noqa: E402

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(torch_device_type != "cuda", reason="Requires the CUDA backend"),
    pytest.mark.skipif(
        not hasattr(cuda_ops, "execute_direct_copy_transfer")
        or not cuda_ops.batch_memcpy_supported(),
        reason=(
            "cudaMemcpyBatchAsync unavailable (needs CUDA >= 12.8 or ROCm/HIP >= 7.15)"
        ),
    ),
]

H2D = lmcache_native.TransferDirection.H2D
D2H = lmcache_native.TransferDirection.D2H
_DEVICE = torch.device("cuda:0")
_DTYPE = torch.bfloat16
_CHUNK = 256
_BLOCK = 64
_WINDOW = 128
_NUM_BLOCKS = 40
_SENTINEL = 0xAB
# Per-layer paged shapes, HND with one KV head: [NB, 1, BS, 2 * HS]. The
# two sliding-window groups differ in width, so they are two kernel groups.
_LAYER_SHAPES = [
    [_NUM_BLOCKS, 1, _BLOCK, 2 * 128],
    [_NUM_BLOCKS, 1, _BLOCK, 2 * 128],
    [_NUM_BLOCKS, 1, _BLOCK, 2 * 256],
    [_NUM_BLOCKS, 1, _BLOCK, 2 * 128],
    [_NUM_BLOCKS, 1, _BLOCK, 2 * 128],
]
_ENGINE_GROUPS = [
    EngineGroupInfo(0, (0, 1), tokens_per_block=_BLOCK, sw_size_tokens=_WINDOW),
    EngineGroupInfo(1, (2,), tokens_per_block=_BLOCK, sw_size_tokens=_WINDOW),
    EngineGroupInfo(2, (3, 4), tokens_per_block=_BLOCK),
]


class _FakeIPCWrapper:
    """Hands ``GPUCacheContext`` a local CUDA tensor (same-process CUDA IPC
    cannot reimport its own handle)."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def to_tensor(self) -> torch.Tensor:
        return self._tensor

    def close(self) -> None:
        return None


def _make_context() -> tuple[GPUCacheContext, list[torch.Tensor]]:
    tensors = [
        torch.rand(shape, dtype=_DTYPE, device=_DEVICE) for shape in _LAYER_SHAPES
    ]
    ctx = GPUCacheContext(
        [_FakeIPCWrapper(t) for t in tensors],  # type: ignore
        lmcache_tokens_per_chunk=_CHUNK,
        layout_hints={"kv_layout": "HND"},
        engine_group_infos=_ENGINE_GROUPS,
    )
    build_dma_contexts(ctx, no_l1)
    return ctx, tensors


def _view(obj: MemoryObj) -> torch.Tensor:
    raw = obj.raw_tensor
    assert raw is not None
    return raw.view(torch.uint8)[: obj.get_size()]


def _allocate_objects(
    allocator: LazyMemoryAllocator, ctx: GPUCacheContext
) -> list[MemoryObj]:
    """One sentinel-filled unfull-chunk object per object group."""
    objs: list[MemoryObj] = []
    for object_group_id in range(ctx.kv_layer_groups_manager.num_object_groups):
        layout = get_unfull_chunk_layout_desc(ctx, object_group_id)
        obj = allocator.allocate(layout.shapes, layout.dtypes)
        if obj is None:
            raise RuntimeError("allocator out of space")
        _view(obj).fill_(_SENTINEL)
        objs.append(obj)
    return objs


def _written_mask(
    ctx: GPUCacheContext,
    object_group_id: int,
    skip_blocks: list[int],
    lead_blocks: list[int],
) -> torch.Tensor:
    """Bytes of an object group's unfull-chunk object the direct path moves:
    every window block that is not skipped, and the lead blocks it copies."""
    manager = ctx.kv_layer_groups_manager
    kernel_group_ids = manager.object_groups[object_group_id].kernel_group_indices
    layout = get_unfull_chunk_layout_desc(ctx, object_group_id)
    regions: list[torch.Tensor] = []
    for position, kernel_group_id in enumerate(kernel_group_ids):
        shape, dtype = layout.shapes[position], layout.dtypes[position]
        blocks = ctx.calculate_num_blocks(
            min(_CHUNK, manager.get_subchunk_sw_size_tokens(kernel_group_id)),
            kernel_group_id,
        )
        region = torch.zeros(shape.numel() * dtype.itemsize, dtype=torch.bool)
        # 2LTD: the slot dimension is the second to last, so every leading
        # plane holds the window's blocks one after another.
        region.view(shape[:-2].numel(), blocks, -1)[
            :, skip_blocks[kernel_group_id] :
        ] = True
        regions.append(region)
    for position in range(len(kernel_group_ids), len(layout.shapes)):
        shape, dtype = layout.shapes[position], layout.dtypes[position]
        regions.append(torch.zeros(shape.numel() * dtype.itemsize, dtype=torch.bool))
    lead_group_ids = [
        kernel_group_id
        for kernel_group_id in kernel_group_ids
        if unfull_chunk_module.has_unfull_chunk_lead_block(ctx, kernel_group_id)
    ]
    assert len(lead_group_ids) == len(layout.shapes) - len(kernel_group_ids)
    for position, kernel_group_id in enumerate(lead_group_ids):
        if lead_blocks[kernel_group_id]:
            regions[len(kernel_group_ids) + position][:] = True
    return torch.cat(regions)


class _Transfers:
    """Runs unfull-chunk transfers and counts those the direct path took and
    the block id lists staged on the GPU."""

    def __init__(self, ctx: GPUCacheContext, num_tokens: int, monkeypatch) -> None:
        self._ctx = ctx
        self._num_tokens = num_tokens
        self.direct_calls = 0
        self.staged_lists = 0
        self._allow_direct = True
        batch_memcpy_available = gpu_dma_module.batch_memcpy_available
        monkeypatch.setattr(
            gpu_dma_module,
            "batch_memcpy_available",
            lambda: self._allow_direct and batch_memcpy_available(),
        )
        stage_block_ids = ctx.stage_block_ids

        def counted_stage(block_ids):
            self.staged_lists += 1
            return stage_block_ids(block_ids)

        monkeypatch.setattr(ctx, "stage_block_ids", counted_stage)
        run_direct = gpu_dma_module.run_unfull_chunk_direct_transfer

        def counted(*args, **kwargs):
            self.direct_calls += 1
            return run_direct(*args, **kwargs)

        monkeypatch.setattr(gpu_dma_module, "run_unfull_chunk_direct_transfer", counted)

    def run(
        self,
        block_ids: list[list[int]],
        objs: list[MemoryObj],
        direction: "lmcache_native.TransferDirection",
        direct: bool,
        skip_first_n_tokens: int = 0,
    ) -> tuple[list[int], list[int], list[int]]:
        """Move every object group's object; returns the bytes copied per
        object group, the skipped blocks and the lead blocks."""
        ctx = self._ctx
        host_ids = [list(ids) for ids in block_ids]
        calls_before = self.direct_calls
        staged_before = self.staged_lists
        self._allow_direct = direct
        copied: list[int] = []
        with torch_dev.device(ctx.device), torch_dev.stream(ctx.stream):
            skip_blocks, lead_blocks = trim_unfull_chunk_block_ids(
                ctx, host_ids, self._num_tokens, skip_first_n_tokens
            )
            deferred = DeferredBlockIds(ctx, host_ids)
            for object_group_id, obj in enumerate(objs):
                object_buffer = get_unfull_chunk_staging_buffer(ctx, object_group_id)
                assert object_buffer is not None
                assert direct_transfer_supported(ctx, object_group_id, [obj], host_ids)
                copied.append(
                    transfer_unfull_chunk(
                        ctx,
                        deferred,
                        skip_blocks,
                        lead_blocks,
                        obj,
                        object_group_id,
                        object_buffer,
                        direction,
                    )
                )
        ctx.stream.synchronize()
        assert self.direct_calls - calls_before == (len(objs) if direct else 0)
        # The ids reach the GPU once for the staged path, never for the direct.
        assert self.staged_lists - staged_before == (0 if direct else 1)
        return copied, skip_blocks, lead_blocks


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.fixture(autouse=True)
def _seed() -> None:
    random.seed(11)
    torch.manual_seed(11)


@pytest.fixture
def allocator():
    alloc = LazyMemoryAllocator(init_size=256 << 20, final_size=256 << 20)
    yield alloc
    alloc.close()


@pytest.mark.parametrize(
    ("num_tokens", "skip_first_n_tokens", "has_lead"),
    [
        # One block: padded in every group, no lead block.
        (60, 0, False),
        # Two blocks fill the 128-token window: no lead block.
        (128, 0, False),
        (128, 64, False),
        # The window of the last token starts in a third block: a lead block.
        (150, 0, True),
        (150, 64, True),
        (150, 128, True),
        # The window starts at the last token of the first block.
        (191, 0, True),
        # Three full blocks, the window starts in the second: no lead block.
        (192, 0, False),
        # Four blocks, a lead block and one block beyond the window.
        (200, 0, True),
        (200, 64, True),
        (200, 192, True),
    ],
)
def test_unfull_chunk_direct_matches_staged(
    num_tokens: int,
    skip_first_n_tokens: int,
    has_lead: bool,
    allocator: LazyMemoryAllocator,
    monkeypatch,
) -> None:
    ctx, tensors = _make_context()
    manager = ctx.kv_layer_groups_manager
    num_blocks = -(-num_tokens // _BLOCK)
    store_ids = [
        random.sample(range(_NUM_BLOCKS), num_blocks)
        for _ in range(manager.num_kernel_groups)
    ]
    load_ids = [
        random.sample(range(_NUM_BLOCKS), num_blocks)
        for _ in range(manager.num_kernel_groups)
    ]
    transfers = _Transfers(ctx, num_tokens, monkeypatch)
    try:
        assert any(
            unfull_chunk_module.has_unfull_chunk_lead_block(ctx, kernel_group_id)
            for kernel_group_id in range(manager.num_kernel_groups)
        )
        # Push the next objects up to a pin chunk boundary, so that one of
        # them is split across two pinned regions.
        pin_chunk = LazyMemoryAllocator.PIN_CHUNK_SIZE
        filler = allocator.allocate(torch.Size([pin_chunk - (64 << 10)]), torch.uint8)
        assert filler is not None
        staged_objs = _allocate_objects(allocator, ctx)
        direct_objs = _allocate_objects(allocator, ctx)
        assert any(
            obj.meta.address // pin_chunk
            != (obj.meta.address + obj.get_size() - 1) // pin_chunk
            for obj in staged_objs + direct_objs
        )
        before = [t.clone() for t in tensors]

        # --- Store: the direct path writes the same bytes, and only them ---
        staged_copied, _, _ = transfers.run(store_ids, staged_objs, D2H, False)
        direct_copied, skip_blocks, lead_blocks = transfers.run(
            store_ids, direct_objs, D2H, True
        )
        assert any(lead_blocks) == has_lead
        for object_group_id, (staged_obj, direct_obj) in enumerate(
            zip(staged_objs, direct_objs, strict=True)
        ):
            written = _written_mask(ctx, object_group_id, skip_blocks, lead_blocks)
            assert written.numel() == direct_obj.get_size()
            assert staged_copied[object_group_id] == staged_obj.get_size()
            assert direct_copied[object_group_id] == int(written.sum())
            staged_bytes, direct_bytes = _view(staged_obj), _view(direct_obj)
            assert torch.equal(direct_bytes[written], staged_bytes[written])
            assert bool((direct_bytes[~written] == _SENTINEL).all())
            # Something other than the sentinel was copied.
            assert bool((direct_bytes[written] != _SENTINEL).any())
        for tensor, snapshot in zip(tensors, before, strict=True):
            assert _bitwise_equal(tensor, snapshot)

        # --- Load: either path, from either object, writes the same pages ---
        loaded: list[list[torch.Tensor]] = []
        for objs in (staged_objs, direct_objs):
            for direct in (False, True):
                for tensor in tensors:
                    tensor.zero_()
                # The reset runs on the default stream; finish it before the
                # transfer starts on the context's stream.
                torch_dev.synchronize()
                copied, load_skip, load_lead = transfers.run(
                    load_ids, objs, H2D, direct, skip_first_n_tokens
                )
                for object_group_id, obj in enumerate(objs):
                    expected = (
                        int(
                            _written_mask(
                                ctx, object_group_id, load_skip, load_lead
                            ).sum()
                        )
                        if direct
                        else obj.get_size()
                    )
                    assert copied[object_group_id] == expected
                loaded.append([t.clone() for t in tensors])
        for pages in loaded[1:]:
            for got, expected_page in zip(pages, loaded[0], strict=True):
                assert _bitwise_equal(got, expected_page)

        # The pages are the stored blocks: the last block arrived, and no
        # block the engine already holds was written.
        held_blocks = skip_first_n_tokens // _BLOCK
        for kernel_group_id, kernel_group in enumerate(manager.kernel_groups):
            src = store_ids[kernel_group_id][-1]
            dst = load_ids[kernel_group_id][-1]
            held = load_ids[kernel_group_id][:held_blocks]
            for layer in kernel_group.layer_indices:
                assert _bitwise_equal(loaded[0][layer][dst], before[layer][src])
                assert not loaded[0][layer][held].any()

        for obj in [filler, *staged_objs, *direct_objs]:
            allocator.free(obj)
    finally:
        ctx.close()
