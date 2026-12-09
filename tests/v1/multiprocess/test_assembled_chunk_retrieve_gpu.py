# SPDX-License-Identifier: Apache-2.0
"""GPU test of retrieving chunks assembled from another TP's objects.

A destination rank's chunk is described as head spans of source objects
stored at another TP size (an :class:`AssembledChunk`). Retrieving it through
``transfer_kv_per_object_group`` must write the same pages, bit for bit, as
retrieving the destination-form object that holds those heads. The source
objects come from a real ``LazyMemoryAllocator`` and span several 64 MB pin
chunks; with source TP 1 some of them straddle a pin-chunk boundary, so their
span copies are split there.
"""

# Standard
from collections.abc import Iterator, Sequence
import random

# Third Party
import pytest
import torch

# First Party
from lmcache import device_ops, torch_dev, torch_device_type
from lmcache.v1.common.custom_types import EngineType

pytest.importorskip("cupy", reason="GPU cache context tests require cupy")
pytest.importorskip("lmcache.cuda_ops", reason="Requires lmcache.cuda_ops")

# First Party
from lmcache.v1.common.api import MemoryLayoutDesc, RowSpan  # noqa: E402
from lmcache.v1.common.assembled_chunk import (  # noqa: E402
    AssembledChunk,
    ChunkSource,
)
from lmcache.v1.memory_management import MemoryObj  # noqa: E402
from lmcache.v1.multiprocess.object_group_transfer import (  # noqa: E402
    assembled_dma,
    build_dma_contexts,
    downsample_and_stage_block_ids,
    transfer_kv_per_object_group,
)
from lmcache.v1.platform.devices.cuda.cache_context import (  # noqa: E402
    GPUCacheContext,
)
from lmcache.v1.server_common.memory.allocators.lazy_memory_allocator import (  # noqa: E402
    LazyMemoryAllocator,
)
from tests.v1.multiprocess.dma_test_utils import no_l1  # noqa: E402
import lmcache.lmcache_native as lmcache_native  # noqa: E402

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(torch_device_type != "cuda", reason="Requires the CUDA backend"),
]

H2D = lmcache_native.TransferDirection.H2D
_DEVICE = torch.device("cuda:0")
_DTYPE = torch.bfloat16
_NUM_LAYERS = 4
_NUM_BLOCKS = 96
_BLOCK_TOKENS = 16
_HEAD_SIZE = 128
_CHUNK = 256
_NUM_CHUNKS = 12
_TOTAL_HEADS = 16
_DST_TP = 2
_DST_RANK = 1
_DST_HEADS = _TOTAL_HEADS // _DST_TP


class _FakeIPCWrapper:
    """Hands ``GPUCacheContext`` a local CUDA tensor (same-process CUDA IPC
    cannot reimport its own handle)."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def to_tensor(self) -> torch.Tensor:
        """The wrapped tensor."""
        return self._tensor

    def close(self) -> None:
        """Nothing to release."""
        return None


@pytest.fixture(autouse=True)
def _seed() -> None:
    random.seed(11)
    torch.manual_seed(11)


@pytest.fixture
def allocator() -> Iterator[LazyMemoryAllocator]:
    """A pinned allocator that spans several 64 MB pin chunks."""
    alloc = LazyMemoryAllocator(init_size=512 << 20, final_size=512 << 20)
    yield alloc
    alloc.close()


def _make_context() -> tuple[GPUCacheContext, list[torch.Tensor]]:
    """A destination rank of a vLLM NHD cache with ``_DST_HEADS`` heads."""
    tensors = [
        torch.rand(
            [2, _NUM_BLOCKS, _BLOCK_TOKENS, _DST_HEADS, _HEAD_SIZE],
            dtype=_DTYPE,
            device=_DEVICE,
        )
        for _ in range(_NUM_LAYERS)
    ]
    ctx = GPUCacheContext(
        [_FakeIPCWrapper(t) for t in tensors],  # type: ignore
        lmcache_tokens_per_chunk=_CHUNK,
        engine_type=EngineType.VLLM,
    )
    # The sources come from a bare lazy allocator: no L1 owns them.
    build_dma_contexts(ctx, no_l1)
    return ctx, tensors


def _object(
    allocator: LazyMemoryAllocator, heads: int, data: torch.Tensor
) -> MemoryObj:
    """Allocate a ``[kv, L, T, heads * head_size]`` object holding ``data``."""
    shape = torch.Size([2, _NUM_LAYERS, _CHUNK, heads * _HEAD_SIZE])
    obj = allocator.allocate(shape, _DTYPE)
    if obj is None:
        raise RuntimeError("allocator out of space")
    assert obj.tensor is not None
    obj.tensor.copy_(data.reshape(shape))
    return obj


def _chunks(
    allocator: LazyMemoryAllocator, source_tp: int
) -> tuple[list[MemoryObj], list[AssembledChunk]]:
    """Per chunk, the destination object and the same chunk assembled from
    ``source_tp`` source objects, one head span per destination head.

    Every chunk starts from a random full-head tensor; each rank's object is
    its contiguous head range of it.
    """
    src_heads = _TOTAL_HEADS // source_tp
    head_bytes = _HEAD_SIZE * _DTYPE.itemsize
    shape = torch.Size([2, _NUM_LAYERS, _CHUNK, _DST_HEADS * _HEAD_SIZE])
    layout = MemoryLayoutDesc(shapes=[shape], dtypes=[_DTYPE])
    dst_objs: list[MemoryObj] = []
    assembled: list[AssembledChunk] = []
    for _ in range(_NUM_CHUNKS):
        full = torch.rand([2, _NUM_LAYERS, _CHUNK, _TOTAL_HEADS, _HEAD_SIZE]).to(_DTYPE)
        dst_lo = _DST_RANK * _DST_HEADS
        dst_full = full[..., dst_lo : dst_lo + _DST_HEADS, :]
        dst_objs.append(_object(allocator, _DST_HEADS, dst_full))
        sources = [
            _object(allocator, src_heads, part)
            for part in full.split(src_heads, dim=-2)
        ]
        parts = []
        for dst_head in range(_DST_HEADS):
            rank, src_head = divmod(dst_lo + dst_head, src_heads)
            span = RowSpan(src_head * head_bytes, dst_head * head_bytes, head_bytes)
            parts.append((sources[rank], (span,)))
        assembled.append(AssembledChunk(parts=tuple(parts), layout=layout))
    return dst_objs, assembled


def _retrieve(
    ctx: GPUCacheContext,
    block_ids: list[list[int]],
    chunks: Sequence[ChunkSource],
    block_ids_host: list[list[int]],
) -> None:
    """Retrieve ``chunks`` into ``block_ids`` through the object-group path."""
    with torch_dev.device(ctx.device), torch_dev.stream(ctx.stream):
        block_ids_gpu = downsample_and_stage_block_ids(ctx, block_ids)
        transfer_kv_per_object_group(
            ctx,
            block_ids_gpu,
            chunks,
            object_group_id=0,
            batch_size=ctx.max_batch_size,
            skip_first_n_tokens=_CHUNK + _BLOCK_TOKENS,
            direction=H2D,
            transfer_key="test-hetero-tp",
            block_ids_host=block_ids_host,
        )
    ctx.stream.synchronize()


@pytest.mark.parametrize("source_tp", [1, 4])
@pytest.mark.parametrize("with_host_block_ids", [False, True])
@pytest.mark.parametrize("native_plan", [True, False])
def test_assembled_retrieve_matches_destination_objects(
    allocator: LazyMemoryAllocator,
    monkeypatch: pytest.MonkeyPatch,
    source_tp: int,
    with_host_block_ids: bool,
    native_plan: bool,
) -> None:
    """Pages written from an assembled chunk equal those written from the
    destination-form object, whether or not the caller offers the direct
    path and whether the run takes the native plan or is staged per batch;
    the first chunks stay plain objects, as a same-TP prefix does."""
    if not native_plan:
        monkeypatch.setattr(assembled_dma, "native_plan_available", lambda: False)
    ctx, tensors = _make_context()
    blocks_per_chunk = _CHUNK // _BLOCK_TOKENS
    block_ids = [random.sample(range(_NUM_BLOCKS), 6 * blocks_per_chunk)]
    host_ids = block_ids if with_host_block_ids else []
    try:
        dst_objs, assembled = _chunks(allocator, source_tp)
        # 6 chunks per retrieve; the source objects of the second half lie
        # past the first 64 MB pin chunk.
        for lo in (0, _NUM_CHUNKS // 2):
            before = [t.clone() for t in tensors]
            _retrieve(ctx, block_ids, dst_objs[lo : lo + 6], host_ids)
            expected = [t.clone() for t in tensors]
            for t, snap in zip(tensors, before, strict=True):
                t.copy_(snap)
            torch_dev.synchronize()

            mixed = dst_objs[lo : lo + 2] + assembled[lo + 2 : lo + 6]
            _retrieve(ctx, block_ids, mixed, host_ids)

            for got, want, old in zip(tensors, expected, before, strict=True):
                assert not torch.equal(want, old)  # the retrieve wrote pages
                assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    finally:
        ctx.close()


def test_an_assembled_run_is_one_native_call(
    allocator: LazyMemoryAllocator, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run of assembled chunks is queued by one native plan call, not by a
    strided copy and a kernel launch per step: each Python-level call
    releases and re-takes the GIL, which other server threads hold during a
    burst of requests."""
    plans: list[int] = []
    step_copies: list[int] = []
    execute = device_ops.execute_object_group_transfer

    def counting_execute(*args: object, **kwargs: object) -> object:
        plans.append(1)
        return execute(*args, **kwargs)

    monkeypatch.setattr(device_ops, "execute_object_group_transfer", counting_execute)
    monkeypatch.setattr(
        device_ops,
        "lmcache_memcpy_2d_async",
        lambda *args: step_copies.append(1),
    )
    ctx, _ = _make_context()
    blocks_per_chunk = _CHUNK // _BLOCK_TOKENS
    block_ids = [random.sample(range(_NUM_BLOCKS), 6 * blocks_per_chunk)]
    try:
        _, assembled = _chunks(allocator, source_tp=1)
        _retrieve(ctx, block_ids, assembled[:6], [])
    finally:
        ctx.close()

    assert plans == [1]
    assert step_copies == []
