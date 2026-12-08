# SPDX-License-Identifier: Apache-2.0
"""GPU tests for GPUCacheContext dual-stream full-duplex store/retrieve."""

# Standard
import threading

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type

pytest.importorskip("cupy", reason="GPU cache context tests require cupy")
pytest.importorskip("lmcache.cuda_ops", reason="Requires lmcache.cuda_ops")

# First Party
from lmcache.v1.multiprocess.object_group_transfer import (  # noqa: E402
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
D2H = lmcache_native.TransferDirection.D2H
_DEVICE = torch.device("cuda:0")
_DTYPE = torch.bfloat16


class _FakeIPCWrapper:
    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def to_tensor(self) -> torch.Tensor:
        return self._tensor

    def close(self) -> None:
        return None


def test_gpu_cache_context_has_distinct_retrieve_stream() -> None:
    """GPUCacheContext exposes a distinct retrieve stream and drains both on close."""
    tensors = [
        torch.zeros((2, 16, 16, 4, 128), dtype=_DTYPE, device=_DEVICE) for _ in range(2)
    ]
    ctx = GPUCacheContext(
        [_FakeIPCWrapper(t) for t in tensors],  # type: ignore
        lmcache_tokens_per_chunk=256,
    )
    try:
        assert ctx.retrieve_stream is not ctx.stream
        assert ctx.retrieve_cupy_stream is not ctx.cupy_stream
        assert ctx.retrieve_stream.cuda_stream != ctx.stream.cuda_stream
    finally:
        ctx.close()


@pytest.mark.parametrize(
    ("num_heads", "num_chunks"),
    [
        (8, 4),  # 32 KB per-layer block -> Direct-Copy path on CUDA >= 12.8
        (4, 4),  # 16 KB per-layer block -> Staged Kernel path
    ],
)
def test_concurrent_dual_stream_store_and_retrieve_bit_exact(
    num_heads: int, num_chunks: int
) -> None:
    """Concurrent D2H store on stream and H2D retrieve on retrieve_stream from
    two threads produce bit-exact results on disjoint KV blocks."""
    chunk_tokens = 256
    block_size = 16
    bpc = chunk_tokens // block_size
    n_blocks = num_chunks * bpc
    total_blocks = 2 * n_blocks + 8

    kv_tensors = [
        torch.randint(
            -100,
            100,
            (2, total_blocks, block_size, num_heads, 128),
            dtype=torch.int16,
            device=_DEVICE,
        ).view(_DTYPE)
        for _ in range(4)
    ]
    ctx = GPUCacheContext(
        [_FakeIPCWrapper(t) for t in kv_tensors],  # type: ignore
        lmcache_tokens_per_chunk=chunk_tokens,
    )
    build_dma_contexts(ctx, no_l1)

    shape, dtype = ctx.get_kernel_group_shape_dtype(chunk_tokens, 0)
    chunk_bytes = shape.numel() * dtype.itemsize
    alloc_bytes = int((3 * num_chunks + 2) * chunk_bytes * 1.25)
    alloc = LazyMemoryAllocator(alloc_bytes, alloc_bytes)
    try:
        store_blocks = list(range(0, n_blocks))
        ret_blocks = list(range(n_blocks, 2 * n_blocks))

        def _alloc(fill: bool) -> list:
            objs = []
            for _ in range(num_chunks):
                obj = alloc.allocate(shape, dtype)
                assert obj is not None
                raw = obj.raw_tensor
                assert raw is not None
                view = raw.view(torch.uint8)[: obj.get_size()]
                if fill:
                    view.copy_(
                        torch.randint(0, 256, (obj.get_size(),), dtype=torch.uint8)
                    )
                else:
                    view.zero_()
                objs.append(obj)
            return objs

        ref_store_objs = _alloc(fill=False)
        store_objs = _alloc(fill=False)
        ret_objs = _alloc(fill=True)

        # Reference serial runs
        with torch_dev.device(_DEVICE), torch_dev.stream(ctx.stream):
            bg = downsample_and_stage_block_ids(ctx, [list(store_blocks)])
            transfer_kv_per_object_group(
                ctx,
                bg,
                ref_store_objs,
                object_group_id=0,
                batch_size=1,
                skip_first_n_tokens=0,
                direction=D2H,
                transfer_key="ref-s",
                block_ids_host=[store_blocks],
            )
        ctx.stream.synchronize()
        ref_store_bytes = [
            o.raw_tensor.view(torch.uint8)[: o.get_size()].clone()
            for o in ref_store_objs
        ]

        for t in kv_tensors:
            t[:, ret_blocks].zero_()
        with torch_dev.device(_DEVICE), torch_dev.stream(ctx.retrieve_stream):
            bg_r = downsample_and_stage_block_ids(
                ctx, [list(ret_blocks)], for_retrieve=True
            )
            transfer_kv_per_object_group(
                ctx,
                bg_r,
                ret_objs,
                object_group_id=0,
                batch_size=4,
                skip_first_n_tokens=0,
                direction=H2D,
                transfer_key="ref-r",
                block_ids_host=[ret_blocks],
            )
        ctx.retrieve_stream.synchronize()
        ref_ret_kv = [t[:, ret_blocks].view(torch.int16).clone() for t in kv_tensors]

        # Concurrent 2-thread dual-stream stress (5 rounds)
        for _ in range(5):
            for t in kv_tensors:
                t[:, ret_blocks].zero_()
            for o in store_objs:
                o.raw_tensor.view(torch.uint8)[: o.get_size()].zero_()
            torch_dev.synchronize()

            errors: list[BaseException] = []
            barrier = threading.Barrier(2)

            def _do_store(
                b: threading.Barrier = barrier,
                errs: list[BaseException] = errors,
            ) -> None:
                try:
                    b.wait()
                    with torch_dev.device(_DEVICE), torch_dev.stream(ctx.stream):
                        bg_s = downsample_and_stage_block_ids(
                            ctx, [list(store_blocks)], for_retrieve=False
                        )
                        transfer_kv_per_object_group(
                            ctx,
                            bg_s,
                            store_objs,
                            object_group_id=0,
                            batch_size=1,
                            skip_first_n_tokens=0,
                            direction=D2H,
                            transfer_key="conc-s",
                            block_ids_host=[store_blocks],
                        )
                except BaseException as exc:
                    errs.append(exc)

            def _do_retrieve(
                b: threading.Barrier = barrier,
                errs: list[BaseException] = errors,
            ) -> None:
                try:
                    b.wait()
                    with (
                        torch_dev.device(_DEVICE),
                        torch_dev.stream(ctx.retrieve_stream),
                    ):
                        bg_r = downsample_and_stage_block_ids(
                            ctx, [list(ret_blocks)], for_retrieve=True
                        )
                        transfer_kv_per_object_group(
                            ctx,
                            bg_r,
                            ret_objs,
                            object_group_id=0,
                            batch_size=4,
                            skip_first_n_tokens=0,
                            direction=H2D,
                            transfer_key="conc-r",
                            block_ids_host=[ret_blocks],
                        )
                except BaseException as exc:
                    errs.append(exc)

            th_s = threading.Thread(target=_do_store)
            th_r = threading.Thread(target=_do_retrieve)
            th_s.start()
            th_r.start()
            th_s.join()
            th_r.join()
            assert not errors, errors

            ctx.stream.synchronize()
            ctx.retrieve_stream.synchronize()

            for i, o in enumerate(store_objs):
                assert torch.equal(
                    o.raw_tensor.view(torch.uint8)[: o.get_size()], ref_store_bytes[i]
                )
            for l_idx, t in enumerate(kv_tensors):
                assert torch.equal(
                    t[:, ret_blocks].view(torch.int16), ref_ret_kv[l_idx]
                )

        for o in ref_store_objs + store_objs + ret_objs:
            alloc.free(o)
    finally:
        alloc.close()
        ctx.close()
