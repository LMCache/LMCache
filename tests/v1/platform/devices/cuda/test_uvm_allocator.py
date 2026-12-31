# SPDX-License-Identifier: Apache-2.0
"""CUDA managed DRAM via the public L1 and allocator interfaces."""

# Standard
import os

# Third Party
import pytest
import torch

# First Party
from lmcache import device_ops, torch_dev, torch_device_type
from lmcache.lmcache_native import TransferDirection
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.config import parse_args
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.memory_manager import L1MemoryManager
from lmcache.v1.gpu_connector import gpu_ops
from lmcache.v1.platform.devices.cuda.utils import _cuda
from lmcache.v1.server_common.memory.allocators.mixed_memory_allocator import (
    MixedMemoryAllocator,
)

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        torch_device_type != "cuda"
        or torch.version.hip is not None
        or not torch_dev.is_available(),
        reason="Requires NVIDIA CUDA",
    ),
]


@pytest.mark.parametrize("unfull", [False, True])
def test_uvm_l1_round_trip(unfull: bool) -> None:
    """CLI selection must reach managed memory and preserve a KV object."""
    args = ["--eviction-policy", "LRU", "--l1-size-gb", "0.015625", "--l1-use-uvm"]
    if unfull:
        args.extend(["--unfull-chunk-l1-size-gb", "0.015625"])
    config = parse_args(args)
    manager = L1MemoryManager(config.l1_manager_configs[-1].memory_config)
    try:
        desc = manager.get_l1_memory_desc()
        rt = _cuda.runtime
        status, attrs = rt.cudaPointerGetAttributes(desc.ptr)
        assert status == 0
        assert attrs.type == rt.cudaMemoryType.cudaMemoryTypeManaged
        assert desc.ptr % (2 << 20) == 0
        assert not desc.use_hugepages
        layout = MemoryLayoutDesc(
            shapes=[torch.Size([3, 1024, 1024])], dtypes=[torch.uint8]
        )
        error, objects = manager.allocate(layout, 1)
        assert error == L1Error.SUCCESS
        tensor = objects[0].tensor
        assert tensor is not None
        source = torch.randint(0, 256, tensor.shape, dtype=tensor.dtype, device="cuda")
        tensor.copy_(source, non_blocking=True)
        restored = tensor.to("cuda", non_blocking=True)
        assert torch.equal(restored, source)
        assert manager.free(objects) == L1Error.SUCCESS
        assert manager.get_memory_usage() == (0, 16 << 20)
    finally:
        manager.close()


def test_uvm_partial_page_capacity_and_cleanup() -> None:
    """Expose exactly the requested bytes and release the owner only once."""
    size = (2 << 20) + 4096
    pool = MixedMemoryAllocator(size, use_uvm=True)
    try:
        assert pool.buffer.numel() == size
        assert pool.buffer.data_ptr() % (2 << 20) == 0
        obj = pool.allocate(torch.Size([size]), torch.uint8)
        assert obj is not None
        assert pool.allocate(torch.Size([1]), torch.uint8) is None
        obj.tensor.fill_(42)
        assert torch.all(obj.tensor.to("cuda") == 42)
        pool.free(obj)
    finally:
        pool.close()
    pool.close()


def test_uvm_setup_failure_releases_owner(monkeypatch: pytest.MonkeyPatch) -> None:
    """A failed advice must free the original allocation before returning."""
    rt = _cuda.runtime
    allocated: list[int] = []
    freed: list[int] = []
    malloc = rt.cudaMallocManaged
    release = rt.cudaFree

    def record_allocation(*args: object) -> tuple[object, int]:
        result = malloc(*args)
        allocated.append(int(result[1]))
        return result

    def record_release(ptr: int) -> tuple[object]:
        freed.append(int(ptr))
        return release(ptr)

    monkeypatch.setattr(rt, "cudaMallocManaged", record_allocation)
    monkeypatch.setattr(rt, "cudaFree", record_release)
    monkeypatch.setattr(
        rt, "cudaMemAdvise", lambda *args: (rt.cudaError_t.cudaErrorInvalidValue,)
    )
    with pytest.raises(RuntimeError, match="cudaMemAdvise"):
        MixedMemoryAllocator(4 << 20, use_uvm=True)
    assert len(allocated) == 1
    assert freed == allocated


@pytest.mark.parametrize("direction", [TransferDirection.D2H, TransferDirection.H2D])
@pytest.mark.parametrize("plan", [False, True], ids=["single", "native-plan"])
def test_uvm_staging_preserves_async_submission(
    direction: TransferDirection, plan: bool
) -> None:
    """Neither the Python copy helper nor the native plan may wait for the stream."""
    size = 4 << 20
    pool = MixedMemoryAllocator(size, use_uvm=True)
    obj = pool.allocate(torch.Size([size]), torch.uint8)
    assert obj is not None
    stream = torch.cuda.Stream()
    before = torch.cuda.Event()
    try:
        host = obj.raw_tensor
        assert host is not None
        host.fill_(49)
        staging = torch.full_like(host, 17, device="cuda")
        is_h2d = direction == TransferDirection.H2D
        torch.cuda._sleep(1)
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            torch.cuda._sleep(250_000_000)
            before.record()
            if plan:
                copies = gpu_ops.build_staging_copies([obj], [staging], is_h2d)
                device_ops.execute_object_group_transfer(
                    direction,
                    stream.device,
                    64 << 20,
                    [],
                    [device_ops.BatchStep(copies, [])],
                )
            elif is_h2d:
                gpu_ops.lmcache_memcpy_async_h2d(obj, staging)
            else:
                gpu_ops.lmcache_memcpy_async_d2h(staging, obj)
            # Buildkite forces synchronous launches. Still verify the bytes below.
            if os.environ.get("CUDA_LAUNCH_BLOCKING") != "1":
                assert not before.query(), "staging waited for prior stream work"
        stream.synchronize()
        assert torch.all(staging == 49) if is_h2d else torch.all(host == 17)
    finally:
        stream.synchronize()
        pool.free(obj)
        pool.close()


def test_uvm_batch_marks_every_tensor() -> None:
    """Every object in one allocation must use the managed staging path."""
    pool = MixedMemoryAllocator(8 << 20, use_uvm=True)
    try:
        objects = pool.batched_allocate(torch.Size([1 << 20]), torch.uint8, 4)
        assert objects is not None
        try:
            assert all(obj.is_managed for obj in objects)
        finally:
            pool.batched_free(objects)
    finally:
        pool.close()
