# SPDX-License-Identifier: Apache-2.0
"""Exercise real Linux mappings and the public L1 and allocator interfaces."""

# Standard
from types import SimpleNamespace
import mmap
import random
import sys

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.distributed import config
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.distributed.error import L1Error
from lmcache.v1.distributed.memory_manager import L1MemoryManager
from lmcache.v1.server_common.memory.allocators import lazy_memory_allocator as lazy

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux memfd")
PAGE = mmap.PAGESIZE
POOL = 8 * PAGE
ONE = torch.Size([PAGE])
TWO = torch.Size([2 * PAGE])


@pytest.fixture
def pins(monkeypatch):
    live = {}
    calls = []
    failures = set()

    def pin(ptr, size, flags):
        assert flags == 2 and ptr not in live
        calls.append((ptr, size))
        if len(calls) in failures:
            return False
        live[ptr] = size
        return True

    def unpin(ptr):
        del live[ptr]
        return True

    device = SimpleNamespace(
        backend_name="cuda", is_pin_supported=True, pin_memory=pin, unpin_memory=unpin
    )
    monkeypatch.setattr(config, "current_device_spec", device)
    monkeypatch.setattr(lazy, "current_device_spec", device)
    monkeypatch.setattr(lazy.LazyMemoryAllocator, "PIN_CHUNK_SIZE", POOL)
    monkeypatch.setenv("LMCACHE_FIRST_FIT_VIRTUAL", "1")
    yield live, calls, failures
    assert not live


def test_l1_fragmented_batch(pins):
    manager = L1MemoryManager(
        config.L1MemoryManagerConfig(POOL, True, align_bytes=PAGE)
    )
    try:
        assert manager.get_l1_memory_desc() is None
        one = MemoryLayoutDesc(shapes=[ONE], dtypes=[torch.uint8])
        two = MemoryLayoutDesc(shapes=[TWO], dtypes=[torch.uint8])
        status, blocks = manager.allocate(one, 8)
        assert status == L1Error.SUCCESS
        manager.free(blocks[::2])
        status, pair = manager.allocate(two, 2)
        assert status == L1Error.SUCCESS
        assert manager.get_memory_usage() == (POOL, POOL)
        assert len(pins[0]) == 3
        manager.free(pair + blocks[1::2])
        assert manager.get_memory_usage() == (0, POOL)
        assert manager.memcheck()
    finally:
        manager.close()


def _fragment(allocator):
    blocks = allocator.batched_allocate(ONE, torch.uint8, 8)
    assert blocks is not None
    allocator.batched_free(blocks[::2])
    return blocks[1::2]


def test_virtual_shares_pages_and_registration(pins):
    allocator = lazy.LazyMemoryAllocator(POOL, POOL, PAGE)
    try:
        held = _fragment(allocator)
        pool = allocator.get_underlying_buffer()
        pool.fill_(7)
        obj = allocator.allocate(torch.Size([2 * PAGE - 1]), torch.uint8)
        assert obj is not None
        assert obj.data_ptr == pool.data_ptr() + obj.meta.address
        assert pins[0][obj.data_ptr] == 2 * PAGE
        assert obj.get_size() == 2 * PAGE - 1
        obj.tensor.fill_(23)
        assert pool[:PAGE].eq(23).all()
        assert pool[2 * PAGE : 3 * PAGE - 1].eq(23).all()
        assert pool[3 * PAGE - 1] == 7
        assert all(item.tensor.eq(7).all() for item in held)
        pool[2 * PAGE] = 99
        assert obj.tensor[PAGE] == 99
        obj.ref_count_down()
        assert obj.data_ptr not in pins[0]
        again = allocator.allocate(TWO, torch.uint8)
        assert again is not None and len(pins[1]) == 3
        allocator.batched_free([again, *held])
        assert allocator.get_address_manager().get_free_size() == POOL
    finally:
        allocator.close()


def test_pin_failure_rolls_back_batch(pins):
    allocator = lazy.LazyMemoryAllocator(POOL, POOL, PAGE)
    try:
        held = _fragment(allocator)
        pins[2].add(3)
        assert allocator.batched_allocate(TWO, torch.uint8, 2) is None
        assert allocator.get_address_manager().get_free_size() == 4 * PAGE
        assert len(pins[0]) == 1 and allocator.memcheck()
        retry = allocator.batched_allocate(TWO, torch.uint8, 2)
        assert retry is not None
        allocator.batched_free(held + retry)
    finally:
        allocator.close()


def test_default_stays_first_fit(pins, monkeypatch):
    monkeypatch.delenv("LMCACHE_FIRST_FIT_VIRTUAL")
    allocator = lazy.LazyMemoryAllocator(POOL, POOL, PAGE)
    try:
        held = _fragment(allocator)
        assert allocator.allocate(TWO, torch.uint8) is None
        assert len(pins[1]) == 1
        allocator.batched_free(held)
    finally:
        allocator.close()


def test_batch_crosses_into_virtual_space(pins):
    allocator = lazy.LazyMemoryAllocator(POOL, POOL, PAGE)
    try:
        objs = allocator.batched_allocate(ONE, torch.uint8, 8)
        assert objs is not None
        # The last regular object and the first virtual one are adjacent offsets.
        allocator.batched_free([objs[i] for i in (0, 2, 6, 7)])
        batch = allocator.batched_allocate(TWO, torch.uint8, 2)
        assert batch is not None
        assert [o.meta.address for o in batch] == [6 * PAGE, POOL]
        allocator.batched_free(batch)
        allocator.batched_free([objs[i] for i in (1, 3, 4, 5)])
        assert allocator.memcheck()
        assert allocator.get_address_manager().get_free_size() == POOL
    finally:
        allocator.close()


def test_churn_preserves_neighbors(pins):
    rng = random.Random(271)
    allocator = lazy.LazyMemoryAllocator(16 * POOL, 16 * POOL, PAGE)
    manager = allocator.get_address_manager()
    live = []
    try:
        for i in range(500):
            pages = rng.randrange(1, 12)
            count = rng.randrange(1, 4)
            free = manager.get_free_size()
            if live and (free < pages * PAGE * count or rng.random() < 0.4):
                obj, value = live.pop(rng.randrange(len(live)))
                assert obj.tensor.eq(value).all()
                allocator.free(obj)
            else:
                shape = torch.Size([pages * PAGE - 1])
                batch = allocator.batched_allocate(shape, torch.uint8, count)
                assert batch is not None
                for obj in batch:
                    obj.tensor.fill_(i % 251)
                    live.append((obj, i % 251))
            assert manager.check_consistency()
        for obj, value in live:
            assert obj.tensor.eq(value).all()
            allocator.free(obj)
        assert manager.get_free_size() == 16 * POOL
        assert len(pins[1]) > 1
    finally:
        allocator.close()


def test_late_release_after_close(pins):
    allocator = lazy.LazyMemoryAllocator(POOL, POOL, PAGE)
    held = _fragment(allocator)
    obj = allocator.allocate(TWO, torch.uint8)
    assert obj is not None
    allocator.close()
    obj.ref_count_down()
    allocator.batched_free(held)
    assert not pins[0]


def _direct_round_trip(obj, src, dst, size):
    # First Party
    from lmcache import cuda_ops
    import lmcache.lmcache_native as native

    if not cuda_ops.batch_memcpy_supported():
        pytest.skip("CUDA batch memcpy unavailable")
    desc = native.PageBufferShapeDesc()
    desc.nl, desc.kv_size, desc.bs, desc.nh, desc.hs = 1, 2, 16, 16, 128
    desc.element_size = 2
    desc.block_stride_elems = 0
    desc.nb = src.nbytes // (2 * 16 * 16 * 128 * 2)
    item = cuda_ops.DirectCopyObject(
        obj.data_ptr, obj.meta.address, obj.get_size(), 0, [0]
    )
    for tensor, direction in (
        (src, native.TransferDirection.D2H),
        (dst, native.TransferDirection.H2D),
    ):
        group = cuda_ops.DirectCopyGroupSpec(
            [tensor.data_ptr()],
            desc,
            native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS,
            desc.nb * desc.bs,
            0,
            list(range(desc.nb)),
        )
        cuda_ops.execute_direct_copy_transfer(
            direction, tensor.device, size, [group], [item]
        )


@pytest.mark.cuda
@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.skipif(
    not (torch_dev.is_available() and torch_device_type == "cuda"),
    reason="Requires CUDA backend",
)
def test_registered_virtual_cuda_round_trip(monkeypatch, direct):
    # First Party
    from lmcache.v1.gpu_connector.gpu_ops import (
        lmcache_memcpy_async_d2h,
        lmcache_memcpy_async_h2d,
    )

    monkeypatch.setenv("LMCACHE_FIRST_FIT_VIRTUAL", "1")
    size = lazy.LazyMemoryAllocator.PIN_CHUNK_SIZE
    allocator = lazy.LazyMemoryAllocator(size, size)
    try:
        blocks = allocator.batched_allocate(torch.Size([size // 4]), torch.uint8, 4)
        allocator.batched_free(blocks[::2])
        obj = allocator.allocate(torch.Size([size // 2]), torch.uint8)
        assert obj is not None and obj.meta.address >= size
        src = torch.randint(256, (size // 2,), device="cuda", dtype=torch.uint8)
        dst = torch.empty_like(src)
        if direct:
            _direct_round_trip(obj, src, dst, size)
        else:
            lmcache_memcpy_async_d2h(src, obj)
            lmcache_memcpy_async_h2d(obj, dst)
        torch_dev.synchronize()
        assert torch.equal(src, dst)
        assert torch.equal(src.cpu(), obj.tensor)
        allocator.batched_free([obj, *blocks[1::2]])
    finally:
        allocator.close()
