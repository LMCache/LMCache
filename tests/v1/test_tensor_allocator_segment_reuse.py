# SPDX-License-Identifier: Apache-2.0
"""Public allocation/free round trips for registration-segment boundaries."""

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.server_common.memory.allocators.tensor_memory_allocator import (
    TensorMemoryAllocator,
)

PAGE = 4096
SEGMENT = 4 * PAGE


@pytest.fixture
def variable_pool() -> tuple[TensorMemoryAllocator, list[MemoryObj], torch.Tensor]:
    """Populate three segments with unequal objects and retain their byte payloads.

    Returns:
        The public allocator, six live objects, and a snapshot of the host pool.
    """
    pool = torch.zeros(3 * SEGMENT, dtype=torch.uint8)
    allocator = TensorMemoryAllocator(pool, align_bytes=PAGE, segment_bytes=SEGMENT)
    objects = []
    for index, size in enumerate([PAGE, 3 * PAGE] * 3):
        obj = allocator.allocate(torch.Size([size]), torch.uint8)
        assert obj is not None
        obj.raw_tensor.fill_(index + 1)
        objects.append(obj)
    return allocator, objects, pool.clone()


def _check_segment_reuse(
    allocator: TensorMemoryAllocator, expected: torch.Tensor
) -> None:
    """Check public capacity, disjoint region reuse and preserved byte views.

    Args:
        allocator: A segmented allocator after every original object was freed.
        expected: Its original host bytes, whose lifetime is separate from views.
    """
    assert allocator.total_allocated_size == 0
    assert allocator.allocate(torch.Size([SEGMENT + PAGE]), torch.uint8) is None
    reused = []
    for _ in range(3):
        obj = allocator.allocate(torch.Size([SEGMENT]), torch.uint8)
        assert obj is not None
        start = obj.meta.address
        assert start % SEGMENT == 0
        assert obj.meta.phy_size == SEGMENT
        assert torch.equal(obj.raw_tensor, expected[start : start + SEGMENT])
        reused.append(obj)
    assert {obj.meta.address for obj in reused} == {0, SEGMENT, 2 * SEGMENT}
    assert allocator.total_allocated_size == 3 * SEGMENT
    allocator.batched_free(reused)
    assert allocator.total_allocated_size == 0


def test_unequal_reverse_batch_reuses_each_registration_segment(
    variable_pool: tuple[TensorMemoryAllocator, list[MemoryObj], torch.Tensor],
) -> None:
    """Free a nonuniform reverse-ordered batch, then reuse all three regions."""
    allocator, objects, expected = variable_pool
    allocator.batched_free(list(reversed(objects)))
    _check_segment_reuse(allocator, expected)


def test_boundary_pair_then_individual_frees_preserve_region_reuse(
    variable_pool: tuple[TensorMemoryAllocator, list[MemoryObj], torch.Tensor],
) -> None:
    """A batch ending across one boundary must not poison later individual frees."""
    allocator, objects, expected = variable_pool
    allocator.batched_free(objects[1:3])
    for index in (0, 3, 4, 5):
        allocator.free(objects[index])
    _check_segment_reuse(allocator, expected)


def test_unsegmented_pool_still_reuses_one_large_contiguous_span() -> None:
    """Without registration segments, adjacent blocks may form one full-pool span."""
    pool = torch.zeros(3 * SEGMENT, dtype=torch.uint8)
    allocator = TensorMemoryAllocator(pool, align_bytes=PAGE)
    objects = []
    for index, size in enumerate([PAGE, 3 * PAGE] * 3):
        obj = allocator.allocate(torch.Size([size]), torch.uint8)
        assert obj is not None
        obj.raw_tensor.fill_(index + 1)
        objects.append(obj)
    expected = pool.clone()
    allocator.batched_free(list(reversed(objects)))
    assert allocator.total_allocated_size == 0
    whole = allocator.allocate(torch.Size([pool.numel()]), torch.uint8)
    assert whole is not None
    assert whole.meta.address == 0
    assert torch.equal(whole.raw_tensor, expected)
    allocator.free(whole)
    assert allocator.total_allocated_size == 0
