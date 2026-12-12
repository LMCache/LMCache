# SPDX-License-Identifier: Apache-2.0
"""Regression tests for TensorMemoryAllocator double-free and AddressManager
overlap / consistency guards.
"""

# Standard
from typing import Optional
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.memory_management import (
    AddressManager,
    FreeBlock,
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
    TensorMemoryObj,
)
from lmcache.v1.server_common.memory.allocators.mixed_memory_allocator import (
    MixedMemoryAllocator,
)
from lmcache.v1.server_common.memory.allocators.tensor_memory_allocator import (
    TensorMemoryAllocator,
)

PAGE_SIZE = 4096


def _make_allocator(num_pages: int = 16, segment_bytes: Optional[int] = None):
    buf = torch.zeros(num_pages * PAGE_SIZE, dtype=torch.uint8, device="cpu")
    return TensorMemoryAllocator(
        buf,
        align_bytes=PAGE_SIZE,
        segment_bytes=segment_bytes,
    )


def _assert_disjoint_ranges(objs: list[TensorMemoryObj]) -> None:
    intervals = sorted(
        (obj.meta.address, obj.meta.address + obj.meta.phy_size) for obj in objs
    )
    for (_, prev_end), (next_start, _) in zip(
        intervals[:-1], intervals[1:], strict=False
    ):
        assert prev_end <= next_start, f"Overlapping physical ranges: {intervals}"


class TestTensorMemoryObjAtomicClaim:
    """Verify atomic invalidation and lock release ordering on TensorMemoryObj."""

    def test_claim_invalidate_succeeds_exactly_once_under_concurrency(self) -> None:
        num_threads = 16
        allocator = _make_allocator(num_pages=4)
        try:
            for _ in range(30):
                obj = allocator.allocate(torch.Size([PAGE_SIZE]), torch.uint8)
                assert obj is not None
                barrier = threading.Barrier(num_threads)
                results: list[bool] = [False] * num_threads

                def worker(
                    idx: int,
                    target: TensorMemoryObj = obj,
                    sync: threading.Barrier = barrier,
                    out: list[bool] = results,
                ) -> None:
                    sync.wait()
                    out[idx] = target.claim_invalidate()

                threads = [
                    threading.Thread(target=worker, args=(i,))
                    for i in range(num_threads)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                assert sum(results) == 1
                assert not obj.is_valid()
                # Reclaim the underlying address directly since we bypassed free().
                assert allocator.address_manager.free(
                    obj.meta.address, obj.meta.phy_size
                )
                with allocator._stats_lock:
                    allocator.num_active_allocations -= 1
            assert allocator.memcheck()
        finally:
            allocator.close()

    def test_ref_count_down_and_unpin_release_lock_before_parent_free(self) -> None:
        """``parent_allocator.free(self)`` must run after releasing ``self.lock``."""

        class _LockCheckingAllocator(MemoryAllocatorInterface):
            def __init__(self) -> None:
                self.free_calls = 0
                self.lock_was_free_from_other_thread: list[bool] = []

            def allocate(self, shapes, dtypes, fmt=MemoryFormat.KV_2LTD, **kwargs):
                return None

            def batched_allocate(
                self, shapes, dtypes, batch_size, fmt=MemoryFormat.KV_2LTD, **kwargs
            ):
                return None

            def free(
                self, memory_obj: MemoryObj, allocator_type: Optional[str] = None
            ) -> None:
                self.free_calls += 1
                assert isinstance(memory_obj, TensorMemoryObj)
                probe_result = [False]

                def probe() -> None:
                    acquired = memory_obj.lock.acquire(blocking=False)
                    if acquired:
                        memory_obj.lock.release()
                    probe_result[0] = acquired

                probe_thread = threading.Thread(target=probe)
                probe_thread.start()
                probe_thread.join()
                self.lock_was_free_from_other_thread.append(probe_result[0])
                memory_obj.claim_invalidate()

            def batched_free(
                self,
                memory_objs,
                allocator_type: Optional[str] = None,
                update_stats: bool = True,
            ) -> None:
                for obj in memory_objs:
                    self.free(obj)

            def memcheck(self) -> bool:
                return True

        def _make_obj(
            parent: MemoryAllocatorInterface, ref_count: int, pin_count: int
        ) -> TensorMemoryObj:
            shape = torch.Size([64])
            meta = MemoryObjMetadata(
                shape=shape,
                dtype=torch.uint8,
                address=0,
                phy_size=64,
                ref_count=ref_count,
                pin_count=pin_count,
                fmt=MemoryFormat.KV_2LTD,
                shapes=[shape],
                dtypes=[torch.uint8],
            )
            return TensorMemoryObj(
                raw_data=torch.zeros(64, dtype=torch.uint8),
                metadata=meta,
                parent_allocator=parent,
            )

        # Path 1: ref_count_down triggers free
        parent_ref = _LockCheckingAllocator()
        obj_ref = _make_obj(parent_ref, ref_count=1, pin_count=0)
        obj_ref.ref_count_down()
        assert parent_ref.free_calls == 1
        assert parent_ref.lock_was_free_from_other_thread == [True]
        assert not obj_ref.is_valid()

        # Path 2: unpin triggers free when ref_count is already 0
        parent_pin = _LockCheckingAllocator()
        obj_pin = _make_obj(parent_pin, ref_count=0, pin_count=1)
        obj_pin.unpin()
        assert parent_pin.free_calls == 1
        assert parent_pin.lock_was_free_from_other_thread == [True]
        assert not obj_pin.is_valid()

    def test_pin_ref_count_down_unpin_lifecycle(self) -> None:
        allocator = _make_allocator(num_pages=4)
        try:
            obj = allocator.allocate(torch.Size([PAGE_SIZE]), torch.uint8)
            assert obj is not None
            obj.pin()
            obj.ref_count_down()
            assert obj.is_valid()
            assert allocator.num_active_allocations == 1

            obj.unpin()
            assert not obj.is_valid()
            assert allocator.num_active_allocations == 0
            assert allocator.total_allocated_size == 0
            assert allocator.memcheck()
        finally:
            allocator.close()


class TestTensorMemoryAllocatorDoubleFreeGuard:
    """Verify concurrent frees cannot double-free or alias physical memory."""

    def test_concurrent_free_calls_invoke_address_manager_once(self) -> None:
        """Deterministic race window: even if address_manager.free pauses, a
        second concurrent free() on the same MemoryObj must be skipped.
        """
        allocator = _make_allocator(num_pages=4)
        try:
            obj = allocator.allocate(torch.Size([PAGE_SIZE]), torch.uint8)
            assert obj is not None

            original_free = allocator.address_manager.free
            call_count = 0
            count_lock = threading.Lock()
            entered = threading.Event()

            def delayed_free(address: int, size: int) -> bool:
                nonlocal call_count
                with count_lock:
                    call_count += 1
                entered.set()
                time.sleep(0.02)
                return original_free(address, size)

            allocator.address_manager.free = delayed_free  # type: ignore[method-assign]

            t1 = threading.Thread(target=allocator.free, args=(obj,))
            t1.start()
            assert entered.wait(timeout=2.0)
            # Second thread arrives while first thread is inside address_manager.free
            t2 = threading.Thread(target=allocator.free, args=(obj,))
            t2.start()
            t1.join()
            t2.join()

            assert call_count == 1
            assert not obj.is_valid()
            assert allocator.num_active_allocations == 0
            assert allocator.total_allocated_size == 0
            assert allocator.memcheck()

            # Re-allocating the entire heap must yield strictly disjoint slices.
            reallocated = [
                allocator.allocate(torch.Size([PAGE_SIZE]), torch.uint8)
                for _ in range(4)
            ]
            assert all(o is not None for o in reallocated)
            live_objs = [o for o in reallocated if o is not None]
            _assert_disjoint_ranges(live_objs)
            for idx, live in enumerate(live_objs):
                assert live.tensor is not None
                live.tensor.fill_(idx + 1)
            for idx, live in enumerate(live_objs):
                assert live.tensor is not None
                assert torch.all(live.tensor == idx + 1)

            allocator.batched_free(live_objs)
            assert allocator.memcheck()
        finally:
            allocator.close()

    def test_concurrent_free_batched_free_and_ref_count_down_no_aliasing(self) -> None:
        """Competing free(), batched_free(), and ref_count_down() threads must
        never double-free or cause subsequent allocations to alias memory.
        """
        num_pages = 8
        allocator = _make_allocator(num_pages=num_pages)
        try:
            for _ in range(25):
                objs = allocator.batched_allocate(
                    torch.Size([PAGE_SIZE]), torch.uint8, num_pages
                )
                assert objs is not None
                errors: list[BaseException] = []
                barrier = threading.Barrier(4)

                def run_free(
                    targets: list[TensorMemoryObj] = objs,
                    sync: threading.Barrier = barrier,
                    errs: list[BaseException] = errors,
                ) -> None:
                    try:
                        sync.wait()
                        for o in targets:
                            allocator.free(o)
                    except BaseException as exc:  # pragma: no cover
                        errs.append(exc)

                def run_batched_free(
                    targets: list[TensorMemoryObj] = objs,
                    sync: threading.Barrier = barrier,
                    errs: list[BaseException] = errors,
                ) -> None:
                    try:
                        sync.wait()
                        allocator.batched_free(list(targets))
                    except BaseException as exc:  # pragma: no cover
                        errs.append(exc)

                def run_ref_count_down(
                    targets: list[TensorMemoryObj] = objs,
                    sync: threading.Barrier = barrier,
                    errs: list[BaseException] = errors,
                ) -> None:
                    try:
                        sync.wait()
                        for o in reversed(targets):
                            o.ref_count_down()
                    except BaseException as exc:  # pragma: no cover
                        errs.append(exc)

                threads = [
                    threading.Thread(target=run_free),
                    threading.Thread(target=run_batched_free),
                    threading.Thread(target=run_batched_free),
                    threading.Thread(target=run_ref_count_down),
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()

                assert not errors
                assert allocator.num_active_allocations == 0
                assert allocator.total_allocated_size == 0
                assert allocator.memcheck()

                # Verify full pool can be re-allocated with zero physical aliasing.
                fresh = allocator.batched_allocate(
                    torch.Size([PAGE_SIZE]), torch.uint8, num_pages
                )
                assert fresh is not None
                _assert_disjoint_ranges(fresh)
                assert allocator.allocate(torch.Size([PAGE_SIZE]), torch.uint8) is None
                allocator.batched_free(fresh)
                assert allocator.memcheck()
        finally:
            allocator.close()

    def test_batched_free_deduplicates_and_does_not_mutate_caller_list(self) -> None:
        allocator = _make_allocator(num_pages=4)
        try:
            obj1 = allocator.allocate(torch.Size([PAGE_SIZE]), torch.uint8)
            obj2 = allocator.allocate(torch.Size([PAGE_SIZE]), torch.uint8)
            assert obj1 is not None and obj2 is not None

            caller_list: list[MemoryObj] = [obj2, obj1, obj2, obj1]
            expected_order = list(caller_list)

            allocator.batched_free(caller_list)

            assert caller_list == expected_order
            assert allocator.num_active_allocations == 0
            assert allocator.total_allocated_size == 0
            assert allocator.memcheck()
        finally:
            allocator.close()

    def test_forged_overlapping_obj_rejected_without_negative_stats(self) -> None:
        allocator = _make_allocator(num_pages=4)
        try:
            real_obj = allocator.allocate(torch.Size([PAGE_SIZE]), torch.uint8)
            assert real_obj is not None

            # Construct a second valid TensorMemoryObj aliasing the same address.
            forged_meta = MemoryObjMetadata(
                shape=real_obj.meta.shape,
                dtype=real_obj.meta.dtype,
                address=real_obj.meta.address,
                phy_size=real_obj.meta.phy_size,
                ref_count=1,
                pin_count=0,
                fmt=real_obj.meta.fmt,
                shapes=real_obj.meta.shapes,
                dtypes=real_obj.meta.dtypes,
            )
            forged_obj = TensorMemoryObj(
                raw_data=real_obj.raw_data,
                metadata=forged_meta,
                parent_allocator=None,
            )

            allocator.batched_free([real_obj, forged_obj])

            assert allocator.num_active_allocations == 0
            assert allocator.total_allocated_size == 0
            assert allocator.memcheck()

            # Repeat with individual free() calls.
            real_obj2 = allocator.allocate(torch.Size([PAGE_SIZE]), torch.uint8)
            assert real_obj2 is not None
            forged_obj2 = TensorMemoryObj(
                raw_data=real_obj2.raw_data,
                metadata=MemoryObjMetadata(
                    shape=real_obj2.meta.shape,
                    dtype=real_obj2.meta.dtype,
                    address=real_obj2.meta.address,
                    phy_size=real_obj2.meta.phy_size,
                    ref_count=1,
                    pin_count=0,
                    fmt=real_obj2.meta.fmt,
                    shapes=real_obj2.meta.shapes,
                    dtypes=real_obj2.meta.dtypes,
                ),
                parent_allocator=None,
            )
            allocator.free(real_obj2)
            allocator.free(forged_obj2)

            assert allocator.num_active_allocations == 0
            assert allocator.total_allocated_size == 0
            assert allocator.memcheck()
        finally:
            allocator.close()

    def test_batched_free_preserves_segment_boundaries(self) -> None:
        segment_bytes = 4 * PAGE_SIZE
        allocator = _make_allocator(num_pages=8, segment_bytes=segment_bytes)
        try:
            obj1 = allocator.allocate(torch.Size([segment_bytes]), torch.uint8)
            obj2 = allocator.allocate(torch.Size([segment_bytes]), torch.uint8)
            assert obj1 is not None and obj2 is not None

            allocator.batched_free([obj1, obj2])

            assert allocator.num_active_allocations == 0
            assert allocator.total_allocated_size == 0
            assert allocator.memcheck()
            # A straddling allocation larger than one segment must still fail.
            assert (
                allocator.allocate(torch.Size([segment_bytes + PAGE_SIZE]), torch.uint8)
                is None
            )
            re_objs = allocator.batched_allocate(
                torch.Size([segment_bytes]), torch.uint8, 2
            )
            assert re_objs is not None
            allocator.batched_free(re_objs)
            assert allocator.memcheck()
        finally:
            allocator.close()

    def test_concurrent_mixed_allocator_free_and_ref_count_down_no_deadlock(
        self,
    ) -> None:
        """Concurrent MixedMemoryAllocator.free() and obj.ref_count_down() must
        not deadlock on host_mem_lock vs obj.lock.
        """
        allocator = MixedMemoryAllocator(PAGE_SIZE * 16)
        try:
            for _ in range(25):
                obj = allocator.allocate(torch.Size([PAGE_SIZE]), torch.uint8)
                assert isinstance(obj, TensorMemoryObj)
                barrier = threading.Barrier(2)

                def call_free(
                    target: TensorMemoryObj = obj, sync: threading.Barrier = barrier
                ) -> None:
                    sync.wait()
                    allocator.free(target)

                def call_ref_down(
                    target: TensorMemoryObj = obj, sync: threading.Barrier = barrier
                ) -> None:
                    sync.wait()
                    target.ref_count_down()

                t1 = threading.Thread(target=call_free)
                t2 = threading.Thread(target=call_ref_down)
                t1.start()
                t2.start()
                t1.join(timeout=5.0)
                t2.join(timeout=5.0)
                assert not t1.is_alive(), "Deadlock detected in MixedMemoryAllocator"
                assert not t2.is_alive(), "Deadlock detected in ref_count_down"
                assert allocator.memcheck()
        finally:
            allocator.close()


class TestAddressManagerOverlapAndBoundsRejection:
    """Verify AddressManager.free() rejects invalid and overlapping ranges."""

    def test_exact_double_free_rejected_without_negative_accounting(self) -> None:
        heap_size = 4 * PAGE_SIZE
        manager = AddressManager(heap_size, align_bytes=PAGE_SIZE)

        addr_a, size_a = manager.allocate(PAGE_SIZE)
        addr_b, size_b = manager.allocate(PAGE_SIZE)

        assert manager.free(addr_a, size_a) is True
        assert manager.total_allocated_size == size_b

        # Duplicate free must be rejected cleanly.
        assert manager.free(addr_a, size_a) is False
        assert manager.total_allocated_size == size_b
        assert manager.get_free_size() == heap_size - size_b
        assert manager.check_consistency()

        # Freeing the last live block twice must not drive total_allocated_size < 0.
        assert manager.free(addr_b, size_b) is True
        assert manager.free(addr_b, size_b) is False
        assert manager.total_allocated_size == 0
        assert manager.get_free_size() == heap_size
        assert manager.check_consistency()

    def test_partial_subset_and_superset_overlaps_rejected(self) -> None:
        heap_size = 8 * PAGE_SIZE
        manager = AddressManager(heap_size, align_bytes=PAGE_SIZE)

        # Allocate 6 contiguous pages so pages 0..5 are allocated and 6..7 are free.
        pages = [manager.allocate(PAGE_SIZE) for _ in range(6)]
        # Free page 2 => free blocks are [2..3) and [6..8).
        assert manager.free(pages[2][0], pages[2][1]) is True
        allocated_before = manager.total_allocated_size
        blocks_before = list(manager._explicit_list)

        # 1. Partial overlap with prev_block [2..3) tail (starts inside [2..3))
        assert manager.free(2 * PAGE_SIZE + 512, PAGE_SIZE) is False
        # 2. Partial overlap with succ_block [2..3) head (ends inside [2..3))
        assert manager.free(PAGE_SIZE + 512, PAGE_SIZE) is False
        # 3. Strictly inside existing free block [6..8)
        assert manager.free(6 * PAGE_SIZE + 1024, 1024) is False
        # 4. Superset enclosing existing free block [2..3)
        assert manager.free(PAGE_SIZE, 3 * PAGE_SIZE) is False
        # 5. Overlap with trailing free block [6..8)
        assert manager.free(5 * PAGE_SIZE, 2 * PAGE_SIZE) is False

        assert manager.total_allocated_size == allocated_before
        assert list(manager._explicit_list) == blocks_before
        assert manager.check_consistency()

        # Remaining live pages can still be freed normally.
        for idx in (0, 1, 3, 4, 5):
            assert manager.free(pages[idx][0], pages[idx][1]) is True
        assert manager.total_allocated_size == 0
        assert manager.check_consistency()

    @pytest.mark.parametrize(
        ("address", "size"),
        [
            (0, 0),
            (0, -PAGE_SIZE),
            (-PAGE_SIZE, PAGE_SIZE),
            (4 * PAGE_SIZE, PAGE_SIZE),
            (3 * PAGE_SIZE, 2 * PAGE_SIZE),
        ],
    )
    def test_out_of_range_and_non_positive_frees_rejected(
        self, address: int, size: int
    ) -> None:
        heap_size = 4 * PAGE_SIZE
        manager = AddressManager(heap_size, align_bytes=PAGE_SIZE)
        alloc = manager.allocate(PAGE_SIZE)

        assert manager.free(address, size) is False
        assert manager.total_allocated_size == PAGE_SIZE
        assert manager.check_consistency()

        assert manager.free(*alloc) is True
        assert manager.total_allocated_size == 0
        assert manager.check_consistency()

    def test_zero_size_manager_and_zero_sbrk_stay_consistent(self) -> None:
        manager = AddressManager(0)
        assert manager.check_consistency()
        assert manager.free(0, PAGE_SIZE) is False
        assert manager.free(0, 0) is False

        manager.sbrk(0)
        assert manager.check_consistency()

        manager.sbrk(2 * PAGE_SIZE)
        assert manager.check_consistency()
        assert manager.allocate(2 * PAGE_SIZE) == (0, 2 * PAGE_SIZE)
        manager.sbrk(0)
        assert manager.check_consistency()

    def test_segmented_overlap_rejection_and_cross_segment_free(self) -> None:
        segment = 4 * PAGE_SIZE
        manager = AddressManager(
            8 * PAGE_SIZE, align_bytes=PAGE_SIZE, segment_bytes=segment
        )
        seg0 = manager.allocate(segment)
        seg1 = manager.allocate(segment)
        assert seg1 == (segment, segment)

        assert manager.free(*seg0) is True
        assert manager.free(*seg0) is False
        # Freeing across the boundary when seg0 is already free overlaps seg0.
        assert manager.free(0, 2 * segment) is False
        assert manager.total_allocated_size == segment
        assert manager.check_consistency()

        # Re-allocate seg0 so both segments are allocated, then free combined range.
        seg0 = manager.allocate(segment)
        assert manager.free(0, 2 * segment) is True
        assert manager.total_allocated_size == 0
        assert manager.check_consistency()
        with pytest.raises(RuntimeError):
            manager.allocate(segment + PAGE_SIZE)


class TestConsistencyAndMemcheckCorruptionDetection:
    """Verify check_consistency() and memcheck() detect corrupted states."""

    def test_detects_overlapping_blocks_with_cancelling_negative_allocated_size(
        self,
    ) -> None:
        """Simulate the pre-fix double-free corruption where +size in the free
        list cancels -size in total_allocated_size.
        """
        allocator = _make_allocator(num_pages=4)
        try:
            am = allocator.address_manager
            # Inject duplicate free block covering [0, PAGE_SIZE) and negative
            # allocated size so sum(blocks) + total_allocated_size == heap_size.
            am._explicit_list.add(FreeBlock(start=0, size=PAGE_SIZE))
            am.total_allocated_size = -PAGE_SIZE

            assert (
                sum(b.size for b in am._explicit_list) + am.total_allocated_size
                == am.get_heap_size()
            )
            assert am.check_consistency() is False
            assert allocator.memcheck() is False
        finally:
            allocator.close()

    def test_detects_overlapping_blocks_even_with_non_negative_allocated_size(
        self,
    ) -> None:
        allocator = _make_allocator(num_pages=6)
        try:
            am = allocator.address_manager
            am._explicit_list.clear()
            am._explicit_list.add(FreeBlock(start=0, size=2 * PAGE_SIZE))
            am._explicit_list.add(FreeBlock(start=PAGE_SIZE, size=2 * PAGE_SIZE))
            am.total_allocated_size = 2 * PAGE_SIZE

            assert (
                sum(b.size for b in am._explicit_list) + am.total_allocated_size
                == am.get_heap_size()
            )
            assert am.check_consistency() is False
            assert allocator.memcheck() is False
        finally:
            allocator.close()

    def test_detects_negative_or_overflow_allocated_size(self) -> None:
        allocator = _make_allocator(num_pages=4)
        try:
            am = allocator.address_manager
            am.total_allocated_size = -PAGE_SIZE
            assert am.check_consistency() is False
            assert allocator.memcheck() is False

            am.total_allocated_size = 5 * PAGE_SIZE
            assert am.check_consistency() is False
            assert allocator.memcheck() is False
        finally:
            allocator.close()

    def test_detects_uncoalesced_adjacent_blocks(self) -> None:
        allocator = _make_allocator(num_pages=4)
        try:
            am = allocator.address_manager
            am._explicit_list.clear()
            am._explicit_list.add(FreeBlock(start=0, size=2 * PAGE_SIZE))
            am._explicit_list.add(FreeBlock(start=2 * PAGE_SIZE, size=2 * PAGE_SIZE))
            am.total_allocated_size = 0

            assert am.check_consistency() is False
            assert allocator.memcheck() is False
        finally:
            allocator.close()

    @pytest.mark.parametrize(
        "bad_block",
        [
            FreeBlock(start=0, size=0),
            FreeBlock(start=0, size=-PAGE_SIZE),
            FreeBlock(start=-PAGE_SIZE, size=PAGE_SIZE),
            FreeBlock(start=3 * PAGE_SIZE, size=2 * PAGE_SIZE),
        ],
    )
    def test_detects_invalid_free_block_bounds_and_size(
        self, bad_block: FreeBlock
    ) -> None:
        manager = AddressManager(4 * PAGE_SIZE, align_bytes=PAGE_SIZE)
        manager._explicit_list.clear()
        manager._explicit_list.add(bad_block)
        manager.total_allocated_size = max(0, 4 * PAGE_SIZE - bad_block.size)

        assert manager.check_consistency() is False

    def test_detects_segment_straddling_free_block(self) -> None:
        segment = 4 * PAGE_SIZE
        manager = AddressManager(
            8 * PAGE_SIZE, align_bytes=PAGE_SIZE, segment_bytes=segment
        )
        manager._explicit_list.clear()
        manager._explicit_list.add(FreeBlock(start=0, size=2 * segment))
        manager.total_allocated_size = 0

        assert manager.check_consistency() is False

    def test_memcheck_detects_negative_active_allocations(self) -> None:
        allocator = _make_allocator(num_pages=4)
        try:
            with allocator._stats_lock:
                allocator.num_active_allocations = -1
            assert allocator.address_manager.check_consistency() is True
            assert allocator.memcheck() is False
        finally:
            allocator.close()

    def test_memcheck_detects_accounting_mismatch_non_tautologically(self) -> None:
        allocator = _make_allocator(num_pages=4)
        try:
            # Leave _explicit_list as full 4 pages, but claim 1 page is allocated.
            allocator.address_manager.total_allocated_size = PAGE_SIZE
            assert allocator.address_manager.check_consistency() is False
            assert allocator.memcheck() is False
        finally:
            allocator.close()
