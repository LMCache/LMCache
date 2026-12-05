# SPDX-License-Identifier: Apache-2.0
"""Fakes for NIC DMA tests: a peer and its transfer channel, a cache
context with real staging slots, and steps that log their kernels."""

# Standard
from types import SimpleNamespace
from typing import Any, Callable, Sequence
import ctypes
import itertools
import threading
import time

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    MemoryObjMetadata,
    PendingRead,
)
from lmcache.v1.multiprocess.object_group_transfer.api import (
    StagingBuffer,
    StepTransfer,
)
from lmcache.v1.platform.base.dma_resources import SlotStaging
import lmcache.lmcache_native as lmcache_native

CHUNK_BYTES = 64
SHADOW_L1 = 3
H2D = lmcache_native.TransferDirection.H2D
D2H = lmcache_native.TransferDirection.D2H
_TIMEOUT_S = 5.0


def shadow_tags(l1_manager_id: int) -> MemoryTags:
    """The tag lookup of a server whose only L1 is the DRAM shadow."""
    return MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW)


def wait_until(condition: Callable[[], bool]) -> None:
    """Poll condition; fail the test if it stays False."""
    deadline = time.monotonic() + _TIMEOUT_S
    while not condition():
        assert time.monotonic() < deadline, "timed out waiting for a condition"
        time.sleep(0.001)


class FakeRead(PendingRead):
    """A read the test finishes by hand; success writes the bytes."""

    def __init__(
        self,
        region: tuple[int, int],
        targets: Sequence[tuple[BorrowedMemoryObj, int]],
        log: list[Any],
    ) -> None:
        self._region = region
        self.targets = list(targets)
        self._log = log
        self._succeeded: bool | None = None

    @property
    def spans(self) -> list[tuple[int, int]]:
        """[start, end) of every target within the region."""
        return [(off, off + obj.get_size()) for obj, off in self.targets]

    def finish(self, succeeded: bool) -> None:
        """Stop the read; on success the peer's bytes are in the region."""
        base, size = self._region
        if succeeded:
            for obj, offset in self.targets:
                assert offset + obj.get_size() <= size
                payload = payload_of(obj)
                ctypes.memmove(base + offset, payload, len(payload))
        self._log.append(("landed", succeeded))
        self._succeeded = succeeded

    def is_finished(self) -> bool:
        return self._succeeded is not None

    def succeeded(self) -> bool:
        return self._succeeded is True


def payload_of(obj: BorrowedMemoryObj) -> bytes:
    """The bytes the peer holds for obj: its address, repeated."""
    return bytes([obj.meta.address % 251 + 1]) * obj.get_size()


class FakeTransport:
    """The transfer channel context and the peers behind it."""

    align_bytes = CHUNK_BYTES

    def __init__(self, log: list[Any]) -> None:
        self._log = log
        self._lock = threading.Lock()
        self._region_ids = itertools.count(11)
        self._addresses = itertools.count(1)
        self.regions: dict[int, tuple[int, int]] = {}
        self.deregistered: list[int] = []
        self.reads: list[FakeRead] = []
        self._ended: set[int] = set()

    def register_memory_region(
        self, ptr: int, size: int, device_id: int | None = None
    ) -> int:
        assert ptr % self.align_bytes == 0 and size % self.align_bytes == 0
        region = next(self._region_ids)
        self.regions[region] = (ptr, size)
        return region

    def deregister_memory_region(self, region: int) -> None:
        del self.regions[region]
        self.deregistered.append(region)

    def borrowed(
        self, source: str = "peer-a", size: int = CHUNK_BYTES
    ) -> BorrowedMemoryObj:
        """A bound object of source, owned by the shadow L1."""
        obj = BorrowedMemoryObj(
            MemoryObjMetadata(
                shape=torch.Size([size]),
                dtype=torch.uint8,
                address=-1,
                phy_size=size,
                ref_count=0,
                shapes=[torch.Size([size])],
                dtypes=[torch.uint8],
            )
        )
        obj.bind(
            (lambda: id(obj) not in self._ended, lambda: None),
            read_many=self._read_many,
            address=next(self._addresses),
            source=source,
        )
        obj.set_l1_manager(SHADOW_L1)
        return obj

    def end_lease(self, obj: BorrowedMemoryObj) -> None:
        """The owner's TTL lapsed."""
        self._ended.add(id(obj))

    def wait_for_reads(self, count: int) -> list[FakeRead]:
        """Return the reads once count were started."""
        wait_until(lambda: len(self.reads) >= count)
        with self._lock:
            assert len(self.reads) == count
            return list(self.reads)

    def _read_many(
        self, region_id: int, targets: Sequence[tuple[BorrowedMemoryObj, int]]
    ) -> PendingRead:
        read = FakeRead(self.regions[region_id], targets, self._log)
        with self._lock:
            self.reads.append(read)
        self._log.append(("read", region_id, sorted({o.source for o, _ in targets})))
        return read


class FakeKernelEvent:
    """A completion event the test completes by hand; log gets the streams
    that wait for it."""

    def __init__(self, stream: object = None, log: list[Any] | None = None) -> None:
        self.complete = False
        self.stream = stream
        self._log = log if log is not None else []

    def is_complete(self) -> bool:
        return self.complete

    def queue_wait(self, stream: object) -> None:
        self._log.append(("wait", self, stream))


class FakeCacheContext:
    """One object group of one kernel group, CHUNK_BYTES per chunk."""

    def __init__(self, max_batch_size: int = 2) -> None:
        self.device = torch.device("cpu")
        self.stream = "cache-stream"
        self.cupy_stream = None
        self.max_batch_size = max_batch_size
        self.kv_layer_groups_manager = SimpleNamespace(
            num_object_groups=1, num_kernel_groups=1
        )
        self.allocated: list[SlotStaging] = []
        self._own = self._slots(max_batch_size, 1)
        self._attached: dict[Any, Any] = {}

    def allocate_dma_staging(self, slots: int, alignment: int = 1) -> SlotStaging:
        staging = self._slots(slots, alignment)
        self.allocated.append(staging)
        return staging

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        return self._own.get_temp_object_group_buffer(batch_idx, object_group_idx)

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        return self._own.get_temp_kernel_group_buffer(batch_idx, kernel_group_idx)

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        return self._own.get_temp_staging_buffer(num_bytes)

    def create_dma_stream(self) -> str:
        return "nic-stream"

    def attach_dma_contexts(self, contexts: dict[Any, Any]) -> None:
        self._attached.update(contexts)

    def dma_context(self, kind: Any) -> Any:
        return self._attached[kind]

    def close(self) -> None:
        for context in self._attached.values():
            context.close()

    def _slots(self, slots: int, alignment: int) -> SlotStaging:
        return SlotStaging(
            [(torch.Size([CHUNK_BYTES]), torch.uint8)],
            [[0]],
            self.device,
            slots,
            alignment,
        )


def chunk_step(
    objs: Sequence[BorrowedMemoryObj],
    log: list[Any],
    block_ids: list[torch.Tensor] | None = None,
    skipped: int = 0,
    direction: Any = H2D,
) -> StepTransfer:
    """A batch of full chunks, as the staged loop builds it: the first
    skipped chunks of the batch have no object.

    Its kernels log ("kernels", thread name, bytes per staged chunk, ids).
    """
    batch_len = skipped + len(objs)

    def staging_regions(staging: StagingBuffer) -> list[torch.Tensor]:
        return [
            staging.get_temp_object_group_buffer(index, 0)
            for index in range(skipped, batch_len)
        ]

    def launch_kernels(staging: StagingBuffer, ids: list[torch.Tensor]) -> None:
        chunks = [
            bytes(staging.get_temp_kernel_group_buffer(index, 0).tolist())
            for index in range(batch_len)
        ]
        log.append(
            (
                "kernels",
                threading.current_thread().name,
                chunks[skipped:],
                [tensor.tolist() for tensor in ids],
            )
        )

    return StepTransfer(
        objs,
        block_ids if block_ids is not None else [torch.arange(len(objs))],
        staging_regions,
        launch_kernels,
        direction,
    )


def spanning_step(obj: BorrowedMemoryObj, log: list[Any]) -> StepTransfer:
    """An unfull chunk with lead blocks: one object longer than a slot,
    staged as one flat region from the step's first slot on."""

    def staging_regions(staging: StagingBuffer) -> list[torch.Tensor]:
        region = staging.get_temp_staging_buffer(obj.get_size())
        assert region is not None
        return [region]

    def launch_kernels(staging: StagingBuffer, ids: list[torch.Tensor]) -> None:
        region = staging_regions(staging)[0]
        log.append(
            (
                "kernels",
                threading.current_thread().name,
                [bytes(region.tolist())],
                [tensor.tolist() for tensor in ids],
            )
        )

    return StepTransfer([obj], [torch.arange(1)], staging_regions, launch_kernels, H2D)


def kernels(log: list[Any]) -> list[Any]:
    """The kernel entries of a log, in order."""
    return [e for e in log if isinstance(e, tuple) and e[0] == "kernels"]
