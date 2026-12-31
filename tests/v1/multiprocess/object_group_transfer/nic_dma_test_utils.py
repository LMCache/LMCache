# SPDX-License-Identifier: Apache-2.0
"""Fakes for NIC DMA tests: a peer and its transfer channel, a channel
whose local client targets a host buffer, a cache context with real staging
slots, and steps that log their kernels."""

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
from lmcache.v1.common.transfer_channel.api import (
    TransferChannelAddress,
    TransferChannelTransferResult,
)
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
)
from lmcache.v1.distributed.internal_api import L1MemoryDesc, L1MemoryInfo
from lmcache.v1.memory_management import (
    BorrowedMemoryObj,
    MemoryObj,
    MemoryObjMetadata,
    PendingRead,
    TensorMemoryObj,
)
from lmcache.v1.multiprocess.object_group_transfer.api import (
    StagingBuffer,
    StepTransfer,
)
from lmcache.v1.platform.base.dma_resources import SlotStaging
import lmcache.lmcache_native as lmcache_native

CHUNK_BYTES = 64
SHADOW_L1 = L1ManagerId(3)
LOCAL_L1 = L1ManagerId(1)
UNFULL_CHUNK_L1 = L1ManagerId(2)
H2D = lmcache_native.TransferDirection.H2D
D2H = lmcache_native.TransferDirection.D2H
_TIMEOUT_S = 5.0


# The L1 tags of a server whose only L1 is the DRAM shadow.
SHADOW_L1_TAGS = {SHADOW_L1: MemoryTags(MemorySegment.DRAM, MemoryResidency.SHADOW)}


# A server with a DRAM L1 and an unfull-chunk L1, both local DRAM.
LOCAL_L1_TAGS = {
    LOCAL_L1: MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL),
    UNFULL_CHUNK_L1: MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL),
}
# What describe_l1_memory reports for LOCAL_L1.
LOCAL_L1_MEMORY = {
    LOCAL_L1: L1MemoryInfo(
        memory_tags=MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL),
        memory_desc=L1MemoryDesc(ptr=4096, size=8192, align_bytes=64),
        read_ttl_seconds=1,
    )
}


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


class FakeLocalChannel(FakeTransport):
    """A transfer channel and its local client: reads and writes between a
    registered region and a host buffer that stands for the L1. The test
    finishes each task by hand; success moves the bytes."""

    def __init__(self, log: list[Any], l1_chunks: int = 16) -> None:
        super().__init__(log)
        self.l1 = torch.zeros(l1_chunks * CHUNK_BYTES, dtype=torch.uint8)
        # Per task: (kind, region, [(staging offset, L1 offset, size)]).
        self.tasks: list[tuple[str, int, list[tuple[int, int, int]]]] = []
        self._results: dict[int, bool] = {}
        self._reported: set[int] = set()

    def get_local_transfer_channel_client(self) -> "FakeLocalChannel":
        return self

    def local_obj(
        self, chunk: int, size: int = CHUNK_BYTES, owner: L1ManagerId = LOCAL_L1
    ) -> MemoryObj:
        """An object at L1 chunk number chunk, owned by owner."""
        offset = chunk * CHUNK_BYTES
        obj = TensorMemoryObj(
            self.l1[offset : offset + size],
            MemoryObjMetadata(torch.Size([size]), torch.uint8, offset, size, 1),
            None,
        )
        obj.set_l1_manager(owner)
        return obj

    def l1_bytes(self, obj: MemoryObj) -> bytes:
        """What the L1 holds for obj."""
        start = obj.shm_offset
        return bytes(self.l1[start : start + obj.get_size()].tolist())

    def submit_read(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
        local_region: int | None = None,
    ) -> int:
        return self._submit("read", local_addresses, remote_addresses, local_region)

    def submit_write(
        self,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
        local_region: int | None = None,
    ) -> int:
        return self._submit("write", local_addresses, remote_addresses, local_region)

    def query_status(self, task_id: int) -> TransferChannelTransferResult:
        with self._lock:
            if task_id in self._reported:
                raise KeyError(task_id)
            if task_id not in self._results:
                return TransferChannelTransferResult(finished=False)
            self._reported.add(task_id)
            count = len(self.tasks[task_id][2])
            return TransferChannelTransferResult(
                finished=True, succeeded_mask=[self._results[task_id]] * count
            )

    def cancel(self, task_id: int) -> bool:
        return False

    def finish(self, task_id: int, succeeded: bool) -> None:
        """Stop a task; on success its bytes moved."""
        kind, region, spans = self.tasks[task_id]
        # A deregistered region's memory may be gone.
        if succeeded and region in self.regions:
            base, size = self.regions[region]
            for staging_offset, l1_offset, nbytes in spans:
                assert staging_offset + nbytes <= size
                staging, l1 = base + staging_offset, self.l1.data_ptr() + l1_offset
                if kind == "read":
                    ctypes.memmove(staging, l1, nbytes)
                else:
                    ctypes.memmove(l1, staging, nbytes)
        self._log.append(("landed", succeeded))
        with self._lock:
            self._results[task_id] = succeeded

    def wait_for_tasks(self, count: int) -> list[int]:
        """Return the task ids once count were submitted."""
        wait_until(lambda: len(self.tasks) >= count)
        with self._lock:
            assert len(self.tasks) == count
            return list(range(count))

    def unfinished_tasks(self) -> list[int]:
        """The ids of the tasks the test has not finished."""
        with self._lock:
            return [i for i in range(len(self.tasks)) if i not in self._results]

    def _submit(
        self,
        kind: str,
        local_addresses: list[TransferChannelAddress],
        remote_addresses: list[TransferChannelAddress],
        local_region: int | None,
    ) -> int:
        assert local_region in self.regions
        spans = [
            (local.offset, remote.offset, remote.size)
            for local, remote in zip(local_addresses, remote_addresses, strict=True)
        ]
        with self._lock:
            self.tasks.append((kind, local_region, spans))
            task_id = len(self.tasks) - 1
        self._log.append((kind, spans))
        return task_id


class FakeKernelEvent:
    """A completion event the test completes by hand."""

    def __init__(self) -> None:
        self.complete = False

    def is_complete(self) -> bool:
        return self.complete


class FakeCacheContext:
    """One object group of one kernel group, CHUNK_BYTES per chunk."""

    def __init__(self, max_batch_size: int = 2) -> None:
        self.device = torch.device("cpu")
        self.stream = None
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

    def attach_dma_contexts(self, contexts: dict[Any, Any]) -> None:
        self._attached.update(contexts)

    def dma_context(self, kind: Any) -> Any:
        return self._attached[kind]

    def close_dma_contexts(self) -> None:
        contexts, self._attached = self._attached, {}
        for context in contexts.values():
            context.close()

    def close(self) -> None:
        self.close_dma_contexts()

    def _slots(self, slots: int, alignment: int) -> SlotStaging:
        return SlotStaging(
            [(torch.Size([CHUNK_BYTES]), torch.uint8)],
            [[0]],
            self.device,
            slots,
            alignment,
        )


def chunk_step(
    objs: Sequence[MemoryObj],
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


def gather_step(
    objs: Sequence[MemoryObj], fills: Sequence[int], log: list[Any]
) -> StepTransfer:
    """A store batch of full chunks: its kernels fill chunk i's staging
    with the byte fills[i] and log ("gathered", fills)."""

    def staging_regions(staging: StagingBuffer) -> list[torch.Tensor]:
        return [
            staging.get_temp_object_group_buffer(index, 0) for index in range(len(objs))
        ]

    def launch_kernels(staging: StagingBuffer, ids: list[torch.Tensor]) -> None:
        for index, fill in enumerate(fills):
            staging.get_temp_kernel_group_buffer(index, 0).fill_(fill)
        log.append(("gathered", list(fills)))

    return StepTransfer(
        objs, [torch.arange(len(objs))], staging_regions, launch_kernels, D2H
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
