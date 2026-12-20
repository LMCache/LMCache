# SPDX-License-Identifier: Apache-2.0
"""L2 adapter over a GDS slab: host writes in, borrowed views out.

A store writes a DRAM object's bytes to the slab from a worker thread. A
load copies nothing: it binds the shadow L1's placeholder to the object's
slab offset, and the NVMe DMA engine reads the bytes into GPU memory at
retrieve. See docs/design/v1/distributed/l2_adapters/gds.md.
"""

# Standard
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, cast
import ctypes
import functools
import mmap
import os
import threading

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.config import GdsL1Config
from lmcache.v1.distributed.internal_api import L1MemoryDesc, L2StoreResult
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface, L2TaskId
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.gpu_connector.gds_context import (
    close_borrowed_gds_slab,
    open_borrowed_gds_slab,
)
from lmcache.v1.memory_management import (
    AddressManager,
    BorrowedMemoryObj,
    Lease,
    MemoryObj,
)
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)

# Aligned GDS reads and direct writes both work in whole pages.
_PAGE = 4096


def _create_gds_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    return GdsL2Adapter(cast(GdsL2AdapterConfig, config))


class GdsL2AdapterConfig(L2AdapterConfigBase):
    """Config of the gds L2 adapter.

    Args:
        file_location: Directory of the slab file.
        size_gb: Slab capacity in GiB.
        backend: GDS backend, as for the GDS L1; it must keep its slab in a
            file.
        use_direct_io: Open the slab with O_DIRECT.
        io_concurrency: Aligned reads a cache context overlaps, 0 to 4.
        num_workers: Threads that write stores to the slab.

    Raises:
        ValueError: If a field is out of range.
    """

    def __init__(
        self,
        file_location: str,
        size_gb: float,
        backend: str = "auto",
        use_direct_io: bool = True,
        io_concurrency: int = 0,
        num_workers: int = 4,
    ) -> None:
        if not file_location:
            raise ValueError("file_location must be a non-empty string")
        if isinstance(size_gb, bool) or not isinstance(size_gb, (int, float)):
            raise ValueError("size_gb must be a positive number")
        size_in_bytes = int(size_gb * (1 << 30)) // _PAGE * _PAGE
        if size_in_bytes <= 0:
            raise ValueError("size_gb must be a positive number")
        self.file_location = file_location
        self.size_in_bytes = size_in_bytes
        self.num_workers = self._validate_num_workers(num_workers)
        # Validates io_concurrency.
        self.gds_config = GdsL1Config(
            file_location=file_location,
            size_in_bytes=size_in_bytes,
            use_direct_io=bool(use_direct_io),
            backend=backend,
            align_bytes=_PAGE,
            io_concurrency=io_concurrency,
        )

    @classmethod
    def from_dict(cls, d: dict) -> "GdsL2AdapterConfig":
        """Parse the adapter's JSON fields; see help()."""
        return cls(
            file_location=d.get("file_location", ""),
            size_gb=d.get("size_gb", 0),
            backend=d.get("backend", "auto"),
            use_direct_io=d.get("use_direct_io", True),
            io_concurrency=d.get("io_concurrency", 0),
            num_workers=d.get("num_workers", 4),
        )

    @classmethod
    def help(cls) -> str:
        """Describe the adapter's JSON fields."""
        return (
            "GDS L2 adapter config fields (needs a SHADOW L1 of segment gds):\n"
            "- file_location (str): directory of the slab file (required)\n"
            "- size_gb (float): slab capacity in GiB (required, >0)\n"
            "- backend (str): GDS backend with a file slab (default auto)\n"
            "- use_direct_io (bool): open the slab with O_DIRECT (default true)\n"
            "- io_concurrency (int): overlapped aligned reads, 0 to 4 (default 0)\n"
            "- num_workers (int): threads that write stores (default 4)"
        )

    def get_wanted_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        """Return (GDS, SHADOW): loads are views in the GDS shadow L1."""
        return (MemoryTags(MemorySegment.GDS, MemoryResidency.SHADOW),)

    def get_store_source_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        """Return the host memory L1 tags: stores are host writes of a DRAM
        or CXL L1's objects."""
        return (
            MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL),
            MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL),
        )


@dataclass
class _Entry:
    """One stored object's slab space.

    Attributes:
        address: Slab offset of the bytes.
        allocated: Bytes of slab space, a whole number of pages.
        size: Bytes of the object.
        pins: Lookup reservations and views that hold the space.
        deleted: Deleted while pinned: the space is freed at the last unpin.
    """

    address: int
    allocated: int
    size: int
    pins: int = 0
    deleted: bool = False


@dataclass
class _View:
    """The lease of one bound placeholder."""

    entry: _Entry
    ended: bool = False


@dataclass
class _StoreTask:
    """A store task whose writes are in flight."""

    task_id: L2TaskId
    remaining: int
    stored_bytes: int = 0
    failed: bool = False


@dataclass
class _Bounce:
    """A worker thread's page-aligned write buffer."""

    buffer: mmap.mmap = field(default_factory=lambda: mmap.mmap(-1, _PAGE))

    def fill(self, memory_obj: MemoryObj, padded: int) -> memoryview:
        """Copy the object in, zero the padding and return padded bytes."""
        if len(self.buffer) < padded:
            # The old mapping goes away with its last view.
            self.buffer = mmap.mmap(-1, padded)
        size = memory_obj.get_size()
        base = ctypes.addressof(ctypes.c_char.from_buffer(self.buffer))
        # ctypes calls release the GIL for the copy.
        ctypes.memmove(base, memory_obj.data_ptr, size)
        ctypes.memset(base + size, 0, padded - size)
        return memoryview(self.buffer)[:padded]


class GdsL2Adapter(L2AdapterInterface):
    """Keep objects in a GDS slab and lend them as views.

    The adapter owns the process's GDS slab, so it cannot be combined with
    a GDS L1, and it must exist before the first KV cache registers: GPU
    staging is registered with the slab then. The slab is cleared at
    startup; nothing survives a restart.

    Thread model: stores come from the store controller and are written by
    worker threads; lookups, loads and unlocks come from the prefetch
    thread and answer at once; a lease ends on whichever thread frees its
    view, under the L1 manager's lock, so ending it only updates counters.

    Args:
        config: Slab location, capacity and backend.

    Raises:
        ValueError: If another GDS slab is open in this process, or the
            backend keeps its slab somewhere else than a file.
        RuntimeError, OSError: If the slab cannot be opened.
    """

    def __init__(self, config: GdsL2AdapterConfig) -> None:
        super().__init__(max_capacity_bytes=config.size_in_bytes)
        self._source = f"gds_l2:{config.file_location}"
        self._slab = open_borrowed_gds_slab(self._source, config.gds_config)
        try:
            if not os.path.isfile(self._slab.slab_path):
                raise ValueError(
                    f"The gds L2 adapter needs a file slab, not "
                    f"{self._slab.slab_path!r}"
                )
            flags = os.O_RDWR
            if config.gds_config.use_direct_io:
                flags |= os.O_DIRECT
            self._fd = os.open(self._slab.slab_path, flags)
        except (ValueError, OSError):
            close_borrowed_gds_slab(self._source)
            raise
        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()
        self._writers = ThreadPoolExecutor(
            max_workers=config.num_workers, thread_name_prefix="gds-l2-store"
        )
        self._bounce = threading.local()

        # Everything below is guarded by the lock.
        self._lock = threading.Lock()
        self._space = AddressManager(config.size_in_bytes, _PAGE)
        self._index: dict[ObjectKey, _Entry] = {}
        self._writing: set[ObjectKey] = set()
        # Per key, the entries its lookup hits pinned and no load bound yet.
        self._reservations: dict[ObjectKey, deque[_Entry]] = {}
        # Per key, bound reservations the prefetch controller's unlock call
        # has not reached yet: that call must not return another request's.
        self._bound_pending_unlock: dict[ObjectKey, int] = {}
        self._live_views = 0
        self._next_task_id: L2TaskId = 0
        self._store_results: dict[L2TaskId, L2StoreResult] = {}
        self._lookup_results: dict[L2TaskId, Bitmap] = {}
        self._load_results: dict[L2TaskId, Bitmap] = {}
        self._closed = False

    def get_store_event_fd(self) -> int:
        """Return the fd signalled when a store task completes."""
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        """Return the fd signalled when a lookup task completes."""
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        """Return the fd signalled when a load task completes."""
        return self._load_efd.fileno()

    def submit_store_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        """Write host objects to the slab on the worker threads.

        A key that is stored or being written already, or that finds no
        slab space, is skipped; the task still succeeds.

        Args:
            keys: Keys to store.
            objects: One host-memory object per key, valid until the task
                completes.

        Returns:
            The store task id.
        """
        placed: list[tuple[ObjectKey, MemoryObj, int, int]] = []
        with self._lock:
            task_id = self._take_task_id_locked()
            for key, obj in zip(keys, objects, strict=True):
                if key in self._index or key in self._writing:
                    continue
                try:
                    address, allocated = self._space.allocate(obj.get_size())
                except RuntimeError:
                    logger.debug("gds L2 slab is full; not storing %s", key)
                    continue
                self._writing.add(key)
                placed.append((key, obj, address, allocated))
            if not placed:
                self._store_results[task_id] = L2StoreResult(True, 0)
        if not placed:
            self._store_efd.notify()
            return task_id
        task = _StoreTask(task_id, len(placed))
        for key, obj, address, allocated in placed:
            self._writers.submit(self._write, task, key, obj, address, allocated)
        return task_id

    def pop_completed_store_tasks(self) -> dict[L2TaskId, L2StoreResult]:
        """Return and forget the store tasks completed so far."""
        with self._lock:
            completed, self._store_results = self._store_results, {}
        return completed

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        """Pin every stored key; the result is ready at once.

        Args:
            keys: Keys to look up.
            group_layout_descs: Ignored.

        Returns:
            The lookup task id.
        """
        bitmap = Bitmap(len(keys))
        with self._lock:
            task_id = self._take_task_id_locked()
            for i, key in enumerate(keys):
                entry = self._index.get(key)
                if entry is None:
                    continue
                entry.pins += 1
                self._reservations.setdefault(key, deque()).append(entry)
                bitmap.set(i)
            self._lookup_results[task_id] = bitmap
        self._lookup_efd.notify()
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        """Return a lookup task's hits, once."""
        with self._lock:
            return self._lookup_results.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        """Return one unbound reservation per key.

        The unlock that follows a load returns nothing for a key the load
        bound: the view holds that pin until it is freed.

        Args:
            keys: Keys whose reservation to return; a key with none is
                skipped.
        """
        with self._lock:
            for key in keys:
                pending = self._bound_pending_unlock.pop(key, 0)
                if pending > 1:
                    self._bound_pending_unlock[key] = pending - 1
                if not pending and key in self._reservations:
                    self._unpin_locked(self._pop_reservation_locked(key))

    def submit_load_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        """Bind each placeholder to one reservation of its key; no bytes
        move.

        Args:
            keys: Planned keys, at most once each.
            objects: The shadow L1's placeholder per key.

        Returns:
            The load task id; its result is ready at once. A key with no
            reservation, a deleted one or a size mismatch is a miss and its
            placeholder stays unbound.
        """
        bitmap = Bitmap(len(keys))
        bound: list[ObjectKey] = []
        with self._lock:
            task_id = self._take_task_id_locked()
            for i, (key, obj) in enumerate(zip(keys, objects, strict=True)):
                held = self._reservations.get(key)
                if not held:
                    continue
                entry = held[0]
                if entry.deleted or obj.get_size() != entry.size:
                    continue
                view = _View(entry)
                lease: Lease = (
                    functools.partial(self._lease_is_valid, view),
                    functools.partial(self._end_lease, view),
                )
                cast(BorrowedMemoryObj, obj).bind(
                    lease, address=entry.address, source=self._source
                )
                self._pop_reservation_locked(key)
                self._bound_pending_unlock[key] = (
                    self._bound_pending_unlock.get(key, 0) + 1
                )
                self._live_views += 1
                bitmap.set(i)
                bound.append(key)
            self._load_results[task_id] = bitmap
        if bound:
            self._notify_keys_accessed(bound)
        self._load_efd.notify()
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        """Return which keys of a load task were bound, once."""
        with self._lock:
            return self._load_results.pop(task_id, None)

    def get_memory_tags(self) -> MemoryTags:
        """Return (GDS, LOCAL): a slab on this host."""
        return MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)

    def delete(self, keys: list[ObjectKey]) -> None:
        """Forget stored keys; pinned slab space is freed at its last unpin.

        Args:
            keys: Keys to delete; a key that is not stored is skipped.
        """
        deleted: list[ObjectKey] = []
        sizes: list[int] = []
        with self._lock:
            for key in keys:
                entry = self._index.pop(key, None)
                if entry is None:
                    continue
                entry.deleted = True
                if not entry.pins:
                    self._space.free(entry.address, entry.allocated)
                deleted.append(key)
                sizes.append(entry.size)
        if deleted:
            self._notify_keys_deleted(deleted, sizes)

    def close(self) -> None:
        """Finish the writes in flight, then close the slab.

        Raises:
            RuntimeError: If a view is still live; the caller retries once
                its reader finished.
        """
        with self._lock:
            if self._closed:
                return
            if self._live_views:
                raise RuntimeError("Cannot close GdsL2Adapter with live views")
            self._closed = True
        self._writers.shutdown(wait=True)
        os.close(self._fd)
        close_borrowed_gds_slab(self._source)
        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()

    def report_status(self) -> dict[str, Any]:
        """Return the slab path, the stored objects and the live views."""
        with self._lock:
            return {
                "is_healthy": not self._closed,
                "type": "GdsL2Adapter",
                "slab_path": self._slab.slab_path,
                "stored_object_count": len(self._index),
                "live_views": self._live_views,
                "max_capacity_bytes": self._max_capacity_bytes,
            }

    def _take_task_id_locked(self) -> L2TaskId:
        task_id = self._next_task_id
        self._next_task_id += 1
        return task_id

    def _pop_reservation_locked(self, key: ObjectKey) -> _Entry:
        """Drop and return the oldest reservation of key."""
        held = self._reservations[key]
        entry = held.popleft()
        if not held:
            del self._reservations[key]
        return entry

    def _unpin_locked(self, entry: _Entry) -> None:
        entry.pins -= 1
        if entry.deleted and not entry.pins:
            self._space.free(entry.address, entry.allocated)

    def _lease_is_valid(self, view: _View) -> bool:
        return not view.ended and not self._closed

    def _end_lease(self, view: _View) -> None:
        # Runs under the L1 manager's lock: counters only. Idempotent.
        with self._lock:
            if view.ended:
                return
            view.ended = True
            self._live_views -= 1
            self._unpin_locked(view.entry)

    def _write(
        self,
        task: _StoreTask,
        key: ObjectKey,
        memory_obj: MemoryObj,
        address: int,
        allocated: int,
    ) -> None:
        """Write one object on a worker thread and account for it."""
        size = memory_obj.get_size()
        try:
            self._write_padded(memory_obj, address, allocated)
            written = True
        except OSError:
            logger.exception("gds L2 write of %s failed", key)
            written = False
        with self._lock:
            self._writing.discard(key)
            if written:
                self._index[key] = _Entry(address, allocated, size)
                task.stored_bytes += size
            else:
                self._space.free(address, allocated)
                task.failed = True
            task.remaining -= 1
            done = not task.remaining
            if done:
                self._store_results[task.task_id] = L2StoreResult(
                    not task.failed, task.stored_bytes
                )
        if written:
            self._notify_keys_stored([key], [size])
        if done:
            self._store_efd.notify()

    def _write_padded(self, memory_obj: MemoryObj, address: int, padded: int) -> None:
        """Write the object and its zero padding at a slab offset.

        Raises:
            OSError: If the write fails.
        """
        bounce = getattr(self._bounce, "value", None)
        if bounce is None:
            bounce = self._bounce.value = _Bounce()
        data = bounce.fill(memory_obj, padded)
        done = 0
        while done < padded:
            done += os.pwrite(self._fd, data[done:], address + done)


register_l2_adapter_type("gds", GdsL2AdapterConfig)
register_l2_adapter_factory("gds", _create_gds_adapter)
