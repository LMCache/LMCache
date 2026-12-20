# SPDX-License-Identifier: Apache-2.0
"""L2 adapter over a GDS slab: host writes in, borrowed views out.

A slab takes two adapter entries. The store entry writes a host L1's
objects to the slab from worker threads. The borrow entry copies nothing on
a load: it binds the GDS shadow L1's placeholder to the object's slab
offset, and the NVMe DMA engine reads the bytes into GPU memory at
retrieve. See docs/design/v1/distributed/l2_adapters/gds.md.
"""

# Standard
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, cast
import ctypes
import functools
import itertools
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
_WRITERS = 4

# Each writer thread's page-aligned write buffer.
_bounce = threading.local()


def _create_gds_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: L1MemoryDesc | None = None,
) -> L2AdapterInterface:
    return GdsL2Adapter(cast(GdsL2AdapterConfig, config))


def _padded(memory_obj: MemoryObj, padded: int) -> memoryview:
    """Copy an object into this thread's buffer and zero its padding."""
    buffer = getattr(_bounce, "buffer", None)
    if buffer is None or len(buffer) < padded:
        buffer = _bounce.buffer = mmap.mmap(-1, padded)
    size = memory_obj.get_size()
    base = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
    # ctypes calls release the GIL for the copy.
    ctypes.memmove(base, memory_obj.data_ptr, size)
    ctypes.memset(base + size, 0, padded - size)
    return memoryview(buffer)[:padded]


class GdsL2AdapterConfig(L2AdapterConfigBase):
    """Config of one of a slab's two entries.

    Args:
        file_location: Directory of the slab file; it names the slab.
        size_gb: Slab capacity in GiB. Store entry only.
        use_direct_io: Open the slab with O_DIRECT. Store entry only.
        io_concurrency: Aligned reads a cache context overlaps, 0 to 4.
            Store entry only.
        load_mode: "none" for the store entry, which opens the slab, or
            "borrow" for the entry that lends its objects as views.

    Raises:
        ValueError: If a field is out of range, or a borrow entry sets the
            slab's size.
    """

    def __init__(
        self,
        file_location: str,
        size_gb: float = 0,
        use_direct_io: bool = True,
        io_concurrency: int = 0,
        load_mode: str = "none",
    ) -> None:
        if not file_location:
            raise ValueError("file_location must be a non-empty string")
        if load_mode not in ("none", "borrow"):
            raise ValueError("load_mode must be 'none' or 'borrow'")
        if isinstance(size_gb, bool) or not isinstance(size_gb, (int, float)):
            raise ValueError("size_gb must be a number")
        self.file_location = file_location
        self.size_in_bytes = int(size_gb * (1 << 30)) // _PAGE * _PAGE
        # None for the borrow entry.
        self.gds_config: GdsL1Config | None = None
        if load_mode == "borrow":
            if size_gb:
                raise ValueError("size_gb belongs to the slab's store entry")
            return
        if self.size_in_bytes <= 0:
            raise ValueError("size_gb must be a positive number")
        # Validates io_concurrency.
        self.gds_config = GdsL1Config(
            file_location=file_location,
            size_in_bytes=self.size_in_bytes,
            use_direct_io=bool(use_direct_io),
            align_bytes=_PAGE,
            io_concurrency=io_concurrency,
        )

    @classmethod
    def from_dict(cls, d: dict) -> "GdsL2AdapterConfig":
        """Parse the adapter's JSON fields; see help()."""
        return cls(
            file_location=d.get("file_location", ""),
            size_gb=d.get("size_gb", 0),
            use_direct_io=d.get("use_direct_io", True),
            io_concurrency=d.get("io_concurrency", 0),
            load_mode=d.get("load_mode", "none"),
        )

    @classmethod
    def help(cls) -> str:
        """Describe the adapter's JSON fields."""
        return (
            "GDS L2 adapter config fields. A slab takes two entries: the\n"
            "store entry, then one with load_mode borrow and only\n"
            "file_location, which needs a SHADOW L1 of segment gds.\n"
            "- file_location (str): directory of the slab file (required)\n"
            "- size_gb (float): slab capacity in GiB (store entry, >0)\n"
            "- use_direct_io (bool): open the slab with O_DIRECT (default true)\n"
            "- io_concurrency (int): overlapped aligned reads, 0 to 4 (default 0)\n"
            "- load_mode (str): none (default) or borrow"
        )

    def get_wanted_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        """Return (GDS, SHADOW) for the borrow entry, whose loads are views;
        the host memory L1 tags for the store entry."""
        if self.gds_config is None:
            return (MemoryTags(MemorySegment.GDS, MemoryResidency.SHADOW),)
        return super().get_wanted_l1_memory_tags()


@dataclass
class _Entry:
    """One stored object's slab space; pins are the lookup reservations and
    views that hold it. Deleted while pinned, it is freed at the last unpin."""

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


class _Slab:
    """What a slab's entries share. The lock guards every field below it
    and the entries' task results."""

    def __init__(self, config: GdsL1Config, store_entry: "GdsL2Adapter") -> None:
        self.location = config.file_location
        self.source = f"gds_l2:{self.location}"
        path = open_borrowed_gds_slab(self.source, config).slab_path
        try:
            if not os.path.isfile(path):
                raise ValueError(f"The gds L2 adapter needs a file slab, not {path!r}")
            direct = os.O_DIRECT if config.use_direct_io else 0
            self.fd = os.open(path, os.O_RDWR | direct)
        except (ValueError, OSError):
            close_borrowed_gds_slab(self.source)
            raise
        # Eviction runs on the store entry, so it hears of every borrow.
        self.store_entry = store_entry
        # Open entries; guarded by _slabs_lock.
        self.entries = 1
        self.lock = threading.Lock()
        self.space = AddressManager(config.size_in_bytes, _PAGE)
        self.index: dict[ObjectKey, _Entry] = {}
        self.writing: set[ObjectKey] = set()
        # Per key, the entries its lookup hits pinned and no load bound yet.
        self.reservations: dict[ObjectKey, deque[_Entry]] = {}
        # Per key, bound reservations the prefetch controller's unlock call
        # has not reached yet: that call must not return another request's.
        self.bound_pending_unlock: dict[ObjectKey, int] = {}
        self.live_views = 0


# Open slabs by file_location.
_slabs: dict[str, _Slab] = {}
_slabs_lock = threading.Lock()


class GdsL2Adapter(L2AdapterInterface):
    """One entry of a GDS slab: keep host objects in it, or lend them as views.

    The store entry opens the process's GDS slab, so it cannot be combined
    with a GDS L1, and it must exist before the first KV cache registers:
    GPU staging is registered with the slab then. The slab is cleared at
    startup. Only the borrow entry hits a lookup.

    Stores are written by worker threads; lookups, loads and unlocks
    answer at once; a lease ends on whichever thread frees its view, under
    the L1 manager's lock, so ending it only updates counters.

    Raises:
        ValueError: If another GDS slab is open in this process, the backend
            keeps its slab somewhere else than a file, or a borrow entry's
            slab has no store entry yet.
        RuntimeError, OSError: If the slab cannot be opened.
    """

    def __init__(self, config: GdsL2AdapterConfig) -> None:
        super().__init__(max_capacity_bytes=config.size_in_bytes)
        self._borrow = config.gds_config is None
        with _slabs_lock:
            if config.gds_config is not None:
                self._slab = _Slab(config.gds_config, self)
                _slabs[config.file_location] = self._slab
            elif config.file_location in _slabs:
                self._slab = _slabs[config.file_location]
                self._slab.entries += 1
            else:
                raise ValueError(
                    f"No gds slab at {config.file_location!r}: list its store "
                    f"entry before the borrow entry"
                )
        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()
        self._writers = ThreadPoolExecutor(
            max_workers=_WRITERS, thread_name_prefix="gds-l2-store"
        )
        self._task_ids = itertools.count()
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
        """Write host objects to the slab on the worker threads. A key that
        is stored or being written already, or that finds no slab space, is
        skipped; the task still succeeds."""
        slab = self._slab
        placed: list[tuple[ObjectKey, MemoryObj, int, int]] = []
        with slab.lock:
            task_id = next(self._task_ids)
            for key, obj in zip(keys, objects, strict=True):
                if key in slab.index or key in slab.writing:
                    continue
                try:
                    address, allocated = slab.space.allocate(obj.get_size())
                except RuntimeError:
                    logger.debug("gds L2 slab is full; not storing %s", key)
                    continue
                slab.writing.add(key)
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
        with self._slab.lock:
            completed, self._store_results = self._store_results, {}
        return completed

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> L2TaskId:
        """Pin every stored key; the result is ready at once. The store
        entry hits nothing: its L1 would need a copy of the bytes."""
        slab = self._slab
        bitmap = Bitmap(len(keys))
        with slab.lock:
            task_id = next(self._task_ids)
            for i, key in enumerate(keys if self._borrow else ()):
                entry = slab.index.get(key)
                if entry is None:
                    continue
                entry.pins += 1
                slab.reservations.setdefault(key, deque()).append(entry)
                bitmap.set(i)
            self._lookup_results[task_id] = bitmap
        self._lookup_efd.notify()
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        """Return a lookup task's hits, once."""
        with self._slab.lock:
            return self._lookup_results.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        """Return one unbound reservation per key. The unlock that follows
        a load returns nothing for a key the load bound: the view holds that
        pin until it is freed."""
        slab = self._slab
        with slab.lock:
            for key in keys:
                pending = slab.bound_pending_unlock.pop(key, 0)
                if pending > 1:
                    slab.bound_pending_unlock[key] = pending - 1
                if not pending and key in slab.reservations:
                    self._unpin_locked(self._pop_reservation_locked(key))

    def submit_load_task(
        self, keys: list[ObjectKey], objects: list[MemoryObj]
    ) -> L2TaskId:
        """Bind each shadow L1 placeholder to one reservation of its key; no
        bytes move. A key with no reservation, a deleted one or a size
        mismatch is a miss and its placeholder stays unbound."""
        slab = self._slab
        bitmap = Bitmap(len(keys))
        bound: list[ObjectKey] = []
        with slab.lock:
            task_id = next(self._task_ids)
            for i, (key, obj) in enumerate(zip(keys, objects, strict=True)):
                held = slab.reservations.get(key)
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
                    lease, address=entry.address, source=slab.source
                )
                self._pop_reservation_locked(key)
                slab.bound_pending_unlock[key] = (
                    slab.bound_pending_unlock.get(key, 0) + 1
                )
                slab.live_views += 1
                bitmap.set(i)
                bound.append(key)
            self._load_results[task_id] = bitmap
        if bound:
            slab.store_entry.submit_touch(bound)
        self._load_efd.notify()
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        """Return which keys of a load task were bound, once."""
        with self._slab.lock:
            return self._load_results.pop(task_id, None)

    def get_memory_tags(self) -> MemoryTags:
        """Return (GDS, LOCAL): a slab on this host."""
        return MemoryTags(MemorySegment.GDS, MemoryResidency.LOCAL)

    def delete(self, keys: list[ObjectKey]) -> None:
        """Forget stored keys; pinned slab space is freed at its last unpin."""
        slab = self._slab
        deleted: list[ObjectKey] = []
        sizes: list[int] = []
        with slab.lock:
            for key in keys:
                entry = slab.index.pop(key, None)
                if entry is None:
                    continue
                entry.deleted = True
                if not entry.pins:
                    slab.space.free(entry.address, entry.allocated)
                deleted.append(key)
                sizes.append(entry.size)
        if deleted:
            self._notify_keys_deleted(deleted, sizes)

    def close(self) -> None:
        """Finish this entry's writes; the last entry closes the slab.

        Raises:
            RuntimeError: If this is the borrow entry and a view is still
                live; the caller retries once its reader finished.
        """
        slab = self._slab
        with _slabs_lock:
            with slab.lock:
                if self._closed:
                    return
                if self._borrow and slab.live_views:
                    raise RuntimeError("Cannot close GdsL2Adapter with live views")
                self._closed = True
            slab.entries -= 1
            last = not slab.entries
            if last:
                del _slabs[slab.location]
        self._writers.shutdown(wait=True)
        if last:
            os.close(slab.fd)
            close_borrowed_gds_slab(slab.source)
        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()

    def report_status(self) -> dict[str, Any]:
        """Return the slab's stored objects and live views."""
        with self._slab.lock:
            return {
                "is_healthy": not self._closed,
                "type": "GdsL2Adapter",
                "stored_object_count": len(self._slab.index),
                "live_views": self._slab.live_views,
            }

    def _pop_reservation_locked(self, key: ObjectKey) -> _Entry:
        """Drop and return the oldest reservation of key."""
        held = self._slab.reservations[key]
        entry = held.popleft()
        if not held:
            del self._slab.reservations[key]
        return entry

    def _unpin_locked(self, entry: _Entry) -> None:
        entry.pins -= 1
        if entry.deleted and not entry.pins:
            self._slab.space.free(entry.address, entry.allocated)

    def _lease_is_valid(self, view: _View) -> bool:
        return not view.ended and not self._closed

    def _end_lease(self, view: _View) -> None:
        # Runs under the L1 manager's lock: counters only. Idempotent.
        with self._slab.lock:
            if view.ended:
                return
            view.ended = True
            self._slab.live_views -= 1
            self._unpin_locked(view.entry)

    def _write(
        self,
        task: _StoreTask,
        key: ObjectKey,
        memory_obj: MemoryObj,
        address: int,
        allocated: int,
    ) -> None:
        """Write one object and its zero padding on a worker thread, and
        account for it."""
        slab = self._slab
        size = memory_obj.get_size()
        try:
            data = _padded(memory_obj, allocated)
            done = 0
            while done < allocated:
                done += os.pwrite(slab.fd, data[done:], address + done)
            written = True
        except OSError:
            logger.exception("gds L2 write of %s failed", key)
            written = False
        with slab.lock:
            slab.writing.discard(key)
            if written:
                slab.index[key] = _Entry(address, allocated, size)
                task.stored_bytes += size
            else:
                slab.space.free(address, allocated)
                task.failed = True
            task.remaining -= 1
            done_task = not task.remaining
            if done_task:
                self._store_results[task.task_id] = L2StoreResult(
                    not task.failed, task.stored_bytes
                )
        if written:
            self._notify_keys_stored([key], [size])
        if done_task:
            self._store_efd.notify()


register_l2_adapter_type("gds", GdsL2AdapterConfig)
register_l2_adapter_factory("gds", _create_gds_adapter)
