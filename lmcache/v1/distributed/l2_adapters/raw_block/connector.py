# SPDX-License-Identifier: Apache-2.0
"""Native connector for the RawBlock storage backend."""

# Future
from __future__ import annotations

# Standard
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from queue import Empty, SimpleQueue
from threading import Lock
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter import (
        RawBlockL2AdapterConfig,
    )

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemoryTags, ObjectKey
from lmcache.v1.distributed.internal_api import (
    L1MemoryDesc,
    L2StoreResult,
)
from lmcache.v1.distributed.key_codec import decode_storage_key
from lmcache.v1.distributed.l2_adapters.raw_block import (
    decode_object_key,
    encode_object_key,
)
from lmcache.v1.distributed.l2_adapters.raw_block.core import RawBlockIndexChange
from lmcache.v1.distributed.l2_adapters.raw_block.device import RawBlockDevice
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)

_TaskResult = list[bool] | L2StoreResult | None
_Completion = tuple[int, bool, str, _TaskResult]


class RawBlockConnector:
    """Expose a RawBlockCore through the native completion interface."""

    def __init__(
        self, config: RawBlockL2AdapterConfig, l1_memory_desc: L1MemoryDesc | None
    ) -> None:
        self._device = RawBlockDevice(config, l1_memory_desc)
        self._core = self._device.core
        self._lock = Lock()
        self._closed = False
        self._next_task_id = 0
        self._store_pool, self._lookup_pool, self._load_pool = self._device.worker_pools
        self._records: SimpleQueue[
            RawBlockIndexChange | tuple[int, _TaskResult, list[ObjectKey]]
        ] = SimpleQueue()
        try:
            self._core.set_index_change_sink(self._records.put)
            self._notifier = create_event_notifier()
            self._delete_pool = ThreadPoolExecutor(max_workers=1)
        except Exception:
            try:
                self._device.close()
            finally:
                notifier = getattr(self, "_notifier", None)
                if notifier is not None:
                    notifier.close()
            raise

    def inventory(self) -> tuple[int, dict[ObjectKey, int]]:
        """Return usable capacity and recovered charges before submitting work."""
        capacity = int(self._core.report_status().get("usable_capacity_bytes", 0))
        keys = self._device.snapshot_indexed_keys()
        return capacity, dict.fromkeys(keys, self._core.slot_bytes)

    def get_memory_tags(self) -> MemoryTags:
        return self._device.memory_tags

    def report_status(self) -> dict:
        return self._device.report_status()

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        self._core.unlock_many([encode_object_key(key).encoded for key in keys])

    def event_fd(self) -> int:
        """Return the notifier shared by the connector's asynchronous tasks."""
        return self._notifier.fileno()

    def drain_completions(
        self,
        apply_inventory: Callable[[list[ObjectKey], int, int | None], None],
        notify_accessed: Callable[[list[ObjectKey]], None],
    ) -> list[_Completion]:
        """Apply committed inventory before returning task completions."""
        self._notifier.consume()
        completions: list[_Completion] = []
        while True:
            try:
                record = self._records.get_nowait()
            except Empty:
                break
            if isinstance(record, RawBlockIndexChange):
                self._publish_index_change(record, apply_inventory)
                continue
            task_id, result, accessed = record
            if isinstance(result, L2StoreResult):
                completions.append((task_id, result.is_successful(), "", result))
            else:
                completions.append((task_id, True, "", result))
            if accessed:
                try:
                    notify_accessed(accessed)
                except Exception:
                    logger.exception("RawBlock access notification failed")
        return completions

    def submit_batch_set(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> int:
        """Queue writes using the original buffers and placement policy."""
        return self._submit(self._store_pool, keys, self._store, list(objects))

    def submit_batch_exists(self, keys: list[ObjectKey]) -> int:
        """Queue a lookup that pins hits before making them visible."""
        return self._submit(self._lookup_pool, keys, self._lookup)

    def submit_batch_get(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> int:
        """Queue reads into the original buffers, preserving metadata."""
        return self._submit(self._load_pool, keys, self._load, list(objects))

    def submit_batch_delete(self, keys: list[str]) -> int:
        """Queue eviction using the serialized keys from the native bridge."""
        return self._submit(
            self._delete_pool, [decode_storage_key(key) for key in keys], self._delete
        )

    def close(self) -> None:
        """Drain the device workers before closing the completion notifier."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._delete_pool.shutdown(wait=True)
            self._device.close()
        finally:
            self._notifier.close()

    def _submit(
        self,
        pool: ThreadPoolExecutor,
        keys: list[ObjectKey],
        work: Callable[..., _TaskResult],
        *args: list[MemoryObj],
    ) -> int:
        if not keys or (args and len(keys) != len(args[0])):
            raise ValueError("Expected non-empty keys and matching objects")
        with self._lock:
            if self._closed:
                raise RuntimeError("RawBlockConnector is closed")
            task_id = self._next_task_id
            self._next_task_id += 1
            batch = list(keys)
            future = (
                pool.submit(work, batch, *args)
                if pool is self._delete_pool
                else self._device.submit(pool, work, batch, *args)
            )
            future.add_done_callback(partial(self._finish, task_id, batch, pool))
        return task_id

    def _finish(
        self,
        task_id: int,
        keys: list[ObjectKey],
        pool: ThreadPoolExecutor,
        future: Future[_TaskResult],
    ) -> None:
        try:
            result = future.result()
        except Exception:
            logger.exception("RawBlock task %d failed", task_id)
            result = None if pool is self._delete_pool else [False] * len(keys)
            if pool is self._store_pool:
                result = L2StoreResult(False, 0)
        accessed = (
            [key for key, hit in zip(keys, result, strict=True) if hit]
            if pool is self._load_pool and isinstance(result, list)
            else []
        )
        self._records.put((task_id, result, accessed))
        self._notifier.notify()

    def _store(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> L2StoreResult:
        result = self._core.put_many(
            [encode_object_key(key) for key in keys],
            objects,
            placement_ids=self._device.assign_fdp_placement_ids(keys),
        )
        return L2StoreResult(
            all(result.results), len(result.stored_keys) * self._core.slot_bytes
        )

    def _lookup(self, keys: list[ObjectKey]) -> list[bool]:
        return self._core.exists_many(
            [encode_object_key(key).encoded for key in keys], lock=True
        )

    def _load(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> list[bool]:
        return self._core.load_many_into(
            [encode_object_key(key).encoded for key in keys], objects
        )

    def _delete(self, keys: list[ObjectKey]) -> None:
        self._core.delete_many([encode_object_key(key).encoded for key in keys])

    def _publish_index_change(
        self,
        change: RawBlockIndexChange,
        apply_inventory: Callable[[list[ObjectKey], int, int | None], None],
    ) -> None:
        keys: list[ObjectKey] = []
        for encoded in change.keys:
            try:
                keys.append(decode_object_key(encoded))
            except ValueError:
                logger.exception("Could not decode indexed RawBlock key %r", encoded)
        try:
            apply_inventory(keys, change.occupied_bytes_per_key, change.capacity_bytes)
        except Exception:
            logger.exception("RawBlock inventory notification failed")
