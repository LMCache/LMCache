# SPDX-License-Identifier: Apache-2.0
"""RawBlock connector and its MP adapter registration."""

# Future
from __future__ import annotations

# Standard
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from queue import Empty, SimpleQueue
from threading import Lock
from typing import Callable

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.internal_api import (
    L1MemoryDesc,
    L2AdapterListener,
    L2StoreResult,
)
from lmcache.v1.distributed.key_codec import decode_storage_key
from lmcache.v1.distributed.l2_adapters.base import AdapterUsage
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
    NativeConnectorL2Adapter,
)
from lmcache.v1.distributed.l2_adapters.raw_block import (
    decode_object_key,
    encode_object_key,
)
from lmcache.v1.distributed.l2_adapters.raw_block.core import RawBlockIndexChange
from lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter import (
    RawBlockL2Adapter,
    RawBlockL2AdapterConfig,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)

_TaskResult = list[bool] | L2StoreResult | None
_Completion = tuple[int, bool, str, list[bool] | None]


class RawBlockConnector(RawBlockL2Adapter):
    """Reuse the RawBlock device setup, workers, and recovered usage."""

    def __init__(
        self, config: RawBlockL2AdapterConfig, l1_memory_desc: L1MemoryDesc | None
    ) -> None:
        super().__init__(config, l1_memory_desc)
        for notifier in (self._store_efd, self._lookup_efd, self._load_efd):
            assert notifier is not None
            notifier.close()
        self._store_efd = self._lookup_efd = self._load_efd = None
        self._records: SimpleQueue[
            RawBlockIndexChange | tuple[int, _TaskResult, list[ObjectKey]]
        ] = SimpleQueue()
        self._indexed_keys = dict.fromkeys(self._snapshot_indexed_object_keys())
        self._inventory_lock = Lock()
        self._store_results: dict[int, L2StoreResult] = {}
        try:
            self._core.set_index_change_sink(self._records.put)
            self._notifier = create_event_notifier()
            self._delete_pool = ThreadPoolExecutor(max_workers=1)
        except Exception:
            try:
                super().close()
            finally:
                notifier = getattr(self, "_notifier", None)
                if notifier is not None:
                    notifier.close()
            raise

    def event_fd(self) -> int:
        """Return the notifier shared by the connector's asynchronous tasks."""
        return self._notifier.fileno()

    def drain_completions(self) -> list[_Completion]:
        """Apply committed inventory before returning task completions."""
        self._notifier.consume()
        completions: list[_Completion] = []
        with self._inventory_lock:
            while True:
                try:
                    record = self._records.get_nowait()
                except Empty:
                    break
                if isinstance(record, RawBlockIndexChange):
                    self._publish_index_change(record)
                    continue
                task_id, result, accessed = record
                if isinstance(result, L2StoreResult):
                    with self._lock:
                        self._store_results[task_id] = result
                    completions.append((task_id, result.is_successful(), "", None))
                else:
                    completions.append((task_id, True, "", result))
                if accessed:
                    try:
                        self._notify_keys_accessed(accessed)
                    except Exception:
                        logger.exception("RawBlock access notification failed")
        return completions

    def next_task_id(self) -> int:
        """Reserve a task ID for the bridge's delete path."""
        with self._lock:
            self._raise_if_closed_locked()
            return self._get_next_task_id_locked()

    def take_store_result(self, task_id: int) -> L2StoreResult:
        """Return the store result with the actual number of committed bytes."""
        with self._lock:
            return self._store_results.pop(task_id)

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

    def register_listener(self, listener: L2AdapterListener) -> None:
        """Replay accounted slots before delivering live changes."""
        with self._inventory_lock:
            self._listeners.append(listener)
            if self._indexed_keys:
                try:
                    keys = list(self._indexed_keys)
                    listener.on_l2_keys_stored(
                        keys, [self._core.slot_bytes] * len(keys)
                    )
                except Exception:
                    logger.exception("RawBlock inventory replay failed")

    def close(self) -> None:
        """Drain the device workers before closing the completion notifier."""
        try:
            self._delete_pool.shutdown(wait=True)
            super().close()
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
            self._raise_if_closed_locked()
            task_id = self._get_next_task_id_locked()
            batch = list(keys)
            future = (
                pool.submit(work, batch, *args)
                if pool is self._delete_pool
                else self._submit_task(pool, work, batch, *args)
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
            placement_ids=self._assign_fdp_placement_ids(keys),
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

    def _publish_index_change(self, change: RawBlockIndexChange) -> None:
        if change.capacity_bytes is not None:
            with self._usage_lock:
                self._max_capacity_bytes = change.capacity_bytes
        keys: list[ObjectKey] = []
        for encoded in change.keys:
            try:
                keys.append(decode_object_key(encoded))
            except ValueError:
                logger.exception("Could not decode indexed RawBlock key %r", encoded)
        if keys:
            try:
                if change.occupied_bytes_per_key:
                    self._indexed_keys.update(dict.fromkeys(keys))
                    self._notify_keys_stored(
                        keys, [change.occupied_bytes_per_key] * len(keys)
                    )
                else:
                    tracked = [key for key in keys if key in self._indexed_keys]
                    for key in tracked:
                        del self._indexed_keys[key]
                    self._notify_keys_deleted(
                        tracked, [self._core.slot_bytes] * len(tracked)
                    )
            except Exception:
                logger.exception("RawBlock inventory notification failed")


class RawBlockNativeL2Adapter(NativeConnectorL2Adapter):
    """Submit typed batches and route native completions through the bridge."""

    def __init__(self, connector: RawBlockConnector) -> None:
        self._connector = connector
        super().__init__(connector, connector.get_memory_tags())

    def _get_next_task_id(self) -> int:
        # Delete and typed submissions share the same task ID namespace.
        if self._stop.is_set():
            raise RuntimeError("RawBlockNativeL2Adapter is closed")
        return self._connector.next_task_id()

    def _submit_batch(
        self,
        operation: str,
        keys: list[ObjectKey],
        submit: Callable[..., int],
        *args: list[MemoryObj],
    ) -> int:
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("RawBlockNativeL2Adapter is closed")
            task_id = submit(keys, *args)
            self._pending_ops[task_id] = (operation, task_id, len(keys), None)
        return task_id

    def submit_store_task(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> int:
        return self._submit_batch(
            self._OP_STORE, keys, self._connector.submit_batch_set, objects
        )

    def submit_lookup_and_lock_task(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> int:
        return self._submit_batch(
            self._OP_LOOKUP, keys, self._connector.submit_batch_exists
        )

    def submit_load_task(self, keys: list[ObjectKey], objects: list[MemoryObj]) -> int:
        return self._submit_batch(
            self._OP_LOAD, keys, self._connector.submit_batch_get, objects
        )

    def pop_completed_store_tasks(self) -> dict[int, L2StoreResult]:
        return {
            task_id: self._connector.take_store_result(task_id)
            for task_id in super().pop_completed_store_tasks()
        }

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        self._connector.submit_unlock(keys)

    @property
    def supports_global_eviction(self) -> bool:
        return self._connector.supports_global_eviction

    def get_usage(self) -> AdapterUsage:
        return self._connector.get_usage()

    def register_listener(self, listener: L2AdapterListener) -> None:
        self._connector.register_listener(listener)

    def submit_touch(self, keys: list[ObjectKey]) -> None:
        self._connector.submit_touch(keys)

    def set_backend_identity(self, name: str, shared: bool = False) -> None:
        self._connector.set_backend_identity(name, shared)

    def report_status(self) -> dict:
        status = self._connector.report_status()
        status["is_healthy"] = (
            status["is_healthy"] and super().report_status()["is_healthy"]
        )
        with self._lock:
            for operation, completed in (
                (self._OP_STORE, self._completed_stores),
                (self._OP_LOOKUP, self._completed_lookups),
                (self._OP_LOAD, self._completed_loads),
            ):
                status[f"{operation}_inflight_task_count"] = sum(
                    entry[0] == operation for entry in self._pending_ops.values()
                )
                status[f"completed_{operation}_task_count"] = len(completed)
        return status


class RawBlockNativeL2AdapterConfig(RawBlockL2AdapterConfig):
    """RawBlock configuration for the native adapter."""


def create_raw_block_native_l2_adapter(
    config: L2AdapterConfigBase, l1_memory_desc: L1MemoryDesc | None = None
) -> NativeConnectorL2Adapter:
    """Create a native adapter backed by the RawBlock connector."""
    if not isinstance(config, RawBlockL2AdapterConfig):
        raise ValueError(f"Expected RawBlockL2AdapterConfig, got {type(config)}")
    connector = RawBlockConnector(config, l1_memory_desc)
    try:
        return RawBlockNativeL2Adapter(connector)
    except Exception:
        connector.close()
        raise


register_l2_adapter_type("raw_block_native", RawBlockNativeL2AdapterConfig)
register_l2_adapter_factory("raw_block_native", create_raw_block_native_l2_adapter)
