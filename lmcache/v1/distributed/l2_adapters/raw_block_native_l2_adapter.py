# SPDX-License-Identifier: Apache-2.0
"""Built-in RawBlock connector for the native L2 adapter."""

# Future
from __future__ import annotations

# Standard
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from queue import Empty, SimpleQueue
from typing import Callable

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
    ConnectorInventory,
    ConnectorInventoryChange,
    ConnectorTaskCompletion,
    NativeConnectorL2Adapter,
    ObjectStorageConnector,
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


class RawBlockConnector(RawBlockL2Adapter, ObjectStorageConnector):
    """Reuse the RawBlock device, placement and workers with one notifier."""

    def __init__(
        self, config: RawBlockL2AdapterConfig, l1_memory_desc: L1MemoryDesc | None
    ) -> None:
        """Open the core and wire its ordered changes into the connector."""
        super().__init__(config, l1_memory_desc)
        # Completion routing is owned by NativeConnectorL2Adapter in this path.
        for notifier in (self._store_efd, self._lookup_efd, self._load_efd):
            assert notifier is not None
            notifier.close()
        self._store_efd = self._lookup_efd = self._load_efd = None
        self._records: SimpleQueue[RawBlockIndexChange | ConnectorTaskCompletion] = (
            SimpleQueue()
        )
        try:
            self._core.set_index_change_sink(self._records.put)
            self._notifier = create_event_notifier()
            self._delete_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="rawblk-delete"
            )
        except Exception:
            try:
                super().close()
            finally:
                notifier = getattr(self, "_notifier", None)
                if notifier is not None:
                    notifier.close()
            raise

    def initial_inventory(self) -> ConnectorInventory:
        """Return recovered slot charges and usable capacity."""
        sizes = {
            key: self._core.slot_bytes for key in self._snapshot_indexed_object_keys()
        }
        return ConnectorInventory(
            sizes, int(self._core.report_status()["usable_capacity_bytes"])
        )

    def event_fd(self) -> int:
        """Return the notifier fd shared by all operations."""
        return self._notifier.fileno()

    def drain_completions(
        self,
    ) -> list[ConnectorTaskCompletion | ConnectorInventoryChange]:
        """Consume the signal and return records in index commit order."""
        self._notifier.consume()
        records: list[ConnectorTaskCompletion | ConnectorInventoryChange] = []
        while True:
            try:
                record = self._records.get_nowait()
            except Empty:
                return records
            if isinstance(record, ConnectorTaskCompletion):
                records.append(record)
                continue
            keys = self._decode_keys(record.keys)
            previous = records[-1] if records else None
            # Preserve the batching of adjacent slot charges and removals.
            if (
                isinstance(previous, ConnectorInventoryChange)
                and previous.occupied_bytes_per_key == record.occupied_bytes_per_key
                and previous.capacity_bytes is None
                and record.capacity_bytes is None
            ):
                previous.keys.extend(keys)
            else:
                records.append(
                    ConnectorInventoryChange(
                        keys, record.occupied_bytes_per_key, record.capacity_bytes
                    )
                )

    def submit_batch_set(self, keys: list[ObjectKey], objs: list[MemoryObj]) -> int:
        """Queue writes using the original memory objects and placement policy."""
        return self._submit(
            self._store_pool, len(keys), partial(self._store, list(keys), list(objs))
        )

    def submit_batch_lookup_and_lock(self, keys: list[ObjectKey]) -> int:
        """Queue an atomic lookup and pin of the hits."""
        return self._submit(
            self._lookup_pool, len(keys), partial(self._lookup, list(keys))
        )

    def unlock_many(self, keys: list[ObjectKey]) -> None:
        """Release one pin per key in the core."""
        self.submit_unlock(keys)

    def submit_batch_get(self, keys: list[ObjectKey], objs: list[MemoryObj]) -> int:
        """Queue reads into the original memory objects."""
        return self._submit(
            self._load_pool, len(keys), partial(self._load, list(keys), list(objs))
        )

    def submit_batch_delete(self, keys: list[ObjectKey]) -> int:
        """Queue deletion of unpinned entries, even after an I/O worker error."""
        return self._submit(
            self._delete_pool,
            len(keys),
            partial(self._delete, list(keys)),
            requires_io=False,
        )

    def close(self) -> None:
        """Drain workers before closing the device and its notifier."""
        self._delete_pool.shutdown(wait=True)
        try:
            super().close()
        finally:
            self._notifier.close()

    def _seed_usage_from_core_snapshot(self) -> None:
        """The native bridge seeds usage from initial_inventory instead."""

    def _submit(
        self,
        pool: ThreadPoolExecutor,
        num_keys: int,
        work: Callable[[], tuple[list[bool], int]],
        *,
        requires_io: bool = True,
    ) -> int:
        with self._lock:
            self._raise_if_closed_locked()
            future_id = self._get_next_task_id_locked()
            future = self._submit_task(pool, work) if requires_io else pool.submit(work)
            future.add_done_callback(partial(self._finish, future_id, num_keys))
            return future_id

    def _finish(
        self, future_id: int, num_keys: int, future: Future[tuple[list[bool], int]]
    ) -> None:
        try:
            results, bytes_transferred = future.result()
        except Exception:
            logger.exception("Raw-block task %d failed", future_id)
            results = [False] * num_keys
            bytes_transferred = 0
        self._records.put(
            ConnectorTaskCompletion(future_id, results, bytes_transferred)
        )
        self._notifier.notify()

    def _store(
        self, keys: list[ObjectKey], objs: list[MemoryObj]
    ) -> tuple[list[bool], int]:
        specs = [encode_object_key(key) for key in keys]
        result = self._core.put_many(
            specs, objs, placement_ids=self._assign_fdp_placement_ids(keys)
        )
        return result.results, len(result.stored_keys) * self._core.slot_bytes

    def _lookup(self, keys: list[ObjectKey]) -> tuple[list[bool], int]:
        encoded = [encode_object_key(key).encoded for key in keys]
        return self._core.exists_many(encoded, lock=True), 0

    def _load(
        self, keys: list[ObjectKey], objs: list[MemoryObj]
    ) -> tuple[list[bool], int]:
        encoded = [encode_object_key(key).encoded for key in keys]
        return self._core.load_many_into(encoded, objs), 0

    def _delete(self, keys: list[ObjectKey]) -> tuple[list[bool], int]:
        encoded = [encode_object_key(key).encoded for key in keys]
        return self._core.delete_many(encoded, force=False), 0

    @staticmethod
    def _decode_keys(encoded_keys: list[str]) -> list[ObjectKey]:
        keys: list[ObjectKey] = []
        for encoded in encoded_keys:
            try:
                keys.append(decode_object_key(encoded))
            except ValueError:
                logger.exception("Could not decode indexed raw-block key %r", encoded)
        return keys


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
        return NativeConnectorL2Adapter(connector, connector.get_memory_tags())
    except Exception:
        connector.close()
        raise


register_l2_adapter_type("raw_block_native", RawBlockNativeL2AdapterConfig)
register_l2_adapter_factory("raw_block_native", create_raw_block_native_l2_adapter)
