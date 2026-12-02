# SPDX-License-Identifier: Apache-2.0
"""RawBlock device resources and native connector."""

# Future
from __future__ import annotations

# Standard
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, Callable, Optional, ParamSpec, TypeVar
import threading

if TYPE_CHECKING:
    from lmcache.v1.distributed.internal_api import L1MemoryDesc
    from lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter import (
        RawBlockL2AdapterConfig,
    )

# First Party
from lmcache import torch_dev
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.key_codec import decode_storage_key
from lmcache.v1.distributed.l2_adapters.raw_block.core import (
    RawBlockCore,
    RawBlockIndexChange,
)
from lmcache.v1.distributed.l2_adapters.raw_block.key_codec import (
    decode_object_key,
    encode_object_key,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)
_TaskArgs = ParamSpec("_TaskArgs")
_TaskResult = TypeVar("_TaskResult")

_FDP_DATA_PLACEMENT_POLICY_NONE = "none"
_FDP_DATA_PLACEMENT_POLICY_CACHE_SALT_PREFIX = "cache_salt_prefix"
_FDP_DATA_PLACEMENT_POLICY_CACHE_SALT_RANK = "cache_salt_rank"
_FDP_SLOT_REUSE_POLICY_NONE = "none"
_FDP_SLOT_REUSE_POLICY_PID_AFFINITY = "pid_affinity"
_FDP_CACHE_SALT_BUCKET_SEPARATOR = ":"
_FDP_CACHE_SALT_FALLBACK_BUCKET_SAMPLE_LIMIT = 64


def _exclude_meta_checkpoint_placement_id(
    placement_ids: list[int],
    meta_checkpoint_placement_id: int | None,
) -> list[int]:
    """Return data placement IDs that exclude the metadata checkpoint ID."""
    if meta_checkpoint_placement_id is None:
        return placement_ids
    return [pid for pid in placement_ids if pid != meta_checkpoint_placement_id]


def _cache_salt_to_fdp_bucket(cache_salt: str) -> str | None:
    """Return the case-insensitive FDP bucket name for a cache salt."""
    if not cache_salt or _FDP_CACHE_SALT_BUCKET_SEPARATOR not in cache_salt:
        return None
    bucket = cache_salt.split(_FDP_CACHE_SALT_BUCKET_SEPARATOR, 1)[0].casefold()
    return bucket or None


def _detect_node_gpu_count() -> int:
    """Return the visible GPU count for cache-salt rank placement quotas."""
    try:
        if not torch_dev.is_available():
            return 0
        return max(0, int(torch_dev.device_count()))
    except Exception as e:
        logger.warning("RawBlockL2Adapter could not detect GPU count: %s", e)
        return 0


def _local_rank_from_kv_rank(kv_rank: int) -> int:
    """Extract the local rank encoded in an ObjectKey KV rank."""
    return int(kv_rank) & 0xFF


class RawBlockDevice:
    """Own a RawBlockCore and the resources needed to submit I/O to it."""

    def __init__(
        self, config: RawBlockL2AdapterConfig, l1_memory_desc: L1MemoryDesc | None
    ) -> None:
        if (
            (config.use_odirect or config.use_uring_cmd)
            and l1_memory_desc is not None
            and l1_memory_desc.align_bytes < config.block_align
        ):
            raise ValueError(
                "raw_block requires l1_align_bytes >= block_align when "
                "use_odirect=true or use_uring_cmd=true"
            )

        self._fdp_lock = threading.Lock()
        self._memory_tags = MemoryTags(
            MemorySegment.STORAGE,
            MemoryResidency.REMOTE if config.shared else MemoryResidency.LOCAL,
        )
        self._fdp_data_placement_policy = config.fdp_data_placement_policy
        self._fdp_slot_reuse_policy = config.fdp_slot_reuse_policy
        self._fdp_cache_salt_bucket_placements: dict[str, int] = {}
        self._fdp_cache_salt_rank_placements: dict[str, dict[int, int]] = {}
        self._fdp_cache_salt_rank_fallback_buckets: set[str] = set()
        self._fdp_cache_salt_rank_max_placements_per_bucket = _detect_node_gpu_count()
        self._fdp_cache_salt_fallback_count = 0
        self._fdp_cache_salt_fallback_bucket_samples: set[str] = set()
        self._fdp_fallback_warning_emitted = False

        self._core = RawBlockCore(config.to_core_config())
        try:
            self._fdp_enabled = bool(config.fdp_enabled)
            self._fdp_discovered_status: list[tuple[int, int]] = []
            self._fdp_placement_ids: list[int] = []
            if self._fdp_enabled:
                self._configure_fdp(config.fdp_placement_ids)
            if config.io_engine == "io_uring" and config.enable_zero_copy:
                if (
                    l1_memory_desc is None
                    or l1_memory_desc.stable_registration_size is None
                ):
                    logger.info(
                        "RawBlockL2Adapter: no stable L1 range is eligible for "
                        "io_uring fixed-buffer registration; using ordinary "
                        "io_uring I/O"
                    )
                else:
                    try:
                        self._core.register_io_buffer_range(
                            l1_memory_desc.ptr,
                            l1_memory_desc.stable_registration_size,
                        )
                    except Exception as e:
                        logger.warning(
                            "RawBlockL2Adapter: failed to register io_uring "
                            "fixed buffers: %s. Falling back to ordinary "
                            "io_uring I/O.",
                            e,
                        )
            self._store_pool = ThreadPoolExecutor(
                max_workers=config.num_store_workers,
                thread_name_prefix="rawblk-store",
            )
            self._lookup_pool = ThreadPoolExecutor(
                max_workers=config.num_lookup_workers,
                thread_name_prefix="rawblk-lookup",
            )
            self._load_pool = ThreadPoolExecutor(
                max_workers=config.num_load_workers,
                thread_name_prefix="rawblk-load",
            )
        except Exception:
            self.close()
            raise

    @property
    def core(self) -> RawBlockCore:
        return self._core

    @property
    def memory_tags(self) -> MemoryTags:
        return self._memory_tags

    @property
    def worker_pools(
        self,
    ) -> tuple[ThreadPoolExecutor, ThreadPoolExecutor, ThreadPoolExecutor]:
        return self._store_pool, self._lookup_pool, self._load_pool

    def close(self) -> None:
        """Drain workers before closing the core, including during failed setup."""
        for name in ("_store_pool", "_lookup_pool", "_load_pool"):
            pool = getattr(self, name, None)
            if pool is not None:
                pool.shutdown(wait=True)
        self._core.close()

    def report_status(self) -> dict:
        """Report backend health and FDP placement state."""
        core_status = self._core.report_status()
        with self._fdp_lock:
            fdp_cache_salt_bucket_placements = dict(
                self._fdp_cache_salt_bucket_placements
            )
            fdp_cache_salt_rank_placements = {
                bucket: dict(rank_placements)
                for bucket, rank_placements in (
                    self._fdp_cache_salt_rank_placements.items()
                )
            }
            fdp_cache_salt_fallback_count = self._fdp_cache_salt_fallback_count
            fdp_cache_salt_fallback_buckets = sorted(
                self._fdp_cache_salt_fallback_bucket_samples
            )
        return {
            "is_healthy": core_status.get("is_healthy", True),
            "fdp_enabled": self._fdp_enabled,
            "fdp_discovered_status": list(self._fdp_discovered_status),
            "fdp_placement_ids": list(self._fdp_placement_ids),
            "fdp_data_placement_policy": self._fdp_data_placement_policy,
            "fdp_slot_reuse_policy": self._fdp_slot_reuse_policy,
            "fdp_cache_salt_bucket_separator": _FDP_CACHE_SALT_BUCKET_SEPARATOR,
            "fdp_cache_salt_bucket_placements": (fdp_cache_salt_bucket_placements),
            "fdp_cache_salt_rank_placements": fdp_cache_salt_rank_placements,
            "fdp_cache_salt_rank_max_placements_per_bucket": (
                self._fdp_cache_salt_rank_max_placements_per_bucket
            ),
            "fdp_cache_salt_fallback_count": fdp_cache_salt_fallback_count,
            "fdp_cache_salt_fallback_buckets": fdp_cache_salt_fallback_buckets,
            "core": core_status,
        }

    def _configure_fdp(self, configured_ids: Optional[list[int]]) -> None:
        """Fetch and register FDP placement identifiers for this adapter."""
        try:
            discovered = self._core.fetch_fdp_status()
        except Exception as e:
            raise RuntimeError("raw_block FDP status query failed") from e
        if not discovered:
            raise RuntimeError(
                "raw_block FDP enabled but device returned no identifiers"
            )

        self._fdp_discovered_status = [
            (int(pid), int(ruhid)) for pid, ruhid in discovered
        ]
        discovered_ids = [pid for pid, _ in self._fdp_discovered_status]
        device_nonzero_ids = [pid for pid in discovered_ids if pid != 0]
        if not device_nonzero_ids:
            raise RuntimeError(
                "raw_block FDP enabled but device returned no non-zero identifiers"
            )

        meta_checkpoint_placement_id = self._core.meta_checkpoint_placement_id
        device_nonzero_set = set(device_nonzero_ids)
        if (
            meta_checkpoint_placement_id is not None
            and meta_checkpoint_placement_id not in device_nonzero_set
        ):
            raise RuntimeError(
                "raw_block metadata checkpoint placement identifier is not "
                "reported by device identifiers: "
                f"configured={meta_checkpoint_placement_id} "
                f"device={device_nonzero_ids}"
            )

        if configured_ids is not None:
            configured_set = set(configured_ids)
            if not configured_set.issubset(device_nonzero_set):
                raise RuntimeError(
                    "raw_block FDP placement identifier list is not reported by "
                    "device "
                    f"identifiers: configured={configured_ids} "
                    f"device={device_nonzero_ids}"
                )
            self._fdp_placement_ids = list(configured_ids)
        else:
            self._fdp_placement_ids = _exclude_meta_checkpoint_placement_id(
                device_nonzero_ids,
                meta_checkpoint_placement_id,
            )

        if not self._fdp_placement_ids:
            raise RuntimeError(
                "raw_block FDP enabled but no non-zero data placement "
                "identifiers remain after excluding metadata checkpoint placement"
            )

        logger.info(
            "RawBlockL2Adapter registered FDP placement identifiers: %s",
            self._fdp_placement_ids,
        )

    def submit(
        self,
        executor: ThreadPoolExecutor,
        function: Callable[_TaskArgs, _TaskResult],
        *args: _TaskArgs.args,
        **kwargs: _TaskArgs.kwargs,
    ) -> Future[_TaskResult]:
        """Propagate worker failure through a future without queuing work."""
        try:
            self._core.raise_if_failed()
        except RuntimeError as error:
            future: Future[_TaskResult] = Future()
            future.set_exception(error)
            return future
        return executor.submit(function, *args, **kwargs)

    def assign_fdp_placement_ids(
        self,
        keys: list[ObjectKey],
    ) -> list[int | None] | None:
        """Return FDP placement identifiers for a store batch.

        cache_salt values containing ":" are grouped by a case-insensitive
        prefix before ":" and assigned exclusive FDP placement identifiers while
        IDs are available. Values without ":" fall back to no directive. When
        the ID pool is exhausted, writes fall back to no directive and a warning
        is emitted once.
        """
        if (
            not self._fdp_enabled
            or self._fdp_data_placement_policy == _FDP_DATA_PLACEMENT_POLICY_NONE
        ):
            return None
        if not self._fdp_placement_ids:
            raise RuntimeError("raw_block FDP placement identifiers are not configured")
        if (
            self._fdp_data_placement_policy
            == _FDP_DATA_PLACEMENT_POLICY_CACHE_SALT_RANK
        ):
            return self._assign_fdp_cache_salt_rank_placement_ids(keys)
        if (
            self._fdp_data_placement_policy
            != _FDP_DATA_PLACEMENT_POLICY_CACHE_SALT_PREFIX
        ):
            raise RuntimeError(
                "raw_block FDP data placement policy is unsupported: "
                f"{self._fdp_data_placement_policy}"
            )

        placement_ids: list[int | None] = []
        for key in keys:
            bucket = _cache_salt_to_fdp_bucket(key.cache_salt)
            if bucket is None:
                placement_ids.append(None)
                continue
            placement_ids.append(self._get_or_assign_fdp_bucket_placement_id(bucket))

        if all(placement_id is None for placement_id in placement_ids):
            return None
        return placement_ids

    def _assign_fdp_cache_salt_rank_placement_ids(
        self,
        keys: list[ObjectKey],
    ) -> list[int | None] | None:
        """Return per-rank FDP placement IDs inside each cache_salt bucket."""
        placement_ids: list[int | None] = []
        for key in keys:
            bucket = _cache_salt_to_fdp_bucket(key.cache_salt)
            if bucket is None:
                placement_ids.append(None)
                continue
            placement_ids.append(
                self._get_or_assign_fdp_rank_placement_id(
                    bucket,
                    _local_rank_from_kv_rank(key.kv_rank),
                )
            )

        if all(placement_id is None for placement_id in placement_ids):
            return None
        return placement_ids

    def _get_or_assign_fdp_bucket_placement_id(self, bucket: str) -> int | None:
        """Return an exclusive placement identifier for a cache_salt bucket."""
        with self._fdp_lock:
            placement_id = self._fdp_cache_salt_bucket_placements.get(bucket)
            if placement_id is not None:
                return placement_id

            if len(self._fdp_cache_salt_bucket_placements) < len(
                self._fdp_placement_ids
            ):
                placement_id = self._fdp_placement_ids[
                    len(self._fdp_cache_salt_bucket_placements)
                ]
                self._fdp_cache_salt_bucket_placements[bucket] = placement_id
                logger.info(
                    "RawBlockL2Adapter assigned FDP placement identifier %d "
                    "to cache_salt bucket %r",
                    placement_id,
                    bucket,
                )
                return placement_id

            self._record_fdp_fallback_bucket_locked(bucket)
            if not self._fdp_fallback_warning_emitted:
                logger.warning(
                    "RawBlockL2Adapter has more cache_salt FDP buckets than "
                    "registered placement identifiers; writes for extra buckets "
                    "will use default NVMe placement without an FDP directive"
                )
                self._fdp_fallback_warning_emitted = True
            return None

    def _get_or_assign_fdp_rank_placement_id(
        self,
        bucket: str,
        rank: int,
    ) -> int | None:
        """Return an exclusive placement identifier for a bucket/rank stream."""
        with self._fdp_lock:
            if bucket in self._fdp_cache_salt_rank_fallback_buckets:
                self._record_fdp_fallback_bucket_locked(bucket)
                return None

            rank_placements = self._fdp_cache_salt_rank_placements.get(bucket)
            if rank_placements is not None:
                placement_id = rank_placements.get(rank)
                if placement_id is not None:
                    return placement_id
                if (
                    len(rank_placements)
                    >= self._fdp_cache_salt_rank_max_placements_per_bucket
                ):
                    self._record_fdp_fallback_bucket_locked(bucket)
                    self._emit_fdp_rank_quota_warning_locked()
                    return None
            elif self._fdp_cache_salt_rank_max_placements_per_bucket <= 0:
                self._fdp_cache_salt_rank_fallback_buckets.add(bucket)
                self._record_fdp_fallback_bucket_locked(bucket)
                self._emit_fdp_rank_quota_warning_locked()
                return None
            elif not self._has_available_fdp_placement_id_locked():
                self._fdp_cache_salt_rank_fallback_buckets.add(bucket)
                self._record_fdp_fallback_bucket_locked(bucket)
                self._emit_fdp_exhausted_warning_locked()
                return None
            else:
                rank_placements = {}
                self._fdp_cache_salt_rank_placements[bucket] = rank_placements

            if not self._has_available_fdp_placement_id_locked():
                self._record_fdp_fallback_bucket_locked(bucket)
                self._emit_fdp_exhausted_warning_locked()
                return None

            placement_id = self._fdp_placement_ids[
                self._fdp_assigned_rank_placement_count_locked()
            ]
            rank_placements[rank] = placement_id
            logger.info(
                "RawBlockL2Adapter assigned FDP placement identifier %d to "
                "cache_salt bucket %r rank %d",
                placement_id,
                bucket,
                rank,
            )
            return placement_id

    def _fdp_assigned_rank_placement_count_locked(self) -> int:
        """Return assigned cache_salt_rank placement count under FDP lock."""
        return sum(
            len(rank_placements)
            for rank_placements in self._fdp_cache_salt_rank_placements.values()
        )

    def _has_available_fdp_placement_id_locked(self) -> bool:
        """Return whether cache_salt_rank can allocate another placement ID."""
        return self._fdp_assigned_rank_placement_count_locked() < len(
            self._fdp_placement_ids
        )

    def _emit_fdp_exhausted_warning_locked(self) -> None:
        """Emit the shared FDP exhaustion warning once under FDP lock."""
        if self._fdp_fallback_warning_emitted:
            return
        logger.warning(
            "RawBlockL2Adapter has more cache_salt FDP buckets/ranks than "
            "registered placement identifiers; writes without assigned "
            "identifiers will use default NVMe placement without an FDP directive"
        )
        self._fdp_fallback_warning_emitted = True

    def _emit_fdp_rank_quota_warning_locked(self) -> None:
        """Emit the cache_salt_rank per-bucket quota warning once under FDP lock."""
        if self._fdp_fallback_warning_emitted:
            return
        logger.warning(
            "RawBlockL2Adapter cache_salt_rank bucket reached the node GPU "
            "count placement quota; extra ranks will use default NVMe placement "
            "without an FDP directive"
        )
        self._fdp_fallback_warning_emitted = True

    def _record_fdp_fallback_bucket_locked(self, bucket: str) -> None:
        """Record fallback telemetry while holding ``self._fdp_lock``."""
        self._fdp_cache_salt_fallback_count += 1
        if (
            len(self._fdp_cache_salt_fallback_bucket_samples)
            < _FDP_CACHE_SALT_FALLBACK_BUCKET_SAMPLE_LIMIT
        ):
            self._fdp_cache_salt_fallback_bucket_samples.add(bucket)

    def snapshot_indexed_keys(self) -> list[ObjectKey]:
        """Return decoded ObjectKeys for all indexed raw-block entries."""
        keys: list[ObjectKey] = []
        for encoded_key in self._core.snapshot_indexed_keys():
            try:
                keys.append(decode_object_key(encoded_key))
            except Exception as e:
                logger.warning(
                    "RawBlockL2Adapter could not decode indexed key %r: %s",
                    encoded_key,
                    e,
                )
        return keys


_ConnectorTaskResult = list[bool] | L2StoreResult | None
_Completion = tuple[int, bool, str, _ConnectorTaskResult]


class RawBlockConnector:
    """Expose a RawBlockCore through the native completion interface."""

    def __init__(
        self, config: RawBlockL2AdapterConfig, l1_memory_desc: L1MemoryDesc | None
    ) -> None:
        self._device = RawBlockDevice(config, l1_memory_desc)
        self._core = self._device.core
        self._lock = threading.Lock()
        self._closed = False
        self._next_task_id = 0
        self._store_pool, self._lookup_pool, self._load_pool = self._device.worker_pools
        self._records: SimpleQueue[
            RawBlockIndexChange | tuple[int, _ConnectorTaskResult, list[ObjectKey]]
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
        work: Callable[..., _ConnectorTaskResult],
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
        future: Future[_ConnectorTaskResult],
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
