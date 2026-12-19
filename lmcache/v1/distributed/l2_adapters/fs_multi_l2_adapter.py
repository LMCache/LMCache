# SPDX-License-Identifier: Apache-2.0
"""Multi-disk filesystem L2 adapter.

Aggregates several independently mounted disk directories into one logical
L2 adapter: every object is placed on one of the ``paths`` disks by a
configurable selection algorithm, and each disk enforces its own capacity
limit with its own LRU eviction.  The on-disk layout is the ``fs``
adapter's — one ``<encoded-key>.data`` file per object, canonical names,
``.tmp`` staging siblings — so ``lmcache tool fsck`` works per disk
unchanged.

Design doc: ``docs/design/v1/distributed/l2_adapters/fs_multi.md``.
"""

# Future
from __future__ import annotations

# Standard
from collections import OrderedDict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING
import asyncio
import os
import random
import threading

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.internal_api import L1MemoryDesc
    from lmcache.v1.memory_management import MemoryObj

# Third Party
import aiofiles
import aiofiles.os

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
from lmcache.v1.distributed.internal_api import L2StoreResult
from lmcache.v1.distributed.key_codec import (
    encode_fs_filename,
    try_decode_fs_filename,
)
from lmcache.v1.distributed.l2_adapters.base import (
    L2AdapterInterface,
    L2TaskId,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import (
    register_l2_adapter_factory,
)
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    _async_readinto_full,
    _write_full,
)
from lmcache.v1.platform import create_event_notifier

logger = init_logger(__name__)

# -----------------------------------------------------------------
# Placement algorithms
# -----------------------------------------------------------------


def _pick_uniform_random(
    rng: random.Random,
    num_disks: int,
    key: ObjectKey,
) -> int:
    """Pick any disk with equal probability; the key is not consulted."""
    return rng.randrange(num_disks)


#: Selection algorithms: name -> picker.  A picker draws the target disk
#: for one new key; it runs on the store submitter thread with the
#: adapter's rng.
_SELECTION_ALGOS: dict[str, Callable[[random.Random, int, ObjectKey], int]] = {
    "uniform_random": _pick_uniform_random,
}


class FSMultiL2AdapterConfig(L2AdapterConfigBase):
    """Config for the multi-disk filesystem L2 adapter.

    Fields:
    - paths: mount directories of the disks (at least 1, no duplicates).
    - per_disk_capacity_gb: per-disk byte limit; when exceeded, that
      disk evicts its least recently used entries.  ``0`` (default)
      disables eviction.  GiB (1024^3), matching ``fs_native``'s
      ``max_capacity_gb``.
    - selection_algo: placement algorithm for new keys.
    - random_seed: seed for the placement rng, for reproducible key ->
      disk assignment (deterministic tests, reproducible deployments);
      ``None`` uses OS entropy.

    The common ``serde`` and ``persist_enabled`` keys are honored.  The
    ``eviction`` and ``shared`` keys are rejected: per-disk LRU already
    runs inside this adapter, and per-instance usage accounting cannot
    see other instances' writes on shared disks.
    """

    def __init__(
        self,
        paths: list[str],
        per_disk_capacity_gb: float = 0.0,
        selection_algo: str = "uniform_random",
        random_seed: int | None = None,
    ):
        """Build the config; see the class docstring for each field.

        Args:
            paths: Mount directories of the disks.
            per_disk_capacity_gb: Per-disk byte limit (GiB).
            selection_algo: Placement algorithm name.
            random_seed: Seed for the placement rng, or ``None``.

        Raises:
            ValueError: If ``selection_algo`` names no registered
                algorithm.
        """
        self.paths = paths
        self.per_disk_capacity_gb = per_disk_capacity_gb
        if selection_algo not in _SELECTION_ALGOS:
            known = ", ".join(sorted(_SELECTION_ALGOS))
            raise ValueError(
                f"selection_algo must be one of: {known}; got {selection_algo!r}"
            )
        self.selection_algo = selection_algo
        self.random_seed = random_seed

    @classmethod
    def from_dict(cls, d: dict) -> "FSMultiL2AdapterConfig":
        raw_paths = d.get("paths")
        if raw_paths is None:
            raise ValueError(
                "fs_multi requires a 'paths' field: a list of disk mount "
                "directories, or one comma-separated string"
            )
        if isinstance(raw_paths, str):
            paths = [p.strip() for p in raw_paths.split(",")]
        elif isinstance(raw_paths, list) and all(
            isinstance(p, str) for p in raw_paths
        ):
            paths = [p.strip() for p in raw_paths]
        else:
            raise ValueError(
                "paths must be a list of strings or a comma-separated string"
            )
        if not paths or any(not p for p in paths):
            raise ValueError(
                "paths must contain at least one non-empty directory"
            )
        seen: set[str] = set()
        for path in paths:
            if path in seen:
                raise ValueError(f"duplicate paths are rejected: {path!r}")
            seen.add(path)

        raw_cap = d.get("per_disk_capacity_gb", 0.0)
        if (
            isinstance(raw_cap, bool)
            or not isinstance(raw_cap, (int, float))
            or raw_cap < 0
        ):
            raise ValueError("per_disk_capacity_gb must be a non-negative number")

        raw_seed = d.get("random_seed")
        if raw_seed is not None and (
            isinstance(raw_seed, bool) or not isinstance(raw_seed, int)
        ):
            raise ValueError("random_seed must be an integer or null")

        if d.get("eviction") is not None:
            raise ValueError(
                "fs_multi rejects the 'eviction' block: each disk already "
                "runs its own per-disk LRU, and a global eviction controller "
                "would delete the same keys twice. Set per_disk_capacity_gb "
                "to drive eviction."
            )
        if d.get("shared"):
            raise ValueError(
                "fs_multi rejects 'shared': with several instances mounting "
                "the same disks, each instance's per-disk usage and LRU "
                "would see only its own writes, so the capacity accounting "
                "would be wrong. One owning instance per disk set is the "
                "supported deployment."
            )

        return cls(
            paths=paths,
            per_disk_capacity_gb=float(raw_cap),
            selection_algo=d.get("selection_algo", "uniform_random"),
            random_seed=raw_seed,
        )

    @classmethod
    def help(cls) -> str:
        return (
            "FS multi L2 adapter config fields:\n"
            "- paths (list[str] or comma-separated str): mount "
            "directories of the disks (required, at least 1, no "
            "duplicates)\n"
            "- per_disk_capacity_gb (float): per-disk byte limit; that "
            "disk evicts its LRU-oldest entries once it is exceeded "
            "(default 0 disables eviction)\n"
            "- selection_algo (str): placement algorithm for new keys "
            '(default "uniform_random")\n'
            "- random_seed (int): seed the placement rng for reproducible "
            "key -> disk assignment (optional, default null)\n"
            "\n"
            "Rejected keys:\n"
            "- eviction: each disk already runs its own per-disk LRU, so a "
            "global eviction controller would delete the same keys twice\n"
            "- shared: per-instance usage and LRU accounting cannot see "
            "other instances' writes, so the capacity numbers would be "
            "wrong\n"
            "\n"
            "Accepted common keys: serde, persist_enabled"
        )


class FSMultiL2Adapter(L2AdapterInterface):
    """Multi-disk filesystem L2 adapter over N mount directories.

    One asyncio event loop thread runs all coroutines, exactly like the
    ``fs`` adapter; stores are batched onto an executor.  In-memory state:

    - ``_key_disk``: key -> disk index.  A cache: the probe (filesystem)
      is the truth, and a lost entry costs stats, never correctness.
    - ``_disk_lru[i]``: ``OrderedDict`` key -> ``(size, owned)`` in
      recency order (oldest first).  ``owned`` marks files this process
      wrote; only those are removed by ``close(persist_enabled=False)``.
    - ``_disk_usage[i]``: bytes charged to disk ``i``.

    The index and LRU structures are mutated on the loop thread only
    (store jobs return their results to the coroutine), except
    ``submit_touch``, which runs on its caller's thread with GIL-atomic
    single operations.  The per-disk capacity is enforced after every
    store batch: ``while usage > cap: evict the disk's oldest entry``.
    """

    _STORE_JOB_MAX_KEYS = 32
    _STORE_JOB_MAX_BYTES = 8 * 1024 * 1024
    _DELETE_WAIT_S = 30.0

    def __init__(self, config: FSMultiL2AdapterConfig):
        """Build the adapter and scan every disk.

        Args:
            config: The adapter configuration.

        Raises:
            ValueError: If ``config.selection_algo`` names no registered
                algorithm.
        """
        num_disks = len(config.paths)
        per_disk_bytes = int(config.per_disk_capacity_gb * (1024**3))
        # Aggregate capacity is declared for get_usage(); the
        # supports_global_eviction property below keeps its honest False.
        super().__init__(max_capacity_bytes=per_disk_bytes * num_disks)

        self._paths: list[Path] = [Path(p) for p in config.paths]
        for path in self._paths:
            path.mkdir(parents=True, exist_ok=True)
        self._num_disks = num_disks
        self._per_disk_capacity_bytes = per_disk_bytes
        self._persist_enabled = config.persist_config.persist_enabled
        self._selection_algo = config.selection_algo
        try:
            self._selector = _SELECTION_ALGOS[config.selection_algo]
        except KeyError:
            known = ", ".join(sorted(_SELECTION_ALGOS))
            raise ValueError(
                f"unknown selection_algo {config.selection_algo!r}; "
                f"known: {known}"
            ) from None
        self._rng = random.Random(config.random_seed)

        self._key_disk: dict[ObjectKey, int] = {}
        self._disk_lru: list[OrderedDict[ObjectKey, tuple[int, bool]]] = [
            OrderedDict() for _ in range(num_disks)
        ]
        self._disk_usage: list[int] = [0] * num_disks

        self._store_efd = create_event_notifier()
        self._lookup_efd = create_event_notifier()
        self._load_efd = create_event_notifier()

        self._next_task_id: L2TaskId = 0
        self._completed_store_tasks: dict[L2TaskId, L2StoreResult] = {}
        self._completed_lookup_tasks: dict[L2TaskId, Bitmap] = {}
        self._completed_load_tasks: dict[L2TaskId, Bitmap] = {}
        self._lock = threading.Lock()

        self._scan_disks()

        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(
            target=self._run_event_loop, daemon=True
        )
        self._loop_thread.start()

        logger.info(
            "Initialized FSMultiL2Adapter with %d disks, "
            "per_disk_capacity_gb=%s, selection_algo=%s",
            num_disks,
            config.per_disk_capacity_gb,
            self._selection_algo,
        )

    # ------------------------------------------------------------------
    # Capability signal
    # ------------------------------------------------------------------

    @property
    def supports_global_eviction(self) -> bool:
        """Aggregate usage-driven eviction is not supported: eviction is
        internal and per disk (see the design doc's capacity section)."""
        return False

    # ------------------------------------------------------------------
    # Event Fd Interface
    # ------------------------------------------------------------------

    def get_store_event_fd(self) -> int:
        return self._store_efd.fileno()

    def get_lookup_and_lock_event_fd(self) -> int:
        return self._lookup_efd.fileno()

    def get_load_event_fd(self) -> int:
        return self._load_efd.fileno()

    # ------------------------------------------------------------------
    # Store Interface
    # ------------------------------------------------------------------

    def submit_store_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        """Submit a store task placing each key on one of the disks.

        The target disk of each key comes from the index, or from a fresh
        selector pick for a new key.  The pick happens here, on the single
        store submitter thread, so the rng has no races.  The index is
        only written when the write succeeds (in the coroutine).
        """
        with self._lock:
            task_id = self._get_next_task_id()

        targets: list[int] = []
        for key in keys:
            disk = self._key_disk.get(key)
            if disk is None:
                disk = self._selector(self._rng, self._num_disks, key)
            targets.append(disk)

        asyncio.run_coroutine_threadsafe(
            self._execute_store(keys, objects, targets, task_id),
            self._loop,
        )
        return task_id

    def pop_completed_store_tasks(
        self,
    ) -> dict[L2TaskId, L2StoreResult]:
        with self._lock:
            completed = self._completed_store_tasks
            self._completed_store_tasks = {}
        return completed

    # ------------------------------------------------------------------
    # Lookup and Lock Interface
    # ------------------------------------------------------------------

    def submit_lookup_and_lock_task(
        self,
        keys: list[ObjectKey],
        group_layout_descs: dict[int, MemoryLayoutDesc],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._get_next_task_id()

        asyncio.run_coroutine_threadsafe(
            self._execute_lookup(keys, task_id),
            self._loop,
        )
        return task_id

    def query_lookup_and_lock_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._completed_lookup_tasks.pop(task_id, None)

    def submit_unlock(self, keys: list[ObjectKey]) -> None:
        # No-op: the FS adapter family tracks no per-key locks; a delete
        # racing the lookup -> load window degrades the load to a miss.
        pass

    # ------------------------------------------------------------------
    # Load Interface
    # ------------------------------------------------------------------

    def submit_load_task(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
    ) -> L2TaskId:
        with self._lock:
            task_id = self._get_next_task_id()

        asyncio.run_coroutine_threadsafe(
            self._execute_load(keys, objects, task_id),
            self._loop,
        )
        return task_id

    def query_load_result(self, task_id: L2TaskId) -> Bitmap | None:
        with self._lock:
            return self._completed_load_tasks.pop(task_id, None)

    # ------------------------------------------------------------------
    # Memory Tags Interface
    # ------------------------------------------------------------------

    def get_memory_tags(self) -> MemoryTags:
        residency = (
            MemoryResidency.REMOTE if self._shared else MemoryResidency.LOCAL
        )
        return MemoryTags(MemorySegment.STORAGE, residency)

    # ------------------------------------------------------------------
    # Eviction / Delete Interface
    # ------------------------------------------------------------------

    def delete(self, keys: list[ObjectKey]) -> None:
        """Delete each key's files and update the per-disk structures.

        Every disk is checked, so duplicate copies (races across
        processes) are reclaimed too.  Deletion is best-effort.
        """
        if not keys:
            return
        try:
            fut = asyncio.run_coroutine_threadsafe(
                self._execute_delete(keys),
                self._loop,
            )
            deleted_keys, deleted_sizes = fut.result(timeout=self._DELETE_WAIT_S)
        except Exception as e:
            logger.warning("FSMultiL2Adapter delete failed: %s", e)
            return
        if deleted_keys:
            self._notify_keys_deleted(deleted_keys, deleted_sizes)

    def submit_touch(self, keys: list[ObjectKey]) -> None:
        """Mark ``keys`` accessed: listener notify plus an LRU refresh.

        Runs on the caller's thread; each operation below (dict get,
        ``move_to_end``) is a single GIL-atomic call.
        """
        super().submit_touch(keys)
        for key in keys:
            disk = self._key_disk.get(key)
            if disk is None:
                continue
            lru = self._disk_lru[disk]
            if key in lru:
                lru.move_to_end(key)

    # ------------------------------------------------------------------
    # Status Interface
    # ------------------------------------------------------------------

    def report_status(self) -> dict:
        """Return a status dict for the multi-disk FS L2 adapter."""
        return {
            "is_healthy": self._loop_thread.is_alive(),
            "type": "FSMultiL2Adapter",
            "paths": [str(p) for p in self._paths],
            "selection_algo": self._selection_algo,
            "per_disk_capacity_bytes": self._per_disk_capacity_bytes,
            "per_disk_usage_bytes": list(self._disk_usage),
            "per_disk_files": [len(lru) for lru in self._disk_lru],
        }

    # ------------------------------------------------------------------
    # Cleanup Interface
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Stop the loop; wipe this process's files when persist is off.

        ``persist_enabled=False`` unlinks only the files this process
        wrote (``owned`` entries): files adopted by the startup scan —
        written by previous runs or other processes — always survive.
        """

        async def _stop_tasks() -> None:
            tasks = [
                t
                for t in asyncio.all_tasks(self._loop)
                if t is not asyncio.current_task()
            ]
            for task in tasks:
                task.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)

        if self._loop.is_running():
            fut = asyncio.run_coroutine_threadsafe(_stop_tasks(), self._loop)
            try:
                fut.result(timeout=5)
            except Exception:
                pass
            self._loop.call_soon_threadsafe(self._loop.stop)

        self._loop_thread.join()
        self._loop.close()

        if self._persist_enabled:
            logger.info("persist_enabled=True, keeping data files on disk")
        else:
            logger.info(
                "persist_enabled=False, deleting files written by this process"
            )
            for disk_index, lru in enumerate(self._disk_lru):
                for key, (_size, owned) in list(lru.items()):
                    if not owned:
                        continue
                    path = self._paths[disk_index] / encode_fs_filename(key)
                    try:
                        os.unlink(path)
                    except OSError:
                        logger.exception(
                            "FSMultiL2Adapter failed to remove %s", path
                        )

        self._store_efd.close()
        self._lookup_efd.close()
        self._load_efd.close()
        logger.info("FSMultiL2Adapter closed")

    # ------------------------------------------------------------------
    # Internal helpers: startup scan
    # ------------------------------------------------------------------

    def _scan_disks(self) -> None:
        """One ``scandir`` pass per disk rebuilding the in-memory state.

        A regular file with a canonical name (decodable and re-encoding
        to itself) is adopted: index entry, LRU entry ``(size,
        owned=False)`` and usage.  Each disk's LRU is seeded in mtime
        order so the oldest files are the first eviction candidates.
        Staging leftovers, digest names and foreign files are skipped
        and counted in one summary warning; they stay managed by
        ``lmcache tool fsck``.

        Adopted bytes are charged through ``_record_stored_bytes`` —
        the accounting half of ``_notify_keys_stored`` — because at
        construction time no listener is registered yet and the event
        bus must not see a startup flood.
        """
        foreign = 0
        all_keys: list[ObjectKey] = []
        all_sizes: list[int] = []
        for disk_index, path in enumerate(self._paths):
            adopted: list[tuple[float, int, ObjectKey]] = []
            with os.scandir(path) as entries:
                for entry in entries:
                    if not entry.is_file():
                        continue
                    if not entry.name.endswith(".data"):
                        foreign += 1
                        continue
                    key = try_decode_fs_filename(entry.name)
                    if (
                        key is None
                        or encode_fs_filename(key) != entry.name
                        or key in self._key_disk
                    ):
                        # Non-canonical names, digest names, and duplicate
                        # copies of an already-adopted key.
                        foreign += 1
                        continue
                    stat = entry.stat()
                    adopted.append((stat.st_mtime, stat.st_size, key))
            # Oldest mtime first; a stable sort keeps ties in scan order.
            adopted.sort(key=lambda item: item[0])
            for _mtime, size, key in adopted:
                self._key_disk[key] = disk_index
                self._disk_lru[disk_index][key] = (size, False)
                self._disk_usage[disk_index] += size
                all_keys.append(key)
                all_sizes.append(size)
        if all_keys:
            self._record_stored_bytes(all_keys, all_sizes)
        if foreign:
            logger.warning(
                "fs_multi startup scan skipped %d staging, digest-named, "
                "foreign or duplicate files across %s; they are not managed "
                "by this adapter",
                foreign,
                [str(p) for p in self._paths],
            )

    # ------------------------------------------------------------------
    # Internal helpers: paths
    # ------------------------------------------------------------------

    def _final_path(self, disk_index: int, key: ObjectKey) -> Path:
        return self._paths[disk_index] / encode_fs_filename(key)

    def _tmp_path(self, disk_index: int, key: ObjectKey) -> Path:
        final = self._final_path(disk_index, key)
        return final.with_suffix(".tmp")

    # ------------------------------------------------------------------
    # Internal helpers: store
    # ------------------------------------------------------------------

    def _store_batches(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        targets: list[int],
    ) -> Iterator[list[tuple[ObjectKey, MemoryObj, int]]]:
        """Yield bounded (key, object, disk) batches for the executor."""
        batch: list[tuple[ObjectKey, MemoryObj, int]] = []
        batch_bytes = 0
        for key, obj, target in zip(keys, objects, targets, strict=True):
            size = obj.get_size()
            if batch and (
                len(batch) >= self._STORE_JOB_MAX_KEYS
                or batch_bytes + size > self._STORE_JOB_MAX_BYTES
            ):
                yield batch
                batch = []
                batch_bytes = 0
            batch.append((key, obj, target))
            batch_bytes += size
        if batch:
            yield batch

    def _find_existing_disk_sync(
        self, key: ObjectKey, target: int
    ) -> int | None:
        """The disk whose canonical file for *key* exists, target first."""
        for disk in (target, *(d for d in range(self._num_disks) if d != target)):
            if self._final_path(disk, key).is_file():
                return disk
        return None

    def _store_keys_sync(
        self, pairs: list[tuple[ObjectKey, MemoryObj, int]]
    ) -> tuple[list[tuple[ObjectKey, int, int]], list[tuple[ObjectKey, int, int]], bool]:
        """Run one bounded batch on the executor thread.

        The dedup check (file exists on any disk) runs before
        ``byte_array`` is touched, so a key already on disk never depends
        on the source object.  Returns the (key, size, disk) triples this
        process wrote, the ones found already on disk, and whether any
        key failed.
        """
        written: list[tuple[ObjectKey, int, int]] = []
        found: list[tuple[ObjectKey, int, int]] = []
        failed = False
        for key, obj, target in pairs:
            existing = self._find_existing_disk_sync(key, target)
            if existing is not None:
                size = self._final_path(existing, key).stat().st_size
                found.append((key, size, existing))
                continue
            file_path = self._final_path(target, key)
            tmp_path = self._tmp_path(target, key)
            try:
                buf = obj.byte_array
                size = len(buf)
                fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
                try:
                    _write_full(fd, buf)
                finally:
                    os.close(fd)
                os.replace(tmp_path, file_path)
            except Exception:
                logger.exception(
                    "FSMultiL2Adapter failed to store %s", file_path
                )
                failed = True
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass
                continue
            written.append((key, size, target))
        return written, found, failed

    async def _execute_store(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        targets: list[int],
        task_id: L2TaskId,
    ) -> None:
        success = True
        bytes_written = 0
        stored_keys: list[ObjectKey] = []
        stored_sizes: list[int] = []
        touched: set[int] = set()

        try:
            for batch in self._store_batches(keys, objects, targets):
                try:
                    written, found, failed = await self._loop.run_in_executor(
                        None, self._store_keys_sync, batch
                    )
                except Exception:
                    logger.exception(
                        "FSMultiL2Adapter store task %s failed", task_id
                    )
                    success = False
                    continue
                success = success and not failed
                for key, size, disk in written:
                    self._record_stored(disk, key, size)
                    stored_keys.append(key)
                    stored_sizes.append(size)
                    bytes_written += size
                    touched.add(disk)
                for key, size, disk in found:
                    self._adopt(disk, key, size)
                    touched.add(disk)
        except Exception:
            logger.exception("FSMultiL2Adapter store task %s failed", task_id)
            success = False

        # Publish the stored bytes before evictions so a key stored and
        # evicted in the same task leaves accounting at zero.
        if stored_keys:
            self._notify_keys_stored(stored_keys, stored_sizes)

        for disk in sorted(touched):
            await self._evict_disk_if_over(disk)

        with self._lock:
            self._completed_store_tasks[task_id] = L2StoreResult(
                success, bytes_written
            )
        self._store_efd.notify()

    def _record_stored(self, disk: int, key: ObjectKey, size: int) -> None:
        """Charge a written file to the disk's LRU, usage and index.

        Replaces a stale entry (the file was deleted externally) instead
        of double-charging it.
        """
        self._key_disk[key] = disk
        lru = self._disk_lru[disk]
        if key in lru:
            old_size, _owned = lru[key]
            self._disk_usage[disk] -= old_size
        lru[key] = (size, True)
        lru.move_to_end(key)
        self._disk_usage[disk] += size

    def _adopt(self, disk: int, key: ObjectKey, size: int) -> None:
        """Track a file found on disk that this process did not write.

        Both the index and the LRU entry are written (design: "index +
        LRU entry ``(size, owned=False)``"), so a dedup hit that never
        went through a lookup still leaves ``_key_disk`` and
        ``_disk_lru`` consistent.  A dedup hit on an already-tracked key
        only refreshes recency.
        """
        self._key_disk[key] = disk
        lru = self._disk_lru[disk]
        if key in lru:
            lru.move_to_end(key)
            return
        lru[key] = (size, False)
        self._disk_usage[disk] += size

    async def _evict_disk_if_over(self, disk: int) -> None:
        """Evict the disk's oldest entries until usage is at or under the
        per-disk cap (loop thread only)."""
        cap = self._per_disk_capacity_bytes
        if cap <= 0:
            return
        lru = self._disk_lru[disk]
        while self._disk_usage[disk] > cap and lru:
            key, (size, _owned) = lru.popitem(last=False)
            self._disk_usage[disk] -= size
            self._key_disk.pop(key, None)
            path = self._paths[disk] / encode_fs_filename(key)
            try:
                await aiofiles.os.unlink(path)
            except FileNotFoundError:
                pass
            except OSError:
                logger.exception(
                    "FSMultiL2Adapter failed to evict %s", path
                )
            self._notify_keys_deleted([key], [size])

    # ------------------------------------------------------------------
    # Internal helpers: lookup
    # ------------------------------------------------------------------

    async def _execute_lookup(
        self,
        keys: list[ObjectKey],
        task_id: L2TaskId,
    ) -> None:
        bitmap = Bitmap(len(keys))
        for i, key in enumerate(keys):
            if await self._key_exists(key):
                bitmap.set(i)

        with self._lock:
            self._completed_lookup_tasks[task_id] = bitmap
        self._lookup_efd.notify()

    async def _key_exists(self, key: ObjectKey) -> bool:
        """Index first, then a probe of every disk, back-filling the
        index on a hit (loop thread only)."""
        disk = self._key_disk.get(key)
        if disk is not None and await aiofiles.os.path.exists(
            self._final_path(disk, key)
        ):
            return True
        found = await self._probe_disks(key, skip=disk)
        if found is not None:
            self._key_disk[key] = found
            return True
        return False

    async def _probe_disks(self, key: ObjectKey, skip: int | None) -> int | None:
        """Check every disk (except *skip*) for the key's file."""
        for disk in range(self._num_disks):
            if disk == skip:
                continue
            if await aiofiles.os.path.exists(self._final_path(disk, key)):
                return disk
        return None

    # ------------------------------------------------------------------
    # Internal helpers: load
    # ------------------------------------------------------------------

    async def _execute_load(
        self,
        keys: list[ObjectKey],
        objects: list[MemoryObj],
        task_id: L2TaskId,
    ) -> None:
        bitmap = Bitmap(len(keys))
        for i, key in enumerate(keys):
            try:
                dst_buf = objects[i].byte_array
                if await self._read_key(key, dst_buf):
                    bitmap.set(i)
                    # A successful load refreshes recency.
                    disk = self._key_disk.get(key)
                    if disk is not None:
                        lru = self._disk_lru[disk]
                        if key in lru:
                            lru.move_to_end(key)
            except Exception:
                logger.exception(
                    "FSMultiL2Adapter failed to load %s", key
                )
                continue

        loaded_keys = [keys[i] for i in bitmap.get_indices_list()]
        if loaded_keys:
            self._notify_keys_accessed(loaded_keys)

        with self._lock:
            self._completed_load_tasks[task_id] = bitmap
        self._load_efd.notify()

    async def _read_key(
        self, key: ObjectKey, dst_buf: bytearray | memoryview | bytes
    ) -> bool:
        """Read the key into *dst_buf*; ``False`` is a miss.

        The indexed disk is tried first; on ``FileNotFoundError`` or an
        incomplete read the remaining disks are probed (a file written by
        another process after our scan is found this way) and the index
        is back-filled on the hit.
        """
        expected = len(dst_buf)
        indexed = self._key_disk.get(key)
        candidates = [d for d in range(self._num_disks) if d != indexed]
        if indexed is not None:
            candidates.insert(0, indexed)

        for disk in candidates:
            try:
                async with aiofiles.open(self._final_path(disk, key), "rb") as f:
                    num_read = await _async_readinto_full(f, dst_buf)
            except FileNotFoundError:
                continue
            if num_read != expected:
                logger.warning(
                    "Incomplete read for %s on disk %d: expected %d, got %d",
                    encode_fs_filename(key),
                    disk,
                    expected,
                    num_read,
                )
                continue
            self._key_disk[key] = disk
            return True
        return False

    # ------------------------------------------------------------------
    # Internal helpers: delete
    # ------------------------------------------------------------------

    async def _execute_delete(
        self, keys: list[ObjectKey]
    ) -> tuple[list[ObjectKey], list[int]]:
        """Unlink the key's file on every disk; return keys + sizes."""
        deleted_keys: list[ObjectKey] = []
        deleted_sizes: list[int] = []
        for key in keys:
            name = encode_fs_filename(key)
            for disk in range(self._num_disks):
                path = self._paths[disk] / name
                try:
                    size = (await aiofiles.os.stat(path)).st_size
                    await aiofiles.os.unlink(path)
                except FileNotFoundError:
                    continue
                except Exception:
                    logger.exception(
                        "FSMultiL2Adapter failed to delete %s", path
                    )
                    continue
                lru = self._disk_lru[disk]
                if key in lru:
                    entry_size, _owned = lru.pop(key)
                    self._disk_usage[disk] -= entry_size
                self._key_disk.pop(key, None)
                deleted_keys.append(key)
                deleted_sizes.append(size)
        return deleted_keys, deleted_sizes

    # ------------------------------------------------------------------
    # Internal helpers: loop plumbing
    # ------------------------------------------------------------------

    def _run_event_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _get_next_task_id(self) -> L2TaskId:
        """Must be called under ``_lock``."""
        tid = self._next_task_id
        self._next_task_id += 1
        return tid


# Self-register config type and adapter factory
register_l2_adapter_type("fs_multi", FSMultiL2AdapterConfig)


def _create_fs_multi_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: "L1MemoryDesc | None" = None,
) -> L2AdapterInterface:
    """Create an FSMultiL2Adapter from config."""
    return FSMultiL2Adapter(config)  # type: ignore[arg-type]


register_l2_adapter_factory("fs_multi", _create_fs_multi_adapter)
