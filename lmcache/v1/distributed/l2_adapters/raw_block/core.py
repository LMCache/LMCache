# SPDX-License-Identifier: Apache-2.0

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any, Optional
import ctypes
import json
import struct
import threading
import time
import zlib

# Third Party
import msgspec
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.l2_adapters.raw_block.io_engine import (
    DEFAULT_IOURING_QUEUE_DEPTH,
    IoUringBlockIOConfig,
    PlacementId,
    PosixBlockIOConfig,
    RawBlockIO,
    RawBlockIOConfig,
    SpdkBlockIOConfig,
    make_raw_block_io,
    normalize_raw_block_io_engine,
    normalize_raw_block_placement_ids,
)
from lmcache.v1.distributed.l2_adapters.raw_block.key_codec import (
    RawBlockKeySpec,
    object_key_slot_identity,
)
from lmcache.v1.distributed.utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    TORCH_DTYPE_TO_STR_DTYPE,
    DiskCacheMetadata,
)
from lmcache.v1.memory_management import MemoryFormat, MemoryObj

logger = init_logger(__name__)


_DEFAULT_META_MAGIC = b"LMCIDX01"
_DEFAULT_META_VERSION = 1
_META_HEADER_STRUCT = struct.Struct("<8sIQQI")
_MAX_PUT_MANY_BATCH_KEYS = 64
_MAX_FIXED_BUFFER_REGION_BYTES = 1 << 30

# Slot-header validation issues many small synchronous read calls during
# blocking-engine restart recovery (max_batch_size == 1). Use a conservative
# reader count to expose device parallelism without relying on high thread
# counts; batching engines use the batched read path instead.
DEFAULT_RECOVERY_READ_THREADS = 8
# Warn once when a checkpoint payload uses this share of one metadata copy.
_META_USAGE_WARN_RATIO = 0.8


def round_up(x: int, align: int) -> int:
    """Round a value up to the nearest alignment boundary.

    Args:
        x: Value to align.
        align: Positive alignment in bytes.

    Returns:
        ``x`` rounded up to a multiple of ``align``.
    """
    return ((x + align - 1) // align) * align


def _allocation_span_bytes(memory_obj: MemoryObj) -> int:
    """Return how many bytes the object's allocation spans from its data start.

    Args:
        memory_obj: Memory object whose tensor starts at its data pointer.

    Returns:
        The smaller of the backing tensor size and the physical size, or 0 when
        the object has no local tensor.
    """
    tensor = memory_obj.raw_tensor
    if tensor is None:
        return 0
    return min(tensor.nbytes, memory_obj.get_physical_size())


@dataclass(frozen=True)
class RawBlockCoreConfig:
    """Configuration for RawBlockCore device layout, I/O, and checkpoints."""

    device_path: str
    capacity_bytes: int
    block_align: int
    header_bytes: int
    slot_bytes: int
    use_odirect: bool
    enable_zero_copy: bool
    meta_total_bytes: int
    meta_magic: bytes
    meta_version: int
    meta_checkpoint_interval_sec: int
    meta_idle_quiet_ms: int
    meta_enable_periodic: bool
    meta_verify_on_load: bool
    max_data_transfer_size: int = 0
    load_checkpoint_on_init: bool = True
    io_engine: str = "posix"
    iouring_queue_depth: int = DEFAULT_IOURING_QUEUE_DEPTH
    use_uring_cmd: bool = False
    meta_checkpoint_placement_id: PlacementId = None
    fdp_slot_affinity_enabled: bool = False

    # SPDK-specific configuration (consumed when io_engine="spdk")
    spdk_transport_type: str = "tcp"  # "pcie" for local NVMe, "tcp" for NVMe-oF
    spdk_target_ip: str = "127.0.0.1"  # For PCIe: device address (e.g., "0000:01:00.0")
    spdk_target_port: str = "4420"
    spdk_target_nqn: str = "nqn.2016-06.io.spdk:cnode1"
    spdk_core_mask: str = ""  # Hex core mask for SPDK (e.g., "0x3f" for cores 0-5)
    spdk_mem_size_mb: int = 4096  # MB for SPDK hugepage memory allocation


@dataclass
class _Entry:
    offset: int
    size: int
    meta: DiskCacheMetadata


class _CheckpointEntry(msgspec.Struct, gc=False):
    """A version-1 JSON record with only acyclic metadata fields."""

    offset: int
    size: int
    shape: torch.Size | None
    dtype: str | None
    fmt: str | None
    cached_positions: list[Any] | None


@dataclass
class _Inflight:
    offset: int
    meta: DiskCacheMetadata
    canceled: bool = False


@dataclass(frozen=True)
class RawBlockPutManyResult:
    """Result of a RawBlockCore batched write."""

    results: list[bool]
    stored_keys: list[str]


@dataclass(frozen=True)
class RawBlockDeleteManyResult:
    """Per-key outcome of a RawBlockCore batched delete.

    ``deleted[i]`` keeps the historical ``delete_many`` meaning: true when the
    key was removed from the index or an in-flight first store was canceled.
    ``removed_from_index[i]`` is true only when a committed index entry left
    the index under the core lock. An in-flight first store has never been
    charged, so adapters must subtract slot bytes only for the latter.
    """

    deleted: list[bool]
    removed_from_index: list[bool]


class RawBlockCore:
    """
    Raw-block storage engine for the distributed L2 path.

    This class owns the raw-device I/O path, slot allocation, checkpoint/recovery,
    and lock refcounts that protect slots from deletion while in use.
    """

    def __init__(self, config: RawBlockCoreConfig):
        """Initialize the raw-block storage engine.

        Args:
            config: Raw-block device, layout, I/O, and checkpoint settings.

        Raises:
            ValueError: If the supplied configuration is invalid.
            RuntimeError: If the raw device cannot be opened or the computed
                layout cannot fit metadata and at least one data slot.

        Notes:
            If initialization opens the device and a later recovery step fails,
            the partially opened resources are closed before the exception is
            re-raised.
        """
        self.device_path = config.device_path
        self.capacity_bytes = int(config.capacity_bytes)
        self.block_align = int(config.block_align)
        self.header_bytes = int(config.header_bytes)
        self.slot_bytes = int(config.slot_bytes)
        self.use_odirect = bool(config.use_odirect)
        self.enable_zero_copy = bool(config.enable_zero_copy)

        self.meta_total_bytes = int(config.meta_total_bytes)
        self.meta_magic = bytes(config.meta_magic)
        self.meta_version = int(config.meta_version)
        self.meta_checkpoint_interval_sec = int(config.meta_checkpoint_interval_sec)
        self.meta_idle_quiet_ms = int(config.meta_idle_quiet_ms)
        self.meta_enable_periodic = bool(config.meta_enable_periodic)
        self.load_checkpoint_on_init = bool(config.load_checkpoint_on_init)
        self.meta_verify_on_load = bool(config.meta_verify_on_load)
        self.io_engine = normalize_raw_block_io_engine(config.io_engine)
        self.use_uring_cmd = bool(config.use_uring_cmd)
        self.fdp_slot_affinity_enabled = bool(config.fdp_slot_affinity_enabled)

        # SPDK-specific configuration (consumed when io_engine="spdk")
        self.spdk_transport_type = str(config.spdk_transport_type)
        self.spdk_target_ip = str(config.spdk_target_ip)
        self.spdk_target_port = str(config.spdk_target_port)
        self.spdk_target_nqn = str(config.spdk_target_nqn)
        self.spdk_core_mask = str(config.spdk_core_mask)
        self.spdk_mem_size_mb = int(config.spdk_mem_size_mb)

        self.meta_checkpoint_placement_id = normalize_raw_block_placement_ids(
            [config.meta_checkpoint_placement_id],
            1,
            field_name="meta_checkpoint_placement_id",
        )[0]
        if self.meta_checkpoint_placement_id is not None and (
            self.io_engine != "io_uring" or not self.use_uring_cmd
        ):
            raise ValueError(
                "meta_checkpoint_placement_id requires "
                "io_engine='io_uring' and use_uring_cmd=true"
            )
        self._recovery_read_threads = DEFAULT_RECOVERY_READ_THREADS
        if self.block_align <= 0 or (self.block_align & (self.block_align - 1)) != 0:
            raise ValueError(
                f"block_align must be a power of 2, got {self.block_align}"
            )
        if self.header_bytes < 24:
            raise ValueError("header_bytes must be >= 24")
        if self.header_bytes % self.block_align != 0:
            raise ValueError("header_bytes must be a multiple of block_align")
        if self.slot_bytes < self.header_bytes + 1:
            raise ValueError("slot_bytes must be >= header_bytes + 1")
        if self.slot_bytes % self.block_align != 0:
            raise ValueError("slot_bytes must be a multiple of block_align")
        if self.meta_total_bytes <= self.block_align:
            raise ValueError("meta_total_bytes must provide room for metadata header")
        if self.meta_total_bytes % self.block_align != 0:
            raise ValueError("meta_total_bytes must be a multiple of block_align")
        if len(self.meta_magic) != 8:
            raise ValueError("meta_magic must be exactly 8 bytes")
        if self.meta_version <= 0:
            raise ValueError("meta_version must be > 0")

        try:
            self.meta_magic_text = self.meta_magic.decode("ascii")
        except UnicodeDecodeError as e:
            raise ValueError("meta_magic must be ASCII bytes") from e

        self._meta_copy_count: int = 2
        self._meta_container_bytes: int = (
            (self.meta_total_bytes // self._meta_copy_count) // self.block_align
        ) * self.block_align
        if self._meta_container_bytes <= self.block_align:
            raise ValueError(
                "meta_total_bytes must provide room for at least two metadata copies"
            )

        self._lock = threading.Lock()
        self._index: dict[str, _Entry] = {}
        self._lock_refcnt: dict[str, int] = {}
        self._inflight: dict[str, _Inflight] = {}

        self._next_slot: int = 0
        self._quarantined_slots: set[int] = set()
        self._last_payload_uecc: str | None = None
        self._free_slots: dict[int, None] = {}
        self._free_slots_by_placement_id: dict[int, dict[int, None]] = {}
        self._slot_placement_ids: dict[int, int] = {}
        self._fdp_slot_affinity_hit_count: int = 0
        self._fdp_slot_affinity_fallback_count: int = 0
        self._max_slots: int = 0
        self._effective_capacity_bytes: int = 0
        self._data_base_offset: int = 0

        self._io_engine: Optional[RawBlockIO] = None
        self._closed = False
        self._worker_error_logged: bool = False

        self._meta_seq: int = 0
        self._meta_usage_warned = False
        # Checkpoints skipped because the payload did not fit in one metadata
        # copy, for report_status().
        self._meta_checkpoint_skipped_count = 0
        self._meta_dirty_total: int = 0
        self._meta_persisted: int = 0
        self._inflight_io_count: int = 0
        self._last_io_ts: float = time.monotonic()
        # Start of the wait for the next checkpoint: the last checkpoint's
        # snapshot, or when unpersisted metadata was first seen after a quiet
        # period.
        self._meta_dirty_since: Optional[float] = None
        self._meta_stop_evt = threading.Event()
        self._meta_thread: Optional[threading.Thread] = None

        self._io_engine = make_raw_block_io(
            self._build_io_engine_config(config),
        )
        self.use_odirect = self._io_engine.use_odirect
        self.max_data_transfer_size = self._io_engine.max_data_transfer_size

        try:
            self._ensure_capacity_and_layout()
            if self.load_checkpoint_on_init:
                self._load_checkpoint_from_device()
            else:
                logger.info("RawBlockCore: skipping on-device metadata checkpoint load")

            if self.meta_enable_periodic:
                self._meta_thread = threading.Thread(
                    target=self._checkpoint_loop,
                    daemon=True,
                    name="raw-block-core-checkpoint",
                )
                self._meta_thread.start()
        except Exception:
            self._cleanup_after_init_failure()
            raise

    def _build_io_engine_config(self, config: RawBlockCoreConfig) -> RawBlockIOConfig:
        """Assemble the normalized config for the configured I/O engine.

        Args:
            config: The raw-block core configuration whose I/O fields describe
                the target engine.

        Returns:
            A ``PosixBlockIOConfig`` for ``io_engine='posix'``, an
            ``IoUringBlockIOConfig`` for ``io_engine='io_uring'``, or an
            ``SpdkBlockIOConfig`` for ``io_engine='spdk'``.
        """
        if self.io_engine == "posix":
            return PosixBlockIOConfig(
                device_path=self.device_path,
                block_align=self.block_align,
                io_engine=self.io_engine,
                use_odirect=self.use_odirect,
            )
        if self.io_engine == "spdk":
            # SPDK manages the NVMe connection directly, so no host device path
            # is required; the transport/device fields live on the core config.
            return SpdkBlockIOConfig(
                device_path="",
                block_align=self.block_align,
                io_engine=self.io_engine,
                transport_type=config.spdk_transport_type,
                target_ip=config.spdk_target_ip,
                target_port=config.spdk_target_port,
                target_nqn=config.spdk_target_nqn,
                core_mask=config.spdk_core_mask,
                mem_size_mb=config.spdk_mem_size_mb,
                header_bytes=self.header_bytes,
            )
        return IoUringBlockIOConfig(
            device_path=self.device_path,
            block_align=self.block_align,
            io_engine=self.io_engine,
            use_odirect=self.use_odirect,
            use_uring_cmd=self.use_uring_cmd,
            iouring_queue_depth=config.iouring_queue_depth,
            max_data_transfer_size=config.max_data_transfer_size,
        )

    @property
    def _requires_transfer_alignment(self) -> bool:
        """Return whether I/O transfers require block alignment.

        Returns:
            True when transfers must be aligned to ``self.block_align``.
            This is required for O_DIRECT I/O and for io_uring_cmd operations.
        """
        return self.use_odirect or self.use_uring_cmd

    def fetch_fdp_status(self) -> list[tuple[int, int]]:
        """Fetch NVMe FDP placement/RUH status from the raw device.

        Returns:
            List of ``(placement_id, ruh_id)`` tuples.

        Raises:
            RuntimeError: If the raw device binding or target device cannot
                provide FDP status.
        """
        assert self._io_engine is not None
        return self._io_engine.fetch_fdp_status()

    def register_io_buffers_from_allocator(self, memory_allocator: Any) -> None:
        """Register allocator pages for zero-copy I/O when the allocator exposes them.

        Args:
            memory_allocator: Local CPU allocator that may expose
                ``get_paged_buffers()``.

        Raises:
            Exception: Propagates Rust registration errors after logging.
        """
        assert self._io_engine is not None
        if not self._io_engine.supports_buffer_registration():
            return
        paged_buffers = getattr(memory_allocator, "get_paged_buffers", None)
        if not callable(paged_buffers):
            logger.warning(
                "RawBlockCore: allocator does not expose paged buffers; "
                "zero-copy I/O is disabled"
            )
            return
        buffers = paged_buffers()
        if not buffers:
            logger.warning(
                "RawBlockCore: allocator returned no paged buffers; "
                "zero-copy I/O is disabled"
            )
            return
        buffer_ptrs = [buf.data_ptr() for buf in buffers]
        buffer_sizes = [buf.numel() * buf.element_size() for buf in buffers]
        self._io_engine.register_io_buffers(buffer_ptrs, buffer_sizes)
        logger.info(
            "RawBlockCore: registered %d paged buffers for zero-copy I/O",
            len(buffers),
        )

    def register_io_buffer_range(self, ptr: int, size: int) -> None:
        """Register one stable memory range for zero-copy I/O.

        Args:
            ptr: Base address of the stable memory range.
            size: Size of the stable memory range in bytes.

        Raises:
            ValueError: If ``ptr`` or ``size`` is not positive.
            Exception: Propagates errors from the Rust registration API.

        Notes:
            The range is divided into regions no larger than 1 GiB, which is
            the maximum size supported for one registered buffer.
        """
        assert self._io_engine is not None
        if not self._io_engine.supports_buffer_registration():
            return

        ptr = int(ptr)
        size = int(size)
        if ptr <= 0:
            raise ValueError("fixed-buffer range pointer must be > 0")
        if size <= 0:
            raise ValueError("fixed-buffer range size must be > 0")

        buffer_ptrs: list[int] = []
        buffer_sizes: list[int] = []
        next_ptr = ptr
        remaining = size
        while remaining > 0:
            region_size = min(remaining, _MAX_FIXED_BUFFER_REGION_BYTES)
            buffer_ptrs.append(next_ptr)
            buffer_sizes.append(region_size)
            next_ptr += region_size
            remaining -= region_size

        self._io_engine.register_io_buffers(buffer_ptrs, buffer_sizes)
        logger.info(
            "RawBlockCore: registered %d regions covering %d bytes for zero-copy I/O",
            len(buffer_ptrs),
            size,
        )

    def contains_key(self, encoded_key: str, *, lock: bool = False) -> bool:
        """Return whether one encoded key is present in the raw-block index.

        Args:
            encoded_key: Encoded raw-block key string.
            lock: If true, increment the key's L2 lock refcount on hit.

        Returns:
            True when the key is indexed and available for load.
        """
        return self.exists_many([encoded_key], lock=lock)[0]

    def exists_inflight(self, encoded_key: str) -> bool:
        """Return whether a key currently has an in-flight write.

        Args:
            encoded_key: Encoded raw-block key string.

        Returns:
            True when the key is being written but not committed yet.
        """
        with self._lock:
            return encoded_key in self._inflight

    def get_metadata_many(
        self, encoded_keys: Sequence[str]
    ) -> list[DiskCacheMetadata | None]:
        """Return metadata for encoded keys without loading payload bytes.

        Args:
            encoded_keys: Ordered encoded raw-block keys to inspect.

        Returns:
            A metadata-or-None list aligned with ``encoded_keys``.
        """
        with self._lock:
            metas: list[DiskCacheMetadata | None] = []
            for encoded_key in encoded_keys:
                entry = self._index.get(encoded_key)
                metas.append(entry.meta if entry is not None else None)
            return metas

    def get_metadata_prefix(
        self,
        encoded_keys: Sequence[str],
        *,
        lock: bool = False,
        skip_locked: set[str] | None = None,
    ) -> list[DiskCacheMetadata]:
        """Return leading-hit metadata and optionally lock those entries.

        Args:
            encoded_keys: Ordered encoded raw-block keys to inspect.
            lock: If true, increment L2 lock refcounts for every returned
                metadata entry while holding the index lock.
            skip_locked: Encoded keys that are already protected by the caller
                and should not receive an additional lock refcount.

        Returns:
            Metadata for the contiguous leading hit prefix. The returned list
            stops at the first missing key. A terminal worker failure returns
            an empty list without locking entries.
        """
        assert self._io_engine is not None
        worker_error = self._io_engine.worker_error()
        if worker_error is not None:
            self._log_worker_error_once(worker_error)
            return []
        with self._lock:
            metas: list[DiskCacheMetadata] = []
            for encoded_key in encoded_keys:
                entry = self._index.get(encoded_key)
                if entry is None:
                    break
                metas.append(entry.meta)
                if lock and (skip_locked is None or encoded_key not in skip_locked):
                    self._lock_refcnt[encoded_key] = (
                        self._lock_refcnt.get(encoded_key, 0) + 1
                    )
            return metas

    def first_encoded_key(self) -> str | None:
        """Return one indexed encoded key for diagnostics.

        Returns:
            The first indexed key according to dictionary iteration order, or
            None if the recovered/indexed metadata is empty.
        """
        with self._lock:
            return next(iter(self._index), None)

    def lock_refcount(self, encoded_key: str) -> int:
        """Return the L2 lock refcount for an encoded key.

        Args:
            encoded_key: Encoded raw-block key string.

        Returns:
            Current lock refcount, or zero when the key is unlocked or absent.
        """
        with self._lock:
            return int(self._lock_refcnt.get(encoded_key, 0))

    def inflight_io_count(self) -> int:
        """Return the number of currently active raw-device I/O operations."""
        with self._lock:
            return int(self._inflight_io_count)

    def indexed_key_count(self) -> int:
        """Return the number of entries currently present in the key index."""
        with self._lock:
            return len(self._index)

    def snapshot_indexed_keys(self) -> list[str]:
        """Return a detached snapshot of encoded keys currently in the index."""
        with self._lock:
            return list(self._index.keys())

    def entry_offset(self, encoded_key: str) -> int | None:
        """Return the raw-device slot offset for an indexed key.

        Args:
            encoded_key: Encoded raw-block key string.

        Returns:
            Slot offset in bytes, or None when the key is not indexed.
        """
        with self._lock:
            entry = self._index.get(encoded_key)
            return None if entry is None else int(entry.offset)

    def metadata_container_offsets(self) -> list[int]:
        """Return checkpoint metadata container offsets in bytes."""
        return self._meta_container_offsets()

    def data_base_offset(self) -> int:
        """Return the byte offset where raw-block data slots begin."""
        return int(self._data_base_offset)

    def put_many(
        self,
        keys: Sequence[RawBlockKeySpec],
        objs: Sequence[MemoryObj],
        placement_ids: Sequence[PlacementId] | None = None,
    ) -> RawBlockPutManyResult:
        """Persist a batch of memory objects into raw-block slots.

        With a batching engine (``max_batch_size > 1``) and more than one key,
        writes are submitted in batches and failure is no longer independent per
        key: a device write failure rolls back every key submitted in the same
        batch. Batches are bounded, so a request larger than one batch can leave
        earlier batches committed while a later one rolls back.

        With ``io_engine='io_uring'`` and zero-copy enabled, a payload that is
        not block-aligned is written straight from its allocation: the padding
        after the logical payload, up to the next block boundary, is zeroed in
        place. The logical payload is unchanged.

        Args:
            keys: Ordered raw-block key specs corresponding to ``objs``.
            objs: Memory objects whose byte buffers should be written.
            placement_ids: Optional per-key FDP placement identifiers for
                raw-block writes. ``None`` omits the directive; explicit identifier
                0 is rejected because default writes already use that mapping.

        Returns:
            Per-key success results and newly stored encoded keys. A key is
            reported as failed when no free raw-block slot is available or when
            its payload does not fit a slot. Slot reclamation is owned by the
            adapter/controller calling ``delete_many``.

        Raises:
            ValueError: If either sequence is empty, sequence lengths do not
                match, or a placement identifier is 0.
            RuntimeError: If the native io_uring worker has permanently failed.
        """
        if not keys or not objs:
            raise ValueError("keys and objs must be non-empty")
        if len(keys) != len(objs):
            raise ValueError("keys and objs must have the same length")
        per_key_placement_ids = normalize_raw_block_placement_ids(
            placement_ids,
            len(keys),
            field_name="placement_ids",
        )
        self.raise_if_failed()

        assert self._io_engine is not None
        if self._io_engine.max_batch_size > 1 and len(keys) > 1:
            return self._put_many_batch_io(keys, objs, per_key_placement_ids)

        results = [False] * len(keys)
        stored_keys: list[str] = []

        for i, (key, obj) in enumerate(zip(keys, objs, strict=False)):
            placement_id = per_key_placement_ids[i]
            if self._closed:
                break

            with self._lock:
                if key.encoded in self._index:
                    results[i] = True
                    continue
                if key.encoded in self._inflight:
                    continue

                try:
                    offset = self._allocate_slot_locked(placement_id)
                except RuntimeError:
                    logger.warning(
                        "RawBlockCore: no free slot available for key %s",
                        key.encoded,
                    )
                    continue

                meta = DiskCacheMetadata(
                    path=f"{self.device_path}@{offset}",
                    size=len(obj.byte_array),
                    shape=obj.metadata.shape,
                    dtype=obj.metadata.dtype,
                    cached_positions=obj.metadata.cached_positions,
                    fmt=obj.metadata.fmt,
                    pin_count=0,
                )
                self._inflight[key.encoded] = _Inflight(offset=offset, meta=meta)

            success = self._write_one(key, obj, offset, placement_id=placement_id)

            with self._lock:
                inflight = self._inflight.pop(key.encoded, None)
                if inflight is None:
                    results[i] = False
                    continue
                if inflight.canceled or not success:
                    self._append_free_slot_locked(
                        self._offset_to_slot(int(inflight.offset))
                    )
                    self._meta_dirty_total += 1
                    results[i] = False
                    continue

                self._index[key.encoded] = _Entry(
                    offset=inflight.offset,
                    size=inflight.meta.size,
                    meta=inflight.meta,
                )
                self._meta_dirty_total += 1
                results[i] = True
                stored_keys.append(key.encoded)

        return RawBlockPutManyResult(
            results=results,
            stored_keys=stored_keys,
        )

    def exists_many(
        self,
        encoded_keys: Sequence[str],
        *,
        lock: bool = False,
    ) -> list[bool]:
        """Return a full hit bitmap as booleans for encoded keys.

        Args:
            encoded_keys: Ordered encoded raw-block keys to check.
            lock: If true, increment L2 lock refcounts for every hit.

        Returns:
            A list of booleans aligned with ``encoded_keys``. A permanently
            failed io_uring worker reports all misses without
            locking keys.
        """
        worker_error = self._worker_error()
        if worker_error is not None:
            self._log_worker_error_once(worker_error)
            return [False] * len(encoded_keys)
        results: list[bool] = []
        with self._lock:
            for encoded_key in encoded_keys:
                found = encoded_key in self._index
                results.append(found)
                if found and lock:
                    self._lock_refcnt[encoded_key] = (
                        self._lock_refcnt.get(encoded_key, 0) + 1
                    )
        return results

    def load_many_into(
        self,
        encoded_keys: Sequence[str],
        objs: Sequence[MemoryObj],
        *,
        on_quarantine: Callable[[list[str]], None] | None = None,
    ) -> list[bool]:
        """Load raw-block payloads into caller-provided memory objects.

        With zero-copy enabled, a read may fill the destination up to the
        block-aligned end of the stored payload, including allocation padding
        beyond the logical destination.

        Args:
            encoded_keys: Ordered encoded raw-block keys to load.
            objs: Destination memory objects. Buffers must remain valid until
                this method returns. A destination whose size differs from its
                stored payload is reported as an unsuccessful load.
            on_quarantine: Called after retiring payload slots, with the encoded
                keys removed from the index, outside the core lock.

        Returns:
            A list of per-key load success booleans aligned with
            ``encoded_keys``. A confirmed passthrough payload UECC removes its
            slot for this open handle. Other successfully loaded keys remain
            hits. A terminal worker failure reports all misses.

        Raises:
            ValueError: If either sequence is empty or the sequence lengths do
                not match.
        """
        if not encoded_keys or not objs:
            raise ValueError("encoded_keys and objs must be non-empty")
        if len(encoded_keys) != len(objs):
            raise ValueError("encoded_keys and objs must have the same length")
        assert self._io_engine is not None
        worker_error = self._io_engine.worker_error()
        if worker_error is not None:
            self._log_worker_error_once(worker_error)
            return [False] * len(encoded_keys)

        with self._lock:
            items = [
                (encoded_key, self._index.get(encoded_key))
                for encoded_key in encoded_keys
            ]
            self._inflight_io_count += 1

        results = [False] * len(encoded_keys)
        try:
            read_indices: list[int] = []
            read_offsets: list[int] = []
            read_buffers: list[Any] = []
            read_payload_lens: list[int] = []
            read_total_lens: list[int] = []

            for i, (encoded_key, entry) in enumerate(items):
                if entry is None:
                    continue
                try:
                    payload_len = int(entry.size)
                    total_len = (
                        round_up(payload_len, self.block_align)
                        if self._requires_transfer_alignment
                        else payload_len
                    )
                    buf = memoryview(objs[i].byte_array)
                    try:
                        buf = buf.cast("B")
                    except Exception:
                        pass
                    # Exact match: upper-bound serde estimates are unsupported here.
                    if len(buf) != payload_len:
                        raise ValueError(
                            f"destination buffer size {len(buf)} does not match "
                            f"stored payload {payload_len}"
                        )

                    direct_view = self._build_direct_odirect_view(
                        memory_obj=objs[i],
                        payload_len=payload_len,
                        total_len=total_len,
                        buffer_len=len(buf),
                        zero_tail=False,
                    )
                    if direct_view is not None:
                        read_buffer = direct_view
                        read_payload_len = (
                            total_len if len(direct_view) >= total_len else payload_len
                        )
                    else:
                        read_buffer = buf
                        read_payload_len = payload_len

                    read_indices.append(i)
                    read_offsets.append(entry.offset + self.header_bytes)
                    read_buffers.append(read_buffer)
                    read_payload_lens.append(read_payload_len)
                    read_total_lens.append(total_len)
                except Exception as e:
                    logger.error("RawBlockCore load failed for %s: %s", encoded_key, e)

            if read_indices:
                unrecovered_reads: dict[int, str] = {}
                try:
                    io_results = self._io_engine.read_buffers(
                        read_offsets,
                        read_buffers,
                        read_payload_lens,
                        read_total_lens,
                        unrecovered_reads=unrecovered_reads,
                    )
                except Exception as e:
                    logger.error("RawBlockCore batched load failed: %s", e)
                    io_results = [False] * len(read_indices)

                if unrecovered_reads:
                    removed = []
                    with self._lock:
                        for read_idx, error in unrecovered_reads.items():
                            key, entry = items[read_indices[read_idx]]
                            assert entry is not None
                            removed.extend(
                                self._quarantine_slot_locked(key, entry, error)
                            )
                    if on_quarantine is not None:
                        on_quarantine(removed)

                worker_error = self._io_engine.worker_error()
                if worker_error is not None:
                    self._log_worker_error_once(worker_error)
                    return results

                with self._lock:
                    for item_idx, ok in zip(read_indices, io_results, strict=True):
                        key, entry = items[item_idx]
                        if ok and entry is not None and self._index.get(key) is entry:
                            objs[
                                item_idx
                            ].metadata.cached_positions = entry.meta.cached_positions
                            results[item_idx] = True
        finally:
            with self._lock:
                self._inflight_io_count -= 1
                self._last_io_ts = time.monotonic()
        return results

    def unlock_many(self, encoded_keys: Sequence[str]) -> None:
        """Release L2 lock references for encoded keys.

        Args:
            encoded_keys: Encoded raw-block keys whose lock refcounts should be
                decremented. Missing keys and underflow are treated as no-ops.
        """
        with self._lock:
            for encoded_key in encoded_keys:
                refcnt = self._lock_refcnt.get(encoded_key, 0)
                if refcnt <= 1:
                    self._lock_refcnt.pop(encoded_key, None)
                else:
                    self._lock_refcnt[encoded_key] = refcnt - 1

    def delete_many(
        self,
        encoded_keys: Sequence[str],
        *,
        force: bool = False,
    ) -> list[bool]:
        """Delete indexed keys and recycle their slots when allowed.

        Args:
            encoded_keys: Ordered encoded raw-block keys to delete.
            force: If true, delete locked keys as well. Normal MP eviction uses
                false so locked entries are preserved.

        Returns:
            A list of per-key deletion booleans aligned with ``encoded_keys``.
            True means the key left the index or an in-flight first store was
            canceled. Callers that charge bytes must use
            ``delete_many_result`` so they can tell those cases apart.
        """
        return list(self.delete_many_result(encoded_keys, force=force).deleted)

    def delete_many_result(
        self,
        encoded_keys: Sequence[str],
        *,
        force: bool = False,
    ) -> RawBlockDeleteManyResult:
        """Delete keys and report which committed index entries were removed.

        The index membership check runs under the core lock together with the
        delete, so a store that commits between a metadata read and the delete
        cannot be missed, and an in-flight first store is not treated as a
        charged removal.

        Args:
            encoded_keys: Ordered encoded raw-block keys to delete.
            force: If true, delete locked keys as well. Normal MP eviction uses
                false so locked entries are preserved.

        Returns:
            Per-key ``deleted`` flags with the same meaning as ``delete_many``,
            plus ``removed_from_index`` flags that are true only when a
            committed entry was removed from the index.
        """
        deleted: list[bool] = []
        removed_from_index: list[bool] = []
        with self._lock:
            for encoded_key in encoded_keys:
                locked = self._lock_refcnt.get(encoded_key, 0) > 0
                if locked and not force:
                    deleted.append(False)
                    removed_from_index.append(False)
                    continue

                removed_entry = self._index.pop(encoded_key, None)
                inflight = self._inflight.get(encoded_key)
                if inflight is not None:
                    inflight.canceled = True
                self._lock_refcnt.pop(encoded_key, None)
                left_index = removed_entry is not None
                if removed_entry is not None:
                    self._append_free_slot_locked(
                        self._offset_to_slot(int(removed_entry.offset))
                    )
                    self._meta_dirty_total += 1
                deleted.append(left_index or inflight is not None)
                removed_from_index.append(left_index)
        return RawBlockDeleteManyResult(
            deleted=deleted,
            removed_from_index=removed_from_index,
        )

    def usage(self) -> tuple[float, float]:
        """Return current raw-block slot usage fractions.

        Returns:
            ``(current_usage, projected_usage)``. Raw-block has no separate
            projected value, so both values are identical. ``(-1.0, -1.0)``
            indicates that usable capacity is unknown.
        """
        with self._lock:
            usable_capacity = (
                self._max_slots - len(self._quarantined_slots)
            ) * self.slot_bytes
            if usable_capacity <= 0:
                return (-1.0, -1.0)
            used_slots = len(self._index) + len(self._inflight)
            usage = (used_slots * self.slot_bytes) / usable_capacity
            return (usage, usage)

    def checkpoint_now(self) -> None:
        """Synchronously write a metadata checkpoint."""
        self._checkpoint_once(force=True)

    def apply_loaded_state(self, data: dict[str, Any]) -> bool:
        """Validate and apply a recovered metadata checkpoint payload.

        Args:
            data: Decoded checkpoint dictionary.

        Returns:
            True when the payload shape and layout match this core and all
            valid entries were applied. Invalid per-entry records are skipped.
        """
        return self._apply_loaded_state(data)

    def raise_if_failed(self) -> None:
        """Reject work after a terminal native io_uring submission failure.

        Raises:
            RuntimeError: Includes the worker's terminal error. Recoverable
                submission errors and ordinary per-request I/O failures do not
                mark the worker as failed.
        """
        assert self._io_engine is not None
        self._io_engine.raise_if_failed()

    def report_status(self) -> dict:
        """Return health, registration, layout, and in-flight status.

        Returns:
            Status dictionary with ``is_healthy=False`` after close or terminal
            worker failure, and the failure reason in ``worker_error`` when
            available. Fixed-buffer fields describe successful kernel
            registration. Inspecting status never opens a new native device.
        """
        with self._lock:
            assert self._io_engine is not None
            worker_error = self._worker_error()
            fixed_buffers_registered, fixed_buffer_registered_bytes = (
                self._io_engine.fixed_buffer_status()
            )
            return {
                "is_healthy": not self._closed and worker_error is None,
                "worker_error": worker_error,
                "type": "RawBlockCore",
                "device_path": self.device_path,
                "block_align": self.block_align,
                "header_bytes": self.header_bytes,
                "slot_bytes": self.slot_bytes,
                "meta_total_bytes": self.meta_total_bytes,
                "usable_capacity_bytes": (
                    self._max_slots - len(self._quarantined_slots)
                )
                * self.slot_bytes,
                "quarantined_slot_count": len(self._quarantined_slots),
                "last_payload_uecc": self._last_payload_uecc,
                "indexed_key_count": len(self._index),
                "inflight_key_count": len(self._inflight),
                "locked_key_count": sum(
                    1 for refcnt in self._lock_refcnt.values() if refcnt > 0
                ),
                "free_slot_count": len(self._free_slots),
                "next_slot": self._next_slot,
                "max_slots": self._max_slots,
                "metadata_seq": self._meta_seq,
                "metadata_dirty_total": self._meta_dirty_total,
                "metadata_persisted": self._meta_persisted,
                "metadata_checkpoint_skipped_count": (
                    self._meta_checkpoint_skipped_count
                ),
                "inflight_io_count": self._inflight_io_count,
                "use_odirect": self.use_odirect,
                "enable_zero_copy": self.enable_zero_copy,
                "fixed_buffers_registered": fixed_buffers_registered,
                "fixed_buffer_registered_bytes": fixed_buffer_registered_bytes,
                "io_engine": self.io_engine,
                "max_batch_size": self._io_engine.max_batch_size,
                "use_uring_cmd": self.use_uring_cmd,
                "fdp_slot_affinity_enabled": self.fdp_slot_affinity_enabled,
                "fdp_slot_affinity_hit_count": (self._fdp_slot_affinity_hit_count),
                "fdp_slot_affinity_fallback_count": (
                    self._fdp_slot_affinity_fallback_count
                ),
            }

    def close(self) -> None:
        """Stop checkpointing, write a final checkpoint, and close the device."""
        with self._lock:
            if self._closed:
                return
            self._closed = True

        self._meta_stop_evt.set()
        if self._meta_thread is not None:
            self._meta_thread.join(timeout=5)
            self._meta_thread = None

        try:
            self._checkpoint_once(force=True)
        except Exception as e:
            logger.warning("RawBlockCore final checkpoint failed: %s", e)

        assert self._io_engine is not None
        self._io_engine.close()

    def _worker_error(self) -> str | None:
        if self._closed:
            return None
        assert self._io_engine is not None
        return self._io_engine.worker_error()

    def _log_worker_error_once(self, worker_error: str) -> None:
        """Log the terminal worker error at ERROR the first time it is seen.

        After close, ``report_status()`` reports ``worker_error: None``, so
        this log line is what survives for operators. Called from the
        data paths that observe the error, not from status inspection.

        Args:
            worker_error: Terminal worker error observed by the data path.
        """
        if self._worker_error_logged:
            return
        with self._lock:
            if self._worker_error_logged:
                return
            self._worker_error_logged = True
        logger.error(
            "RawBlockCore terminal worker error on %s: %s",
            self.device_path,
            worker_error,
        )

    def _cleanup_after_init_failure(self) -> None:
        """Close resources that may have been opened before init failed."""
        self._meta_stop_evt.set()
        if self._meta_thread is not None:
            self._meta_thread.join(timeout=5)
            self._meta_thread = None
        assert self._io_engine is not None
        self._io_engine.close()
        self._closed = True

    def _build_direct_odirect_view(
        self,
        memory_obj: MemoryObj,
        payload_len: int,
        total_len: int,
        buffer_len: int,
        *,
        zero_tail: bool,
    ) -> Optional[memoryview]:
        """Build an aligned memoryview for direct block-aligned I/O when possible.

        With ``io_engine='io_uring'`` (regular or io_uring_cmd), the view of a
        padded payload extends into the object's physical allocation when that
        allocation covers ``total_len``, so the transfer needs no bounce
        buffer. ``[payload_len, total_len)`` is then zeroed in place when
        ``zero_tail`` is true; the logical payload is unchanged.

        Args:
            memory_obj: Memory object whose backing allocation may be aligned.
            payload_len: Logical payload length in bytes.
            total_len: I/O length after block-alignment padding.
            buffer_len: Logical buffer length exposed by the caller.
            zero_tail: Whether to zero any padded tail bytes before writing.

        Returns:
            A direct memoryview over the allocation, or None when the memory
            object is unsuitable for direct I/O.
        """
        if not self._requires_transfer_alignment or not self.enable_zero_copy:
            return None
        if self.use_uring_cmd and buffer_len >= total_len:
            # io_uring_cmd already submits a full-length logical buffer as is.
            return None

        ptr_val = getattr(memory_obj, "data_ptr", None)
        if callable(ptr_val):
            try:
                ptr_val = ptr_val()
            except Exception:
                ptr_val = None
        if ptr_val is None:
            return None
        if buffer_len <= 0:
            return None

        ptr = int(ptr_val)
        if ptr <= 0 or ptr % self.block_align != 0:
            return None
        if buffer_len < payload_len:
            return None
        # POSIX already writes the aligned prefix directly and pads only the
        # tail, so only io_uring gains from reaching into the allocation.
        if (
            buffer_len < total_len
            and self.io_engine == "io_uring"
            and _allocation_span_bytes(memory_obj) >= total_len
        ):
            buffer_len = total_len

        view_len = min(buffer_len, total_len)
        if view_len < payload_len:
            return None

        try:
            raw = (ctypes.c_ubyte * view_len).from_address(ptr)
            view = memoryview(raw)
            if zero_tail and total_len > payload_len and view_len >= total_len:
                ctypes.memset(ptr + payload_len, 0, total_len - payload_len)
            return view
        except Exception:
            return None

    def _payload_fits_slot(self, payload_len: int) -> bool:
        """Return whether a logical payload can fit in one raw-block slot."""
        payload_capacity = self.slot_bytes - self.header_bytes
        if payload_len > payload_capacity:
            return False
        if self._requires_transfer_alignment:
            return round_up(payload_len, self.block_align) <= payload_capacity
        return True

    def _prepare_write_payload(self, memory_obj: MemoryObj) -> tuple[Any, int, int]:
        """Prepare the payload buffer and lengths for a raw-block write.

        Args:
            memory_obj: Source object to persist.

        Returns:
            A tuple of ``(buffer, payload_len, total_len)`` where ``total_len``
            includes any O_DIRECT padding.

        Raises:
            RuntimeError: If the aligned payload would exceed slot capacity.
        """
        buf = memory_obj.byte_array
        if hasattr(buf, "cast"):
            buf = buf.cast("B")
        payload_len = len(memory_obj.byte_array)
        payload_capacity = self.slot_bytes - self.header_bytes
        if payload_len > payload_capacity:
            raise RuntimeError(
                f"RawBlockCore payload {payload_len} exceeds slot capacity "
                f"{payload_capacity}"
            )
        total_len = payload_len
        if self._requires_transfer_alignment:
            total_len = round_up(payload_len, self.block_align)
            if total_len > payload_capacity:
                raise RuntimeError(
                    f"Aligned payload {total_len} exceeds slot capacity "
                    f"{payload_capacity}"
                )
            # byte_array exposes only payload_len bytes. Without a direct view
            # covering total_len, the I/O engine bounces the payload and zeroes
            # [payload_len, total_len) in its own buffer.
            direct_view = self._build_direct_odirect_view(
                memory_obj=memory_obj,
                payload_len=payload_len,
                total_len=total_len,
                buffer_len=len(buf),
                zero_tail=True,
            )
            if direct_view is not None:
                buf = direct_view
        return buf, payload_len, total_len

    def _write_buffers(
        self,
        offsets: Sequence[int],
        buffers: Sequence[Any],
        payload_lens: Sequence[int],
        total_lens: Sequence[int],
        placement_ids: Sequence[PlacementId] | None = None,
    ) -> None:
        """Write one or more buffers through the configured Rust I/O path.

        Args:
            offsets: Device offsets for each write.
            buffers: Python buffers to write.
            payload_lens: Logical payload lengths for each buffer.
            total_lens: Physical I/O lengths for each buffer.
            placement_ids: Optional FDP placement identifiers for raw-block writes.
                ``None`` omits the directive; explicit identifier 0 is rejected.

        Raises:
            RuntimeError: If the requested io_uring mode is unavailable.
            Exception: Propagates Rust raw-device write errors.
        """
        assert self._io_engine is not None
        self._io_engine.write_buffers(
            offsets, buffers, payload_lens, total_lens, placement_ids
        )

    def _read_buffers(
        self,
        offsets: Sequence[int],
        buffers: Sequence[Any],
        payload_lens: Sequence[int],
        total_lens: Sequence[int],
    ) -> list[bool]:
        """Read one or more buffers through the configured Rust I/O path.

        Args:
            offsets: Device offsets for each read.
            buffers: Destination Python buffers.
            payload_lens: Logical payload lengths to expose to callers.
            total_lens: Physical I/O lengths for each read.

        Returns:
            A list of per-read success booleans aligned with ``offsets``. The
            returned list always has the same length as ``offsets``; completion
            count mismatches are reported as false entries.

        Raises:
            RuntimeError: If the requested io_uring mode is unavailable before
                reads are submitted.
        """
        assert self._io_engine is not None
        return self._io_engine.read_buffers(offsets, buffers, payload_lens, total_lens)

    def _write_one(
        self,
        key: RawBlockKeySpec,
        memory_obj: MemoryObj,
        offset: int,
        *,
        placement_id: PlacementId = None,
    ) -> bool:
        """Write one object header and payload into a raw-block slot.

        Args:
            key: Raw-block key spec with the slot-header identity.
            memory_obj: Source object to write.
            offset: Slot byte offset on the raw device.
            placement_id: FDP placement identifier for this raw-block write.
                ``None`` omits the directive; explicit identifier 0 is rejected.

        Returns:
            True when both header and payload writes complete; false otherwise.
        """
        assert self._io_engine is not None
        try:
            with self._io_engine.lease_buffer(self.header_bytes) as header_buf:
                self._encode_header_into_buffer(
                    header_buf, key.slot_identity, len(memory_obj.byte_array)
                )
                buf, payload_len, total_len = self._prepare_write_payload(memory_obj)
                hdr_total = (
                    round_up(self.header_bytes, self.block_align)
                    if self._requires_transfer_alignment
                    else self.header_bytes
                )

                with self._lock:
                    self._inflight_io_count += 1
                try:
                    # Keep each slot header on the same placement identifier
                    # as its payload; future policy can split them if needed.
                    self._write_buffers(
                        [offset, offset + self.header_bytes],
                        [header_buf, buf],
                        [hdr_total, payload_len],
                        [hdr_total, total_len],
                        [placement_id, placement_id],
                    )
                finally:
                    with self._lock:
                        self._inflight_io_count -= 1
                        self._last_io_ts = time.monotonic()
                return True
        except Exception as e:
            logger.error("RawBlockCore write failed for %s: %s", key.encoded, e)
            return False

    def _put_many_batch_io(
        self,
        keys: Sequence[RawBlockKeySpec],
        objs: Sequence[MemoryObj],
        placement_ids: Sequence[PlacementId],
    ) -> RawBlockPutManyResult:
        """Persist objects using bounded batch submissions.

        Large ``put_many`` calls are split into chunks so one caller cannot
        monopolize the RawBlockCore lock while planning slots, and so the
        transient memory a single batch holds stays bounded.

        Each key contributes at least two write entries (header + payload).
        The io_uring_cmd path splits those further by
        ``max_data_transfer_size``, so one chunk can expand to many more
        entries there. Alignment and padding are handled by the existing write
        paths, which may allocate bounce buffers retained until I/O completes.

        Args:
            keys: Ordered raw-block key specs corresponding to ``objs``.
            objs: Memory objects whose byte buffers should be written.
            placement_ids: Normalized per-key FDP placement identifiers, one
                entry per key. ``None`` entries omit the directive.

        Returns:
            Per-key success results aligned with ``keys`` and the list of
            encoded keys that were newly committed to the index.

        Raises:
            ValueError: If ``keys``, ``objs``, and ``placement_ids`` do not all
                have the same length.
        """
        if len(keys) <= _MAX_PUT_MANY_BATCH_KEYS:
            return self._put_many_batch_io_chunk(keys, objs, placement_ids)

        results = [False] * len(keys)
        stored_keys: list[str] = []
        first_occurrences: dict[str, int] = {}
        unique_plan: list[tuple[int, RawBlockKeySpec, MemoryObj, PlacementId]] = []
        duplicate_indices: list[tuple[int, int]] = []

        # Deduplicate before chunking so duplicates that cross chunk boundaries
        # still inherit the first occurrence result without being rewritten.
        for i, (key, obj, placement_id) in enumerate(
            zip(keys, objs, placement_ids, strict=True)
        ):
            first_index = first_occurrences.get(key.encoded)
            if first_index is not None:
                duplicate_indices.append((i, first_index))
                continue
            first_occurrences[key.encoded] = i
            unique_plan.append((i, key, obj, placement_id))

        chunk_size = _MAX_PUT_MANY_BATCH_KEYS
        for start in range(0, len(unique_plan), chunk_size):
            chunk = unique_plan[start : start + chunk_size]
            chunk_result = self._put_many_batch_io_chunk(
                [key for _, key, _, _ in chunk],
                [obj for _, _, obj, _ in chunk],
                [placement_id for _, _, _, placement_id in chunk],
            )
            for local_i, (global_i, _key, _obj, _placement_id) in enumerate(chunk):
                results[global_i] = chunk_result.results[local_i]
            stored_keys.extend(chunk_result.stored_keys)

        for duplicate_i, first_i in duplicate_indices:
            results[duplicate_i] = results[first_i]

        return RawBlockPutManyResult(results=results, stored_keys=stored_keys)

    def _put_many_batch_io_chunk(
        self,
        keys: Sequence[RawBlockKeySpec],
        objs: Sequence[MemoryObj],
        placement_ids: Sequence[PlacementId],
    ) -> RawBlockPutManyResult:
        """Persist one bounded chunk through a single ``_write_buffers`` call.

        Eligible new keys are submitted through one ``_write_buffers`` call so
        the io_uring path can submit those writes as one batch.

        Failures before submission are reported per key: already indexed keys
        report success without rewriting, duplicates of keys already reserved
        in this chunk share that key's final result, and keys with no free
        slot, payloads that cannot fit one slot, or buffer preparation errors
        fail individually.
        Once a combined device write is submitted, any write failure rolls back
        every submitted new key and commits none of them.

        Args:
            keys: Ordered raw-block key specs corresponding to ``objs``. Must be
                the same length as ``objs``.
            objs: Memory objects whose byte buffers should be written. Must be
                the same length as ``keys``.
            placement_ids: Normalized per-key FDP placement identifiers. Must be
                the same length as ``keys``. Each key's header and payload write
                inherit that key's identifier; ``None`` omits the directive.

        Returns:
            Per-key success results aligned with ``keys`` and the list of
            encoded keys that were newly committed to the index.

        Raises:
            ValueError: If ``keys``, ``objs``, and ``placement_ids`` do not all
                have the same length.
        """
        results = [False] * len(keys)
        stored_keys: list[str] = []
        write_plan: list[tuple[int, RawBlockKeySpec, MemoryObj, int, PlacementId]] = []
        planned_keys: set[str] = set()
        batch_duplicates: list[tuple[int, str]] = []

        # Reserve slots for eligible first-occurrence keys under the lock.
        with self._lock:
            for i, (key, obj, placement_id) in enumerate(
                zip(keys, objs, placement_ids, strict=True)
            ):
                if self._closed:
                    break
                encoded_key = key.encoded
                if encoded_key in self._index:
                    results[i] = True
                    continue
                if encoded_key in planned_keys:
                    batch_duplicates.append((i, encoded_key))
                    continue
                if encoded_key in self._inflight:
                    continue
                payload_len = len(obj.byte_array)
                if not self._payload_fits_slot(payload_len):
                    logger.warning(
                        "RawBlockCore: payload for key %s does not fit slot",
                        encoded_key,
                    )
                    continue
                try:
                    offset = self._allocate_slot_locked(placement_id)
                except RuntimeError:
                    logger.warning(
                        "RawBlockCore: no free slot available for key %s",
                        key.encoded,
                    )
                    continue
                meta = DiskCacheMetadata(
                    path=f"{self.device_path}@{offset}",
                    size=payload_len,
                    shape=obj.metadata.shape,
                    dtype=obj.metadata.dtype,
                    cached_positions=obj.metadata.cached_positions,
                    fmt=obj.metadata.fmt,
                    pin_count=0,
                )
                self._inflight[encoded_key] = _Inflight(offset=offset, meta=meta)
                planned_keys.add(encoded_key)
                write_plan.append((i, key, obj, offset, placement_id))

        if not write_plan:
            return RawBlockPutManyResult(results=results, stored_keys=stored_keys)

        # Build header/payload write entries outside the lock. Preparation
        # failures happen before device submission and are isolated per key.
        assert self._io_engine is not None
        offsets: list[int] = []
        buffers: list[Any] = []
        payload_lens: list[int] = []
        total_lens: list[int] = []
        write_placement_ids: list[PlacementId] = []
        prepared_plan: list[tuple[int, RawBlockKeySpec, MemoryObj, int]] = []
        write_succeeded = True
        with ExitStack() as released_buffers:
            for i, key, obj, offset, placement_id in write_plan:
                try:
                    header_buf = released_buffers.enter_context(
                        self._io_engine.lease_buffer(self.header_bytes)
                    )
                    self._encode_header_into_buffer(
                        header_buf, key.slot_identity, len(obj.byte_array)
                    )
                    hdr_total = (
                        round_up(self.header_bytes, self.block_align)
                        if self._requires_transfer_alignment
                        else self.header_bytes
                    )
                    buf, payload_len, total_len = self._prepare_write_payload(obj)
                except Exception as e:
                    logger.error(
                        "RawBlockCore batch buffer preparation failed for %s: %s",
                        key.encoded,
                        e,
                    )
                    with self._lock:
                        inflight = self._inflight.pop(key.encoded, None)
                        if inflight is not None:
                            self._append_free_slot_locked(
                                self._offset_to_slot(int(inflight.offset))
                            )
                            self._meta_dirty_total += 1
                    continue

                # Queue the key only once every fallible step has succeeded, so a
                # failed key never leaves a header behind for a slot that the
                # rollback above just returned to the free list.
                offsets.extend((offset, offset + self.header_bytes))
                buffers.extend((header_buf, buf))
                payload_lens.extend((hdr_total, payload_len))
                total_lens.extend((hdr_total, total_len))
                write_placement_ids.extend((placement_id, placement_id))
                prepared_plan.append((i, key, obj, offset))

            if prepared_plan:
                with self._lock:
                    self._inflight_io_count += len(prepared_plan)
                try:
                    self._write_buffers(
                        offsets,
                        buffers,
                        payload_lens,
                        total_lens,
                        write_placement_ids,
                    )
                except Exception as e:
                    write_succeeded = False
                    logger.error("RawBlockCore batched write failed: %s", e)
                finally:
                    with self._lock:
                        self._inflight_io_count -= len(prepared_plan)
                        self._last_io_ts = time.monotonic()
            # released_buffers returns every leased header buffer here, after
            # the batch write, on every path.

        # Commit successful writes, or roll back submitted keys if the device
        # write failed.
        with self._lock:
            for i, key, _obj, _offset in prepared_plan:
                inflight = self._inflight.pop(key.encoded, None)
                if inflight is None:
                    continue
                if not write_succeeded or inflight.canceled:
                    self._append_free_slot_locked(
                        self._offset_to_slot(int(inflight.offset))
                    )
                    self._meta_dirty_total += 1
                    continue
                self._index[key.encoded] = _Entry(
                    offset=inflight.offset,
                    size=inflight.meta.size,
                    meta=inflight.meta,
                )
                self._meta_dirty_total += 1
                results[i] = True
                stored_keys.append(key.encoded)
            for i, encoded_key in batch_duplicates:
                results[i] = encoded_key in self._index

        return RawBlockPutManyResult(results=results, stored_keys=stored_keys)

    def _encode_header_into_buffer(
        self, buf: Any, slot_identity: int, payload_len: int
    ) -> None:
        """Encode a fixed-size raw-block slot header into ``buf`` in place.

        Args:
            buf: Writable buffer of at least ``header_bytes`` bytes.
            slot_identity: Encoded slot identity to store.
            payload_len: Logical payload length to store.
        """
        buf[0:8] = b"LMCBLK01"
        buf[8:16] = int(slot_identity & ((1 << 64) - 1)).to_bytes(
            8,
            "little",
            signed=False,
        )
        buf[16:24] = int(payload_len).to_bytes(8, "little", signed=False)

    def _decode_slot_header(self, hdr: bytes) -> Optional[tuple[int, int]]:
        """Decode a raw-block slot header into identity and payload length."""
        if len(hdr) < 24 or hdr[0:8] != b"LMCBLK01":
            return None
        slot_identity = int.from_bytes(hdr[8:16], "little", signed=False)
        payload_len = int.from_bytes(hdr[16:24], "little", signed=False)
        return slot_identity, payload_len

    def _read_slot_header(self, offset: int) -> Optional[tuple[int, int]]:
        """Read and decode the slot header at a raw-device offset."""
        assert self._io_engine is not None
        with self._io_engine.lease_buffer(self.header_bytes) as buf:
            with self._lock:
                self._inflight_io_count += 1
            try:
                if not all(
                    self._read_buffers(
                        [offset],
                        [buf],
                        [self.header_bytes],
                        [self.header_bytes],
                    )
                ):
                    return None
                return self._decode_slot_header(bytes(buf))
            except Exception:
                return None
            finally:
                with self._lock:
                    self._inflight_io_count -= 1
                    self._last_io_ts = time.monotonic()

    def _ensure_capacity_and_layout(self) -> None:
        """Compute metadata/data layout from the configured raw device."""
        if self._effective_capacity_bytes > 0 and self._max_slots > 0:
            return

        assert self._io_engine is not None
        device_capacity = self._io_engine.capacity_bytes()
        requested = self.capacity_bytes if self.capacity_bytes > 0 else device_capacity
        self._effective_capacity_bytes = min(requested, device_capacity)
        self.capacity_bytes = self._effective_capacity_bytes

        if self.meta_total_bytes >= self._effective_capacity_bytes:
            raise RuntimeError("metadata region exceeds usable device capacity")

        self._data_base_offset = self.meta_total_bytes
        data_bytes = self._effective_capacity_bytes - self._data_base_offset
        self._max_slots = data_bytes // self.slot_bytes
        if self._max_slots <= 0:
            raise RuntimeError(
                "raw block capacity too small for slot size after metadata"
            )

    def _slot_to_offset(self, slot: int) -> int:
        """Convert a data-slot index to its byte offset."""
        return self._data_base_offset + slot * self.slot_bytes

    def _offset_to_slot(self, offset: int) -> int:
        """Convert a data-slot byte offset to its slot index."""
        return (offset - self._data_base_offset) // self.slot_bytes

    def _quarantine_slot_locked(
        self, key: str, observed: _Entry, error: str
    ) -> list[str]:
        """Retire the failed physical slot and invalidate its current owner."""
        slot = self._offset_to_slot(observed.offset)
        if slot in self._quarantined_slots:
            return []
        self._quarantined_slots.add(slot)
        self._last_payload_uecc = error
        self._free_slots.pop(slot, None)
        self._remove_slot_from_affinity_pool_locked(slot)
        if self._index.get(key) is observed:
            removed = [key]
        else:
            # A force-delete or unlocked reader can race slot reuse. Invalidate
            # the owner at the failed offset, preserving a new copy elsewhere.
            removed = [
                k for k, entry in self._index.items() if entry.offset == observed.offset
            ]
            for pending in self._inflight.values():
                if pending.offset == observed.offset:
                    pending.canceled = True
        for encoded_key in removed:
            del self._index[encoded_key]
        self._meta_dirty_total += len(removed)
        logger.error(
            "RawBlockCore quarantined slot %d on %s: %s", slot, self.device_path, error
        )
        return removed

    def _allocate_slot_locked(self, placement_id: PlacementId = None) -> int:
        """Allocate a slot offset while ``self._lock`` is held."""
        self._ensure_capacity_and_layout()

        if self.fdp_slot_affinity_enabled and placement_id is not None:
            affinity_slots = self._free_slots_by_placement_id.get(placement_id)
            if affinity_slots:
                slot, _ = affinity_slots.popitem()
                if not affinity_slots:
                    self._free_slots_by_placement_id.pop(placement_id, None)
                self._free_slots.pop(slot, None)
                self._fdp_slot_affinity_hit_count += 1
                self._set_slot_placement_id_locked(slot, placement_id)
                return self._slot_to_offset(slot)

        if self._free_slots:
            slot, _ = self._free_slots.popitem()
            self._remove_slot_from_affinity_pool_locked(slot)
            if self.fdp_slot_affinity_enabled and placement_id is not None:
                self._fdp_slot_affinity_fallback_count += 1
            self._set_slot_placement_id_locked(slot, placement_id)
            return self._slot_to_offset(slot)

        while self._next_slot in self._quarantined_slots:
            self._next_slot += 1
        if self._next_slot < self._max_slots:
            slot = self._next_slot
            self._next_slot += 1
            self._set_slot_placement_id_locked(slot, placement_id)
            return self._slot_to_offset(slot)
        raise RuntimeError("No free slots available")

    def _append_free_slot_locked(self, slot: int) -> None:
        """Add a slot to the free list while ``self._lock`` is held."""
        if slot < 0 or slot >= self._max_slots:
            return
        if slot in self._free_slots or slot in self._quarantined_slots:
            return
        self._free_slots[slot] = None
        if not self.fdp_slot_affinity_enabled:
            return
        placement_id = self._slot_placement_ids.get(slot)
        if placement_id is not None:
            self._free_slots_by_placement_id.setdefault(placement_id, {})[slot] = None

    def _remove_slot_from_affinity_pool_locked(self, slot: int) -> None:
        """Remove an allocated slot from its PID-specific free-slot pool."""
        placement_id = self._slot_placement_ids.get(slot)
        if placement_id is None:
            return
        affinity_slots = self._free_slots_by_placement_id.get(placement_id)
        if affinity_slots is None:
            return
        affinity_slots.pop(slot, None)
        if not affinity_slots:
            self._free_slots_by_placement_id.pop(placement_id, None)

    def _set_slot_placement_id_locked(
        self,
        slot: int,
        placement_id: PlacementId,
    ) -> None:
        """Record the latest runtime-only placement identifier for a slot."""
        if not self.fdp_slot_affinity_enabled or placement_id is None:
            self._slot_placement_ids.pop(slot, None)
            return
        self._slot_placement_ids[slot] = placement_id

    def _checkpoint_loop(self) -> None:
        """Periodically checkpoint dirty metadata until shutdown."""
        interval = max(1, self.meta_checkpoint_interval_sec)
        while not self._meta_stop_evt.wait(interval):
            try:
                self._checkpoint_once(force=False)
            except Exception as e:
                logger.warning("Periodic raw-block metadata checkpoint failed: %s", e)

    def _meta_payload_capacity(self) -> int:
        """Return usable bytes in one metadata checkpoint payload area."""
        return self._meta_container_bytes - self.block_align

    def _meta_container_offsets(self) -> list[int]:
        """Return byte offsets for mirrored metadata checkpoint containers."""
        return [
            idx * self._meta_container_bytes for idx in range(self._meta_copy_count)
        ]

    def _read_meta_header(self, container_offset: int) -> Optional[dict[str, int]]:
        """Read and validate a metadata checkpoint header."""
        assert self._io_engine is not None
        with self._io_engine.lease_buffer(self.block_align) as buf:
            try:
                if not all(
                    self._read_buffers(
                        [container_offset],
                        [buf],
                        [self.block_align],
                        [self.block_align],
                    )
                ):
                    return None
            except Exception:
                return None

            hdr = bytes(buf[: _META_HEADER_STRUCT.size])
            magic, version, seq, payload_len, crc = _META_HEADER_STRUCT.unpack(hdr)
            if magic != self.meta_magic or version != self.meta_version:
                return None

            payload_cap = self._meta_payload_capacity()
            if payload_len <= 0 or payload_len > payload_cap:
                return None
            return {
                "seq": int(seq),
                "payload_len": int(payload_len),
                "crc": int(crc),
                "container_offset": int(container_offset),
            }

    def _load_meta_payload(self, header: dict[str, int]) -> Optional[bytes]:
        """Load and CRC-validate a checkpoint payload for a metadata header."""
        payload_len = int(header["payload_len"])
        payload_off = int(header["container_offset"]) + self.block_align
        total_len = round_up(payload_len, self.block_align)
        assert self._io_engine is not None
        with self._io_engine.lease_buffer(total_len) as buf:
            try:
                if not all(
                    self._read_buffers(
                        [payload_off],
                        [buf],
                        [payload_len],
                        [total_len],
                    )
                ):
                    return None
            except Exception:
                return None

            payload = bytes(buf[:payload_len])
            crc = zlib.crc32(payload) & 0xFFFFFFFF
            if crc != int(header["crc"]):
                return None
            return payload

    def _select_latest_checkpoint(
        self,
    ) -> tuple[Optional[dict[str, int]], Optional[bytes]]:
        """Return the newest valid checkpoint header and payload."""
        best_header: Optional[dict[str, int]] = None
        best_payload: Optional[bytes] = None
        for offset in self._meta_container_offsets():
            header = self._read_meta_header(offset)
            if header is None:
                continue
            payload = self._load_meta_payload(header)
            if payload is None:
                continue
            if best_header is None or int(header["seq"]) > int(best_header["seq"]):
                best_header = header
                best_payload = payload
        return best_header, best_payload

    def _snapshot_state(self) -> tuple[dict[str, Any], int]:
        """Build a JSON-serializable checkpoint state snapshot."""
        with self._lock:
            dirty_total = self._meta_dirty_total
            snapshot = {
                "version": 1,
                "device_path": self.device_path,
                "capacity_bytes": self.capacity_bytes,
                "block_align": self.block_align,
                "header_bytes": self.header_bytes,
                "slot_bytes": self.slot_bytes,
                "meta_total_bytes": self.meta_total_bytes,
                "meta_magic": self.meta_magic_text,
                "meta_version": self.meta_version,
                "data_base_offset": self._data_base_offset,
                "next_slot": self._next_slot,
                "entries": {
                    encoded_key: _CheckpointEntry(
                        offset=entry.offset,
                        size=entry.meta.size,
                        shape=entry.meta.shape,
                        dtype=self._checkpoint_dtype_name(entry.meta.dtype),
                        fmt=(
                            entry.meta.fmt.name
                            if entry.meta.fmt is not None
                            and hasattr(entry.meta.fmt, "name")
                            else str(entry.meta.fmt)
                            if entry.meta.fmt is not None
                            else None
                        ),
                        cached_positions=(
                            entry.meta.cached_positions.tolist()
                            if entry.meta.cached_positions is not None
                            and hasattr(entry.meta.cached_positions, "tolist")
                            else None
                        ),
                    )
                    for encoded_key, entry in self._index.items()
                },
            }
        return snapshot, dirty_total

    def _checkpoint_dtype_name(self, dtype: torch.dtype | None) -> str | None:
        """Return a durable checkpoint string for a torch dtype.

        Args:
            dtype: Torch dtype from recovered or live memory metadata.

        Returns:
            Stable LMCache dtype name when known, ``str(dtype)`` for unknown
            torch dtypes, or None when no dtype is available.
        """
        if dtype is None:
            return None
        return TORCH_DTYPE_TO_STR_DTYPE.get(dtype) or str(dtype)

    def _write_checkpoint(self, payload: bytes, dirty_total_snapshot: int) -> bool:
        """Write one checkpoint copy and advance persisted metadata counters."""
        payload_cap = self._meta_payload_capacity()
        if len(payload) > payload_cap:
            with self._lock:
                self._meta_checkpoint_skipped_count += 1
            logger.warning(
                "RawBlockCore metadata payload too large (%d > %d), "
                "skipping checkpoint; newer entries are lost on restart. "
                "Increase meta_total_bytes (this changes the device layout, "
                "so the existing cache is not recovered).",
                len(payload),
                payload_cap,
            )
            return False
        if (
            not self._meta_usage_warned
            and len(payload) >= _META_USAGE_WARN_RATIO * payload_cap
        ):
            self._meta_usage_warned = True
            logger.warning(
                "RawBlockCore metadata checkpoint uses %d of %d bytes (%.0f%%); "
                "checkpoints are skipped once the index no longer fits. "
                "Increase meta_total_bytes if the index keeps growing (this "
                "changes the device layout, so the existing cache is not "
                "recovered).",
                len(payload),
                payload_cap,
                100.0 * len(payload) / payload_cap,
            )

        next_seq = self._meta_seq + 1
        target_idx = int((next_seq - 1) % self._meta_copy_count)
        target = self._meta_container_offsets()[target_idx]

        payload_len = len(payload)
        payload_total_len = round_up(payload_len, self.block_align)
        payload_off = target + self.block_align
        crc = zlib.crc32(payload) & 0xFFFFFFFF

        assert self._io_engine is not None
        with (
            self._io_engine.lease_buffer(self.block_align) as header_block,
            self._io_engine.lease_buffer(payload_total_len) as payload_buf,
        ):
            header_block[: _META_HEADER_STRUCT.size] = _META_HEADER_STRUCT.pack(
                self.meta_magic,
                self.meta_version,
                int(next_seq),
                int(payload_len),
                int(crc),
            )
            payload_buf[:payload_len] = payload

            placement_id = self.meta_checkpoint_placement_id
            self._write_buffers(
                [payload_off, target],
                [payload_buf, header_block],
                [payload_len, self.block_align],
                [payload_total_len, self.block_align],
                [placement_id, placement_id],
            )

            with self._lock:
                self._meta_seq = int(next_seq)
                self._meta_persisted = max(
                    self._meta_persisted, int(dirty_total_snapshot)
                )
            return True

    def _checkpoint_once(self, force: bool) -> bool:
        """Write a metadata checkpoint when dirty and sufficiently idle.

        Under steady traffic the device may never be idle for
        ``meta_idle_quiet_ms``, so metadata that has waited a full checkpoint
        interval is written anyway. Without that, a crash under load loses
        every store since startup.
        """
        now = time.monotonic()
        with self._lock:
            dirty = self._meta_dirty_total > self._meta_persisted
            idle_ok = self._inflight_io_count == 0 and (now - self._last_io_ts) >= (
                self.meta_idle_quiet_ms / 1000.0
            )
            overdue = False
            if not dirty:
                self._meta_dirty_since = None
            else:
                dirty_since = self._meta_dirty_since
                if dirty_since is None:
                    dirty_since = now
                    self._meta_dirty_since = now
                overdue = now - dirty_since >= max(1, self.meta_checkpoint_interval_sec)

        if not dirty:
            return False
        if not force and not idle_ok and not overdue:
            return False

        snapshot_ts = time.monotonic()
        snapshot, dirty_total_snapshot = self._snapshot_state()
        payload = msgspec.json.encode(snapshot)
        written = self._write_checkpoint(payload, dirty_total_snapshot)
        if written:
            with self._lock:
                # Changes after the snapshot are due one interval after it, so
                # steady traffic still gets one checkpoint per interval. The
                # next check resets this if nothing changed.
                self._meta_dirty_since = snapshot_ts
        return written

    def _is_valid_checkpoint_entry(self, offset: int, size: int) -> bool:
        """Return whether a checkpoint entry references a valid data slot."""
        if offset < self._data_base_offset:
            return False
        rel = offset - self._data_base_offset
        if rel % self.slot_bytes != 0:
            return False
        slot = rel // self.slot_bytes
        if slot >= self._max_slots:
            return False
        return 0 < size <= (self.slot_bytes - self.header_bytes)

    def _apply_loaded_state(self, data: dict[str, Any]) -> bool:
        """Apply decoded checkpoint state after validating layout fields."""
        if not isinstance(data, dict):
            return False
        if int(data.get("version", 0)) != 1:
            return False
        checkpoint_device_path = data.get("device_path")
        if checkpoint_device_path and checkpoint_device_path != self.device_path:
            logger.warning("Device metadata device_path mismatch; ignoring metadata")
            return False
        if int(data.get("block_align", self.block_align)) != self.block_align:
            logger.warning("Device metadata block_align mismatch; ignoring metadata")
            return False
        if int(data.get("header_bytes", self.header_bytes)) != self.header_bytes:
            logger.warning("Device metadata header_bytes mismatch; ignoring metadata")
            return False
        if int(data.get("slot_bytes", self.slot_bytes)) != self.slot_bytes:
            logger.warning("Device metadata slot_bytes mismatch; ignoring metadata")
            return False
        if (
            int(data.get("meta_total_bytes", self.meta_total_bytes))
            != self.meta_total_bytes
        ):
            logger.warning(
                "Device metadata meta_total_bytes mismatch; ignoring metadata"
            )
            return False
        if str(data.get("meta_magic", self.meta_magic_text)) != self.meta_magic_text:
            logger.warning("Device metadata meta_magic mismatch; ignoring metadata")
            return False
        if int(data.get("meta_version", self.meta_version)) != self.meta_version:
            logger.warning("Device metadata meta_version mismatch; ignoring metadata")
            return False

        try:
            next_slot = int(data.get("next_slot", 0))
        except Exception:
            logger.warning("Device metadata next_slot is invalid; ignoring metadata")
            return False
        if next_slot < 0 or next_slot > self._max_slots:
            logger.warning(
                "Device metadata next_slot out of range (%d); ignoring metadata",
                next_slot,
            )
            return False

        with self._lock:
            self._next_slot = next_slot
            self._free_slots = {}
            self._free_slots_by_placement_id.clear()
            self._slot_placement_ids.clear()
            self._index.clear()
            self._lock_refcnt.clear()

            entries = data.get("entries", {})
            if isinstance(entries, dict):
                for encoded_key, entry in entries.items():
                    if not isinstance(entry, dict):
                        continue

                    offset = int(entry.get("offset", 0))
                    size = int(entry.get("size", 0))
                    shape_list = entry.get("shape")
                    fmt_name = entry.get("fmt")
                    cached_positions_list = entry.get("cached_positions")
                    dtype_name = entry.get("dtype")

                    if self._offset_to_slot(offset) in self._quarantined_slots:
                        continue
                    if not self._is_valid_checkpoint_entry(offset, size):
                        continue

                    shape = (
                        torch.Size(list(shape_list)) if shape_list is not None else None
                    )
                    fmt = (
                        MemoryFormat[fmt_name]
                        if isinstance(fmt_name, str)
                        and fmt_name in MemoryFormat.__members__
                        else MemoryFormat.UNDEFINED
                    )
                    cached_positions = (
                        torch.tensor(cached_positions_list, dtype=torch.long)
                        if cached_positions_list is not None
                        else None
                    )
                    dtype = self._recover_checkpoint_dtype(dtype_name)

                    meta = DiskCacheMetadata(
                        path=f"{self.device_path}@{offset}",
                        size=size,
                        shape=shape,
                        dtype=dtype,
                        cached_positions=cached_positions,
                        fmt=fmt,
                        pin_count=0,
                    )
                    self._index[encoded_key] = _Entry(
                        offset=offset, size=size, meta=meta
                    )

            used_slots = {
                self._offset_to_slot(int(entry.offset))
                for entry in self._index.values()
            }
            used_slots.update(self._quarantined_slots)
            # Rebuild from committed entries instead of trusting checkpoint
            # free_slots. A crash-time checkpoint can otherwise preserve a slot
            # reserved by an uncommitted in-flight write as neither used nor free.
            self._free_slots = {
                slot: None for slot in range(self._next_slot) if slot not in used_slots
            }

            self._meta_dirty_total = 0
            self._meta_persisted = 0

        if self.meta_verify_on_load:
            self._validate_loaded_entries()
        return True

    def _recover_checkpoint_dtype(
        self,
        dtype_name: Any,
    ) -> torch.dtype | None:
        """Recover checkpoint dtype from entry metadata.

        Args:
            dtype_name: Raw dtype value stored in the checkpoint entry.

        Returns:
            A torch dtype when recovery succeeds, otherwise None.
        """
        if isinstance(dtype_name, str):
            dtype = STR_DTYPE_TO_TORCH_DTYPE.get(dtype_name)
            if dtype is not None:
                return dtype

            torch_prefix = "torch."
            if dtype_name.startswith(torch_prefix):
                dtype_attr = dtype_name.removeprefix(torch_prefix)
                dtype = STR_DTYPE_TO_TORCH_DTYPE.get(dtype_attr)
                if dtype is not None:
                    return dtype
                torch_dtype = getattr(torch, dtype_attr, None)
                if isinstance(torch_dtype, torch.dtype):
                    return torch_dtype

        return None

    def _validate_loaded_entries(self) -> None:
        """Drop recovered entries whose slot headers do not match metadata."""
        with self._lock:
            items = list(self._index.items())

        if not items:
            return

        offsets = [int(entry.offset) for _, entry in items]
        headers = self._read_slot_headers(offsets)
        to_drop = [
            encoded_key
            for (encoded_key, entry), slot_hdr in zip(items, headers, strict=True)
            if self._is_stale_header(encoded_key, entry, slot_hdr)
        ]

        if not to_drop:
            return

        with self._lock:
            for encoded_key in to_drop:
                removed_entry = self._index.pop(encoded_key, None)
                self._lock_refcnt.pop(encoded_key, None)
                if removed_entry is not None:
                    self._append_free_slot_locked(
                        self._offset_to_slot(int(removed_entry.offset))
                    )
            self._meta_dirty_total += 1

        logger.warning(
            "RawBlockCore dropped %d stale metadata entries after "
            "slot-header validation",
            len(to_drop),
        )

    def _read_slot_headers(
        self,
        offsets: list[int],
    ) -> list[Optional[tuple[int, int]]]:
        """Dispatch slot-header reads to the engine-appropriate recovery path.

        Engines that batch (``max_batch_size > 1``) read many headers per
        submission; blocking engines (``max_batch_size == 1``, such as posix)
        parallelize single reads across a thread pool instead. Dispatch is driven
        by the engine's batch size, not its name, so new engines need no branch.
        """
        assert self._io_engine is not None
        n = len(offsets)
        if n <= 1:
            return [self._read_slot_header(off) for off in offsets]
        if self._io_engine.max_batch_size == 1:
            return self._read_slot_headers_parallel(offsets)
        return self._read_slot_headers_batched(offsets)

    def _read_slot_headers_parallel(
        self,
        offsets: list[int],
    ) -> list[Optional[tuple[int, int]]]:
        """Return slot headers using a bounded reader thread pool.

        Used by blocking engines (``max_batch_size == 1``) that cannot submit a
        batch, so parallelism comes from a thread pool of single reads instead.
        """
        n = len(offsets)
        max_workers = min(self._recovery_read_threads, n)
        ranges = self._build_recovery_item_ranges(n, max_workers)
        work_items = [(offsets, start, end) for start, end in ranges]

        with ThreadPoolExecutor(
            max_workers=max_workers,
            thread_name_prefix="rawblk-recover",
        ) as pool:
            return [
                header
                for range_headers in pool.map(self._read_slot_header_range, work_items)
                for header in range_headers
            ]

    def _read_slot_header_range(
        self,
        work_item: tuple[list[int], int, int],
    ) -> list[Optional[tuple[int, int]]]:
        """Read one recovery range, preserving offset order and failed reads."""
        offsets, start, end = work_item
        return [self._read_slot_header(offsets[i]) for i in range(start, end)]

    def _read_slot_headers_batched(
        self,
        offsets: list[int],
    ) -> list[Optional[tuple[int, int]]]:
        """Return slot headers using the shared batched read path.

        Splits the reads into ``max_batch_size``-sized batches so a large
        checkpoint does not allocate one buffer for every entry at once, then
        reads each batch and concatenates results in input order. Failed
        completions are retried individually before returning their headers.

        Args:
            offsets: Device byte offsets for each slot header to read.

        Returns:
            Decoded (slot_identity, payload_len) per slot, or None on error,
            in the same order as ``offsets``.
        """
        n = len(offsets)
        assert self._io_engine is not None
        batch_size = self._io_engine.max_batch_size
        headers: list[Optional[tuple[int, int]]] = []
        for start in range(0, n, batch_size):
            headers.extend(
                self._read_slot_header_batch(offsets[start : start + batch_size])
            )
        return headers

    def _read_slot_header_batch(
        self,
        offsets: list[int],
    ) -> list[Optional[tuple[int, int]]]:
        """Read one bounded batch of slot headers through the engine read path.

        Submission, splitting, and completion are delegated to the engine's
        synchronous :meth:`read_buffers`, so every accepted read is complete
        before the leased buffers are returned to the pool. Headers are decoded
        while the leased buffers are still valid, then only failed slots are
        reread individually.

        Args:
            offsets: Device byte offsets for this batch (non-empty).

        Returns:
            Decoded (slot_identity, payload_len) per slot, or None on error.
            Decode successful completions directly and reread only failed
            slots. Submission errors or a completion-count mismatch require
            rereading every slot because individual results are unavailable.
        """
        n = len(offsets)
        hdr = self.header_bytes
        assert self._io_engine is not None
        results: list[bool]
        with self._io_engine.lease_buffers(n, hdr) as bufs:
            with self._lock:
                self._inflight_io_count += 1
            try:
                results = self._read_buffers(
                    offsets,
                    bufs,
                    [hdr] * n,
                    [hdr] * n,
                )
            except Exception:
                logger.exception("RawBlockCore recovery header read failed")
                results = [False] * n
            finally:
                with self._lock:
                    self._inflight_io_count -= 1
                    self._last_io_ts = time.monotonic()
            return [
                self._decode_slot_header(bytes(buf))
                if success
                else self._read_slot_header(offset)
                for offset, buf, success in zip(offsets, bufs, results, strict=True)
            ]

    def _is_stale_header(
        self,
        encoded_key: str,
        entry: _Entry,
        slot_hdr: Optional[tuple[int, int]],
    ) -> bool:
        """Return True when the recovered slot header does not match metadata."""
        if slot_hdr is None:
            return True
        try:
            expected_identity = object_key_slot_identity(encoded_key)
        except Exception:
            return True
        slot_identity, payload_len = slot_hdr
        return int(slot_identity) != int(expected_identity) or int(payload_len) != int(
            entry.size
        )

    def _build_recovery_item_ranges(
        self,
        item_count: int,
        num_ranges: int,
    ) -> list[tuple[int, int]]:
        """Build bounded work ranges for recovered checkpoint entries."""
        range_size = max(1, (item_count + num_ranges - 1) // num_ranges)
        return [
            (start, min(start + range_size, item_count))
            for start in range(0, item_count, range_size)
        ]

    def _load_checkpoint_from_device(self) -> None:
        """Load the newest valid checkpoint from the raw device if present."""
        header, payload = self._select_latest_checkpoint()
        if header is None:
            logger.info("RawBlockCore: no valid on-device metadata checkpoint found")
            return
        if payload is None:
            logger.warning("RawBlockCore: checkpoint header had no payload")
            return
        try:
            data = json.loads(payload.decode("utf-8"))
        except Exception:
            logger.warning("RawBlockCore: failed to decode metadata payload")
            return
        if not self.apply_loaded_state(data):
            logger.warning("RawBlockCore: metadata payload rejected by checks")
            return
        self._meta_seq = int(header["seq"])
        logger.info(
            "RawBlockCore loaded checkpoint (entries=%d next_slot=%d seq=%d device=%s)",
            len(self._index),
            self._next_slot,
            self._meta_seq,
            self.device_path,
        )
