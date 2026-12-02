# SPDX-License-Identifier: Apache-2.0

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Any, NamedTuple, Optional
import ctypes
import json
import math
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
    make_raw_block_io,
    normalize_raw_block_io_engine,
    normalize_raw_block_placement_ids,
)
from lmcache.v1.distributed.l2_adapters.raw_block.key_codec import (
    RawBlockKeySpec,
    decode_object_key,
    object_key_slot_identity,
)
from lmcache.v1.distributed.utils import (
    STR_DTYPE_TO_TORCH_DTYPE,
    TORCH_DTYPE_TO_STR_DTYPE,
    DiskCacheMetadata,
)
from lmcache.v1.memory_management import MemoryFormat, MemoryObj, MemoryObjMetadata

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
# Size classes refuse to start on a metadata copy that stays unreadable after
# this many reads: without its contents the gate cannot know which slots it
# names.
_META_READ_ATTEMPTS = 3
# Size class of every stride that fills a slot alone (k = 1).
_WHOLE_SLOT_CLASS = 0
# Class of a slot whose checkpoint copies disagree inside the slot: it takes no
# writes until neither copy names it.
_HELD_CLASS = -1
# Object sizes whose fit is logged at their first store.
_MAX_LOGGED_STRIDES = 64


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
    # Must match the core class: ``SizeClassRawBlockCore`` when set.
    slot_size_classes_enabled: bool = False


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


class _CopyRecord(NamedTuple):
    """A checkpoint-copy entry that passed the fixed checks at startup."""

    seq: int
    key: str
    offset: int
    size: int
    # Size class of the entry's stride.
    cls: int
    entry: dict[str, Any]
    salt: str


class _CheckpointBudgetFull(RuntimeError):
    """The checkpoint budget refused a reservation's record."""


@dataclass(frozen=True)
class _PreparedRecord:
    """A checkpoint record prepared before its object's offset is known."""

    salt: str
    payload_len: int
    # The record is ``head + str(offset) + tail``, with a leading separator.
    head: bytes
    tail: bytes


@dataclass
class _Segment:
    """A slot holding objects of one size class at fixed sub-slot offsets."""

    # Sub-slot stride, ``_WHOLE_SLOT_CLASS`` or ``_HELD_CLASS``.
    cls: int
    home_salt: str
    sub_slots: int
    # Sub-slots below the cursor were handed out once; bit i of ``free_bits``
    # marks sub-slot i freed again. Retained state is O(k) bits, not a list.
    next_unused: int = 0
    free_bits: int = 0
    # Sub-slot index -> (encoded key, cache salt) of a reservation or entry.
    owners: dict[int, tuple[str, str]] = field(default_factory=dict)
    # Largest ``owners`` size since it was last rebuilt (dicts never shrink).
    peak_owners: int = 0
    # Number of committed entries.
    committed: int = 0
    # Parked after emptying in this run, so checkpoints keep running.
    emptied: bool = False
    # Named by a copy that a load-off run did not load: kept for the run.
    pinned: bool = False
    retired: bool = False
    # With FDP slot affinity: (class, home salt, placement id) it is listed
    # under while open.
    placement_key: tuple[int, str, int] | None = None

    def has_free(self) -> bool:
        """Return whether a sub-slot is free."""
        return len(self.owners) < self.sub_slots

    def peek(self) -> int:
        """Return the sub-slot ``take`` would hand out next."""
        if self.free_bits:
            return (self.free_bits & -self.free_bits).bit_length() - 1
        # Entries recovered at startup occupy indexes the cursor has not
        # reached yet.
        sub = self.next_unused
        while sub in self.owners:
            sub += 1
        return sub

    def take(self, owner: tuple[str, str]) -> int:
        """Give ``owner`` the lowest freed sub-slot, else the next unused one."""
        sub = self.peek()
        if sub < self.next_unused:
            self.free_bits &= ~(1 << sub)
        else:
            self.next_unused = sub + 1
        self.owners[sub] = owner
        self.peak_owners = max(self.peak_owners, len(self.owners))
        return sub

    def release(self, sub: int) -> tuple[str, str]:
        """Free a sub-slot and return its owner."""
        owner = self.owners.pop(sub)
        if not self.owners:
            # The slot is now parked or returned: start from a clean state.
            self.owners = {}
            self.next_unused = 0
            self.free_bits = 0
            self.peak_owners = 0
            return owner
        # One at or past the cursor is reached by the cursor again.
        if sub < self.next_unused:
            self.free_bits |= 1 << sub
        if 4 * len(self.owners) < self.peak_owners:
            self.owners = dict(self.owners)
            self.peak_owners = len(self.owners)
        return owner


@dataclass(frozen=True)
class RawBlockPutManyResult:
    """Result of a RawBlockCore batched write."""

    results: list[bool]
    stored_keys: list[str]


@dataclass(frozen=True)
class RawBlockSizeClassPutResult(RawBlockPutManyResult):
    """Result of a batched write with slot size classes enabled."""

    # (request index, payload length) of each newly committed key.
    committed: list[tuple[int, int]]


class RawBlockCore:
    """
    Raw-block storage engine for the distributed L2 path.

    This class owns the raw-device I/O path, slot allocation, checkpoint/recovery,
    and lock refcounts that protect slots from deletion while in use.
    """

    slot_size_classes_enabled: bool = False

    def __init__(self, config: RawBlockCoreConfig):
        """Initialize the raw-block storage engine.

        Args:
            config: Raw-block device, layout, I/O, and checkpoint settings.

        Raises:
            ValueError: If the supplied configuration is invalid, or
                ``slot_size_classes_enabled`` does not match the class.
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
        if bool(config.slot_size_classes_enabled) != self.slot_size_classes_enabled:
            raise ValueError(
                "slot_size_classes_enabled requires SizeClassRawBlockCore, and only it"
            )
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
            self._open_from_device()
            self._start_checkpoint_thread()
        except Exception:
            self._cleanup_after_init_failure()
            raise

    def _build_io_engine_config(self, config: RawBlockCoreConfig) -> RawBlockIOConfig:
        """Assemble the normalized config for the configured I/O engine.

        Args:
            config: The raw-block core configuration whose I/O fields describe
                the target engine.

        Returns:
            A ``PosixBlockIOConfig`` for ``io_engine='posix'`` or an
            ``IoUringBlockIOConfig`` otherwise.
        """
        if self.io_engine == "posix":
            return PosixBlockIOConfig(
                device_path=self.device_path,
                block_align=self.block_align,
                io_engine=self.io_engine,
                use_odirect=self.use_odirect,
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

    def snapshot_indexed_sizes(self) -> list[tuple[str, int]]:
        """Return a detached snapshot of indexed keys and payload lengths.

        Returns:
            ``(encoded key, payload length)`` of every indexed entry, taken
            under one lock.
        """
        with self._lock:
            return [(key, entry.size) for key, entry in self._index.items()]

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
        per_key_placement_ids = self._check_put_args(keys, objs, placement_ids)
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
                this method returns. A destination shorter than its stored
                payload is reported as an unsuccessful load.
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
                    if len(buf) < payload_len:
                        raise ValueError(
                            "destination buffer shorter than stored payload"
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
        """
        deleted: list[bool] = []
        with self._lock:
            for encoded_key in encoded_keys:
                locked = self._lock_refcnt.get(encoded_key, 0) > 0
                if locked and not force:
                    deleted.append(False)
                    continue

                removed_entry = self._index.pop(encoded_key, None)
                inflight = self._inflight.get(encoded_key)
                if inflight is not None:
                    inflight.canceled = True
                self._lock_refcnt.pop(encoded_key, None)
                if removed_entry is not None:
                    self._free_entry_locked(encoded_key, removed_entry)
                    self._meta_dirty_total += 1
                deleted.append(removed_entry is not None or inflight is not None)
        return deleted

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

    def _open_from_device(self) -> None:
        """Recover state from the device at startup, after the layout is known."""
        if self.load_checkpoint_on_init:
            self._load_checkpoint_from_device()
        else:
            logger.info("RawBlockCore: skipping on-device metadata checkpoint load")

    def _start_checkpoint_thread(self) -> None:
        """Start the periodic checkpoint thread when periodic checkpoints are on."""
        if self.meta_enable_periodic:
            self._meta_thread = threading.Thread(
                target=self._checkpoint_loop,
                daemon=True,
                name="raw-block-core-checkpoint",
            )
            self._meta_thread.start()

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

    def _check_put_args(
        self,
        keys: Sequence[RawBlockKeySpec],
        objs: Sequence[MemoryObj],
        placement_ids: Sequence[PlacementId] | None,
    ) -> list[PlacementId]:
        """Validate ``put_many`` arguments; see ``put_many``.

        Returns:
            The placement identifier of each key.

        Raises:
            ValueError: If either sequence is empty, their lengths differ, or a
                placement identifier is 0.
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
        return per_key_placement_ids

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
        slot = self._peek_free_slot_locked(placement_id)
        if (
            self.fdp_slot_affinity_enabled
            and placement_id is not None
            and self._free_slots_by_placement_id.get(placement_id)
        ):
            affinity_slots = self._free_slots_by_placement_id[placement_id]
            del affinity_slots[slot]
            if not affinity_slots:
                self._free_slots_by_placement_id.pop(placement_id, None)
            self._free_slots.pop(slot, None)
            self._fdp_slot_affinity_hit_count += 1
        elif self._free_slots:
            del self._free_slots[slot]
            self._remove_slot_from_affinity_pool_locked(slot)
            if self.fdp_slot_affinity_enabled and placement_id is not None:
                self._fdp_slot_affinity_fallback_count += 1
        else:
            # Quarantined slots are skipped even when no slot is left.
            self._next_slot = slot
            if slot >= self._max_slots:
                raise RuntimeError("No free slots available")
            self._next_slot = slot + 1
        self._set_slot_placement_id_locked(slot, placement_id)
        return self._slot_to_offset(slot)

    def _peek_free_slot_locked(self, placement_id: PlacementId = None) -> int:
        """Return the slot ``_allocate_slot_locked`` takes next, changing nothing.

        Args:
            placement_id: FDP placement identifier of the write, or None.

        Returns:
            The most recently freed slot (with FDP slot affinity, of the
            placement identifier's pool first), else the first unquarantined
            slot from ``next_slot`` on. A value of at least ``max_slots`` means
            no slot is free.
        """
        if self.fdp_slot_affinity_enabled and placement_id is not None:
            affinity_slots = self._free_slots_by_placement_id.get(placement_id)
            if affinity_slots:
                return next(reversed(affinity_slots))
        if self._free_slots:
            return next(reversed(self._free_slots))
        slot = self._next_slot
        while slot in self._quarantined_slots:
            slot += 1
        return slot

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

    def _free_entry_locked(self, encoded_key: str, entry: _Entry) -> None:
        """Free the slot of an entry just removed from the index.

        Args:
            encoded_key: Encoded key of the entry.
            entry: The removed entry.
        """
        self._append_free_slot_locked(self._offset_to_slot(int(entry.offset)))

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
                **self._checkpoint_envelope(self._next_slot),
                "entries": {
                    encoded_key: self._checkpoint_entry(
                        entry.offset, entry.meta.size, entry.meta
                    )
                    for encoded_key, entry in self._index.items()
                },
            }
        return snapshot, dirty_total

    def _checkpoint_envelope(self, next_slot: int) -> dict[str, Any]:
        """Return the checkpoint fields that precede ``entries``."""
        return {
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
            "next_slot": next_slot,
        }

    def _checkpoint_entry(
        self,
        offset: int,
        size: int,
        metadata: MemoryObjMetadata | DiskCacheMetadata,
    ) -> _CheckpointEntry:
        """Return the checkpoint record of one entry.

        Args:
            offset: Device offset of the entry's header.
            size: Payload length in bytes.
            metadata: Metadata of the stored object.
        """
        return _CheckpointEntry(
            offset=offset,
            size=size,
            shape=metadata.shape,
            dtype=self._checkpoint_dtype_name(metadata.dtype),
            fmt=(
                metadata.fmt.name
                if metadata.fmt is not None and hasattr(metadata.fmt, "name")
                else str(metadata.fmt)
                if metadata.fmt is not None
                else None
            ),
            cached_positions=(
                metadata.cached_positions.tolist()
                if metadata.cached_positions is not None
                and hasattr(metadata.cached_positions, "tolist")
                else None
            ),
        )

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
        if not self._checkpoint_due(force):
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

    def _checkpoint_due(self, force: bool, *, write_clean: bool = False) -> bool:
        """Return whether a checkpoint is due, tracking how long metadata waited.

        Args:
            force: Skip the idle and overdue checks.
            write_clean: Also write when no metadata is dirty.

        Returns:
            True when dirty (or ``write_clean``) and forced, idle for
            ``meta_idle_quiet_ms``, or dirty for a full checkpoint interval.
        """
        now = time.monotonic()
        with self._lock:
            dirty = self._metadata_dirty_locked()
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

        if not dirty and not write_clean:
            return False
        return force or idle_ok or overdue

    def _metadata_dirty_locked(self) -> bool:
        """Return whether metadata changed since the last checkpoint."""
        return self._meta_dirty_total > self._meta_persisted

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
                    if self._offset_to_slot(offset) in self._quarantined_slots:
                        continue
                    if not self._is_valid_checkpoint_entry(offset, size):
                        continue

                    meta = self._recover_checkpoint_meta(offset, size, entry)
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

    def _recover_checkpoint_meta(
        self, offset: int, size: int, entry: dict[str, Any]
    ) -> DiskCacheMetadata:
        """Rebuild the metadata of one checkpoint entry."""
        shape_list = entry.get("shape")
        fmt_name = entry.get("fmt")
        cached_positions_list = entry.get("cached_positions")
        return DiskCacheMetadata(
            path=f"{self.device_path}@{offset}",
            size=size,
            shape=torch.Size(list(shape_list)) if shape_list is not None else None,
            dtype=self._recover_checkpoint_dtype(entry.get("dtype")),
            cached_positions=(
                torch.tensor(cached_positions_list, dtype=torch.long)
                if cached_positions_list is not None
                else None
            ),
            fmt=(
                MemoryFormat[fmt_name]
                if isinstance(fmt_name, str) and fmt_name in MemoryFormat.__members__
                else MemoryFormat.UNDEFINED
            ),
            pin_count=0,
        )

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

        to_drop = self._stale_entry_keys(items)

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
        reread individually. Used for both regular io_uring block I/O and NVMe
        passthrough (``use_uring_cmd``).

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

    def _stale_entry_keys(self, items: list[tuple[str, _Entry]]) -> list[str]:
        """Return the keys of entries whose slot header does not match.

        Args:
            items: ``(encoded key, entry)`` pairs to check.
        """
        headers = self._read_slot_headers([int(entry.offset) for _, entry in items])
        return [
            encoded_key
            for (encoded_key, entry), slot_hdr in zip(items, headers, strict=True)
            if self._is_stale_header(encoded_key, entry, slot_hdr)
        ]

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


class SizeClassRawBlockCore(RawBlockCore):
    """RawBlockCore whose slots hold objects of one size at fixed sub-slot offsets.

    Selected by ``slot_size_classes_enabled``; see "Slot Size Classes" in
    docs/design/v1/distributed/l2_adapters/raw_block.md.
    """

    slot_size_classes_enabled = True

    def __init__(self, config: RawBlockCoreConfig):
        """Initialize a raw-block core with slot size classes.

        Args:
            config: Raw-block settings with ``slot_size_classes_enabled`` set;
                ``slot_bytes`` is the segment size.

        Raises:
            ValueError: If the supplied configuration is invalid.
            RuntimeError: As ``RawBlockCore``, and if a metadata copy stays
                unreadable or holds a checkpoint written with another metadata
                magic or version.
        """
        self._segments: dict[int, _Segment] = {}
        # Class -> home salt -> slots with a free sub-slot, most recent
        # last; with FDP slot affinity also by the slot's placement id.
        self._open_segments: dict[int, dict[str, dict[int, None]]] = {}
        self._open_by_placement: dict[tuple[int, str, int], dict[int, None]] = {}
        self._parked_slots: set[int] = set()
        self._unpinned_parked = 0
        self._committed_slots: set[int] = set()
        # Per metadata container: slots named by its last successful
        # checkpoint and by every attempt at it since (set up at startup).
        self._gate: list[set[int]] = []
        self._written_containers: set[int] = set()
        # Strides of committed entries: the logical bytes usage reports.
        self._stride_bytes = 0
        self._stride_bytes_by_salt: dict[str, int] = {}
        # Encoded key -> checkpoint record, for reservations and entries.
        self._reserved_records: dict[str, bytes] = {}
        self._committed_records: dict[str, bytes] = {}
        self._record_bytes_by_salt: dict[str, int] = {}
        self._committed_record_bytes = 0
        self._reserved_record_bytes = 0
        self._meta_envelope_bytes = 0
        self._meta_envelope_base = 0
        # Record size the checkpoint budget refused, per cache salt that
        # has committed records, and once for all other salts.
        self._meta_pressure: dict[str, int] = {}
        self._meta_pressure_other = 0
        # Size class a store found no sub-slot or slot for -> salts whose
        # eviction can make room (none: only the total is raised); kept until
        # that class can allocate again.
        self._slot_pressure: dict[int, set[str]] = {}
        # (cache salt, size class) -> committed entries outside retired
        # segments.
        self._class_entries: dict[tuple[str, int], int] = {}
        # Owner count -> slots of non-retired segments with committed entries,
        # so the segment with the fewest owners is found without a scan.
        self._owner_buckets: dict[int, dict[int, None]] = {}
        # Stores refused because no sub-slot of their class and no slot was free.
        self._slot_refused_stores = 0
        self._offset_digits = 0
        self._checkpoint_lock = threading.Lock()
        self._checkpoint_closed = False
        self._force_checkpoint_evt = threading.Event()
        # Parked slots that blocked a store; forced checkpoints run until none
        # of them is parked.
        self._blocking_slots: set[int] = set()
        self._store_blocked = False
        self._logged_strides: set[int] = set()

        super().__init__(config)

    def put_many(
        self,
        keys: Sequence[RawBlockKeySpec],
        objs: Sequence[MemoryObj],
        placement_ids: Sequence[PlacementId] | None = None,
    ) -> RawBlockSizeClassPutResult:
        """Persist a batch of memory objects into sub-slots of their size class.

        As without size classes, a blocking engine writes keys one at a time,
        in request order; a batching engine writes batches of up to 64 keys,
        where a repeated key shares its first occurrence's result.

        Args:
            keys: Ordered raw-block key specs corresponding to ``objs``.
            objs: Memory objects whose byte buffers should be written.
            placement_ids: Optional per-key FDP placement identifiers.

        Returns:
            Per-key results, newly stored keys, and the request index and
            payload length of each newly committed key. A key fails when its
            object does not fit a segment, no sub-slot is free, or the
            checkpoint budget refuses its record.

        Raises:
            ValueError: If either sequence is empty, sequence lengths do not
                match, or a placement identifier is 0.
            RuntimeError: If the native io_uring worker has permanently failed.
        """
        placement_ids = self._check_put_args(keys, objs, placement_ids)
        results = [False] * len(keys)
        committed: list[tuple[int, int]] = []
        assert self._io_engine is not None
        chunk = 1 if self._io_engine.max_batch_size == 1 else _MAX_PUT_MANY_BATCH_KEYS
        order = list(range(len(keys)))
        repeats: list[tuple[int, int]] = []
        if chunk > 1:
            first: dict[str, int] = {}
            for i, key in enumerate(keys):
                if key.encoded in first:
                    repeats.append((i, first[key.encoded]))
                else:
                    first[key.encoded] = i
            order = list(first.values())
        for start in range(0, len(order), chunk):
            if self._closed:
                break
            self._store_size_class_chunk(
                order[start : start + chunk],
                keys,
                objs,
                placement_ids,
                results,
                committed,
            )
        for i, first_i in repeats:
            results[i] = results[first_i]
        return RawBlockSizeClassPutResult(
            results=results,
            stored_keys=[keys[i].encoded for i, _ in committed],
            committed=committed,
        )

    def object_stride(self, payload_len: int) -> int:
        """Return the device bytes one object of ``payload_len`` occupies.

        Args:
            payload_len: Logical payload length in bytes.

        Returns:
            The header plus the payload rounded up to ``block_align``: the
            sub-slot stride, and the size reported to listeners.
        """
        return self.header_bytes + round_up(payload_len, self.block_align)

    def size_class_usage(
        self, pressure_watermark: float
    ) -> tuple[int, int, dict[str, int]]:
        """Return capacity and logical usage with slot size classes enabled.

        Usage is the sum of the strides of committed entries, in total and per
        cache salt, so deleting any entry lowers it and salts do not affect
        each other. Reservations and free sub-slots are not charged. The
        committed checkpoint index raises both values: the total to at least
        ``capacity * index bytes / container payload capacity`` and each salt
        to at least its own records' share.

        Entries in retired (quarantined) segments are not counted, as
        capacity excludes those slots.

        Pressure raises the total, and some salts, to at least
        ``pressure_watermark * capacity``. After the checkpoint budget refused
        a record because of committed records, the requesting salt when it has
        committed records, until a record of that size fits. After a store
        found no sub-slot of its class and no free slot, the salts whose
        eviction can make room (see ``_slot_pressure_salts_locked``), until
        that class can allocate again; it is not reported while an emptied
        segment waits for a checkpoint to release it, as that frees a slot
        without eviction. Without it, logical bytes can stay below the
        watermark while every segment holds an object, and stores fail
        without eviction. A salt's pressure ends with its last entry. Reading
        usage changes no state.

        Args:
            pressure_watermark: Eviction watermark of the adapter (1.0 when it
                has none).

        Returns:
            ``(capacity_bytes, total_bytes_used, bytes_by_cache_salt)`` from
            one snapshot. When pressure dominates, the per-salt values can sum
            to more than the total.
        """
        with self._lock:
            capacity = (
                self._max_slots - len(self._quarantined_slots)
            ) * self.slot_bytes
            payload_cap = self._meta_payload_capacity()
            # The payload drops one leading record separator.
            committed_index = (
                self._envelope_len(self._next_slot) - 1 + self._committed_record_bytes
            )
            total = max(self._stride_bytes, capacity * committed_index // payload_cap)
            by_salt = dict(self._stride_bytes_by_salt)
            for salt, record_bytes in self._record_bytes_by_salt.items():
                by_salt[salt] = max(
                    by_salt.get(salt, 0), capacity * record_bytes // payload_cap
                )
            floor = math.ceil(pressure_watermark * capacity)
            slot_pressure = {} if self._unpinned_parked else self._slot_pressure
            for salt in set(self._meta_pressure).union(*slot_pressure.values()):
                by_salt[salt] = max(by_salt.get(salt, 0), floor)
            if self._meta_pressure or self._meta_pressure_other or slot_pressure:
                total = max(total, floor)
            return capacity, total, by_salt

    def report_status(self) -> dict:
        """Return ``RawBlockCore.report_status`` plus segment counts.

        ``occupied_segment_count`` counts segments holding an object or a
        reservation (not parked or retired): the physical occupancy next to
        the logical usage. ``parked_segment_count`` counts emptied segments
        waiting for checkpoints. ``slot_refused_store_count`` counts stores
        refused because no sub-slot of their class and no slot was free. These
        are read under a separate lock acquisition, so they are advisory: they
        may not match the other fields exactly.
        """
        status = super().report_status()
        with self._lock:
            status["occupied_segment_count"] = sum(
                1 for seg in self._segments.values() if seg.owners and not seg.retired
            )
            status["parked_segment_count"] = len(self._parked_slots)
            status["slot_refused_store_count"] = self._slot_refused_stores
        return status

    def apply_loaded_state(self, data: dict[str, Any]) -> bool:
        """Reject a loaded state: size-class recovery reads both copies at startup.

        Raises:
            RuntimeError: Always.
        """
        raise RuntimeError("apply_loaded_state does not support slot size classes")

    def close(self) -> None:
        """Write a final checkpoint and close the device.

        The final checkpoint is written and the device closed under the
        checkpoint lock, so any writer that takes the lock afterwards sees
        checkpointing closed and no write is admitted after shutdown starts or
        outlives the device. Device close and thread cleanup also run when the
        final checkpoint fails unexpectedly.
        """
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._meta_stop_evt.set()
        self._force_checkpoint_evt.set()
        try:
            with self._checkpoint_lock:
                self._checkpoint_closed = True
                try:
                    self._checkpoint_once_locked(force=True)
                except (RuntimeError, OSError, ValueError):
                    logger.exception("RawBlockCore final checkpoint failed")
                finally:
                    assert self._io_engine is not None
                    self._io_engine.close()
        finally:
            if self._meta_thread is not None:
                self._meta_thread.join(timeout=5)
                self._meta_thread = None

    def _open_from_device(self) -> None:
        """Rebuild size-class state from both metadata copies at startup.

        Every slot a valid copy names stays gated by that copy; such a slot
        with no surviving entry becomes a parked segment of its recorded
        class. Only the newest copy is loaded, and only when
        ``load_checkpoint_on_init`` is set and its ``device_path`` matches;
        when nothing is loaded the named slots keep their class until this run
        has rewritten both copies, so the cache a normal restart would recover
        is not overwritten by another class.

        Raises:
            RuntimeError: If a metadata copy stays unreadable or holds a
                checkpoint written with another metadata magic or version.
        """
        self._gate = [set() for _ in self._meta_container_offsets()]
        self._offset_digits = len(str(self.capacity_bytes))
        # The envelope's size without the digits of next_slot.
        self._meta_envelope_base = (
            len(
                msgspec.json.encode(
                    {**self._checkpoint_envelope(0), "entries": msgspec.Raw(b"{}")}
                )
            )
            - 1
        )
        self._meta_envelope_bytes = self._envelope_len(self._max_slots)
        copies: list[tuple[int, int, dict[str, Any]]] = []
        for idx, container_offset in enumerate(self._meta_container_offsets()):
            copy = self._read_meta_copy(container_offset)
            if copy is not None and self._copy_matches_layout(copy[1]):
                copies.append((idx, *copy))
        if not copies:
            logger.info("RawBlockCore: no valid on-device metadata checkpoint found")
            return

        newest = max(copies, key=lambda copy: copy[1])
        self._meta_seq = newest[1]
        self._next_slot = max(int(data["next_slot"]) for _, _, data in copies)
        loaded_seq = None
        if self.load_checkpoint_on_init:
            if newest[2].get("device_path") in (None, "", self.device_path):
                loaded_seq = newest[1]
            else:
                logger.warning(
                    "Device metadata device_path mismatch; ignoring metadata"
                )
        else:
            logger.info("RawBlockCore: skipping on-device metadata checkpoint load")

        named: dict[int, list[_CopyRecord]] = {}
        for idx, seq, data in copies:
            per_slot = self._checked_copy_entries(seq, data)
            self._gate[idx] = set(per_slot)
            for slot, records in per_slot.items():
                named.setdefault(slot, []).extend(records)
        assert all(slot < self._next_slot for slot in named)

        classes = {
            slot: self._recovered_class(slot, recs) for slot, recs in named.items()
        }
        entries: dict[str, tuple[_Entry, str]] = {
            rec.key: (
                _Entry(
                    offset=rec.offset,
                    size=rec.size,
                    meta=self._recover_checkpoint_meta(rec.offset, rec.size, rec.entry),
                ),
                rec.salt,
            )
            for slot, recs in named.items()
            if classes[slot] != _HELD_CLASS
            for rec in recs
            if rec.seq == loaded_seq
        }
        if self.meta_verify_on_load and entries:
            stale = self._stale_entry_keys(
                [(key, entry) for key, (entry, _) in entries.items()]
            )
            for key in stale:
                del entries[key]
            if stale:
                self._meta_dirty_total += 1
                logger.warning(
                    "RawBlockCore dropped %d stale metadata entries after "
                    "slot-header validation",
                    len(stale),
                )

        with self._lock:
            survivors: dict[int, dict[int, tuple[str, str]]] = {}
            for key, (entry, salt) in entries.items():
                slot, rel = divmod(
                    entry.offset - self._data_base_offset, self.slot_bytes
                )
                cls = classes[slot]
                survivors.setdefault(slot, {})[rel // cls if cls else 0] = (key, salt)
            for slot, recs in named.items():
                cls = classes[slot]
                self._segments[slot] = _Segment(
                    cls=cls,
                    home_salt=recs[0].salt,
                    sub_slots=(
                        0
                        if cls == _HELD_CLASS
                        else self.slot_bytes // cls
                        if cls
                        else 1
                    ),
                    owners=survivors.get(slot, {}),
                    peak_owners=len(survivors.get(slot, {})),
                    # Nothing was loaded (load off, or a device_path alias):
                    # keep the copies' slots until this run replaced both.
                    pinned=loaded_seq is None,
                )
            for key, (entry, salt) in entries.items():
                self._index[key] = entry
                record = self._prepare_record(key, entry.size, entry.meta)
                self._reserved_records[key] = (
                    record.head + str(entry.offset).encode() + record.tail
                )
                self._reserved_record_bytes += len(self._reserved_records[key])
                self._commit_owner_locked(key, entry)
            for slot, seg in self._segments.items():
                self._set_open_locked(slot, seg)
                if not seg.owners:
                    self._park_locked(slot)
            self._free_slots = {
                slot: None
                for slot in range(self._next_slot)
                if slot not in self._segments
            }
        logger.info(
            "RawBlockCore opened %d checkpoint copies with slot size classes "
            "(entries=%d parked=%d next_slot=%d seq=%d device=%s)",
            len(copies),
            len(self._index),
            len(self._parked_slots),
            self._next_slot,
            self._meta_seq,
            self.device_path,
        )

    def _start_checkpoint_thread(self) -> None:
        """Start the checkpoint thread, also with periodic checkpoints off.

        It also serves the forced checkpoints blocked stores request.
        """
        self._meta_thread = threading.Thread(
            target=self._checkpoint_loop,
            daemon=True,
            name="raw-block-core-checkpoint",
        )
        self._meta_thread.start()

    def _checkpoint_loop(self) -> None:
        """Run periodic checkpoints and the forced ones blocked stores request.

        Forced checkpoints run at most once per second while a slot that
        blocked a store is still parked; after a failed write they retry once
        per interval, also with periodic checkpoints off.
        """
        interval = max(1, self.meta_checkpoint_interval_sec)
        next_forced = 0.0
        next_periodic = time.monotonic() + interval
        while not self._meta_stop_evt.is_set():
            with self._lock:
                if self._store_blocked:
                    self._store_blocked = False
                    self._blocking_slots |= {
                        slot
                        for slot in self._parked_slots
                        if not self._segments[slot].pinned
                    }
                self._blocking_slots &= self._parked_slots
                forced = bool(self._blocking_slots)
            deadline = min(next_periodic, next_forced) if forced else next_periodic
            self._force_checkpoint_evt.wait(max(0.0, deadline - time.monotonic()))
            if self._meta_stop_evt.is_set():
                return
            self._force_checkpoint_evt.clear()
            now = time.monotonic()
            if forced and now >= next_forced:
                try:
                    written = self._checkpoint_once(force=True, write_clean=True)
                except Exception:
                    logger.exception("Raw-block forced metadata checkpoint failed")
                    written = False
                next_forced = time.monotonic() + (1.0 if written else interval)
            elif now >= next_periodic:
                next_periodic = now + interval
                if self.meta_enable_periodic:
                    try:
                        self._checkpoint_once(force=False)
                    except Exception:
                        logger.exception(
                            "Periodic raw-block metadata checkpoint failed"
                        )

    def _free_entry_locked(self, encoded_key: str, entry: _Entry) -> None:
        """Return the sub-slot of an entry just removed from the index."""
        self._release_owner_locked(entry.offset, encoded_key, entry)

    def _quarantine_slot_locked(
        self, key: str, observed: _Entry, error: str
    ) -> list[str]:
        """Retire a failed slot, dropping only owners that overlap the failed read.

        Args:
            key: Encoded key the failed read was for (unused: every
                overlapping owner is dropped).
            observed: Entry whose payload read hit a media error.
            error: Error text from the I/O engine.

        Returns:
            Encoded keys removed from the index.
        """
        slot = self._offset_to_slot(observed.offset)
        read_start = observed.offset + self.header_bytes
        read_end = read_start + round_up(observed.size, self.block_align)
        self._last_payload_uecc = error
        seg = self._segments.get(slot)
        if slot not in self._quarantined_slots:
            self._quarantined_slots.add(slot)
            self._free_slots.pop(slot, None)
            self._remove_slot_from_affinity_pool_locked(slot)
            if seg is not None:
                base = self._slot_to_offset(slot)
                for sub, (owner, salt) in seg.owners.items():
                    entry = self._index.get(owner)
                    if entry is not None and entry.offset == base + sub * seg.cls:
                        self._charge_stride_locked(
                            salt, -self.object_stride(entry.size)
                        )
                        self._count_class_entry_locked(salt, seg.cls, -1)
                self._unbucket_locked(slot, seg)
                seg.retired = True
                if seg.owners:
                    self._set_open_locked(slot, seg)
                else:
                    self._drop_segment_locked(slot)
                    seg = None
            logger.error(
                "RawBlockCore quarantined slot %d on %s: %s",
                slot,
                self.device_path,
                error,
            )
        if seg is None:
            return []
        removed: list[str] = []
        base = self._slot_to_offset(slot)
        for sub, (key, _) in list(seg.owners.items()):
            offset = base + sub * seg.cls
            entry = self._index.get(key)
            if entry is not None and entry.offset == offset:
                if self._overlaps(offset, entry.size, read_start, read_end):
                    removed.append(key)
            elif self._overlaps(
                offset, self._inflight[key].meta.size, read_start, read_end
            ):
                self._inflight[key].canceled = True
        for key in removed:
            entry = self._index.pop(key)
            self._release_owner_locked(entry.offset, key, entry)
        self._meta_dirty_total += len(removed)
        return removed

    def _metadata_dirty_locked(self) -> bool:
        """Also count a segment emptied in this run and still parked as dirty.

        Checkpoints then keep running until the gate releases it.
        """
        return super()._metadata_dirty_locked() or any(
            self._segments[slot].emptied for slot in self._parked_slots
        )

    def _checkpoint_once(self, force: bool, *, write_clean: bool = False) -> bool:
        """Write a checkpoint unless ``close()`` already closed checkpointing.

        Args:
            force: Skip the idle and overdue checks.
            write_clean: Write even when nothing is dirty (forced checkpoints).

        Returns:
            True when a checkpoint was written.
        """
        with self._checkpoint_lock:
            if self._checkpoint_closed:
                return False
            return self._checkpoint_once_locked(force, write_clean=write_clean)

    def _checkpoint_once_locked(
        self, force: bool, *, write_clean: bool = False
    ) -> bool:
        """Write a checkpoint and move the gate, with ``_checkpoint_lock`` held.

        Once this run has written every container, slots named only by
        unloaded copies (load off) are no longer pinned.
        """
        if not self._checkpoint_due(force, write_clean=write_clean):
            return False

        snapshot_ts = time.monotonic()
        with self._lock:
            dirty_total = self._meta_dirty_total
            records = list(self._committed_records.values())
            next_slot = self._next_slot
            slots = set(self._committed_slots)
            target = self._meta_seq % self._meta_copy_count
            # Gate the snapshot's slots before writing: a write reported failed
            # may still land and be selected at the next start.
            self._gate[target] |= slots
        payload = msgspec.json.encode(
            {
                **self._checkpoint_envelope(next_slot),
                "entries": msgspec.Raw(b"{" + b"".join(records)[1:] + b"}"),
            }
        )
        written = self._write_checkpoint(payload, dirty_total)
        if written:
            with self._lock:
                self._meta_dirty_since = snapshot_ts
                self._gate[target] = slots
                if target not in self._written_containers:
                    self._written_containers.add(target)
                    if len(self._written_containers) == self._meta_copy_count:
                        self._unpin_locked()
                self._release_parked_locked()
        return written

    def _store_size_class_chunk(
        self,
        indexes: list[int],
        keys: Sequence[RawBlockKeySpec],
        objs: Sequence[MemoryObj],
        placement_ids: Sequence[PlacementId],
        results: list[bool],
        committed: list[tuple[int, int]],
    ) -> None:
        """Reserve, write in one submission, and commit or roll back a chunk.

        Records are prepared outside the core lock first, also for keys stored
        or in flight now (they can be deleted or rolled back before the lock is
        taken). An uncommitted store changes no checkpoint content, so a
        rollback leaves metadata clean. An unexpected exception during buffer
        preparation or the write releases the chunk's reservations.
        """
        prepared = {i: self._prepare_store(keys[i], objs[i]) for i in indexes}
        # This chunk's reservations: (request index, its own _Inflight).
        plan: list[tuple[int, _Inflight]] = []
        with self._lock:
            for i in indexes:
                # close() may have taken its final snapshot meanwhile.
                if self._closed:
                    break
                key, record = keys[i], prepared[i]
                if key.encoded in self._index:
                    results[i] = True
                    continue
                if key.encoded in self._inflight or record is None:
                    continue
                try:
                    offset = self._reserve_locked(key.encoded, record, placement_ids[i])
                except _CheckpointBudgetFull:
                    logger.warning(
                        "RawBlockCore: checkpoint budget (meta_total_bytes) is "
                        "full; not storing key %s",
                        key.encoded,
                    )
                    continue
                except RuntimeError:
                    logger.warning(
                        "RawBlockCore: no free slot available for key %s", key.encoded
                    )
                    continue
                metadata = objs[i].metadata
                inflight = self._inflight[key.encoded] = _Inflight(
                    offset=offset,
                    meta=DiskCacheMetadata(
                        path=f"{self.device_path}@{offset}",
                        size=record.payload_len,
                        shape=metadata.shape,
                        dtype=metadata.dtype,
                        cached_positions=metadata.cached_positions,
                        fmt=metadata.fmt,
                        pin_count=0,
                    ),
                )
                plan.append((i, inflight))
        if not plan:
            return

        writes: list[tuple[int, _Inflight]] = []
        write_succeeded = False
        finished = False
        try:
            write_succeeded = self._write_size_class_chunk(
                plan, keys, objs, placement_ids, writes
            )
            finished = True
        finally:
            if not finished:
                with self._lock:
                    # A key released early after a failed preparation can be
                    # reserved again by another store: release only our own.
                    for i, inflight in plan:
                        encoded_key = keys[i].encoded
                        if self._inflight.get(encoded_key) is inflight:
                            del self._inflight[encoded_key]
                            self._release_owner_locked(inflight.offset, encoded_key)

        with self._lock:
            for i, inflight in writes:
                encoded_key = keys[i].encoded
                del self._inflight[encoded_key]
                if not write_succeeded or inflight.canceled:
                    self._release_owner_locked(inflight.offset, encoded_key)
                    continue
                entry = self._index[encoded_key] = _Entry(
                    offset=inflight.offset, size=inflight.meta.size, meta=inflight.meta
                )
                self._commit_owner_locked(encoded_key, entry)
                self._meta_dirty_total += 1
                results[i] = True
                committed.append((i, inflight.meta.size))

    def _write_size_class_chunk(
        self,
        plan: list[tuple[int, _Inflight]],
        keys: Sequence[RawBlockKeySpec],
        objs: Sequence[MemoryObj],
        placement_ids: Sequence[PlacementId],
        writes: list[tuple[int, _Inflight]],
    ) -> bool:
        """Write a chunk's headers and payloads in one submission.

        A key whose buffers cannot be prepared is released here; the others
        are appended to ``writes``.

        Returns:
            Whether the device write succeeded (True when nothing was written).
        """
        assert self._io_engine is not None
        hdr_total = (
            round_up(self.header_bytes, self.block_align)
            if self._requires_transfer_alignment
            else self.header_bytes
        )
        offsets: list[int] = []
        buffers: list[Any] = []
        payload_lens: list[int] = []
        total_lens: list[int] = []
        write_placement_ids: list[PlacementId] = []
        with ExitStack() as released_buffers:
            for i, inflight in plan:
                encoded_key = keys[i].encoded
                offset = inflight.offset
                try:
                    header_buf = released_buffers.enter_context(
                        self._io_engine.lease_buffer(self.header_bytes)
                    )
                    self._encode_header_into_buffer(
                        header_buf, keys[i].slot_identity, len(objs[i].byte_array)
                    )
                    buf, payload_len, total_len = self._prepare_write_payload(objs[i])
                except (RuntimeError, ValueError, BufferError):
                    logger.exception(
                        "RawBlockCore buffer preparation failed for %s", encoded_key
                    )
                    with self._lock:
                        del self._inflight[encoded_key]
                        self._release_owner_locked(offset, encoded_key)
                    continue
                offsets.extend((offset, offset + self.header_bytes))
                buffers.extend((header_buf, buf))
                payload_lens.extend((hdr_total, payload_len))
                total_lens.extend((hdr_total, total_len))
                write_placement_ids.extend((placement_ids[i],) * 2)
                writes.append((i, inflight))
            if not writes:
                return True
            with self._lock:
                self._inflight_io_count += len(writes)
            try:
                self._write_buffers(
                    offsets, buffers, payload_lens, total_lens, write_placement_ids
                )
                return True
            except (RuntimeError, OSError, ValueError):
                logger.exception("RawBlockCore write failed")
                return False
            finally:
                with self._lock:
                    self._inflight_io_count -= len(writes)
                    self._last_io_ts = time.monotonic()

    def _prepare_store(
        self, key: RawBlockKeySpec, obj: MemoryObj
    ) -> _PreparedRecord | None:
        """Check a payload's fit and prepare its record, outside the core lock.

        Args:
            key: Raw-block key spec of the object.
            obj: Object to store.

        Returns:
            The prepared record, or None (logged) when the payload does not fit
            a slot or its record cannot be built; the key then fails without
            reserving anything.
        """
        payload_len = len(obj.byte_array)
        stride = self.object_stride(payload_len)
        logged = 0
        # Unlocked fast path; the claim below is made under the lock.
        if stride not in self._logged_strides:
            with self._lock:
                if (
                    stride not in self._logged_strides
                    and len(self._logged_strides) <= _MAX_LOGGED_STRIDES
                ):
                    self._logged_strides.add(stride)
                    logged = len(self._logged_strides)
        if logged:
            self._log_stride_fit(stride, logged)
        if not 0 < payload_len or stride > self.slot_bytes:
            logger.warning(
                "RawBlockCore: payload for key %s does not fit slot", key.encoded
            )
            return None
        try:
            return self._prepare_record(key.encoded, payload_len, obj.metadata)
        except (ValueError, TypeError, msgspec.EncodeError):
            logger.exception(
                "RawBlockCore: cannot build the checkpoint record of key %s",
                key.encoded,
            )
            return None

    def _log_stride_fit(self, stride: int, logged: int) -> None:
        """Log how the first objects of a size fit a segment (once per size).

        Size classes assume a small fixed set of sizes; after
        ``_MAX_LOGGED_STRIDES`` sizes one summary line ends the logging.
        """
        if logged > _MAX_LOGGED_STRIDES:
            logger.info(
                "RawBlockCore: more than %d object sizes; no longer logging "
                "new ones (slot size classes assume a small fixed size set)",
                _MAX_LOGGED_STRIDES,
            )
        elif stride <= self.slot_bytes:
            logger.info(
                "RawBlockCore: objects of stride %d take %d per %d-byte segment",
                stride,
                self.slot_bytes // stride,
                self.slot_bytes,
            )
        else:
            logger.error(
                "RawBlockCore: objects of stride %d do not fit the %d-byte "
                "segment; their stores fail. Set slot_bytes to at least %d "
                "(clear the metadata region first)",
                stride,
                self.slot_bytes,
                stride,
            )

    def _prepare_record(
        self,
        encoded_key: str,
        payload_len: int,
        metadata: MemoryObjMetadata | DiskCacheMetadata,
    ) -> _PreparedRecord:
        """Encode an entry's checkpoint record, all but its offset.

        Raises:
            ValueError: If the key is not an encoded ObjectKey.
            msgspec.EncodeError: If the metadata cannot be encoded.
        """
        entry = msgspec.json.encode(self._checkpoint_entry(0, payload_len, metadata))
        # ``offset`` is the struct's first field, so the record splits there.
        offset_prefix = b'{"offset":0'
        assert entry.startswith(offset_prefix)
        return _PreparedRecord(
            salt=decode_object_key(encoded_key).cache_salt,
            payload_len=payload_len,
            head=b"," + msgspec.json.encode(encoded_key) + b':{"offset":',
            tail=entry[len(offset_prefix) :],
        )

    def _reserve_locked(
        self, encoded_key: str, prepared: _PreparedRecord, placement_id: PlacementId
    ) -> int:
        """Reserve a sub-slot and charge its record to the checkpoint budget.

        The object takes a free sub-slot of its class in a segment of its own
        cache salt, else a whole free slot, else a sub-slot in another salt's
        segment. Nothing stays reserved when this raises.

        Args:
            encoded_key: Encoded raw-block key of the object.
            prepared: The object's prepared record.
            placement_id: FDP placement identifier of the write, or None.

        Returns:
            Byte offset of the object's header on the device.

        Raises:
            _CheckpointBudgetFull: If the record could make the index exceed
                one metadata container (checked first, so a refusal touches no
                allocator state).
            RuntimeError: If no sub-slot is free.
        """
        salt = prepared.salt
        # Every data offset has at most as many digits as the capacity.
        record_bound = len(prepared.head) + len(prepared.tail) + self._offset_digits
        payload_cap = self._meta_payload_capacity()
        peeked = None
        if self._index_bytes_locked() + record_bound > payload_cap:
            peeked = self._check_budget_exactly_locked(
                prepared, placement_id, payload_cap
            )
        cls = self._size_class(prepared.payload_len)
        slot = self._pick_open_segment_locked(cls, salt, placement_id)
        if slot is None:
            try:
                slot = self._offset_to_slot(self._allocate_slot_locked(placement_id))
            except RuntimeError:
                slot = self._pick_open_segment_locked(cls, None, placement_id)
                if slot is None:
                    # Fail at once, as on a full device; the checkpoint thread
                    # releases any parked slots that blocked this store.
                    if self._unpinned_parked:
                        self._store_blocked = True
                        self._force_checkpoint_evt.set()
                    self._slot_pressure[cls] = self._slot_pressure_salts_locked(
                        cls, salt
                    )
                    self._slot_refused_stores += 1
                    raise
            else:
                assert self._slot_eligible(slot)
                self._segments[slot] = _Segment(
                    cls=cls,
                    home_salt=salt,
                    sub_slots=self.slot_bytes // cls if cls else 1,
                )
        seg = self._segments[slot]
        self._unbucket_locked(slot, seg)
        sub = seg.take((encoded_key, salt))
        self._bucket_locked(slot, seg)
        seg.emptied = False
        self._unpark_locked(slot)
        self._set_slot_placement_id_locked(slot, placement_id)
        self._set_open_locked(slot, seg)
        offset = self._slot_to_offset(slot) + sub * seg.cls
        # The exact budget check measured the offset this reservation takes.
        assert peeked is None or offset == peeked
        record = prepared.head + str(offset).encode() + prepared.tail
        self._reserved_records[encoded_key] = record
        self._reserved_record_bytes += len(record)
        return offset

    def _size_class(self, payload_len: int) -> int:
        """Return a payload's class: its stride, or the whole-slot class (k=1)."""
        stride = self.object_stride(payload_len)
        return stride if self.slot_bytes // stride > 1 else _WHOLE_SLOT_CLASS

    def _slot_eligible(self, slot: int) -> bool:
        """Return whether no checkpoint copy can name ``slot``, so it may change class.

        Every path that hands a slot back to the slot allocator checks this.
        """
        return all(slot not in gate for gate in self._gate)

    def _pick_open_segment_locked(
        self,
        cls: int,
        home_salt: str | None,
        placement_id: PlacementId,
        *,
        count: bool = True,
    ) -> int | None:
        """Return a segment slot of class ``cls`` with a free sub-slot.

        Args:
            cls: Size class of the object.
            home_salt: Only segments of this home salt (preferring, with FDP
                slot affinity, the most recent one last written with
                ``placement_id``), or, when None, the first home-salt pool of
                the class that has an open segment.
            placement_id: FDP placement identifier of the write, or None.
            count: Whether to count FDP affinity hits and fallbacks.

        Returns:
            The most recently used open slot of the chosen pool, or None when
            no such segment exists.
        """
        pools = self._open_segments.get(cls)
        if not pools:
            return None
        pool = pools.get(home_salt) if home_salt is not None else None
        if home_salt is None:
            pool = next(iter(pools.values()))
        elif not pool:
            return None
        if self.fdp_slot_affinity_enabled and placement_id is not None:
            matching = (
                self._open_by_placement.get((cls, home_salt, placement_id))
                if home_salt is not None
                else None
            )
            if matching:
                self._fdp_slot_affinity_hit_count += count
                return next(reversed(matching))
            self._fdp_slot_affinity_fallback_count += count
        assert pool is not None
        return next(reversed(pool))

    def _set_open_locked(self, slot: int, seg: _Segment) -> None:
        """List ``slot`` as its pools' most recent open segment, or unlist it."""
        is_open = seg.has_free() and not seg.retired and slot in self._segments
        pools = self._open_segments.setdefault(seg.cls, {})
        pool = pools.setdefault(seg.home_salt, {})
        pool.pop(slot, None)
        if is_open:
            pool[slot] = None
        elif not pool:
            del pools[seg.home_salt]
            if not pools:
                del self._open_segments[seg.cls]
        if not self.fdp_slot_affinity_enabled:
            return
        if seg.placement_key is not None:
            by_placement = self._open_by_placement[seg.placement_key]
            by_placement.pop(slot, None)
            if not by_placement:
                del self._open_by_placement[seg.placement_key]
        placement_id = self._slot_placement_ids.get(slot)
        seg.placement_key = (
            (seg.cls, seg.home_salt, placement_id)
            if is_open and placement_id is not None
            else None
        )
        if seg.placement_key is not None:
            self._open_by_placement.setdefault(seg.placement_key, {})[slot] = None

    def _check_budget_exactly_locked(
        self, prepared: _PreparedRecord, placement_id: PlacementId, payload_cap: int
    ) -> int | None:
        """Check the budget for the offset and next_slot the store would get.

        The fast path bounds both by their widest form; this rechecks with the
        actual widths, changing no allocator state. Evicting helps only when
        committed records are in the way: not for in-flight reservations, nor
        for a record larger than an empty index, so only then is pressure
        recorded.

        Returns:
            The offset the reservation will take, or None when no sub-slot is
            free (the reservation then fails as on a full device).

        Raises:
            _CheckpointBudgetFull: If the record does not fit.
        """
        # No eviction makes a record fit that exceeds an empty copy even at
        # the shortest offset: refused without pressure.
        shortest = (
            len(prepared.head) + len(str(self._data_base_offset)) + len(prepared.tail)
        )
        if self._envelope_len(self._next_slot) - 1 + shortest > payload_cap:
            raise _CheckpointBudgetFull("record exceeds an empty checkpoint copy")
        candidate = self._peek_offset_locked(
            self._size_class(prepared.payload_len), prepared.salt, placement_id
        )
        if candidate is None:
            return None
        offset, next_slot = candidate
        record_len = len(prepared.head) + len(str(offset)) + len(prepared.tail)
        # Every record carries a leading separator the payload drops once.
        envelope = self._envelope_len(next_slot) - 1
        committed = envelope + self._committed_record_bytes + record_len
        if committed + self._reserved_record_bytes <= payload_cap:
            return offset
        if committed > payload_cap and envelope + record_len <= payload_cap:
            if prepared.salt in self._record_bytes_by_salt:
                self._meta_pressure[prepared.salt] = max(
                    self._meta_pressure.get(prepared.salt, 0), record_len
                )
            else:
                self._meta_pressure_other = max(self._meta_pressure_other, record_len)
        raise _CheckpointBudgetFull("checkpoint index is full")

    def _peek_offset_locked(
        self, cls: int, salt: str, placement_id: PlacementId
    ) -> tuple[int, int] | None:
        """Return ``(offset, next_slot)`` a reservation would get, changing nothing.

        Takes the order of ``_reserve_locked``: an open segment of the salt,
        else the slot ``_allocate_slot_locked`` would take, else another
        salt's open segment.
        """
        slot = self._pick_open_segment_locked(cls, salt, placement_id, count=False)
        if slot is None:
            free = self._peek_free_slot_locked(placement_id)
            if free < self._max_slots:
                return self._slot_to_offset(free), max(self._next_slot, free + 1)
            slot = self._pick_open_segment_locked(cls, None, placement_id, count=False)
            if slot is None:
                return None
        seg = self._segments[slot]
        return self._slot_to_offset(slot) + seg.peek() * seg.cls, self._next_slot

    def _envelope_len(self, next_slot: int) -> int:
        """Return the checkpoint payload size without entries at ``next_slot``."""
        return self._meta_envelope_base + len(str(next_slot))

    def _index_bytes_locked(self) -> int:
        """Return the checkpoint size of the index, reservations included."""
        return (
            self._meta_envelope_bytes
            + self._reserved_record_bytes
            + self._committed_record_bytes
        )

    def _commit_owner_locked(self, encoded_key: str, entry: _Entry) -> None:
        """Count a committed reservation in usage and in the checkpoint index."""
        slot, seg, sub = self._locate_owner_locked(entry.offset)
        _, salt = seg.owners[sub]
        record = self._reserved_records.pop(encoded_key)
        self._committed_records[encoded_key] = record
        self._reserved_record_bytes -= len(record)
        self._committed_record_bytes += len(record)
        self._record_bytes_by_salt[salt] = self._record_bytes_by_salt.get(
            salt, 0
        ) + len(record)
        if not seg.retired:
            self._charge_stride_locked(salt, self.object_stride(entry.size))
            self._count_class_entry_locked(salt, seg.cls, 1)
        self._unbucket_locked(slot, seg)
        seg.committed += 1
        self._bucket_locked(slot, seg)
        self._committed_slots.add(slot)

    def _release_owner_locked(
        self, offset: int, encoded_key: str, entry: _Entry | None = None
    ) -> None:
        """Return the sub-slot of a reservation or entry to its segment.

        Args:
            offset: Device offset of the object.
            encoded_key: Encoded raw-block key of the object.
            entry: The committed entry, or None for a reservation.
        """
        slot, seg, sub = self._locate_owner_locked(offset)
        self._unbucket_locked(slot, seg)
        _, salt = seg.release(sub)
        if entry is not None:
            record = self._committed_records.pop(encoded_key)
            self._committed_record_bytes -= len(record)
            if not seg.retired:
                self._charge_stride_locked(salt, -self.object_stride(entry.size))
                self._count_class_entry_locked(salt, seg.cls, -1)
            remaining = self._record_bytes_by_salt[salt] - len(record)
            if remaining:
                self._record_bytes_by_salt[salt] = remaining
            else:
                del self._record_bytes_by_salt[salt]
                self._meta_pressure.pop(salt, None)
                for salts in self._slot_pressure.values():
                    salts.discard(salt)
            seg.committed -= 1
            if not seg.committed:
                self._committed_slots.discard(slot)
        else:
            self._reserved_record_bytes -= len(self._reserved_records.pop(encoded_key))
        self._bucket_locked(slot, seg)
        if seg.retired:
            if not seg.owners:
                self._drop_segment_locked(slot)
        else:
            self._set_open_locked(slot, seg)
            if not seg.owners:
                if seg.pinned or not self._slot_eligible(slot):
                    seg.emptied = not seg.pinned
                    self._park_locked(slot)
                    if self._slot_pressure and not seg.pinned:
                        # A refused store waits for this slot: release it soon.
                        self._store_blocked = True
                        self._force_checkpoint_evt.set()
                else:
                    self._drop_segment_locked(slot)
                    self._append_free_slot_locked(slot)
        self._expire_pressure_locked(seg.cls)

    def _charge_stride_locked(self, salt: str, stride: int) -> None:
        """Add ``stride`` (negative to remove) to the logical usage of ``salt``."""
        self._stride_bytes += stride
        value = self._stride_bytes_by_salt.get(salt, 0) + stride
        if value:
            self._stride_bytes_by_salt[salt] = value
        else:
            self._stride_bytes_by_salt.pop(salt, None)

    def _count_class_entry_locked(self, salt: str, cls: int, delta: int) -> None:
        """Add ``delta`` to the entries of ``salt`` in class ``cls``."""
        key = (salt, cls)
        value = self._class_entries.get(key, 0) + delta
        if value:
            self._class_entries[key] = value
        else:
            del self._class_entries[key]

    def _slot_pressure_salts_locked(self, cls: int, salt: str) -> set[str]:
        """Return the salts whose eviction can make room for class ``cls``.

        Those are the salts owning the committed entries of a segment with
        the fewest owners (not retired; among equals the one longest at that
        count), which per-salt eviction can empty to free a slot even when
        other salts' entries share it, and the requesting salt when it has
        entries of ``cls``.
        """
        salts: set[str] = set()
        if self._owner_buckets:
            bucket = self._owner_buckets[min(self._owner_buckets)]
            segment = self._segments[next(iter(bucket))]
            salts = {
                owner_salt
                for key, owner_salt in segment.owners.values()
                if key in self._index
            }
        if (salt, cls) in self._class_entries:
            salts.add(salt)
        return salts

    def _bucket_locked(self, slot: int, seg: _Segment) -> None:
        """List ``slot`` under its owner count if it is a pressure candidate."""
        if seg.committed and not seg.retired:
            self._owner_buckets.setdefault(len(seg.owners), {})[slot] = None

    def _unbucket_locked(self, slot: int, seg: _Segment) -> None:
        """Unlist ``slot`` before its owners, entries or retirement change."""
        if seg.committed and not seg.retired:
            bucket = self._owner_buckets[len(seg.owners)]
            del bucket[slot]
            if not bucket:
                del self._owner_buckets[len(seg.owners)]

    def _locate_owner_locked(self, offset: int) -> tuple[int, _Segment, int]:
        """Return ``(slot, segment, sub-slot index)`` of an object offset."""
        slot = self._offset_to_slot(offset)
        seg = self._segments[slot]
        sub = (offset - self._slot_to_offset(slot)) // seg.cls if seg.cls > 0 else 0
        return slot, seg, sub

    def _drop_segment_locked(self, slot: int) -> None:
        """Forget the segment of ``slot``; the caller decides where the slot goes."""
        self._unpark_locked(slot)
        seg = self._segments.pop(slot)
        self._set_open_locked(slot, seg)

    def _park_locked(self, slot: int) -> None:
        """Mark the empty segment of ``slot`` parked."""
        if slot not in self._parked_slots:
            self._parked_slots.add(slot)
            self._unpinned_parked += not self._segments[slot].pinned

    def _unpark_locked(self, slot: int) -> None:
        """Unmark ``slot`` parked, if it was."""
        if slot in self._parked_slots:
            self._parked_slots.remove(slot)
            self._unpinned_parked -= not self._segments[slot].pinned

    def _expire_pressure_locked(self, cls: int | None = None) -> None:
        """Drop pressure whose refused record or size class now fits.

        Args:
            cls: Class of the segment that just freed a sub-slot, the only
                class that can have gained one; None when only whole slots
                were freed.
        """
        # A record fits when the payload, which drops one leading separator,
        # stays within the container.
        room = (
            self._meta_payload_capacity()
            - (self._envelope_len(self._next_slot) - 1)
            - self._committed_record_bytes
        )
        for salt in [s for s, size in self._meta_pressure.items() if size <= room]:
            del self._meta_pressure[salt]
        if self._meta_pressure_other <= room:
            self._meta_pressure_other = 0
        if not self._slot_pressure:
            return
        if self._peek_free_slot_locked() < self._max_slots:
            self._slot_pressure.clear()
        elif cls in self._slot_pressure and cls in self._open_segments:
            del self._slot_pressure[cls]

    def _release_parked_locked(self) -> None:
        """Return parked slots that no checkpoint copy names to the allocator."""
        released = [
            slot
            for slot in self._parked_slots
            if not self._segments[slot].pinned and self._slot_eligible(slot)
        ]
        for slot in released:
            self._drop_segment_locked(slot)
            self._append_free_slot_locked(slot)
        self._expire_pressure_locked()

    def _overlaps(self, offset: int, size: int, start: int, end: int) -> bool:
        """Return whether an object's sub-slot overlaps ``[start, end)``."""
        return offset < end and start < offset + self.object_stride(size)

    def _unpin_locked(self) -> None:
        """Stop keeping slots for copies this run has now overwritten."""
        for slot, seg in self._segments.items():
            if seg.pinned:
                seg.pinned = False
                if slot in self._parked_slots:
                    seg.emptied = True
                    self._unpinned_parked += 1

    def _read_meta_copy(self, container_offset: int) -> Optional[tuple[int, Any]]:
        """Read one metadata copy, telling an absent copy from an unreadable one.

        Args:
            container_offset: Byte offset of the metadata container.

        Returns:
            ``(seq, decoded payload)`` for a valid copy, or None when the bytes
            were read and the header, CRC or JSON does not match (absent).

        Raises:
            RuntimeError: If the copy stays unreadable, or holds a valid
                checkpoint written with another metadata magic or version (it
                could be selected again after a config change back).
        """
        header = self._read_meta_bytes(container_offset, self.block_align)
        magic, version, seq, payload_len, crc = _META_HEADER_STRUCT.unpack(
            header[: _META_HEADER_STRUCT.size]
        )
        if not 0 < payload_len <= self._meta_payload_capacity():
            return None
        payload = self._read_meta_bytes(
            container_offset + self.block_align, payload_len
        )
        if zlib.crc32(payload) & 0xFFFFFFFF != crc:
            return None
        if magic != self.meta_magic or version != self.meta_version:
            raise RuntimeError(
                f"RawBlockCore: metadata copy at offset {container_offset} on "
                f"{self.device_path} was written with meta_magic={magic!r} "
                f"meta_version={version}; slot size classes cannot start "
                "without knowing which slots it names. Restore that config or "
                "clear the metadata region (the cache is lost)."
            )
        try:
            return int(seq), json.loads(payload)
        except ValueError:
            return None

    def _read_meta_bytes(self, offset: int, length: int) -> bytes:
        """Read metadata bytes, retrying I/O errors.

        Raises:
            RuntimeError: If every attempt fails; names the remedy.
        """
        total_len = round_up(length, self.block_align)
        assert self._io_engine is not None
        for _ in range(_META_READ_ATTEMPTS):
            with self._io_engine.lease_buffer(total_len) as buf:
                try:
                    if all(self._read_buffers([offset], [buf], [length], [total_len])):
                        return bytes(buf[:length])
                except (OSError, RuntimeError):
                    logger.exception("RawBlockCore metadata read at %d failed", offset)
        raise RuntimeError(
            f"RawBlockCore: metadata at offset {offset} on {self.device_path} is "
            f"unreadable after {_META_READ_ATTEMPTS} attempts; slot size classes "
            "cannot start without it. Fix the device, or clear the metadata "
            f"region (the first {self.meta_total_bytes} bytes; the cache is lost)."
        )

    def _copy_matches_layout(self, data: Any) -> bool:
        """Return whether a checkpoint copy has this core's layout.

        Unlike dev's load, a ``device_path`` alias still matches: the copy can
        be selected by a later start, so its slots must stay gated.
        """
        if not isinstance(data, dict) or data.get("version") != 1:
            return False
        expected = self._checkpoint_envelope(0)
        for name in (
            "block_align",
            "header_bytes",
            "slot_bytes",
            "meta_total_bytes",
            "meta_magic",
            "meta_version",
        ):
            if data.get(name, expected[name]) != expected[name]:
                logger.warning("Device metadata %s mismatch; ignoring metadata", name)
                return False
        next_slot = data.get("next_slot")
        return isinstance(next_slot, int) and 0 <= next_slot <= self._max_slots

    def _checked_copy_entries(
        self, seq: int, data: dict[str, Any]
    ) -> dict[int, list[_CopyRecord]]:
        """Return a copy's entries that pass the fixed checks, by slot.

        An entry needs integer ``offset`` and ``size``, a positive size whose
        stride fits a slot, a decodable key, a slot below the copy's
        ``next_slot`` and an offset at one of its class's sub-slots. A slot
        whose entries mix classes or share an offset loses all of them: only a
        corrupt checkpoint produces that, and every later load drops them
        again, so the slot needs no gate.

        Args:
            seq: Sequence number of the copy.
            data: The copy's decoded payload.

        Returns:
            Slot -> records of the entries that passed.
        """
        entries = data.get("entries")
        if not isinstance(entries, dict):
            return {}
        per_slot: dict[int, list[_CopyRecord]] = {}
        for key, entry in entries.items():
            if not isinstance(entry, dict):
                continue
            offset, size = entry.get("offset"), entry.get("size")
            # Version-1 offsets and sizes are JSON integers (bool is not).
            if type(offset) is not int or type(size) is not int:
                continue
            stride = self.object_stride(size)
            if size <= 0 or stride > self.slot_bytes:
                continue
            slot, rel = divmod(offset - self._data_base_offset, self.slot_bytes)
            if not 0 <= slot < data["next_slot"] or rel % stride:
                continue
            if rel // stride >= self.slot_bytes // stride:
                continue
            try:
                salt = decode_object_key(key).cache_salt
            except ValueError:
                continue
            per_slot.setdefault(slot, []).append(
                _CopyRecord(seq, key, offset, size, self._size_class(size), entry, salt)
            )
        return {
            slot: records
            for slot, records in per_slot.items()
            if len({rec.cls for rec in records}) == 1
            and len({rec.offset for rec in records}) == len(records)
        }

    def _recovered_class(self, slot: int, records: list[_CopyRecord]) -> int:
        """Return the class of a slot named by one or both checkpoint copies.

        Copies that disagree only at the slot base (dev's same-offset reuse,
        e.g. a device written by dev) leave the slot whole-slot only: taking
        either copy's sub-slot layout could overwrite the other copy's object.
        A disagreement inside the slot only comes from a corrupt copy; the slot
        is then held until neither copy names it.
        """
        classes = {rec.cls for rec in records}
        if len(classes) == 1:
            return classes.pop()
        if all(rec.offset == self._slot_to_offset(slot) for rec in records):
            return _WHOLE_SLOT_CLASS
        return _HELD_CLASS
