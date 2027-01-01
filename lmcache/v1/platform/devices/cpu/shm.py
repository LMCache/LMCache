# SPDX-License-Identifier: Apache-2.0
"""CPU-only KV-cache IPC wrapper backed by POSIX shared memory.

Mirrors the GPU-mode CUDA-IPC zero-copy semantics for hosts without an
accelerator: client and LMCache mp server map the **same** physical
pages so transfers are pointer-shuffles rather than memcpys.

Bound to ``device_type="cpu"`` via
:attr:`~lmcache.v1.platform.devices.cpu.CpuDeviceSpec.ipc_wrapper_cls`, so the
multiprocess adapter can dispatch by ``tensor.device.type`` without
any if/elif chain.
"""

# Future
from __future__ import annotations

# Standard
from typing import ClassVar, NamedTuple
import ctypes
import itertools
import os
import re
import threading
import time
import weakref

# Third Party
import msgspec
import torch

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
from lmcache.v1.platform.devices.cpu.ipc_wire import CpuShmIPCData
from lmcache.v1.platform.posix_shm import (
    shm_create_readwrite,
    shm_map_readwrite,
    shm_munmap,
    shm_unlink,
)

logger = init_logger(__name__)

# Re-export POSIX-SHM primitives so existing callers keep working.
# The canonical home is :mod:`lmcache.v1.platform.posix_shm`; new
# code (e.g. the MP non-GPU SHM transport) should import from there.
__all__ = [
    "CpuShmTensorWrapper",
    "inject_stale_cache_entry_for_test",
    "migrate_to_shm_and_wrap",
    "shm_create_readwrite",
    "shm_map_readwrite",
    "shm_munmap",
    "shm_unlink",
]

# ---------------------------------------------------------------------------
# Wrapper class                                                             #
# ---------------------------------------------------------------------------


class CpuShmTensorWrapper(DeviceIPCWrapper):
    """IPC wrapper for CPU tensors backed by POSIX shared memory.

    Used by the ``lmcache bench kvcache --mode cpu`` path and engine
    CPU integrations so that the client and the LMCache mp server
    map the **same** physical pages for the KV cache, mirroring the
    GPU-mode CUDA-IPC zero-copy semantics.

    Subclassing :class:`DeviceIPCWrapper` is load-bearing for the same
    reason :class:`RawCudaIPCWrapper` does it: all wire-level KV-cache
    wrappers share the single message codec registered for
    ``DeviceIPCWrapper``. An explicit descriptor tag preserves the subclass
    identity so ``to_tensor`` dispatches correctly on both sides.
    """

    #: ``torch.device.type`` this wrapper handles. Kept as a class-level
    #: constant so external tooling / tests can introspect the binding
    #: without instantiating the wrapper.
    device_type: ClassVar[str] = "cpu"
    wire_type: ClassVar[type[msgspec.Struct]] = CpuShmIPCData

    # POSIX shared-memory name (``/lmcache_...``) -- leading ``/`` is
    # required by ``shm_open(3)`` on both Linux and macOS.
    SHM_NAME_PREFIX = "/lmcache_kv_"

    @classmethod
    def wrap(cls, tensor: torch.Tensor) -> "CpuShmTensorWrapper":
        """Factory used by
        :func:`~lmcache.v1.platform.resolve_kv_wrapper_factory`.

        Delegates to :func:`migrate_to_shm_and_wrap`, which migrates the
        tensor's storage to a POSIX SHM segment so the LMCache mp server
        can map the same physical pages.

        Args:
            tensor: A contiguous CPU tensor to migrate and wrap.

        Returns:
            A new :class:`CpuShmTensorWrapper` referencing the SHM
            segment that now backs ``tensor``.
        """
        return migrate_to_shm_and_wrap(tensor)

    def __init__(
        self,
        tensor: torch.Tensor,
        shm_name: str,
        segment_nbytes: int | None = None,
    ) -> None:
        """Describe ``tensor``'s view of the SHM segment ``shm_name``.

        Args:
            tensor: The (already SHM-backed) CPU tensor to describe.
            shm_name: POSIX SHM name of the backing segment, or ``""``
                for empty tensors that carry no segment.
            segment_nbytes: Byte length of the SHM segment. Defaults to
                the tensor's own span (``numel * element_size``); pass
                the storage's byte size when views share one segment.

        Raises:
            ValueError: If the tensor is not a contiguous CPU tensor,
                or its view does not fit inside the segment.
        """
        if tensor.device.type != "cpu":
            raise ValueError(
                "CpuShmTensorWrapper requires a CPU tensor, got %s" % tensor.device
            )
        if not tensor.is_contiguous():
            raise ValueError("CpuShmTensorWrapper requires a contiguous tensor")

        self.shm_name = shm_name
        # ``nbytes`` is the mmap length on the receiving side.
        view_nbytes = tensor.numel() * tensor.element_size()
        self.nbytes = view_nbytes if segment_nbytes is None else segment_nbytes

        # DeviceIPCWrapper interface fields. ``handle`` / ``device_uuid``
        # are unused on the CPU path but kept to satisfy the base
        # contract used by equality checks.
        self.handle = None
        self.dtype = tensor.dtype
        self.shape = tuple(tensor.shape)
        self.stride = tuple(tensor.stride())
        self.storage_offset = int(tensor.storage_offset())
        self.device_uuid = "cpu"

        # The view must land inside the segment, or ``to_tensor`` on
        # the receiving side would read past the mapping.
        view_end = (self.storage_offset * tensor.element_size()) + view_nbytes
        if self.shm_name and view_end > self.nbytes:
            raise ValueError(
                "CpuShmTensorWrapper: view ends at byte %d but the SHM "
                "segment is only %d bytes; a nonzero storage_offset "
                "requires a segment covering the whole backing storage"
                % (view_end, self.nbytes)
            )

    def to_wire(self) -> CpuShmIPCData:
        """Return the shared-memory name, size and tensor metadata."""
        return CpuShmIPCData(
            version=1,
            metadata=self.wire_metadata(),
            shm_name=self.shm_name,
            nbytes=self.nbytes,
        )

    @classmethod
    def from_wire(cls, data: msgspec.Struct) -> "CpuShmTensorWrapper":
        """Restore a shared-memory descriptor without mapping the segment."""
        if not isinstance(data, CpuShmIPCData):
            raise ValueError("Expected CPU SHM IPC descriptor")
        obj = object.__new__(cls)
        obj.restore_metadata(data.metadata)
        obj.handle = None
        obj.shm_name = data.shm_name
        obj.nbytes = data.nbytes
        return obj

    def to_tensor(self) -> torch.Tensor:
        """Reconstruct the tensor by mapping the same SHM segment.

        The returned tensor owns the mmap: a ``weakref.finalize`` hook
        runs ``munmap`` once the tensor (and any views derived from it)
        is garbage-collected, so the per-process virtual address space
        does not leak across repeated ``to_tensor`` calls. Wrappers
        sharing one segment map it independently (pages are shared).

        We rebuild the view through ``as_strided`` so the original
        memory layout (stride / storage_offset / memory_format) is
        replayed faithfully on the receiving side; reshape would
        silently re-coalesce strides and lose, e.g., channels_last.
        """
        # Empty tensors carry no SHM segment (mmap with length 0 is
        # undefined / EINVAL on POSIX); rebuild the empty view in-process.
        if self.nbytes == 0:
            return torch.empty(self.shape, dtype=self.dtype)
        addr = shm_map_readwrite(self.shm_name, self.nbytes)
        _track_mapped_shm_segment(self.shm_name)
        # ``torch.frombuffer`` requires a writable buffer; build one
        # via ctypes so the resulting torch tensor shares storage
        # with the SHM mapping (zero copy across processes).
        buf_type = ctypes.c_uint8 * self.nbytes
        buf = buf_type.from_address(addr)
        flat = torch.frombuffer(buf, dtype=torch.uint8)
        # Truncate to a multiple of the element size before the typed
        # view: a whole-storage segment is not guaranteed to divide
        # evenly by this view's dtype width.
        itemsize = self.dtype.itemsize
        typed = flat[: self.nbytes - (self.nbytes % itemsize)].view(self.dtype)
        out = torch.as_strided(typed, self.shape, self.stride, self.storage_offset)
        # Pin the mmap to the *storage*, not the outer tensor: views
        # (reshape / slicing) create new tensor objects that share the
        # storage but do not inherit Python attributes, so a finalizer
        # attached to ``out`` would munmap as soon as ``out`` is GC'd
        # even when a view is still reading the SHM segment.
        # ``UntypedStorage`` is shared across views, so finalizing on it
        # only fires once every view is also dropped.
        storage = out.untyped_storage()
        # ``torch.frombuffer`` does not keep the exported ctypes buffer
        # alive by itself, so ``buf`` must outlive every tensor view of
        # the mapping. Hand it to the storage finalizer instead of
        # pinning ``flat`` in a process-wide dict: ``flat`` shares
        # storage with ``out``, so a dict entry holding ``flat`` would
        # keep the storage alive and the finalizer (the only code that
        # unmaps) could never run (LMCache#7859). The finalizer holds
        # ``buf`` without referencing the storage, so it fires once the
        # last view of the storage is dropped.
        weakref.finalize(storage, _release_shm_segment, buf, addr, self.nbytes)
        return out


# ---------------------------------------------------------------------------
# Migrate-and-wrap factory (used by the multiprocess adapter)              #
# ---------------------------------------------------------------------------


# Registry record for one migrated backing storage:
# ``(origin_ref, shm_storage_ref, shm_name, segment_nbytes)``.
# ``origin_ref`` weak-references the storage the entry was keyed for (a
# CPython id-recycling collision reads as a miss); ``shm_storage_ref``
# weak-references the SHM-backed storage so a hit can re-point sibling
# views without the registry keeping the segment alive.
_ShmSegmentRecord = tuple[
    "weakref.ReferenceType[object]",
    "weakref.ReferenceType[object]",
    str,
    int,
]


# Per-process registry of SHM segments we have created, so each backing
# storage is migrated only once no matter how many of its views are
# wrapped. Keyed by ``id(untyped_storage)``; PyTorch preserves the
# ``UntypedStorage`` PyObject for the lifetime of its C++ impl, so the
# id is stable while any view is alive. Each record is inserted under
# two keys -- the original storage and the SHM-backed one -- so both
# "wrap a sibling view" and "re-wrap a migrated tensor" hit.
_CPU_SHM_SEGMENTS: dict[int, _ShmSegmentRecord] = {}
_CPU_SHM_LOCK = threading.Lock()
_CPU_SHM_COUNTER = itertools.count()


def _release_shm_segment(buf: object, addr: int, nbytes: int) -> None:
    """``munmap`` a mapping created by ``to_tensor``.

    Invoked by ``weakref.finalize`` on the tensor's ``UntypedStorage`` once
    every view of the mapping is gone, so views (e.g. ``reshape`` returning
    a new tensor without ``_lmcache_shm_buf``) cannot trigger a premature
    unmap that would turn into a use-after-free in the next read.

    Args:
        buf: The ctypes buffer exported to ``torch.frombuffer``. Held by
            the finalizer until this callback runs so it outlives every
            view of the mapping.
        addr: Base address of the mapping.
        nbytes: Length of the mapping.
    """
    del buf
    shm_munmap(addr, nbytes)


def _cleanup_shm_segment(
    origin_sid: int,
    shm_sid: int,
    shm_name: str,
    addr: int,
    nbytes: int,
) -> None:
    """Release the mmap, unlink, and forget both registry keys.

    Registered via ``weakref.finalize`` on the SHM-backed storage, so it
    fires only once the *last* view sharing the segment is gone.
    """
    with _CPU_SHM_LOCK:
        for sid in (origin_sid, shm_sid):
            # Only drop an entry still pointing at *this* segment; a
            # future storage reusing the id may already have replaced it.
            cached = _CPU_SHM_SEGMENTS.get(sid)
            if cached is not None and cached[2] == shm_name:
                _CPU_SHM_SEGMENTS.pop(sid, None)
    shm_munmap(addr, nbytes)
    shm_unlink(shm_name)


def migrate_to_shm_and_wrap(tensor: torch.Tensor) -> CpuShmTensorWrapper:
    """Re-point ``tensor``'s storage at a POSIX SHM segment, then wrap.

    Used as the registered ``"cpu"`` KV-wrapper factory: the LMCache mp
    server can mmap the same physical pages on the receiving side.

    The unit of migration is the tensor's *backing storage*: the first
    view of a storage to arrive copies the whole storage into a fresh
    SHM segment; every later view is re-pointed at that segment with
    its own ``storage_offset`` / stride preserved, so all views keep
    aliasing the same bytes. Views must be migrated *before* the buffer
    is written -- only the tensors handed in are re-pointed.

    The segment is released (``munmap`` + ``shm_unlink``) once the last
    migrated view of it is garbage-collected. Concurrent first-time
    migration of views sharing one storage is not supported; the
    register-time ``wrap_kv_caches`` loop wraps sequentially.
    """
    # First Party
    from lmcache.v1.common.kv_format.contiguity import (
        attempt_permute_to_contiguous_view,
    )

    # Validate and normalise the tensor *before* touching the registry
    # or mutating storage, so a bad input never leaves things half-done.
    normalized = attempt_permute_to_contiguous_view(tensor)
    if not isinstance(normalized, torch.Tensor):
        raise TypeError(
            "attempt_permute_to_contiguous_view returned %s, expected a tensor"
            % type(normalized)
        )
    if tensor.device.type != "cpu":
        raise ValueError(
            "migrate_to_shm_and_wrap requires a CPU tensor, got %s" % tensor.device
        )
    if not normalized.is_contiguous():
        raise ValueError("migrate_to_shm_and_wrap requires a contiguous tensor")

    if tensor.numel() == 0:
        # No SHM segment for empty tensors: ``mmap`` with length 0
        # is undefined / EINVAL on POSIX. ``to_tensor`` rebuilds an
        # empty view directly when ``shm_name`` is empty.
        return CpuShmTensorWrapper(tensor, "")

    storage = tensor.untyped_storage()
    segment_nbytes = storage.nbytes()

    # Fast path: the storage was already migrated (either this very
    # tensor, or a sibling view of the same buffer). Validate the hit
    # under the lock, re-point outside it.
    shm_storage: torch.UntypedStorage | None = None
    hit_name = ""
    hit_nbytes = 0
    with _CPU_SHM_LOCK:
        cached = _CPU_SHM_SEGMENTS.get(id(storage))
        if cached is not None:
            origin_ref, shm_storage_ref, cached_name, cached_nbytes = cached
            if origin_ref() is storage:
                resolved = shm_storage_ref()
                if resolved is not None:
                    shm_storage = resolved
                    hit_name = cached_name
                    hit_nbytes = cached_nbytes
            if shm_storage is None:
                # Stale entry: a recycled id, or a segment whose last
                # view already died. Fall through to a fresh migration.
                _CPU_SHM_SEGMENTS.pop(id(storage), None)

    if shm_storage is not None:
        if storage is not shm_storage:
            # Sibling view: re-point it, keeping its offset / layout.
            tensor.set_(
                shm_storage,
                normalized.storage_offset(),
                normalized.shape,
                normalized.stride(),
            )
            logger.debug(
                "Re-pointed sibling KV view (offset=%d) onto SHM %s",
                int(tensor.storage_offset()),
                hit_name,
            )
        return CpuShmTensorWrapper(tensor, hit_name, segment_nbytes=hit_nbytes)

    shm_name = _cpu_kv_shm_name(next(_CPU_SHM_COUNTER))
    # Perform the heavy work (syscall + copy + tensor mutation) outside
    # the lock to keep the critical section small.
    addr = shm_create_readwrite(shm_name, segment_nbytes)
    try:
        buf_type = ctypes.c_uint8 * segment_nbytes
        buf = buf_type.from_address(addr)
        shm_flat = torch.frombuffer(buf, dtype=torch.uint8)
        # Copy the whole origin storage so sibling views keep their
        # bytes and their offsets stay valid.
        src_flat = torch.empty(0, dtype=torch.uint8)
        src_flat.set_(storage)
        shm_flat.copy_(src_flat)
        shm_storage = shm_flat.untyped_storage()
        tensor.set_(
            shm_storage,
            normalized.storage_offset(),
            normalized.shape,
            normalized.stride(),
        )
    except Exception:
        # Make sure the SHM resources don't leak if migration fails
        # part-way (e.g. ``set_`` rejects an unusual stride).
        shm_munmap(addr, segment_nbytes)
        shm_unlink(shm_name)
        raise

    shm_storage_ref = weakref.ref(shm_storage)
    with _CPU_SHM_LOCK:
        _CPU_SHM_SEGMENTS[id(storage)] = (
            weakref.ref(storage),
            shm_storage_ref,
            shm_name,
            segment_nbytes,
        )
        _CPU_SHM_SEGMENTS[id(shm_storage)] = (
            shm_storage_ref,
            shm_storage_ref,
            shm_name,
            segment_nbytes,
        )
    # Unlink fires when the SHM-backed storage dies, i.e. once the last
    # view sharing the segment is garbage-collected.
    weakref.finalize(
        shm_storage,
        _cleanup_shm_segment,
        id(storage),
        id(shm_storage),
        shm_name,
        addr,
        segment_nbytes,
    )
    logger.info(
        "Migrated CPU KV backing storage (segment_nbytes=%d, view_offset=%d) to SHM %s",
        segment_nbytes,
        int(tensor.storage_offset()),
        shm_name,
    )
    return CpuShmTensorWrapper(tensor, shm_name, segment_nbytes=segment_nbytes)


def inject_stale_cache_entry_for_test(
    tensor: torch.Tensor,
    dead_ref: "weakref.ReferenceType[object]",
    stale_shm_name: str,
) -> None:
    """Test-only hook: pre-seed the registry with a stale entry.

    Lets unit tests reproduce the CPython id-reuse race -- where a
    fresh storage lands on the same id as a previously migrated and
    garbage-collected one -- without the per-test global-state
    surgery that would otherwise have to reach into the module's
    private dict / lock.
    """
    with _CPU_SHM_LOCK:
        _CPU_SHM_SEGMENTS[id(tensor.untyped_storage())] = (
            dead_ref,
            dead_ref,
            stale_shm_name,
            0,
        )


# ---------------------------------------------------------------------------
# Segment names and PID-namespace identity                                  #
# ---------------------------------------------------------------------------

# Linux: ``/lmcache_kv_<pid_ns_inode>_<creator pid>_<counter>``.
# Fallback when ``/proc/self/ns/pid`` cannot be read:
# ``/lmcache_kv_<creator pid>_<counter>``. See ``_cpu_kv_shm_name``.
_CPU_SHM_PREFIX_RE = re.escape(CpuShmTensorWrapper.SHM_NAME_PREFIX.lstrip("/"))
_CPU_SHM_NAME_TAGGED_RE = re.compile(r"^/?" + _CPU_SHM_PREFIX_RE + r"(\d+)_(\d+)_\d+$")
_CPU_SHM_NAME_LEGACY_RE = re.compile(r"^/?" + _CPU_SHM_PREFIX_RE + r"(\d+)_\d+$")


class _CpuShmName(NamedTuple):
    """Parsed CPU KV SHM name.

    Attributes:
        pid_ns_inode: Creator PID-namespace inode, or ``None`` for a legacy
            untagged name.
        creator_pid: PID encoded in the name, as seen in the creator's
            PID namespace.
    """

    pid_ns_inode: int | None
    creator_pid: int


def _pid_namespace_inode() -> int | None:
    """Return the inode of this process's PID namespace, or ``None``.

    Linux exposes the identifier as the inode of ``/proc/self/ns/pid``.
    Other platforms, and Linux hosts without that procfs entry, return
    ``None`` so callers can fall back to an untagged segment name.
    """
    try:
        return os.stat("/proc/self/ns/pid").st_ino
    except OSError:
        return None


def _cpu_kv_shm_name(counter: int) -> str:
    """Return a new CPU KV POSIX SHM name for this process.

    When the PID-namespace inode is available the name is
    ``/lmcache_kv_<pid_ns_inode>_<pid>_<counter>``. That tag lets a
    sweeper skip segments created in another PID namespace, which is
    required when LMCache and the engine share ``/dev/shm`` but not
    PIDs. When the inode cannot be read, the fallback name is
    ``/lmcache_kv_<pid>_<counter>``, which stays within macOS
    ``PSHMNAMLEN`` (31 bytes including the leading ``/``).

    Args:
        counter: Per-process segment counter that uniquifies names
            created by the same PID.

    Returns:
        A slash-prefixed POSIX SHM name.
    """
    pid = os.getpid()
    pid_ns_inode = _pid_namespace_inode()
    if pid_ns_inode is None:
        return "%s%d_%d" % (CpuShmTensorWrapper.SHM_NAME_PREFIX, pid, counter)
    return "%s%d_%d_%d" % (
        CpuShmTensorWrapper.SHM_NAME_PREFIX,
        pid_ns_inode,
        pid,
        counter,
    )


def _parse_cpu_shm_name(shm_name: str) -> _CpuShmName | None:
    """Parse a CPU KV SHM name, or return ``None`` if it is not one.

    Args:
        shm_name: POSIX SHM name, with or without a leading slash.

    Returns:
        The namespace inode (if tagged) and creator PID, or ``None``
        when ``shm_name`` is not a CPU KV segment name.
    """
    tagged = _CPU_SHM_NAME_TAGGED_RE.match(shm_name)
    if tagged is not None:
        return _CpuShmName(int(tagged.group(1)), int(tagged.group(2)))
    legacy = _CPU_SHM_NAME_LEGACY_RE.match(shm_name)
    if legacy is not None:
        return _CpuShmName(None, int(legacy.group(1)))
    return None


# ---------------------------------------------------------------------------
# Orphaned-segment cleanup (segments whose creating process died)            #
# ---------------------------------------------------------------------------

# How often the background sweeper looks for segments whose creator died.
_ORPHAN_SWEEP_INTERVAL_S = 5.0

# Segments this process mapped through ``to_tensor``. Used where ``/dev/shm``
# cannot be listed (e.g. macOS). Entries are dropped once unlinked.
_MAPPED_SHM_NAMES: set[str] = set()
_ORPHAN_SWEEP_LOCK = threading.Lock()
_orphan_sweeper: threading.Thread | None = None


def _pid_is_alive(pid: int) -> bool:
    """Best-effort liveness check for ``pid`` in this PID namespace.

    Unknown outcomes (e.g. the process belongs to another user) count as
    alive so a segment is never unlinked on a guess.
    """
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True
    return True


def _mapped_shm_path(shm_name: str) -> str:
    return "/dev/shm/" + shm_name.lstrip("/")


def _other_process_maps_segment(shm_name: str) -> bool:
    """Whether a process other than this one maps ``shm_name``.

    The creating engine keeps its segment mapped for as long as its KV
    cache tensors live, even after unregistering (sleep) and even when
    its PID as seen from this process differs (PID namespaces) or was
    reused. Such a segment must keep its name so the engine can register
    it again. Returns ``False`` where ``/proc`` cannot be listed.
    """
    if not os.path.isdir("/proc/self"):
        return False
    target = _mapped_shm_path(shm_name)
    me = str(os.getpid())
    try:
        pids = os.listdir("/proc")
    except OSError:
        return False
    for entry in pids:
        if not entry.isdigit() or entry == me:
            continue
        try:
            with open("/proc/%s/maps" % entry) as maps:
                for line in maps:
                    fields = line.rstrip("\n").split(" ", 5)
                    if (
                        len(fields) == 6
                        and fields[5].strip().removesuffix(" (deleted)") == target
                    ):
                        return True
        except OSError:
            # Exited meanwhile, or not inspectable.
            continue
    return False


def _candidate_shm_names() -> set[str]:
    """Collect CPU KV SHM segment names visible to this process."""
    with _ORPHAN_SWEEP_LOCK:
        names = set(_MAPPED_SHM_NAMES)
    try:
        names.update(
            "/" + entry
            for entry in os.listdir("/dev/shm")
            if entry.startswith(CpuShmTensorWrapper.SHM_NAME_PREFIX.lstrip("/"))
        )
    except OSError:
        pass
    return names


def sweep_orphaned_cpu_shm_segments() -> list[str]:
    """Unlink CPU KV SHM segments whose creating process is gone.

    The creating engine normally unlinks its segments on exit, but with
    vLLM's default ``--shutdown-timeout 0`` the worker is killed before
    that cleanup runs, leaving the segment name in ``/dev/shm``
    (LMCache#7859). Linux names are
    ``/lmcache_kv_<pid_ns_inode>_<pid>_<n>``. A tagged segment is
    unlinked only when the inode matches this process's PID namespace,
    the PID encoded in the name is dead, and no other process maps the
    segment, so segments of live engines -- including engines that
    unregistered for sleep and will register the same segment again on
    wake-up or heartbeat recovery -- are left alone.

    Segments tagged with a different PID-namespace inode are skipped.
    ``os.kill`` and ``/proc`` cannot observe a creator in another
    namespace, which is the Docker MP layout that shares ``/dev/shm``
    across containers without sharing PIDs. Untagged legacy names
    ``/lmcache_kv_<pid>_<n>`` are also skipped when this process can
    read its PID-namespace inode, because the creator may live in
    another namespace. When that inode cannot be read, untagged names
    keep the PID-liveness and mapping checks, and tagged names are
    skipped. Unlinking does not disturb existing mappings.

    Returns:
        The names of the segments unlinked by this sweep.
    """
    current_ns_inode = _pid_namespace_inode()
    unlinked: list[str] = []
    for name in sorted(_candidate_shm_names()):
        parsed = _parse_cpu_shm_name(name)
        if parsed is None:
            continue
        if parsed.pid_ns_inode is None:
            # Untagged names do not identify a namespace. Unlink them
            # only when this process also has no namespace inode, which
            # is the fallback platform where every creator uses that
            # legacy format.
            if current_ns_inode is not None:
                continue
        elif current_ns_inode is None or parsed.pid_ns_inode != current_ns_inode:
            continue
        if _pid_is_alive(parsed.creator_pid):
            continue
        if _other_process_maps_segment(name):
            continue
        shm_unlink(name)
        unlinked.append(name)
        with _ORPHAN_SWEEP_LOCK:
            _MAPPED_SHM_NAMES.discard(name)
            _MAPPED_SHM_NAMES.discard(name.lstrip("/"))
    if unlinked:
        logger.info(
            "Unlinked %d CPU KV SHM segment(s) whose creator exited: %s",
            len(unlinked),
            unlinked,
        )
    return unlinked


def _orphan_sweep_loop() -> None:
    while True:
        time.sleep(_ORPHAN_SWEEP_INTERVAL_S)
        try:
            sweep_orphaned_cpu_shm_segments()
        except Exception:  # pragma: no cover - keep the sweeper alive
            logger.debug("CPU KV SHM orphan sweep failed", exc_info=True)


def _track_mapped_shm_segment(shm_name: str) -> None:
    """Remember a segment mapped by ``to_tensor`` and start the sweeper."""
    global _orphan_sweeper
    if not shm_name:
        return
    with _ORPHAN_SWEEP_LOCK:
        _MAPPED_SHM_NAMES.add(shm_name)
        if _orphan_sweeper is None:
            _orphan_sweeper = threading.Thread(
                target=_orphan_sweep_loop,
                name="lmcache-cpu-shm-orphan-sweeper",
                daemon=True,
            )
            _orphan_sweeper.start()
