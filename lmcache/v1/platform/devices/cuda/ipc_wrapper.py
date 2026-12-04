# SPDX-License-Identifier: Apache-2.0
"""CUDA IPC wrapper implementations.

:class:`CudaIPCWrapper` shares tensors through PyTorch's storage IPC
(needs a shared ``/dev/shm``); :class:`RawCudaIPCWrapper` shares them
through driver-level CUDA IPC memory handles alone, which work across
fully isolated containers and also cover tensors allocated outside
PyTorch (e.g. TRT-LLM's ``cudaMalloc``'d pool);
:class:`VmmCudaIPCWrapper` shares CUDA VMM (``cuMemCreate``) memory,
which no legacy IPC handle can express (vLLM's cumem allocator, torch
``expandable_segments``).

``device_type="cuda"`` binds to one of the three via
:attr:`~lmcache.v1.platform.devices.cuda.CudaDeviceSpec.ipc_wrapper_cls`,
driven by two process-global policy switches:
:class:`CudaIPCWrapper` by default, :class:`RawCudaIPCWrapper` under
``isolated_ipc``, and
:class:`VmmCudaIPCWrapper` under ``use_vmm_api``
(``lmcache.v1.platform.ipc_policy``). The multiprocess adapter
dispatches through :func:`~lmcache.v1.platform.resolve_kv_wrapper_factory`;
the TRT-LLM adapter instantiates :class:`RawCudaIPCWrapper` directly.
"""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from types import ModuleType
from typing import ClassVar, Literal, cast
import os
import threading
import uuid
import weakref

# Third Party
import msgspec
import torch

# First Party
from lmcache import torch_device_type
from lmcache.v1.common.logging import init_logger
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper, resolve_fd
from lmcache.v1.platform.devices.cuda import retention_allocator
from lmcache.v1.platform.devices.cuda.ipc_wire import (
    CudaIPCData,
    RawCudaIPCData,
    VmmCudaIPCData,
)
from lmcache.v1.platform.devices.cuda.utils import (
    _bind_primary_context,
    _cuda,
    cuda_ipc_handle_from_bytes,
    cuda_ipc_handle_to_bytes,
)
from lmcache.v1.platform.ipc_policy import is_isolated_ipc

logger = init_logger(__name__)

_NON_IPC_MEMORY_HINT = (
    "CUDA IPC memory handles only support cudaMalloc-style allocations. "
    "Memory created through the CUDA VMM API cannot be shared this way -- "
    "common sources are PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
    "and vLLM's sleep mode (CuMemAllocator). Disable those or turn off "
    "isolated IPC for this deployment."
)

_VMM_NOT_EXPORTABLE_HINT = (
    "the VMM allocation was created without an exportable handle type "
    "(requestedHandleTypes has neither POSIX_FILE_DESCRIPTOR nor FABRIC). "
    "Exportability is fixed at cuMemCreate time and cannot be added later. "
    "vLLM's cumem allocator only requests exportable memory on "
    "fabric-capable devices (falling back to a POSIX fd when IMEX is not "
    "provisioned); on devices without fabric support it needs a patch to "
    "request CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR. vLLM's extensible KV "
    "cache requests POSIX-fd-exportable memory in versions that support "
    "LMCacheMPConnector with lmcache.mp.use_vmm_api."
)

_VMM_MULTI_CHUNK_HINT = (
    "the tensor spans more than one cuMemCreate physical chunk "
    "(cuMemGetAddressRange reports per-chunk ranges, and one exported "
    "handle maps exactly one chunk). Multi-chunk VMM allocations (e.g. "
    "vLLM's ROCm cumem path) are not supported; vLLM's extensible KV cache "
    "backs each layer with one chunk for LMCacheMPConnector only in versions "
    "that support lmcache.mp.use_vmm_api."
)

# Refcounted registry of allocations this process has mapped via
# cudaIpcOpenMemHandle, keyed by handle bytes: handle -> [mapped_ptr, opens].
# The driver returns ONE mapping per (process, allocation) no matter how
# often it is opened, and a single cudaIpcCloseMemHandle unmaps it for
# every user -- so per-layer tensors sharing one allocation must be
# counted, and the mapping unmapped only when the last wrapper closes.
# An unclosed mapping pins the exporting process's device memory even
# after the exporter dies (a dead vLLM worker's KV pool stays resident
# until the server closes or exits). Keyed by handle bytes alone: a KV
# allocation is only ever imported on the wrapper's own device.
_MAPPED_ALLOCATIONS: dict[bytes, list[int]] = {}
_MAPPINGS_LOCK = threading.Lock()


@dataclass
class _VmmMapping:
    """One imported VMM mapping held by this process.

    Attributes:
        base_ptr: Mapped base address in this process.
        alloc_handle: The imported ``CUmemGenericAllocationHandle``
            (opaque cuda-bindings object; released on last close).
        refcount: References taken by ``to_tensor`` calls.
    """

    base_ptr: int
    alloc_handle: object
    refcount: int


# Refcounted registry of VMM allocations this process has imported via
# cuMemImportFromShareableHandle, keyed by the wrapper's export id.
# Unlike the legacy registry above there is no driver-side dedup to
# mirror -- each import creates an independent mapping -- so the
# registry only serves repeated to_tensor() calls on (copies of) the
# same wrapper, and close() releases the mapping when the last
# reference drops.
_MAPPED_VMM_ALLOCATIONS: dict[bytes, _VmmMapping] = {}


class CudaIPCWrapper(DeviceIPCWrapper):
    #: ``torch.device.type`` this wrapper handles. Kept as a class-level
    #: constant so external tooling / tests can introspect the binding.
    device_type: ClassVar[str] = "cuda"
    wire_type: ClassVar[type[msgspec.Struct]] = CudaIPCData

    @classmethod
    def wrap(cls, tensor: torch.Tensor) -> "CudaIPCWrapper":
        """Factory used by
        :func:`~lmcache.v1.platform.resolve_kv_wrapper_factory`.

        Args:
            tensor: A CUDA tensor backed by PyTorch's caching allocator.

        Returns:
            A new :class:`CudaIPCWrapper` wrapping ``tensor`` for the
            multiprocess wire.
        """
        return cls(tensor)

    def __init__(self, tensor: torch.Tensor) -> None:
        # First Party
        from lmcache.v1.common.kv_format.contiguity import (
            attempt_permute_to_contiguous_view,
        )

        # Permute any non-contiguous view (e.g. vLLM's NHD-over-HND) so the
        # shape/stride we encode across IPC reflects the physical layout.
        # Offset is preserved by the wrapper's storage_offset field.
        tensor = attempt_permute_to_contiguous_view(tensor)

        storage = tensor.untyped_storage()
        handle = storage._share_cuda_()

        self.handle = handle
        self.dtype = tensor.dtype
        self.shape = tuple(tensor.shape)
        self.stride = tuple(tensor.stride())
        self.storage_offset = int(tensor.storage_offset())

        device_index = tensor.device.index
        self.device_uuid = self._get_device_uuid(device_index)

    def to_wire(self) -> CudaIPCData:
        """Return the shared-storage handle and tensor metadata."""
        return CudaIPCData(version=1, metadata=self.wire_metadata(), handle=self.handle)

    @classmethod
    def from_wire(cls, data: msgspec.Struct) -> "CudaIPCWrapper":
        """Restore a validated shared-storage descriptor without opening it."""
        if not isinstance(data, CudaIPCData):
            raise ValueError("Expected CUDA IPC descriptor")
        obj = object.__new__(cls)
        obj.restore_metadata(data.metadata)
        obj.handle = data.handle
        return obj

    def to_tensor(self) -> torch.Tensor:
        """
        Note:
            This function may break if the accelerator is not initialized.
            We should call ``torch_dev.init()`` before using this function
            (guarded by hasattr since not all backends expose init()).
        """
        device_index = self._get_device_index_from_uuid(self.device_uuid)

        storage = torch.UntypedStorage._new_shared_cuda(  # noqa: SLF001
            device_index, *self.handle[1:]
        )

        t = torch.empty(
            (), device=f"{torch_device_type}:{device_index}", dtype=self.dtype
        )
        t.set_(storage, self.storage_offset, self.shape, self.stride)
        return t


class RawCudaIPCWrapper(DeviceIPCWrapper):
    """IPC wrapper that shares CUDA tensors through driver-level IPC only.

    ``CudaIPCWrapper`` rides PyTorch's ``UntypedStorage._share_cuda_()``,
    which requires a shared ``/dev/shm`` between the processes (torch
    keeps its IPC reference counter there). This wrapper instead calls
    ``cudaIpcGetMemHandle`` on the tensor's allocation and reconstructs
    on the receiving side via ``cudaIpcOpenMemHandle`` plus a CuPy
    ``UnownedMemory`` → DLPack → ``torch`` round-trip. CUDA IPC *memory*
    handles rendezvous in the kernel driver, so this works across fully
    isolated containers -- no shared IPC namespace, no common /dev/shm.

    Two caller groups use it:

    - the MP registration path selects it via
      :attr:`~lmcache.v1.platform.devices.cuda.CudaDeviceSpec.ipc_wrapper_cls`
      when the isolated-IPC switch is on
      (``lmcache.v1.platform.ipc_policy``);
    - the TRT-LLM adapter instantiates it directly for its
      ``cudaMalloc``'d KV pool, which ``_share_cuda_()`` cannot wrap at
      all.

    An IPC mem handle always maps the *whole allocation* it was taken
    from, and opening it returns the allocation's *base* pointer. Torch
    caching-allocator tensors usually sit at an interior pointer, so the
    wrapper ships ``data_ptr - cuMemGetAddressRange(data_ptr).base`` and
    the consumer reads at that offset from the opened base.

    Sharing the ``DeviceIPCWrapper`` base (rather than introducing a
    parallel class with its own msgspec ext code) is load-bearing —
    msgspec does not support unions of custom ext-encoded types. With a
    common base, ``KVCache = list[DeviceIPCWrapper]`` type-checks, the
    single ext code 1 round-trips every wrapper, and a data-only tag preserves
    the concrete subclass identity through the wire so ``to_tensor``
    dispatches correctly.
    """

    #: Same ``torch.device.type`` as ``CudaIPCWrapper``; exposed on
    #: :attr:`~lmcache.v1.platform.devices.cuda.CudaDeviceSpec.ipc_wrapper_cls`
    #: under isolated IPC, instantiated directly by the TRT-LLM adapter.
    device_type: ClassVar[str] = "cuda"
    wire_type: ClassVar[type[msgspec.Struct]] = RawCudaIPCData

    @classmethod
    def wrap(cls, tensor: torch.Tensor) -> "RawCudaIPCWrapper":
        """Factory used by
        :func:`~lmcache.v1.platform.resolve_kv_wrapper_factory`.

        Args:
            tensor: A CUDA tensor backed by ``cudaMalloc``-style memory
                (PyTorch caching-allocator tensors included).

        Returns:
            A new :class:`RawCudaIPCWrapper` wrapping ``tensor`` for the
            multiprocess wire.
        """
        return cls(tensor)

    def __init__(self, tensor: torch.Tensor) -> None:
        # First Party
        from lmcache.v1.common.kv_format.contiguity import (
            attempt_permute_to_contiguous_view,
        )

        # Same layout normalization as CudaIPCWrapper: permute
        # non-contiguous views (e.g. vLLM's NHD-over-HND) into contiguous
        # ones, metadata-only. Anything still non-contiguous is a validated
        # dim-0-padded view (other layouts raise there), which to_tensor()
        # rebuilds from the shipped strides.
        tensor = attempt_permute_to_contiguous_view(tensor)

        data_ptr = tensor.data_ptr()
        _bind_primary_context(tensor.device.index)
        range_result = _cuda.driver.cuMemGetAddressRange(
            _cuda.driver.CUdeviceptr(data_ptr)
        )
        if range_result[0] != 0:
            raise RuntimeError(
                f"cuMemGetAddressRange failed: {range_result[0]} "
                f"(ptr=0x{data_ptr:x}). " + _NON_IPC_MEMORY_HINT
            )
        _err, alloc_base, _alloc_size = range_result

        err, ipc_handle = _cuda.runtime.cudaIpcGetMemHandle(int(alloc_base))
        if err != _cuda.runtime.cudaError_t.cudaSuccess:
            raise RuntimeError(
                f"cudaIpcGetMemHandle failed: {err} (ptr=0x{data_ptr:x}). "
                + _NON_IPC_MEMORY_HINT
            )

        # Store only what's needed for reconstruction. The handle maps
        # the whole allocation; the offset locates the tensor within it.
        self._ipc_handle_reserved = cuda_ipc_handle_to_bytes(ipc_handle)
        self._alloc_offset = data_ptr - int(
            alloc_base
        )  # offset in bytes not the same as storage offset

        # DeviceIPCWrapper interface fields. ``handle`` is unused —
        # ``to_tensor`` is overridden to bypass it — but kept (None) so
        # the base-class equality check has a value to compare.
        # ``storage_offset`` is 0 because ``data_ptr`` (folded into
        # ``_alloc_offset``) already points at the tensor's first element.
        self.handle = None
        self.dtype = tensor.dtype
        self.shape = tuple(tensor.shape)
        self.stride = tuple(tensor.stride())
        self.storage_offset = 0

        # Opens this wrapper holds on the shared mapping registry;
        # released by close(). Is restored as 0 (the producer
        # never opens), so a receiver always starts at 0.
        self._opens = 0

        device_index = tensor.device.index
        self.device_uuid = self._get_device_uuid(device_index)
        # Byte range spans dim-0 padding too; equals numel bytes if contiguous.
        self._nbytes = self.wire_metadata().byte_span()

    def to_wire(self) -> RawCudaIPCData:
        """Return the driver handle and tensor byte range."""
        return RawCudaIPCData(
            version=1,
            metadata=self.wire_metadata(),
            ipc_handle=self._ipc_handle_reserved,
            alloc_offset=self._alloc_offset,
            nbytes=self._nbytes,
        )

    @classmethod
    def from_wire(cls, data: msgspec.Struct) -> "RawCudaIPCWrapper":
        """Restore a driver descriptor with no imported mappings."""
        if not isinstance(data, RawCudaIPCData):
            raise ValueError("Expected raw CUDA IPC descriptor")
        obj = object.__new__(cls)
        obj.restore_metadata(data.metadata)
        obj.handle = None
        obj._ipc_handle_reserved = data.ipc_handle
        obj._alloc_offset = data.alloc_offset
        obj._nbytes = data.nbytes
        obj._opens = 0
        return obj

    def to_tensor(self) -> torch.Tensor:
        """Reconstruct the tensor in this process via raw CUDA IPC.

        Opens the allocation's mem handle through the process-wide
        refcounted registry (one physical mapping per allocation).
        Every call takes one reference; :meth:`close` releases all
        references this wrapper holds.
        """
        # Third Party
        import cupy

        device_index = self._get_device_index_from_uuid(self.device_uuid)

        with _MAPPINGS_LOCK:
            entry = _MAPPED_ALLOCATIONS.get(self._ipc_handle_reserved)
            if entry is None:
                handle = cuda_ipc_handle_from_bytes(self._ipc_handle_reserved)
                with torch.cuda.device(device_index):
                    err, ptr = _cuda.runtime.cudaIpcOpenMemHandle(
                        handle, _cuda.runtime.cudaIpcMemLazyEnablePeerAccess
                    )
                if err != _cuda.runtime.cudaError_t.cudaSuccess:
                    raise RuntimeError(f"cudaIpcOpenMemHandle failed: {err}")
                entry = [int(ptr), 0]
                _MAPPED_ALLOCATIONS[self._ipc_handle_reserved] = entry
            entry[1] += 1
            self._opens += 1
            base_ptr = entry[0]

        # Wrap as a flat ``uint8`` CuPy array at the allocation offset,
        # DLPack to torch, then view as the original dtype/shape.
        # ``uint8`` avoids dtype-conversion gaps (bfloat16, fp8 have no
        # direct CuPy/NumPy equivalent without ml_dtypes).
        with cupy.cuda.Device(device_index):
            mem = cupy.cuda.UnownedMemory(
                base_ptr, self._alloc_offset + self._nbytes, owner=self
            )
            memptr = cupy.cuda.MemoryPointer(mem, self._alloc_offset)
            cp_flat = cupy.ndarray(self._nbytes, dtype=cupy.uint8, memptr=memptr)

        raw = torch.from_dlpack(cp_flat)
        return raw.view(self.dtype).as_strided(self.shape, self.stride)

    def close(self) -> None:
        """Release this wrapper's references on the imported mapping.

        Unmaps the allocation (``cudaIpcCloseMemHandle``) when the last
        reference across all wrappers is released, returning the
        exporter's device memory once the exporter itself has freed it.
        Idempotent; safe on wrappers that never imported. Tensors from
        :meth:`to_tensor` must no longer be dereferenced after the last
        close -- their later garbage collection is harmless (the CuPy
        memory is unowned; no device call is issued on collection).

        Unmap failures are logged, not raised: close runs on teardown
        paths (the worker reaper) where raising would abort cleanup of
        the remaining entries.
        """
        opens = getattr(self, "_opens", 0)
        if opens <= 0:
            return
        with _MAPPINGS_LOCK:
            self._opens = 0
            entry = _MAPPED_ALLOCATIONS.get(self._ipc_handle_reserved)
            if entry is None:
                return
            entry[1] -= opens
            if entry[1] > 0:
                return
            del _MAPPED_ALLOCATIONS[self._ipc_handle_reserved]
            device_index = self._get_device_index_from_uuid(self.device_uuid)
            with torch.cuda.device(device_index):
                (err,) = _cuda.runtime.cudaIpcCloseMemHandle(entry[0])
            if err != _cuda.runtime.cudaError_t.cudaSuccess:
                logger.warning(
                    "cudaIpcCloseMemHandle failed: %s (ptr=0x%x)", err, entry[0]
                )


def _close_unsent_fd(fd: int, export_id: bytes, creation_id: str | None) -> None:
    os.close(fd)
    retention_allocator.record(
        "unoffered_fd_closed", fd=fd, export_id=export_id.hex(), creation_id=creation_id
    )


class VmmCudaIPCWrapper(DeviceIPCWrapper):
    """IPC wrapper for CUDA VMM (``cuMemCreate``/``cuMemMap``) memory.

    Legacy CUDA IPC fails on VMM-backed pointers (vLLM's cumem
    allocator, torch ``expandable_segments``); VMM has its own IPC:
    export the allocation as an OS shareable handle, import + map it in
    the receiver. The shareable form is fixed at ``cuMemCreate`` time
    (``requestedHandleTypes``); the wrapper reads it off the allocation
    and picks per allocation:

    - ``POSIX_FILE_DESCRIPTOR``: an fd -- meaningless outside this
      process, so it never rides the descriptor; :meth:`fd_payload`
      exposes it for out-of-band delivery (``SCM_RIGHTS`` over the MP
      server's fd channel, :mod:`lmcache.v1.platform.fd_channel`), and the
      importer looks it up by the wrapper's export id through
      :func:`~lmcache.v1.platform.base.ipc_wrapper.resolve_fd`.
    - ``FABRIC``: a 64-byte blob, travels inline; needs IMEX channel
      access in both processes.
    - neither: wrap fails loudly (nothing can export the allocation).

    Each wrapper exports/imports its own mapping (N views of one
    allocation cost N fds + N mappings; dedup only if that
    materializes). Unlike legacy IPC, VMM handles are driver-refcounted:
    an imported mapping keeps the physical memory alive after the
    exporter releases it, so :meth:`close` is mandatory on the importing
    side (cache-context teardown calls it). Full rationale:
    ``docs/design/v1/platform/devices/cuda/vmm_cuda_ipc.md``.
    """

    #: Same ``torch.device.type`` as the other CUDA wrappers; exposed on
    #: :attr:`~lmcache.v1.platform.devices.cuda.CudaDeviceSpec.ipc_wrapper_cls`
    #: when the ``use_vmm_api`` switch is on.
    device_type: ClassVar[str] = "cuda"
    #: Wire descriptor type; a subclass for another runtime brings its own tag.
    wire_type: ClassVar[type[VmmCudaIPCData]] = VmmCudaIPCData

    @classmethod
    def wrap(cls, tensor: torch.Tensor) -> "VmmCudaIPCWrapper":
        """Factory mirror of the other wrappers' ``wrap``.

        Args:
            tensor: A CUDA tensor backed by VMM (``cuMemMap``'d) memory.

        Returns:
            A new :class:`VmmCudaIPCWrapper` wrapping ``tensor``.
        """
        return cls(tensor)

    def __init__(self, tensor: torch.Tensor) -> None:
        # First Party
        from lmcache.v1.common.kv_format.contiguity import (
            attempt_permute_to_contiguous_view,
        )

        # Permute non-contiguous views (e.g. vLLM's NHD-over-HND) into
        # contiguous ones, metadata-only. Anything still non-contiguous is a
        # validated dim-0-padded view (other layouts raise there), which
        # to_tensor() rebuilds from the shipped strides.
        tensor = attempt_permute_to_contiguous_view(tensor)

        data_ptr = tensor.data_ptr()
        device_index = tensor.device.index

        # DeviceIPCWrapper interface fields, set first so byte_span() can
        # size the chunk check below. ``storage_offset`` is 0 because
        # ``data_ptr`` (folded into ``_alloc_offset``) already points at
        # the tensor's first element.
        self.dtype = tensor.dtype
        self.shape = tuple(tensor.shape)
        self.stride = tuple(tensor.stride())
        self.storage_offset = 0
        self.device_uuid = self._get_device_uuid(device_index)
        # Byte range spans dim-0 padding too; equals numel bytes if contiguous.
        nbytes = self.wire_metadata().byte_span()

        creation = retention_allocator.lookup_creation(data_ptr, nbytes)
        self.creation_id = creation[0] if creation else None
        self._export_id = uuid.uuid4().bytes
        kind: str = ""
        payload: object = None
        driver = self._driver()
        with torch.cuda.device(device_index):
            self._bind_context(device_index)
            # Recover the allocation handle from the bare pointer (works
            # for interior pointers; adds one driver reference we must
            # release below).
            err, alloc_handle = driver.cuMemRetainAllocationHandle(
                creation[1] if creation else int(data_ptr)
            )
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"cuMemRetainAllocationHandle failed: {err} "
                    f"(ptr=0x{data_ptr:x}); the tensor does not appear to "
                    "be VMM-backed."
                )
            try:
                self._event(
                    "export_probe_retain", pointer=data_ptr, handle=alloc_handle
                )
                kind, payload = self._export_allocation(alloc_handle)
                self._event(
                    "shareable_exported",
                    kind=kind,
                    fd=payload if kind == "posix_fd" else None,
                    handle=alloc_handle,
                )

                # The fabric kind is isolation-clean (inline blob, IMEX
                # channel device); a POSIX fd is not -- it must cross via
                # SCM_RIGHTS over a shared filesystem path, which the
                # zero-share isolated-IPC model rules out.
                if kind == "posix_fd" and is_isolated_ipc():
                    raise RuntimeError(
                        "VMM allocation is only POSIX-fd exportable, but "
                        "isolated_ipc is enabled: fd passing needs a shared "
                        "filesystem path between the processes. Provision an "
                        "IMEX channel (NVreg_CreateImexChannel0 / "
                        "NVIDIA_IMEX_CHANNELS) so the pool is fabric-"
                        "exportable, or disable isolated_ipc."
                    )

                # One exported handle maps exactly one physical chunk.
                # cuMemGetAddressRange on VMM reports the mapped chunk
                # containing data_ptr, so the tensor must fit inside it.
                if creation:
                    # cuMemMap succeeded for this exact extent, and lookup_creation
                    # already checked the full byte span under the allocator mutex.
                    _, chunk_base, chunk_size = creation
                else:
                    range_result = driver.cuMemGetAddressRange(
                        driver.CUdeviceptr(data_ptr)
                    )
                    if range_result[0] != driver.CUresult.CUDA_SUCCESS:
                        raise RuntimeError(
                            f"cuMemGetAddressRange failed: {range_result[0]} "
                            f"(ptr=0x{data_ptr:x})"
                        )
                    _err, chunk_base, chunk_size = range_result
                alloc_offset = data_ptr - int(chunk_base)
                self._event(
                    "export_view",
                    base=int(chunk_base),
                    size=int(chunk_size),
                    offset=alloc_offset,
                    span=nbytes,
                    shape=self.shape,
                    stride=self.stride,
                    dtype=str(self.dtype),
                    device_uuid=str(self.device_uuid),
                    kind=kind,
                )
                if alloc_offset + nbytes > int(chunk_size):
                    raise RuntimeError(
                        f"tensor bytes [{alloc_offset}, {alloc_offset + nbytes}) "
                        f"exceed the {int(chunk_size)}-byte physical chunk at "
                        f"0x{int(chunk_base):x}: " + _VMM_MULTI_CHUNK_HINT
                    )
            except BaseException:
                if kind == "posix_fd" and isinstance(payload, int):
                    os.close(payload)
                    self._event("export_fd_rollback", fd=payload)
                raise
            finally:
                # The exported fd/blob (or, failing that, the exporter's
                # own live mapping) keeps the allocation reachable; the
                # retained reference is ours to drop.
                (release_err,) = driver.cuMemRelease(alloc_handle)
                self._event(
                    "export_probe_release",
                    rc=int(release_err),
                    handle=alloc_handle,
                )
                if release_err != driver.CUresult.CUDA_SUCCESS:
                    logger.warning(
                        "cuMemRelease of retained handle failed: %s", release_err
                    )

        self._kind = kind
        self._fabric_blob = payload if kind == "fabric" else None
        self._fd = payload if kind == "posix_fd" else None
        if self._fd is not None and os.environ.get("LMCACHE_ZC_RUN_ID"):
            self._fd_finalizer = weakref.finalize(
                self,
                _close_unsent_fd,
                self._fd,
                self._export_id,
                self.creation_id,
            )
        self._alloc_size = int(chunk_size)
        self._alloc_offset = alloc_offset
        self._nbytes = nbytes

        # ``handle`` carries the export id so the base-class equality check
        # compares identity; ``to_tensor`` is overridden and never reads it.
        self.handle = self._export_id

        # References this wrapper holds on the imported-mapping registry;
        # producer-side wrappers never import, so receivers start at 0.
        self._opens = 0

    def fd_payload(self) -> "tuple[bytes, int] | None":
        """Return the out-of-band fd payload, if this wrapper carries one.

        Returns:
            ``(export_id, fd)`` on the exporting side of a POSIX-fd
            wrapper, ``None`` otherwise (fabric wrappers, or any
            decoded copy -- the fd never travels with the descriptor).
            The fd remains owned by the wrapper until :meth:`close`.
        """
        fd = getattr(self, "_fd", None)
        if fd is None:
            return None
        return (self._export_id, fd)

    def on_fd_delivered(self, fd: int) -> None:
        """Record the server ACK for the existing LMCache FD channel."""
        self._event("fd_sent", fd=fd)

    def to_wire(self) -> VmmCudaIPCData:
        """Return the VMM descriptor, excluding local fds and mapping counts."""
        return self.wire_type(
            creation_id=getattr(self, "creation_id", None),
            version=1,
            metadata=self.wire_metadata(),
            export_id=self._export_id,
            kind=cast(Literal["posix_fd", "fabric"], self._kind),
            fabric_blob=cast(bytes | None, self._fabric_blob),
            alloc_size=self._alloc_size,
            alloc_offset=self._alloc_offset,
            nbytes=self._nbytes,
        )

    @classmethod
    def from_wire(cls, data: msgspec.Struct) -> "VmmCudaIPCWrapper":
        """Restore a VMM descriptor with no local fd or imported mappings."""
        if not isinstance(data, cls.wire_type):
            raise ValueError("Expected VMM CUDA IPC descriptor")
        obj = object.__new__(cls)
        obj.restore_metadata(data.metadata)
        obj.handle = data.export_id
        obj.creation_id = data.creation_id
        obj._export_id = data.export_id
        obj._kind = data.kind
        obj._fabric_blob = data.fabric_blob
        obj._alloc_size = data.alloc_size
        obj._alloc_offset = data.alloc_offset
        obj._nbytes = data.nbytes
        obj._fd = None
        obj._opens = 0
        return obj

    def to_tensor(self) -> torch.Tensor:
        """Reconstruct the tensor in this process via VMM IPC.

        Imports and maps the allocation through the process-wide
        refcounted registry (one mapping per export id, however often
        this wrapper -- or a decoded copy sharing its export id -- is
        materialized). Every call takes one reference; :meth:`close`
        releases all references this wrapper holds.

        Returns:
            The reconstructed tensor, viewing the imported mapping.

        Raises:
            RuntimeError: If the fd resolver is missing (POSIX-fd kind)
                or any driver import/mapping step fails.
        """
        device_index = self._get_device_index_from_uuid(self.device_uuid)

        with _MAPPINGS_LOCK:
            entry = _MAPPED_VMM_ALLOCATIONS.get(self._export_id)
            if entry is None:
                with torch.cuda.device(device_index):
                    if os.environ.get("LMCACHE_ZC_RUN_ID"):
                        self._bind_context(device_index)
                    entry = self._import_and_map(device_index)
                _MAPPED_VMM_ALLOCATIONS[self._export_id] = entry
            entry.refcount += 1
            self._opens += 1
            base_ptr = entry.base_ptr
            if os.environ.get("LMCACHE_ZC_RUN_ID"):
                try:
                    self._event("mapping_acquire", base=base_ptr, refs=entry.refcount)
                    return self._tensor_view(base_ptr)
                except BaseException:
                    self._drop_opens_locked(1)
                    raise
        return self._tensor_view(base_ptr)

    def _tensor_view(self, base_ptr):
        import cupy

        device_index = self._get_device_index_from_uuid(self.device_uuid)
        # Same reconstruction as RawCudaIPCWrapper: flat uint8 CuPy view
        # at the chunk offset, DLPack to torch, then view as the original
        # dtype/shape (uint8 avoids bf16/fp8 dtype-conversion gaps).
        with cupy.cuda.Device(device_index):
            mem = cupy.cuda.UnownedMemory(
                base_ptr, self._alloc_offset + self._nbytes, owner=self
            )
            memptr = cupy.cuda.MemoryPointer(mem, self._alloc_offset)
            cp_flat = cupy.ndarray(self._nbytes, dtype=cupy.uint8, memptr=memptr)

        raw = torch.from_dlpack(cp_flat)
        return raw.view(self.dtype).as_strided(self.shape, self.stride)

    def close(self) -> None:
        """Release everything this wrapper holds, on either side.

        Exporting side: closes the exported fd (if any and not yet
        handed off). Importing side: releases this wrapper's references
        on the imported mapping; when the last reference across all
        holders drops, unmaps the range, frees the VA reservation, and
        releases the imported handle -- returning the exporter's device
        memory once the exporter itself has released the allocation
        (VMM handles are refcounted by the driver, so an unclosed import
        pins the memory even after the exporter dies).

        Idempotent. Failures are logged, not raised: close runs on
        teardown paths where raising would abort cleanup of the
        remaining entries.
        """
        finalizer = getattr(self, "_fd_finalizer", None)
        if finalizer is not None:
            finalizer.detach()
        fd = getattr(self, "_fd", None)
        if fd is not None:
            self._fd = None
            try:
                os.close(fd)
                self._event("sender_fd_closed", fd=fd)
            except OSError:
                logger.warning("closing exported VMM fd %d failed", fd)

        with _MAPPINGS_LOCK:
            if self._opens:
                self._drop_opens_locked(self._opens)

    def _drop_opens_locked(self, opens):
        entry = _MAPPED_VMM_ALLOCATIONS.get(self._export_id)
        if entry is None:
            return
        if entry.refcount == opens and os.environ.get("LMCACHE_ZC_RUN_ID"):
            # Reapers and control RPCs can run on a fresh thread.
            self._bind_context(self._get_device_index_from_uuid(self.device_uuid))
        self._opens -= opens
        entry.refcount -= opens
        self._event(
            "mapping_drop", base=entry.base_ptr, refs=entry.refcount, opens=opens
        )
        if entry.refcount > 0:
            return
        del _MAPPED_VMM_ALLOCATIONS[self._export_id]
        base_ptr, alloc_handle = entry.base_ptr, entry.alloc_handle
        driver = self._driver()
        for what, result in (
            ("cuMemUnmap", driver.cuMemUnmap(base_ptr, self._alloc_size)),
            (
                "cuMemAddressFree",
                driver.cuMemAddressFree(base_ptr, self._alloc_size),
            ),
            ("cuMemRelease", driver.cuMemRelease(alloc_handle)),
        ):
            self._event(what, base=base_ptr, handle=alloc_handle, rc=int(result[0]))
            if result[0] != driver.CUresult.CUDA_SUCCESS:
                logger.warning(
                    "%s failed during VMM mapping close: %s (ptr=0x%x)",
                    what,
                    result[0],
                    base_ptr,
                )

    def __getstate__(self) -> dict[str, object]:
        """Pickle without process-local state (fd, registry references)."""
        state = dict(self.__dict__)
        state["_fd"] = None
        state["_opens"] = 0
        state.pop("_fd_finalizer", None)
        return state

    def _export_allocation(self, alloc_handle: object) -> "tuple[str, int | bytes]":
        """Export ``alloc_handle`` as its allocation's shareable form.

        Args:
            alloc_handle: The retained ``CUmemGenericAllocationHandle``.

        Returns:
            ``("posix_fd", fd)`` or ``("fabric", blob_bytes)``.

        Raises:
            RuntimeError: If the allocation has no exportable handle type
                or the export call fails.
        """
        driver = self._driver()
        err, prop = driver.cuMemGetAllocationPropertiesFromHandle(alloc_handle)
        if err != driver.CUresult.CUDA_SUCCESS:
            raise RuntimeError(f"cuMemGetAllocationPropertiesFromHandle failed: {err}")
        requested = int(prop.requestedHandleTypes)

        handle_types = driver.CUmemAllocationHandleType
        fd_type = handle_types.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        fabric_type = handle_types.CU_MEM_HANDLE_TYPE_FABRIC

        if requested & int(fd_type):
            err, fd = driver.cuMemExportToShareableHandle(alloc_handle, fd_type, 0)
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuMemExportToShareableHandle(fd) failed: {err}")
            return ("posix_fd", int(fd))

        if requested & int(fabric_type):
            err, fabric = driver.cuMemExportToShareableHandle(
                alloc_handle, fabric_type, 0
            )
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"cuMemExportToShareableHandle(fabric) failed: {err}"
                )
            return ("fabric", bytes(fabric.data))

        raise RuntimeError(
            f"cannot export VMM allocation (requestedHandleTypes={requested}): "
            + _VMM_NOT_EXPORTABLE_HINT
        )

    def _import_and_map(self, device_index: int) -> _VmmMapping:
        """Import this wrapper's shareable handle and map it.

        Runs under ``_MAPPINGS_LOCK`` with the target device current.
        Unwinds partial work (reservation/mapping/handle) on failure.

        Args:
            device_index: Importer-local device ordinal.

        Returns:
            The fresh registry entry (refcount 0).

        Raises:
            RuntimeError: If any driver step fails.
        """
        driver = self._driver()
        if self._kind == "posix_fd":
            fd = resolve_fd(self._export_id)
            try:
                self._event("receiver_fd_acquired", fd=fd)
                err, handle = driver.cuMemImportFromShareableHandle(
                    fd,
                    driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                )
            finally:
                os.close(fd)
                self._event("receiver_fd_closed", fd=fd)
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(f"cuMemImportFromShareableHandle(fd) failed: {err}")
        else:
            # The binding takes the CUmemFabricHandle as a raw 64-byte
            # buffer (buffer protocol), not as the struct wrapper object.
            err, handle = driver.cuMemImportFromShareableHandle(
                self._fabric_blob,
                driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC,
            )
            if err != driver.CUresult.CUDA_SUCCESS:
                raise RuntimeError(
                    f"cuMemImportFromShareableHandle(fabric) failed: {err}"
                )

        self._event("import_handle", handle=handle)
        err, base = driver.cuMemAddressReserve(self._alloc_size, 0, 0, 0)
        if err != driver.CUresult.CUDA_SUCCESS:
            self._event(
                "rollback_handle_release",
                handle=handle,
                rc=int(driver.cuMemRelease(handle)[0]),
            )
            raise RuntimeError(f"cuMemAddressReserve failed: {err}")

        (err,) = driver.cuMemMap(base, self._alloc_size, 0, handle, 0)
        if err != driver.CUresult.CUDA_SUCCESS:
            self._event(
                "rollback_va_free",
                base=int(base),
                rc=int(driver.cuMemAddressFree(base, self._alloc_size)[0]),
            )
            self._event(
                "rollback_handle_release",
                handle=handle,
                rc=int(driver.cuMemRelease(handle)[0]),
            )
            raise RuntimeError(f"cuMemMap failed: {err}")

        access = driver.CUmemAccessDesc()
        access.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = device_index
        access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        (err,) = driver.cuMemSetAccess(base, self._alloc_size, [access], 1)
        if err != driver.CUresult.CUDA_SUCCESS:
            self._event(
                "rollback_unmap",
                base=int(base),
                rc=int(driver.cuMemUnmap(base, self._alloc_size)[0]),
            )
            self._event(
                "rollback_va_free",
                base=int(base),
                rc=int(driver.cuMemAddressFree(base, self._alloc_size)[0]),
            )
            self._event(
                "rollback_handle_release",
                handle=handle,
                rc=int(driver.cuMemRelease(handle)[0]),
            )
            raise RuntimeError(f"cuMemSetAccess failed: {err}")

        self._event(
            "import_mapped", base=int(base), size=self._alloc_size, handle=handle
        )
        return _VmmMapping(base_ptr=int(base), alloc_handle=handle, refcount=0)

    @staticmethod
    def _driver() -> ModuleType:
        """Return the bindings module providing the ``cuMem*`` driver calls."""
        return _cuda.driver

    @staticmethod
    def _bind_context(device_index: int) -> None:
        """Make ``device_index``'s context current for the driver calls."""
        _bind_primary_context(device_index)

    def _event(self, event, **fields):
        if os.environ.get("LMCACHE_ZC_RUN_ID"):
            try:
                if "handle" in fields:
                    fields["handle"] = int(fields["handle"])
                retention_allocator.record(
                    event,
                    export_id=self._export_id.hex(),
                    creation_id=getattr(self, "creation_id", None),
                    **fields,
                )
            except OSError:
                logger.exception("Incomplete VMM ledger while recording %s", event)

    def acquire_mapping_lease(self):
        """Hold the registered mapping independently of registration teardown."""
        # Make a descriptor-only holder. Reserve its registry ref before
        # releasing the lock so concurrent registration close cannot unmap it.
        holder = object.__new__(type(self))
        holder.__dict__ = self.__getstate__()
        with _MAPPINGS_LOCK:
            entry = _MAPPED_VMM_ALLOCATIONS.get(self._export_id)
            if entry is None or self._opens == 0:
                raise RuntimeError(
                    "Independent leases require a live imported registration"
                )
            holder._opens = 1
            entry.refcount += 1
            base = entry.base_ptr
        try:
            tensor = holder._tensor_view(base)
            holder._event("lease_acquire", base=base)
            return VmmMappingLease(holder, tensor)
        except BaseException:
            holder.close()
            raise


class VmmMappingLease:
    def __init__(self, holder, tensor):
        self._holder = holder
        self._close_lock = threading.Lock()
        self.tensor = tensor
        self.creation_id = getattr(holder, "creation_id", None)
        self.alloc_size = holder._alloc_size
        self.alloc_offset = holder._alloc_offset
        self.export_id = holder._export_id.hex()

    def close(self):
        with self._close_lock:
            if self._holder is None:
                return
            self.tensor = None
            self._holder.close()
            self._holder._event("lease_drop")
            self._holder = None
