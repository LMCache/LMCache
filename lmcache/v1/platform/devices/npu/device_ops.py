# SPDX-License-Identifier: Apache-2.0
"""Ascend NPU ops backend: bulk-bind the in-tree ``lmcache.npu_ops`` module.

:class:`NpuDeviceOps` calls :meth:`bind_native` in :meth:`ensure_native`
to layer the MP native extension on top of the torch baseline.  The MP core
(block-transfer host code and Ascend C kernel) is built with LMCache as
``lmcache.npu_ops``; the out-of-tree ``lmcache_ascend`` plugin remains an
optional activation hook for hardware-specific patches.  If the extension is
missing, :meth:`ensure_native` raises :class:`ImportError`: the torch baseline
would reconstruct pointer-mode staging buffers as CPU tensors and silently
transfer in the wrong address space.

Host allocation initializes the NPU runtime on demand before calling the
ACL Host allocator, without changing the caller's selected device.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable
from functools import cached_property
from typing import ClassVar
import ctypes
import math

# Third Party
import torch

# First Party
from lmcache.v1.common.ops_types import PageBufferShapeDesc
from lmcache.v1.platform import torch_ops
from lmcache.v1.platform.base.device_ops import DeviceOps
from lmcache.v1.platform.device_ops_helper import (
    transfer_with_address_kernel,
)
from lmcache.v1.platform.devices.npu.acl_runtime import (
    HostAllocation,
    check_acl_status,
    load_host_allocation,
)
import lmcache.lmcache_native as lmcache_native

#: Chunks per kernel launch, matching the CUDA kernel's limit.
MAX_CHUNKS_PER_LAUNCH = 4

_MAX_HOST_ADDRESS = (1 << (8 * ctypes.sizeof(ctypes.c_void_p))) - 1

# Same allow-list as prepare_group in csrc/ascend/mp_mem_kernels.cpp.
_NATIVE_BLOCK_TRANSFER_FORMATS: frozenset[lmcache_native.EngineKVFormat] = frozenset(
    {
        lmcache_native.EngineKVFormat.NL_X_NB_TWO_BS_NH_HS,
        lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS,
        lmcache_native.EngineKVFormat.NL_X_TWO_X_NB_BS_NH_HS,
        lmcache_native.EngineKVFormat.NL_X_NP_X_NB_BS_ONE_HS,
    }
)


def _synchronize_npu_stream_pointer(stream_ptr: int) -> None:
    """Synchronize a raw NPU stream pointer through the CANN runtime.

    Args:
        stream_ptr: Raw ``aclrtStream`` handle.

    Raises:
        TypeError: If ``stream_ptr`` is not an int.
        RuntimeError: If the acl runtime module is unavailable or reports
            an error.
    """
    if not isinstance(stream_ptr, int):
        raise TypeError("NPU stream pointer must be an int")
    try:
        # Third Party
        from acl import rt as aclrt
    except ImportError as exc:
        raise RuntimeError(
            f"Unable to synchronize NPU stream pointer {stream_ptr}: "
            "the acl runtime module is unavailable"
        ) from exc
    try:
        ret = aclrt.synchronize_stream(stream_ptr)
    except Exception as exc:
        raise RuntimeError(
            f"aclrtSynchronizeStream raised for stream {stream_ptr}"
        ) from exc
    # Some CANN binding versions return a NumPy scalar rather than a plain
    # int; coerce so a non-zero error code is never mistaken for success.
    if ret is not None and int(ret) != 0:
        raise RuntimeError(
            f"aclrtSynchronizeStream failed with error {ret} for stream {stream_ptr}"
        )


class NpuDeviceOps(DeviceOps):
    device_type: ClassVar[str] = "npu"

    def __init__(self) -> None:
        super().__init__()
        self._block_transfer_kernel: Callable[..., None] | None = None

    def ensure_native(self) -> None:
        """Load and bind the in-tree ``lmcache.npu_ops`` extension.

        An installed ``lmcache_ascend`` plugin is imported first as an
        activation hook, so the hardware-specific patches it carries are in
        effect once the ops are bound. The plugin is optional; one that is
        installed but fails to import is not skipped, because its patches
        would then silently be missing.

        Raises:
            ImportError: If ``lmcache.npu_ops`` was not built, or the plugin
                is installed but fails to import (for example because one of
                its own dependencies is missing).
        """
        if self._native_bound:
            return
        try:
            # Third Party
            import lmcache_ascend  # noqa: F401
        except ModuleNotFoundError as exc:
            if exc.name != "lmcache_ascend":
                raise ImportError(
                    "The installed lmcache_ascend plugin failed to import; "
                    "fix or uninstall it, its hardware patches are required "
                    "whenever it is present."
                ) from exc
        try:
            # First Party
            import lmcache.npu_ops as native
        except ImportError as exc:
            raise ImportError(
                "NPU MP ops require the in-tree lmcache.npu_ops extension; "
                "rebuild LMCache with BUILD_WITH_ASCEND=1 (CANN + torch_npu)."
            ) from exc
        self._block_transfer_kernel = native.multi_layer_block_kv_transfer
        self.bind_native(
            native,
            skip={
                "multi_layer_block_kv_transfer",
                "alloc_pinned_ptr",
                "free_pinned_ptr",
            },
        )
        self._native_bound = True

    def multi_layer_block_kv_transfer(
        self,
        paged_buffer_ptrs_tensor: torch.Tensor | list,
        lmcache_objects_ptrs: list[int] | list[torch.Tensor],
        block_ids: torch.Tensor | list[int],
        device: torch.device | str,
        direction: lmcache_native.TransferDirection,
        shape_desc: PageBufferShapeDesc,
        lmcache_chunk_size: int,
        engine_kv_format: lmcache_native.EngineKVFormat,
        skip_prefix_n_blocks: int,
    ) -> None:
        args = (
            paged_buffer_ptrs_tensor,
            lmcache_objects_ptrs,
            block_ids,
            device,
            direction,
            shape_desc,
            lmcache_chunk_size,
            engine_kv_format,
            skip_prefix_n_blocks,
        )
        is_tensor_transfer = bool(lmcache_objects_ptrs) and all(
            isinstance(chunk, torch.Tensor) for chunk in lmcache_objects_ptrs
        )
        # shortcut: {2,13,16,17} stay on npu_ops; widen only for unaligned tensors.
        if self._block_transfer_kernel is None or (
            engine_kv_format not in _NATIVE_BLOCK_TRANSFER_FORMATS
            and is_tensor_transfer
        ):
            super().multi_layer_block_kv_transfer(*args)
            return
        transfer_with_address_kernel(
            self._block_transfer_kernel,
            *args,
            max_chunks_per_launch=MAX_CHUNKS_PER_LAUNCH,
        )

    @cached_property
    def _host_allocation(self) -> HostAllocation:
        """Keep the selected ACL allocation/free pair together for this backend."""
        return load_host_allocation()

    def alloc_pinned_ptr(self, size: int, flags: int = 0) -> int:
        """Initialize the NPU runtime on demand and allocate ACL Host memory.

        Does not explicitly register or map the allocation for device access.
        The caller owns the buffer and must release its original address with
        free_pinned_ptr after all uses and communication registrations end.

        Args:
            size: Positive allocation size in bytes, representable as size_t.
            flags: Generic allocator flags, ignored on Ascend.

        Returns:
            The nonzero Host base address as an integer.

        Raises:
            ValueError: The requested size is not positive.
            OverflowError: The size exceeds the native size_t range.
            RuntimeError: Runtime initialization or allocation fails, the ACL
                allocation binding is unavailable, or the returned address is null.
        """
        if size <= 0:
            raise ValueError("alloc_pinned_ptr requires a positive size")
        if size > ctypes.c_size_t(-1).value:
            raise OverflowError("allocation size exceeds size_t")
        torch.npu.init()  # type: ignore[attr-defined]
        ptr, code = self._host_allocation.malloc_host(size)
        check_acl_status(code, f"aclrtMallocHost(size={size})")
        if not ptr:
            raise RuntimeError(f"aclrtMallocHost(size={size}) returned a null pointer")
        return int(ptr)

    def free_pinned_ptr(self, ptr: int) -> None:
        """Release an owned ACL Host buffer allocated by alloc_pinned_ptr.

        The caller must finish all accesses and remove registrations before
        freeing the buffer. Repeated frees are not supported.

        Args:
            ptr: Original Host base address returned by alloc_pinned_ptr, not
                an address inside the allocation.

        Returns:
            None after a successful release.

        Raises:
            ValueError: The pointer is outside the native address range.
            RuntimeError: The ACL allocation binding is unavailable or freeing
                the buffer fails.
        """
        if not 0 <= ptr <= _MAX_HOST_ADDRESS:
            raise ValueError("Host pointer is outside the native address range")
        code = self._host_allocation.free_host(ptr)
        check_acl_status(code, f"aclrtFreeHost(ptr={ptr:#x})")

    def record_completion_on_stream(
        self,
        stream_ptr: int,
        kind: str,
        payload: bytes,
    ) -> None:
        """Publish a completion only after prior NPU stream work finishes.

        torch_npu does not expose the CUDA host-callback primitive used by
        LMCache's native completion recorder, so this torch-baseline override
        synchronizes the stream first. :meth:`ensure_native` replaces it with
        the native recorder of ``lmcache.npu_ops``.

        Args:
            stream_ptr: Raw NPU stream pointer from the generic recorder path.
            kind: Completion handler key.
            payload: Encoded completion payload.

        Raises:
            RuntimeError: If the NPU stream cannot be synchronized.
        """
        _synchronize_npu_stream_pointer(stream_ptr)
        super().record_completion_on_stream(0, kind, payload)

    def record_event_on_stream(
        self,
        stream_ptr: int,
        event_type_name: str,
        session_id: str,
        str_metadata: dict[str, str],
        int_metadata: dict[str, int],
    ) -> None:
        """Record an event only after prior NPU stream work finishes.

        Args:
            stream_ptr: Raw NPU stream pointer from the generic recorder path.
            event_type_name: Serialized event type.
            session_id: Session associated with the event.
            str_metadata: String-valued event metadata.
            int_metadata: Integer-valued event metadata.

        Raises:
            RuntimeError: If the NPU stream cannot be synchronized.
        """
        _synchronize_npu_stream_pointer(stream_ptr)
        super().record_event_on_stream(
            0,
            event_type_name,
            session_id,
            str_metadata,
            int_metadata,
        )

    def tensor_from_ptr(
        self,
        ptr: int,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Create a non-owning NPU tensor from a raw device pointer.

        A copy fallback is intentionally not provided: writes through a
        copied tensor would not update the original paged buffer.

        Args:
            ptr: Non-zero pointer in the current process.
            shape: Logical dense tensor shape.
            dtype: Element dtype of the pointed-to storage.
            device: NPU device that owns the pointer.

        Returns:
            A tensor aliasing ``ptr``; the caller owns the allocation
            lifetime.

        Raises:
            RuntimeError: If TorchNPU cannot construct the non-owning view.
        """
        numel = math.prod(shape)
        try:
            storage = torch._C._construct_storage_from_data_pointer(
                ptr, device, numel * dtype.itemsize
            )
            tensor = torch.empty(0, dtype=dtype, device=storage.device)
            # Runtime accepts the 3-arg form (contiguous stride); the stubs
            # only declare the 4-arg overload.
            tensor.set_(storage, 0, shape)  # type: ignore[call-overload]
            return tensor
        except (RuntimeError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "TorchNPU failed to construct a non-owning tensor from a device pointer"
            ) from exc

    def lmcache_memcpy_async(
        self,
        dest: int | torch.Tensor,
        src: int | torch.Tensor,
        nbytes: int,
        direction: lmcache_native.TransferDirection,
        host_buffer_offset: int,
        host_buffer_alignments: int,
    ) -> None:
        """Copy ``nbytes`` between an NPU device pointer and host memory.

        Torch-baseline override, in effect until :meth:`ensure_native` binds
        ``lmcache.npu_ops``, whose ``lmcache_memcpy_async`` replaces it and,
        like the CUDA op, splits pointer-mode copies at the
        ``host_buffer_alignments`` boundaries around ``host_buffer_offset``.

        Tensor operands delegate to the torch baseline (``copy_``-based).
        Pointer mode must not: the baseline drives ``cudaMemcpy`` through
        libcudart, which cannot address NPU memory and crashes the process.
        Instead build zero-copy views over both pointers and issue one
        stream-ordered ``copy_`` on the current stream. The CUDA-specific
        ``host_buffer_offset`` / ``host_buffer_alignments`` chunking
        parameters are unused by this override: a single ``copy_`` needs no
        boundary splitting.

        Args:
            dest: Destination address or tensor. Host for D2H, device for
                H2D.
            src: Source address or tensor. Device for D2H, host for H2D.
            nbytes: Number of bytes to copy.
            direction: H2D or D2H; selects which side is host memory.
            host_buffer_offset: Host-side offset of the copy inside the
                lmcache allocator; read by the native op only.
            host_buffer_alignments: Pin-chunk size the native op splits a
                copy at; read by the native op only.

        Raises:
            ValueError: If ``nbytes`` is not positive or the direction is
                unsupported.
        """
        if isinstance(dest, torch.Tensor) or isinstance(src, torch.Tensor):
            torch_ops.lmcache_memcpy_async(
                dest,
                src,
                nbytes,
                direction,
                host_buffer_offset,
                host_buffer_alignments,
            )
            return
        if nbytes <= 0:
            raise ValueError(f"nbytes must be positive, got {nbytes}")
        is_d2h = int(direction) == int(lmcache_native.TransferDirection.D2H)
        is_h2d = int(direction) == int(lmcache_native.TransferDirection.H2D)
        if not (is_d2h or is_h2d):
            raise ValueError(f"Unsupported transfer direction: {direction!r}")
        host_ptr, dev_ptr = (dest, src) if is_d2h else (src, dest)
        # torch_npu patches ``torch.npu`` in at runtime; the hasattr guard
        # both fails loudly without it and narrows the attribute for mypy.
        if not hasattr(torch, "npu"):
            raise RuntimeError("torch.npu is unavailable on this build")
        device = torch.device(f"npu:{torch.npu.current_device()}")
        dev_view = self.tensor_from_ptr(dev_ptr, (nbytes,), torch.uint8, device)
        host_view = torch.frombuffer(
            (ctypes.c_uint8 * nbytes).from_address(host_ptr), dtype=torch.uint8
        )
        if is_d2h:
            host_view.copy_(dev_view, non_blocking=True)
        else:
            dev_view.copy_(host_view, non_blocking=True)
