# SPDX-License-Identifier: Apache-2.0
"""CUDA ops backend: bulk-bind the compiled ``lmcache.cuda_ops`` extension.

:class:`CudaDeviceOps` owns CUDA-pointer tensor construction and calls
:meth:`bind_native` in :meth:`ensure_native` to layer the compiled CUDA
extension on top of the torch baseline. If the extension is not installed,
:meth:`ensure_native` logs a warning and keeps the torch baseline. An
installed extension that fails to import raises ``ImportError`` carrying the
underlying error and the PyTorch version.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable
from contextlib import ExitStack
from typing import ClassVar
import ctypes
import math
import weakref

# Third Party
import torch

# First Party
from lmcache.lmcache_native import TransferDirection
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.ops_types import PageBufferShapeDesc
from lmcache.v1.platform.base.device_ops import DeviceOps
from lmcache.v1.platform.device_ops_helper import (
    transfer_with_address_kernel,
)
from lmcache.v1.platform.devices.cuda.utils import _CHECK_CUDA, _cuda
from lmcache.v1.platform.torch_ops._tensor_from_ptr import _get_copy_lib
import lmcache.lmcache_native as lmcache_native

_DTYPE_TO_TYPESTR = {
    torch.float16: "<f2",
    torch.float32: "<f4",
    torch.float64: "<f8",
    torch.int8: "|i1",
    torch.int16: "<i2",
    torch.int32: "<i4",
    torch.int64: "<i8",
    torch.uint8: "|u1",
    torch.bool: "|b1",
}
_MEMCPY_H2D = 1
_MEMCPY_D2H = 2
_MEMCPY_D2D = 3
#: Chunks one kernel launch can address (``TORCH_CHECK(num_objects <= 4)`` in
#: ``csrc/cuda/mp_mem_kernels.cu``).
MAX_CHUNKS_PER_LAUNCH = 4

logger = init_logger(__name__)


class _CudaArrayWrapper:
    """Expose a raw pointer through the CUDA array interface."""

    def __init__(self, ptr: int, numel: int, typestr: str) -> None:
        self.__cuda_array_interface__: dict[str, object] = {
            "data": (ptr, False),
            "shape": (numel,),
            "typestr": typestr,
            "version": 3,
        }


def _from_cuda_array_interface(
    ptr: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    numel = math.prod(shape)
    is_bfloat16 = dtype == torch.bfloat16
    typestr = "<i2" if is_bfloat16 else _DTYPE_TO_TYPESTR.get(dtype, "|u1")
    tensor = torch.as_tensor(
        _CudaArrayWrapper(ptr, numel, typestr),
        device=device,
    )
    if is_bfloat16:
        tensor = tensor.view(torch.bfloat16)
    return tensor.view(*shape)


def _copy_from_device_pointer(
    ptr: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    copy_lib = _get_copy_lib()
    if copy_lib is None:
        raise RuntimeError("Failed to load libcudart/libamdhip")

    cuda_memcpy = copy_lib.cudaMemcpy
    cuda_memcpy.restype = ctypes.c_int
    cuda_memcpy.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
    ]

    numel = math.prod(shape)
    tensor = torch.empty(numel, dtype=dtype, device=device)
    error = cuda_memcpy(
        ctypes.c_void_p(tensor.data_ptr()),
        ctypes.c_void_p(ptr),
        ctypes.c_size_t(numel * dtype.itemsize),
        ctypes.c_int(_MEMCPY_D2D),
    )
    if error != 0:
        raise RuntimeError(f"cudaMemcpy D2D failed with error code {error}.")
    return tensor.view(*shape)


class CudaDeviceOps(DeviceOps):
    device_type: ClassVar[str] = "cuda"

    def __init__(self) -> None:
        super().__init__()
        self._block_transfer_kernel: Callable[..., None] | None = None

    def alloc_managed_host_buffer(
        self, size: int
    ) -> tuple[torch.Tensor, Callable[[], None]]:
        """Allocate a CPU-preferred CUDA managed arena, aligned for 2 MiB mappings.

        Args:
            size: Positive number of usable bytes.

        Returns:
            A CPU byte tensor and a callback that frees the original allocation.

        Raises:
            RuntimeError: A visible device lacks concurrent managed access, or
                allocation, prefetch or mapping advice fails.
        """
        if torch.version.hip is not None:
            return super().alloc_managed_host_buffer(size)

        rt = _cuda.runtime
        devices = range(torch.cuda.device_count())
        for index in devices:
            attr = rt.cudaDeviceAttr.cudaDevAttrConcurrentManagedAccess
            result = rt.cudaDeviceGetAttribute(attr, index)
            _CHECK_CUDA(result, "cudaDeviceGetAttribute")
            if not result[1]:
                raise RuntimeError(
                    f"use_uvm requires concurrent managed access on CUDA device {index}"
                )

        # Alignment of cudaMallocManaged is not guaranteed to match the GPU
        # large page size. Never expose the padding as usable KV capacity.
        page = 2 << 20
        span = (size + page - 1) & -page
        result = rt.cudaMallocManaged(span + page - 1, rt.cudaMemAttachGlobal)
        _CHECK_CUDA(result, "cudaMallocManaged")
        raw = int(result[1])
        ptr = (raw + page - 1) & -page

        def release() -> None:
            _CHECK_CUDA(rt.cudaFree(raw), "cudaFree")

        with ExitStack() as rollback:
            rollback.callback(release)
            prefetch_args: tuple[object, ...]
            # CUDA 13 replaced integer device IDs with cudaMemLocation.
            if rt.CUDART_VERSION >= 13000:
                host = rt.cudaMemLocation()
                host.type = rt.cudaMemLocationType.cudaMemLocationTypeHost
                prefetch_args = (host, 0, 0)
            else:
                host = rt.cudaCpuDeviceId
                prefetch_args = (host, 0)
            prefer = rt.cudaMemoryAdvise.cudaMemAdviseSetPreferredLocation
            _CHECK_CUDA(rt.cudaMemAdvise(ptr, span, prefer, host), "cudaMemAdvise")
            # Populate whole CPU pages before installing remote GPU mappings.
            _CHECK_CUDA(
                rt.cudaMemPrefetchAsync(ptr, span, *prefetch_args),
                "cudaMemPrefetchAsync",
            )
            _CHECK_CUDA(rt.cudaStreamSynchronize(0), "cudaStreamSynchronize")
            access = rt.cudaMemoryAdvise.cudaMemAdviseSetAccessedBy
            for index in devices:
                if rt.CUDART_VERSION >= 13000:
                    device = rt.cudaMemLocation()
                    device.type = rt.cudaMemLocationType.cudaMemLocationTypeDevice
                    device.id = index
                else:
                    device = index
                _CHECK_CUDA(
                    rt.cudaMemAdvise(ptr, span, access, device), "cudaMemAdvise"
                )
            view = (ctypes.c_uint8 * size).from_address(ptr)
            buffer = torch.frombuffer(view, dtype=torch.uint8)
            # The tensor retains view. Free once on close or if its owner
            # fails to finish constructing the allocator.
            cleanup = weakref.finalize(view, release)
            rollback.pop_all()
        return buffer, cleanup

    def tensor_from_ptr(
        self,
        ptr: int,
        shape: tuple[int, ...],
        dtype: "torch.dtype",
        device: "torch.device",
    ) -> "torch.Tensor":
        """Create a CUDA tensor from a process-local device pointer."""
        try:
            return _from_cuda_array_interface(ptr, shape, dtype, device)
        except (RuntimeError, TypeError, ValueError):
            return _copy_from_device_pointer(ptr, shape, dtype, device)

    def lmcache_memcpy_async(
        self,
        dest: int | torch.Tensor,
        src: int | torch.Tensor,
        nbytes: int,
        direction: TransferDirection,
        host_buffer_offset: int,
        host_buffer_alignments: int,
        managed: bool = False,
    ) -> None:
        """Copy bytes between host and device buffers.

        For NVIDIA CUDA pointer copies, split at host registration boundaries
        and enqueue each segment on the current CUDA stream. The caller must
        keep both buffers valid until all segments complete.

        With managed=True the host pointer is GPU-accessible and the transfer
        uses its device mapping. Other requests use the inherited fallback.
        """
        if torch.version.hip is not None or (
            isinstance(dest, torch.Tensor) or isinstance(src, torch.Tensor)
        ):
            super().lmcache_memcpy_async(
                dest, src, nbytes, direction, host_buffer_offset, host_buffer_alignments
            )
            return
        if not isinstance(dest, int) or not isinstance(src, int):
            raise TypeError("CUDA staging operands must both be pointers or tensors")
        if nbytes < 0:
            raise ValueError("nbytes must be non-negative")
        if host_buffer_alignments <= 0 or (
            host_buffer_alignments & (host_buffer_alignments - 1)
        ):
            raise ValueError("host_buffer_alignments must be power of two")
        if int(direction) == int(TransferDirection.H2D):
            kind = _MEMCPY_H2D
        elif int(direction) == int(TransferDirection.D2H):
            kind = _MEMCPY_D2H
        else:
            raise ValueError(f"Unsupported direction: {direction}")
        if nbytes == 0:
            return
        if managed:
            rt = _cuda.runtime
            _CHECK_CUDA(
                rt.cudaMemcpyAsync(
                    dest,
                    src,
                    nbytes,
                    rt.cudaMemcpyKind.cudaMemcpyDeviceToDevice,
                    torch.cuda.current_stream().cuda_stream,
                ),
                "cudaMemcpyAsync",
            )
            return

        copy_lib = _get_copy_lib()
        if copy_lib is None or not hasattr(copy_lib, "cudaMemcpyAsync"):
            raise RuntimeError("CUDA runtime does not provide cudaMemcpyAsync")
        copy_async = copy_lib.cudaMemcpyAsync
        copy_async.restype = ctypes.c_int
        copy_async.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]

        # The default stream can race with staging-slot writes and reuse on
        # PyTorch's non-blocking stream. Each copy must also stay within one
        # lazy allocator host registration.
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        copied = 0
        while copied < nbytes:
            bytes_to_boundary = host_buffer_alignments - (
                (host_buffer_offset + copied) % host_buffer_alignments
            )
            copy_size = min(nbytes - copied, bytes_to_boundary)
            error = copy_async(
                ctypes.c_void_p(dest + copied),
                ctypes.c_void_p(src + copied),
                ctypes.c_size_t(copy_size),
                ctypes.c_int(kind),
                stream,
            )
            if error != 0:
                raise RuntimeError(f"cudaMemcpyAsync failed with error code {error}")
            copied += copy_size

    def ensure_native(self) -> None:
        """Load ``lmcache.cuda_ops`` and bind its ops on this instance.

        A missing extension keeps the torch baseline in place. An installed
        extension that fails to import is an error.

        Raises:
            ImportError: If ``lmcache.cuda_ops`` is installed but fails to
                import.
        """
        if self._native_bound:
            return
        try:
            # First Party
            import lmcache.cuda_ops as native
        except ImportError as exc:
            if isinstance(exc, ModuleNotFoundError) and exc.name == "lmcache.cuda_ops":
                self._native_bound = True
                logger.warning(
                    "lmcache.cuda_ops compiled extension not found; "
                    "CudaDeviceOps stays on the torch baseline for all ops."
                )
                return
            raise ImportError(
                "lmcache.cuda_ops failed to import: "
                f"{exc}. Install the lmcache wheel built for torch "
                f"{torch.__version__}, or rebuild the extension "
                "(pip install -e . --no-build-isolation)."
            ) from exc
        self._block_transfer_kernel = native.multi_layer_block_kv_transfer
        self.bind_native(native, skip={"multi_layer_block_kv_transfer"})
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
        if self._block_transfer_kernel is None:
            super().multi_layer_block_kv_transfer(*args)
            return
        transfer_with_address_kernel(
            self._block_transfer_kernel,
            *args,
            max_chunks_per_launch=MAX_CHUNKS_PER_LAUNCH,
        )
