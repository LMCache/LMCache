# SPDX-License-Identifier: Apache-2.0

# Standard
from typing import Optional
import ctypes
import ctypes.util

# Third Party
# Third party
import torch

__all__ = [
    "_get_copy_lib",
    "_tensor_from_ptr",
    "_copy_bytes_with_tensor",
]

# Cached copy library for lmcache_memcpy_async (lazy-initialized)
_copy_lib_NOT_LOADED = object()
_copy_lib: Optional[ctypes.CDLL] = _copy_lib_NOT_LOADED  # type: ignore
_CUDA_MEMORY_TYPE_DEVICE = 2


class _CudaPointerAttributes(ctypes.Structure):
    """Leading fields of ``cudaPointerAttributes`` (CUDA >= 11.0).

    The trailing padding keeps the buffer large enough for runtimes whose
    struct carries additional fields after the four that are read here.
    """

    _fields_ = [
        ("memory_type", ctypes.c_int),
        ("device", ctypes.c_int),
        ("device_pointer", ctypes.c_void_p),
        ("host_pointer", ctypes.c_void_p),
        ("_padding", ctypes.c_uint8 * 64),
    ]


def _get_copy_lib() -> Optional[ctypes.CDLL]:
    """Lazily load and cache the CUDA/ROCm runtime library, or None for CPU fallback."""
    global _copy_lib
    if _copy_lib is _copy_lib_NOT_LOADED:
        # Try to load GPU runtime libraries in priority order: CUDA first, then ROCm
        # TODO: ROCm path to be validated on real device
        for name, fallback in [
            ("cudart", "libcudart.so"),
            ("amdhip64", "libamdhip64.so"),
        ]:
            try:
                path = ctypes.util.find_library(name)
                if path:
                    _copy_lib = ctypes.CDLL(path)
                else:
                    _copy_lib = ctypes.CDLL(fallback)
                break  # Successfully loaded, stop trying
            except OSError:
                continue  # Current library not available, try next
        else:
            # All GPU libraries failed to load, fall back to CPU
            _copy_lib = None
    return _copy_lib


def _device_of_ptr(ptr: int) -> torch.device:
    """Return the device a raw pointer actually lives on.

    Args:
        ptr: Raw memory pointer as int.

    Returns:
        The CUDA device ordinal for device storage, or CPU for host storage
        and when the CUDA runtime or pointer query is unavailable.
    """
    lib = _get_copy_lib()
    query = getattr(lib, "cudaPointerGetAttributes", None) if lib else None
    if query is None:
        return torch.device("cpu")
    query.restype = ctypes.c_int
    query.argtypes = [ctypes.POINTER(_CudaPointerAttributes), ctypes.c_void_p]
    attributes = _CudaPointerAttributes()
    err = query(ctypes.byref(attributes), ctypes.c_void_p(ptr))
    if err != 0:
        # Plain host allocations report an error on older runtimes. Clear it
        # so an unrelated cudaGetLastError() does not pick up this failure.
        clear_error = getattr(lib, "cudaGetLastError", None)
        if clear_error is not None:
            clear_error()
        return torch.device("cpu")
    if attributes.memory_type == _CUDA_MEMORY_TYPE_DEVICE:
        return torch.device("cuda", attributes.device)
    return torch.device("cpu")


def _tensor_from_ptr(
    ptr: int,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """
    Create a tensor view over a raw pointer (zero-copy where possible).

    Device-specific construction is delegated to the resolved
    :class:`~lmcache.v1.platform.base.device_ops.DeviceOps` implementation.

    Args:
        ptr:    Raw memory pointer as int (must be non-zero).
        shape:  Desired tensor shape.
        dtype:  Desired tensor dtype, must match the memory layout.
        device: Device that owns the pointer. ``None`` selects CPU.

    Returns:
        A tensor created by the resolved device backend.

    Raises:
        ValueError: If ``ptr`` is zero or the resolved backend does not support
            pointer-backed tensor construction.
        RuntimeError: If the device backend cannot be resolved or cannot create
            the tensor.

    Warning:
        The caller is responsible for keeping the underlying memory alive
        for the entire lifetime of the returned tensor.
    """
    if ptr == 0:
        raise ValueError("Pointer must be non-zero")

    # First Party
    from lmcache.v1.platform import resolve_device_ops

    resolved_device = torch.device("cpu" if device is None else device)
    return resolve_device_ops(resolved_device.type).tensor_from_ptr(
        ptr,
        shape,
        dtype,
        resolved_device,
    )


def _copy_bytes_with_tensor(dst: int, src: int, num_bytes: int) -> None:
    """Copy raw bytes between pointers using torch tensor semantics.

    Note: This function only works for CPU-accessible memory. For device
    memory (CUDA/XPU), use lmcache_memcpy_async with the appropriate runtime
    library or PyTorch's tensor copy operations.
    """
    if num_bytes <= 0:
        return

    buffer_type = ctypes.c_uint8 * num_bytes
    dst_tensor = torch.frombuffer(buffer_type.from_address(dst), dtype=torch.uint8)
    src_tensor = torch.frombuffer(buffer_type.from_address(src), dtype=torch.uint8)
    dst_tensor.copy_(src_tensor)
