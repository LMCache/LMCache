# SPDX-License-Identifier: Apache-2.0
"""The unified per-device operations abstraction.

:class:`DeviceOps` is a strategy base class whose portable ops delegate to
:mod:`lmcache.v1.platform.torch_ops`. Accelerator subclasses override
device-specific capabilities via normal OO polymorphism, or bulk-rebind native
kernels via :meth:`DeviceOps.bind_native`.
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Collection
from typing import TYPE_CHECKING, Any, ClassVar

# Third Party
import torch

# First Party
from lmcache.v1.common import ops_types
from lmcache.v1.common.logging import init_logger
from lmcache.v1.common.ops_types import PageBufferShapeDesc
from lmcache.v1.platform import torch_ops
import lmcache.lmcache_native as lmcache_native

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.platform.torch_ops.ipc import IPCMapping

logger = init_logger(__name__)


class DeviceOps:
    """Strategy base: per-device ops resolved via normal instance MRO.

    Every op is an instance method. Portable ops delegate to the torch baseline
    in :mod:`~lmcache.v1.platform.torch_ops`; capabilities that cannot have a
    safe generic implementation fail in the base class. Accelerator subclasses
    either:

    - Override individual methods, such as
      :meth:`multi_layer_block_kv_transfer`.
    - Call :meth:`bind_native` in :meth:`ensure_native` to bulk-rebind
      all ops the compiled extension exports.

    The package-level :data:`lmcache.device_ops` attribute references a
    resolved singleton instance for module-level call sites.
    """

    device_type: ClassVar[str] = ""  # base is unregistered
    # Whether the slow row-by-row lmcache_memcpy_2d_async was reported.
    _warned_row_by_row_2d_copy: ClassVar[bool] = False

    # ── Shared types (explicit for static analysis) ────────────────────
    PageBufferShapeDesc = PageBufferShapeDesc
    StagingCopy = ops_types.StagingCopy
    LaunchVar = ops_types.LaunchVar
    BatchStep = ops_types.BatchStep
    KernelGroupSpec = ops_types.KernelGroupSpec

    # Bound from the native module by bind_native (declared for static analysis).
    TransferDirection: type[lmcache_native.TransferDirection]
    EngineKVFormat: type[lmcache_native.EngineKVFormat]
    GPUKVFormat: type[lmcache_native.EngineKVFormat]

    def __init__(self) -> None:
        self._native_bound: bool = False

    def __getattr__(self, name: str) -> Any:
        """Report an unavailable optional native symbol.

        Native extensions may add platform-specific symbols at runtime through
        :meth:`bind_native`. Returning ``Any`` to static analysis reflects that
        dynamic surface, while raising ``AttributeError`` preserves normal
        ``hasattr`` feature detection when a backend does not provide a symbol.

        Args:
            name: Attribute requested by the caller.

        Raises:
            AttributeError: If the active backend did not bind the symbol.
        """
        raise AttributeError(
            f"{type(self).__name__!s} has no device operation {name!r}"
        )

    # ── Lazy native binding ───────────────────────────────────────────

    def ensure_native(self) -> None:
        """Attempt to load and bind the compiled native extension.

        Subclasses override this to import their compiled module and call
        :meth:`bind_native`.  The base class is a no-op (pure torch).
        Guarded by ``_native_bound`` so it runs at most once per instance.
        """

    def bind_native(self, module: object, *, skip: Collection[str] = ()) -> None:
        """Rebind ops and types from a compiled native module.

        Walks the native module's public symbols.  For each callable or
        type, binds it on this instance — replacing the torch fallback if
        one exists, or adding a native-only symbol that has no pure-Python
        equivalent.
        """
        bound_ops = 0
        bound_types = 0
        for name in dir(module):
            if name.startswith("_") or name in skip:
                continue
            native_sym = getattr(module, name, None)
            if native_sym is None:
                continue
            if isinstance(native_sym, type):
                setattr(self, name, native_sym)
                bound_types += 1
            elif callable(native_sym):
                setattr(self, name, native_sym)
                bound_ops += 1
        # GPUKVFormat alias → EngineKVFormat on native side
        ekf = getattr(module, "EngineKVFormat", None)
        if ekf is not None:
            self.GPUKVFormat = ekf
        logger.debug(
            "bind_native: %s <- %s (%d ops, %d types)",
            type(self).__name__,
            getattr(module, "__name__", repr(module)),
            bound_ops,
            bound_types,
        )

    # ── Ops: memory alloc / free ─────────────────────────────────────

    def alloc_hugepage_pinned_numa_ptr(self, size, numa_id=0):
        return torch_ops.alloc_hugepage_pinned_numa_ptr(size, numa_id)

    def alloc_hugepage_pinned_ptr(self, size, device_id=0):
        return torch_ops.alloc_hugepage_pinned_ptr(size, device_id)

    def alloc_numa_ptr(self, size, numa_id=0):
        return torch_ops.alloc_numa_ptr(size, numa_id)

    def alloc_pinned_numa_ptr(self, size, numa_id=0):
        return torch_ops.alloc_pinned_numa_ptr(size, numa_id)

    def alloc_pinned_ptr(self, size, device_id=0):
        return torch_ops.alloc_pinned_ptr(size, device_id)

    def alloc_shm_pinned_ptr(self, size, shm_name=""):
        return torch_ops.alloc_shm_pinned_ptr(size, shm_name)

    def free_hugepage_pinned_numa_ptr(self, ptr, size=0):
        return torch_ops.free_hugepage_pinned_numa_ptr(ptr, size)

    def free_hugepage_pinned_ptr(self, ptr, size=0):
        return torch_ops.free_hugepage_pinned_ptr(ptr, size)

    def free_numa_ptr(self, ptr, size=None):
        return torch_ops.free_numa_ptr(ptr, size)

    def free_pinned_numa_ptr(self, ptr, size=None):
        return torch_ops.free_pinned_numa_ptr(ptr, size)

    def free_pinned_ptr(self, ptr):
        return torch_ops.free_pinned_ptr(ptr)

    def free_shm_pinned_ptr(self, ptr, size=0, shm_name=""):
        return torch_ops.free_shm_pinned_ptr(ptr, size, shm_name)

    def pinned_registration_span(self, size: int) -> int:
        """Length of the ranges a pinned pool of ``size`` bytes is registered in."""
        return torch_ops.pinned_registration_span(size)

    # ── Ops: KV transfer ─────────────────────────────────────────────

    def tensor_from_ptr(
        self,
        ptr: int,
        shape: tuple[int, ...],
        dtype: "torch.dtype",
        device: "torch.device",
    ) -> "torch.Tensor":
        """Create a tensor from a raw pointer owned by this backend.

        Accelerator subclasses must override this method when their transfer
        path accepts raw pointers.

        Args:
            ptr: Non-zero pointer in the current process.
            shape: Logical dense tensor shape.
            dtype: Element dtype of the pointed-to storage.
            device: Device that owns the pointer.

        Returns:
            A tensor produced by the device-specific implementation.

        Raises:
            ValueError: If this backend does not support raw-pointer tensor
                construction.
        """
        raise ValueError(
            f"Device backend {self.device_type!r} does not support "
            "tensor construction from raw pointers."
        )

    def multi_layer_block_kv_transfer(
        self,
        paged_buffer_ptrs_tensor: "torch.Tensor | list",
        lmcache_objects_ptrs: "list[int] | list[torch.Tensor]",
        block_ids: "torch.Tensor | list[int]",
        device: "torch.device | str",
        direction: lmcache_native.TransferDirection,
        shape_desc: ops_types.PageBufferShapeDesc,
        lmcache_chunk_size: int,
        engine_kv_format: lmcache_native.EngineKVFormat,
        skip_prefix_n_blocks: int,
    ) -> None:
        return torch_ops.multi_layer_block_kv_transfer(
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

    def multi_layer_kv_transfer(self, *args, **kwargs):
        return torch_ops.multi_layer_kv_transfer(*args, **kwargs)

    def single_layer_kv_transfer(self, *args, **kwargs):
        return torch_ops.single_layer_kv_transfer(*args, **kwargs)

    # ── Ops: codec ───────────────────────────────────────────────────

    def calculate_cdf(self, input_tensor, num_bins):
        return torch_ops.calculate_cdf(input_tensor, num_bins)

    def decode_fast_new(self, cdf, bytestreams, lengths, output):
        return torch_ops.decode_fast_new(cdf, bytestreams, lengths, output)

    def decode_fast_prefsum(self, cdf, bytestreams, lengths_prefsum, output):
        return torch_ops.decode_fast_prefsum(cdf, bytestreams, lengths_prefsum, output)

    def encode_fast_new(self, cdf, input_sym, output_buffer, output_lengths):
        return torch_ops.encode_fast_new(cdf, input_sym, output_buffer, output_lengths)

    # ── Ops: async / event recording ─────────────────────────────────

    def drain_recorded_completions(self):
        return torch_ops.drain_recorded_completions()

    def drain_recorded_events(self):
        return torch_ops.drain_recorded_events()

    def record_completion_on_stream(self, *args, **kwargs):
        return torch_ops.record_completion_on_stream(*args, **kwargs)

    def record_event_on_stream(self, *args, **kwargs):
        return torch_ops.record_event_on_stream(*args, **kwargs)

    # ── Ops: misc ────────────────────────────────────────────────────

    def batched_memcpy(self, src_ptrs, dst_ptrs, sizes):
        return torch_ops.batched_memcpy(src_ptrs, dst_ptrs, sizes)

    def get_gpu_pci_bus_id(self, device_id=0):
        return torch_ops.get_gpu_pci_bus_id(device_id)

    def lmcache_memcpy_async(self, *args, **kwargs):
        return torch_ops.lmcache_memcpy_async(*args, **kwargs)

    def has_strided_copy(self) -> bool:
        """Whether :meth:`lmcache_memcpy_2d_async` is a strided copy.

        Binds the native module first. The portable version copies row by
        row; a backend's own version, or one bound from its native module,
        moves all rows in one call.

        Returns:
            True if this backend replaces the portable 2-D copy.
        """
        self.ensure_native()
        copy = getattr(self.lmcache_memcpy_2d_async, "__func__", None)
        return copy is not DeviceOps.lmcache_memcpy_2d_async

    def lmcache_memcpy_2d_async(
        self,
        dest: int,
        dest_pitch: int,
        src: int,
        src_pitch: int,
        width: int,
        height: int,
        direction: "lmcache_native.TransferDirection",
        host_buffer_offset: int,
        host_buffer_alignment: int,
    ) -> None:
        """Copy ``height`` rows of ``width`` bytes between host and device.

        Row ``r`` moves from ``src + r * src_pitch`` to
        ``dest + r * dest_pitch``. Like :meth:`lmcache_memcpy_async`, no copy
        crosses a ``host_buffer_alignment`` boundary of the host side's
        allocator offset. This portable version issues one
        :meth:`lmcache_memcpy_async` per row, and says once that it is slow;
        backends with a strided copy replace it.

        Args:
            dest: Destination pointer.
            dest_pitch: Bytes between consecutive destination rows.
            src: Source pointer.
            src_pitch: Bytes between consecutive source rows.
            width: Bytes copied per row.
            height: Number of rows.
            direction: H2D (the host side is ``src``) or D2H (``dest``).
            host_buffer_offset: Allocator virtual offset of the host side's
                first row.
            host_buffer_alignment: Registration granularity of the host
                buffer; a power of two.
        """
        if not DeviceOps._warned_row_by_row_2d_copy:
            DeviceOps._warned_row_by_row_2d_copy = True
            logger.warning(
                "%s has no strided copy: lmcache_memcpy_2d_async copies %d "
                "rows one by one, which is slow for many narrow rows",
                type(self).__name__,
                height,
            )
        is_h2d = int(direction) == int(lmcache_native.TransferDirection.H2D)
        host_pitch = src_pitch if is_h2d else dest_pitch
        for row in range(height):
            self.lmcache_memcpy_async(
                dest + row * dest_pitch,
                src + row * src_pitch,
                width,
                direction,
                host_buffer_offset + row * host_pitch,
                host_buffer_alignment,
            )

    def rotary_embedding_k_fused(self, *args, **kwargs):
        return torch_ops.rotary_embedding_k_fused(*args, **kwargs)

    def rotary_embedding_k_fused_strided(self, *args, **kwargs):
        return torch_ops.rotary_embedding_k_fused_strided(*args, **kwargs)

    # ── Ops: IPC mappings ────────────────────────────────────────────

    def preopen_ipc_mapping(
        self, device_index: int, handle: bytes
    ) -> IPCMapping | None:
        """Optionally open a temporary mapping for PyTorch storage import.

        Args:
            device_index: Receiver-local device ordinal.
            handle: Opaque byte handle for the backend's allocation.

        Returns:
            A mapping the caller closes after storage reconstruction, or
            ``None`` to let PyTorch open the mapping during reconstruction.
            The default returns ``None``.

        Raises:
            RuntimeError: If a backend's implementation cannot open the mapping.
        """
        return None
