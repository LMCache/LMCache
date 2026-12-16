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
"""

# Future
from __future__ import annotations

# Standard
from collections.abc import Callable
from functools import cached_property
from pathlib import Path
from typing import ClassVar
import ctypes
import math
import subprocess

# Third Party
import torch

# First Party
from lmcache.v1.common.ops_types import PageBufferShapeDesc
from lmcache.v1.platform import torch_ops
from lmcache.v1.platform.base.device_ops import DeviceOps
from lmcache.v1.platform.device_ops_helper import (
    transfer_with_address_kernel,
)
import lmcache.lmcache_native as lmcache_native

#: Chunks per kernel launch, matching the CUDA kernel's limit.
MAX_CHUNKS_PER_LAUNCH = 4
PRODUCT = Path("/sys/class/dmi/id/product_name")


class _PcieInfo(ctypes.Structure):
    """Layout of DCMI's dcmi_pcie_info_all."""

    _fields_ = [
        ("ids", ctypes.c_uint * 4),
        ("domain", ctypes.c_int),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("function", ctypes.c_uint),
        ("reserved", ctypes.c_ubyte * 32),
    ]


def _check_topology_call(name: str, code: int) -> None:
    if code:
        raise RuntimeError(f"{name} failed with {code}. Set explicit numa_sizes_gb.")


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

    @cached_property
    def _dcmi(self) -> ctypes.CDLL:
        driver = ctypes.CDLL("libdcmi.so")
        _check_topology_call("dcmi_init", driver.dcmi_init())
        return driver

    def _device_ids(self, device_id: int) -> tuple[int, int, int]:
        """Resolve a CANN ordinal to physical device, card and chip IDs."""
        physical = ctypes.c_int(-1)
        card = ctypes.c_int(-1)
        chip = ctypes.c_int(-1)
        try:
            runtime = ctypes.CDLL("libascendcl.so")
            _check_topology_call(
                "aclrtGetPhyDevIdByUserDevId",
                runtime.aclrtGetPhyDevIdByUserDevId(device_id, ctypes.byref(physical)),
            )
            _check_topology_call(
                "dcmi_get_card_id_device_id_from_phyid",
                self._dcmi.dcmi_get_card_id_device_id_from_phyid(
                    ctypes.byref(card), ctypes.byref(chip), physical.value
                ),
            )
        except (OSError, AttributeError) as exc:
            raise RuntimeError(
                "NPU PCI discovery requires CANN and DCMI. Set explicit numa_sizes_gb."
            ) from exc
        return physical.value, card.value, chip.value

    def get_gpu_pci_bus_id(self, device_id: int = 0) -> str:
        """Resolve a visible NPU ordinal to its physical PCI address.

        Args:
            device_id: Process-visible ordinal, possibly remapped by CANN.

        Returns:
            The PCI domain, bus, device and function used by Linux sysfs.

        Raises:
            RuntimeError: The runtime or driver cannot provide PCI topology.
        """
        _, card, chip = self._device_ids(device_id)
        info = _PcieInfo()
        try:
            _check_topology_call(
                "dcmi_get_device_pcie_info_v2",
                self._dcmi.dcmi_get_device_pcie_info_v2(card, chip, ctypes.byref(info)),
            )
        except (OSError, AttributeError) as exc:
            raise RuntimeError(
                "NPU PCI discovery requires CANN and DCMI. Set explicit numa_sizes_gb."
            ) from exc
        return f"{info.domain:04x}:{info.bus:02x}:{info.device:02x}.{info.function:x}"

    def has_uniform_numa_affinity(self) -> bool:
        """Identify uniform CPU affinity before requesting per-device PCI IDs."""
        # HDK npu-smi topo documents uniform CPU affinity for these families.
        # A200T A3 Box8, for example, does have PCIe locality.
        try:
            product = PRODUCT.read_text().strip().lower()
        except OSError:
            return False
        return product.startswith(
            (
                "atlas 900 a3 superpod",
                "atlas 9000 a3 superpod",
                "atlas 800t a3",
                "atlas 800i a3",
            )
        )

    @cached_property
    def _cpu_affinities(self) -> dict[str, str]:
        try:
            topology = subprocess.check_output(
                ["npu-smi", "info", "-t", "topo"], text=True, timeout=5
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                "Cannot query NPU affinity. Set explicit numa_sizes_gb."
            ) from exc
        rows: dict[str, str] = {}
        column = None
        for line in topology.splitlines():
            fields = line.split()
            if fields[-2:] == ["CPU", "Affinity"]:
                column = len(fields) - 1  # Data rows also start with the device ID.
            elif (
                column is not None
                and len(fields) == column + 1
                and fields[0].startswith(("NPU", "Phy-ID"))
            ):
                if fields[0] in rows:
                    raise RuntimeError("Duplicate NPU row. Set explicit numa_sizes_gb.")
                rows[fields[0]] = fields[column]
        return rows

    def get_numa_cpu_affinity(self, device_id: int) -> str:
        """Return the topology CPU list for a visible NPU with unknown PCI locality.

        Args:
            device_id: Process-visible ordinal.

        Returns:
            A Linux CPU list.

        Raises:
            RuntimeError: Topology does not identify the physical device.
        """
        rows = self._cpu_affinities
        physical, card, _ = self._device_ids(device_id)
        for key in (f"Phy-ID{physical}", f"NPU{card}"):
            if key in rows:
                return rows[key]
        raise RuntimeError(
            f"No CPU affinity for NPU {card}. Set explicit numa_sizes_gb."
        )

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
