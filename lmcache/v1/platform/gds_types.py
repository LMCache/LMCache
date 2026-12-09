# SPDX-License-Identifier: Apache-2.0
"""Storage slab settings and memory descriptors used by device DMA."""

# Standard
from dataclasses import dataclass
from typing import Optional

# Third Party
import torch

# First Party
from lmcache.v1.common.memory_management import (
    MemoryAllocatorInterface,
    MemoryFormat,
    MemoryObj,
    MemoryObjMetadata,
)


@dataclass
class GdsL1Config:
    """Configuration for the GDS L1 tier.

    When present on :class:`L1ManagerConfig`, the L1 medium becomes an NVMe
    slab accessed via GPUDirect Storage DMA instead of pinned DRAM (mutually
    exclusive with the pinned-DRAM tier in ``memory_config``). cuFile,
    hipFile, phx, and NDS use a filesystem slab; uGDS uses a raw device.
    Phoenix uses a filesystem slab on any VFS-mounted storage: local NVMe
    for the DMA fast path, NFS / NVMe-oF mounts with degraded (non-DMA)
    performance. NDS requires the slab directory on a local block device.
    Carries the slab location, capacity, backend, and DMA mode.
    """

    file_location: str
    """Directory for a cuFile/hipFile/phx/nds slab, or an ``ugds_drv``
    character-device path for uGDS."""

    size_in_bytes: int
    """Slab capacity in bytes (from ``--l1-size-gb``). For uGDS, this reserves
    the corresponding leading range of the dedicated raw character device and
    must not exceed its reported namespace capacity."""

    use_direct_io: bool = True
    """Use ``O_DIRECT`` for cuFile/hipFile/phx/nds. Ignored by uGDS."""

    backend: str = "auto"
    """GPU storage backend. ``auto`` selects cuFile on CUDA, hipFile on
    ROCm, muFile on MUSA, and NDS on Ascend when no earlier backend is the
    default. ``ugds`` can be used on CUDA or ROCm with a matching
    ``libugds.so`` and treats ``file_location`` as a character-device path;
    ``phx`` uses the Phoenix phxfs DMA path with a filesystem slab and a
    matching ``libphoenix.so``; ``nds`` uses openEuler ``libnds.so``."""

    align_bytes: int = 4096
    """Allocation alignment; cuFile/hipFile and O_DIRECT require 4 KiB."""

    io_concurrency: int = 0
    """Aligned transfers a cache context overlaps, 0 to 4; 0 keeps them in
    order. Needs cuFile and use_direct_io."""

    def __post_init__(self) -> None:
        """Raise ValueError unless io_concurrency is an integer from 0 to 4."""
        if type(self.io_concurrency) is not int or not 0 <= self.io_concurrency <= 4:
            raise ValueError("GDS io_concurrency must be an integer from 0 to 4")


class GDSMemoryObject(MemoryObj):
    """A slab-anchored ``MemoryObj`` for the GDS L1 tier.

    The bytes live in the GDS slab file, not in host or device memory, so
    this object carries only the slab ``(offset, size)`` (in ``meta.address``
    / ``meta.phy_size``) and is otherwise a placeholder: ``tensor`` is always
    ``None`` and ``byte_array`` / ``data_ptr`` raise.
    """

    def __init__(self, metadata: MemoryObjMetadata) -> None:
        super().__init__(metadata)
        self.valid = True

    @property
    def slab_offset(self) -> int:
        """Byte offset of this chunk within the slab file (== ``meta.address``)."""
        return self.meta.address

    def invalidate(self) -> None:
        self.valid = False

    def is_valid(self) -> bool:
        return self.valid

    def get_size(self) -> int:
        return self.meta.get_size()

    def get_shape(self) -> torch.Size:
        return self.meta.shape

    def get_dtype(self) -> Optional[torch.dtype]:
        return self.meta.dtype

    def get_shapes(self) -> list[torch.Size]:
        return (
            list(self.meta.shapes)
            if self.meta.shapes is not None
            else [self.meta.shape]
        )

    def get_dtypes(self) -> list[torch.dtype]:
        if self.meta.dtypes is not None:
            return list(self.meta.dtypes)
        if self.meta.dtype is None:
            raise ValueError("GDS object has no dtype")
        return [self.meta.dtype]

    def get_memory_format(self) -> MemoryFormat:
        return self.meta.fmt

    def get_physical_size(self) -> int:
        return self.meta.phy_size

    def ref_count_up(self) -> None:
        raise NotImplementedError(
            "GDSMemoryObject.ref_count_up: not used on the GDS path"
        )

    def ref_count_down(self) -> None:
        raise NotImplementedError(
            "GDSMemoryObject.ref_count_down: not used on the GDS path"
        )

    def get_ref_count(self) -> int:
        raise NotImplementedError(
            "GDSMemoryObject.get_ref_count: not used on the GDS path"
        )

    def get_num_tokens(self) -> int:
        raise NotImplementedError(
            "GDSMemoryObject.get_num_tokens: not used on the GDS path"
        )

    def pin(self) -> bool:
        raise NotImplementedError("GDSMemoryObject.pin: not used on the GDS path")

    def unpin(self) -> bool:
        raise NotImplementedError("GDSMemoryObject.unpin: not used on the GDS path")

    @property
    def metadata(self) -> MemoryObjMetadata:
        return self.meta

    @property
    def tensor(self) -> Optional[torch.Tensor]:
        return None

    @property
    def byte_array(self) -> bytes:
        raise NotImplementedError(
            f"GDSMemoryObject(slab_offset={self.slab_offset}).byte_array is not "
            "supported; bytes live in the GDS slab file and the staging buffer "
            "is registered VRAM (no buffer protocol)."
        )

    @property
    def data_ptr(self) -> int:
        raise NotImplementedError(
            f"GDSMemoryObject(slab_offset={self.slab_offset}).data_ptr is not "
            "supported; GDS reads/writes use gpu_buffer.data_ptr() via the "
            "gpu_ops dispatch, never the MemoryObj's data_ptr."
        )

    @property
    def is_pinned(self) -> bool:
        raise NotImplementedError("GDSMemoryObject.is_pinned: not used on the GDS path")

    @property
    def can_evict(self) -> bool:
        raise NotImplementedError("GDSMemoryObject.can_evict: not used on the GDS path")

    @property
    def raw_tensor(self) -> Optional[torch.Tensor]:
        return None

    def get_tensor(self, index: int) -> Optional[torch.Tensor]:
        return None

    def parent(self) -> Optional["MemoryAllocatorInterface"]:
        # The GDS slab is not a MemoryAllocatorInterface; dispatch in gpu_ops
        # keys off the GDSMemoryObject type, not the parent allocator.
        return None
