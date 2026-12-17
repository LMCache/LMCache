# SPDX-License-Identifier: Apache-2.0

"""
Configuration for distributed storage manager
"""

# Standard
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import ClassVar, Literal, TypeVar, cast
import argparse
import importlib
import json
import math
import mmap
import os

# Third Party
from typing_extensions import Self

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import L1BackendType, MemorySegment
from lmcache.v1.distributed.internal_api import L1ManagerInterface
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    L2AdaptersConfig,
    L2DeviceRange,
    add_l2_adapters_args,
    get_type_name_for_config,
    parse_args_to_l2_adapters_config,
)
from lmcache.v1.platform import current_device_spec

logger = init_logger(__name__)

_L1ConfigT = TypeVar("_L1ConfigT", bound="L1ManagerConfig")


def _l1_number(
    values: dict[str, object], name: str, default: float | None = None
) -> float:
    """Read a finite positive JSON number, rejecting booleans and missing fields."""
    value = values.get(name, default)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number")
    return float(value)


def _l1_bool(values: dict[str, object], name: str, default: bool) -> bool:
    """Read a JSON boolean without coercing strings or numbers."""
    value = values.get(name, default)
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean")
    return value


def _l1_path(values: dict[str, object]) -> str:
    """Read the non-empty backing path required by device-backed L1s."""
    path = values.get("path")
    if not isinstance(path, str) or not path.strip():
        raise ValueError("path must be a non-empty string")
    return path


def _l1_offset_bytes(values: dict[str, object]) -> int:
    """Read the optional ``offset_gb`` JSON field as a byte count (default 0)."""
    value = values.get("offset_gb", 0)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("offset_gb must be a finite non-negative number")
    return int(value * (1 << 30))


def _parse_shared_devdax(raw: object) -> "SharedDevDaxConfig":
    """Read the JSON ``shared`` object; ``SharedDevDaxConfig`` checks the values."""
    if not isinstance(raw, dict):
        raise ValueError("shared must be a JSON object")
    fields = {"orchestrator", "region_id", "client_id", "rpc_timeout_seconds"}
    if unknown := set(raw) - fields:
        raise ValueError(f"Unknown shared fields: {sorted(unknown)}")
    names = ("orchestrator", "region_id", "client_id")
    for name in names:
        if not isinstance(raw.get(name), str):
            raise ValueError(f"shared.{name} must be a string")
    return SharedDevDaxConfig(
        **{name: raw[name] for name in names},
        rpc_timeout_seconds=_l1_number(raw, "rpc_timeout_seconds", 5.0),
    )


def _parse_l1_common(
    cls: type[_L1ConfigT],
    values: dict[str, object],
    defaults: "EvictionConfig | None",
    read_ttl: int,
    write_ttl: int,
    backend_fields: set[str],
) -> _L1ConfigT:
    """Validate shared JSON fields before the backend subclass parses its fields."""
    unknown = (
        set(values)
        - {
            "type",
            "tag",
            "size_gb",
            "align_bytes",
            "eviction",
            "read_ttl_seconds",
            "write_ttl_seconds",
        }
        - backend_fields
    )
    if unknown:
        raise ValueError(f"Unknown L1 fields: {sorted(unknown)}")
    tag = values.get("tag")
    if not isinstance(tag, str) or not tag.strip():
        raise ValueError("tag must be a non-empty string")
    if tag == "_default" and not cls.DEFAULT:
        raise ValueError("The _default tag is reserved for the default L1")
    ints = []
    for name, default in (
        ("align_bytes", 4096),
        ("read_ttl_seconds", read_ttl),
        ("write_ttl_seconds", write_ttl),
    ):
        value = values.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        ints.append(value)
    align, read_ttl, write_ttl = ints
    if align & (align - 1):
        raise ValueError("align_bytes must be a power of two")
    size = int(_l1_number(values, "size_gb") * (1 << 30))
    if size < align:
        raise ValueError("size_gb must provide at least align_bytes bytes")
    raw = values.get("eviction", {})
    if not isinstance(raw, dict) or set(raw) - {
        "eviction_policy",
        "trigger_watermark",
        "eviction_ratio",
    }:
        raise ValueError(
            "eviction must contain policy, watermark and ratio settings only"
        )
    policy = raw.get("eviction_policy", defaults.eviction_policy if defaults else None)
    if policy not in ("LRU", "ARC", "IsolatedLRU", "noop"):
        raise ValueError("An eviction policy is required for each L1")
    eviction = replace(defaults or EvictionConfig(policy), **raw)
    for name in ("trigger_watermark", "eviction_ratio"):
        value = getattr(eviction, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be between zero and one")
    return cls(
        L1MemoryManagerConfig(size, False, align_bytes=align, shm_name=""),
        tag=tag,
        eviction=eviction,
        read_ttl_seconds=read_ttl,
        write_ttl_seconds=write_ttl,
    )


def _unfull_chunk_l1_size_in_bytes(args: argparse.Namespace) -> int:
    """Return ``--unfull-chunk-l1-size-gb`` in bytes (0 when absent).

    Raises:
        ValueError: If the size is negative or not finite.
    """
    size_gb = getattr(args, "unfull_chunk_l1_size_gb", 0.0) or 0.0
    if not math.isfinite(size_gb) or size_gb < 0:
        raise ValueError(f"--unfull-chunk-l1-size-gb must be >= 0, got {size_gb}")
    return int(size_gb * (1 << 30))


def _unfull_chunk_l1_config(config: "StorageManagerConfig") -> "L1ManagerConfig":
    """Build the configuration of the unfull-chunk L1.

    A DRAM pool of its own with the first L1's lock TTLs and allocation
    settings (lazy allocation, initial size, alignment), no shared memory, no
    hugepages and no Device-DAX. Its eviction
    is fixed: FIFO (a read does not refresh a tail; the request reading one
    replaces it with a newer tail soon after) with a high watermark and a
    small ratio, since a tail store that finds no room only skips that tail.

    Args:
        config: The storage manager configuration, with
            ``unfull_chunk_l1_size_in_bytes`` above 0.

    Returns:
        The unfull-chunk L1's configuration.
    """
    first = config.l1_manager_config
    memory = first.memory_config
    defaults = config.eviction_config
    return _default_l1_config_class()(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=config.unfull_chunk_l1_size_in_bytes,
            use_lazy=memory.use_lazy,
            init_size_in_bytes=memory.init_size_in_bytes,
            align_bytes=memory.align_bytes,
            shm_name="",
        ),
        write_ttl_seconds=first.write_ttl_seconds,
        read_ttl_seconds=first.read_ttl_seconds,
        tag=UNFULL_CHUNK_L1_TAG,
        eviction=EvictionConfig(
            eviction_policy="FIFO",
            trigger_watermark=UNFULL_CHUNK_L1_TRIGGER_WATERMARK,
            eviction_ratio=UNFULL_CHUNK_L1_EVICTION_RATIO,
            extra_logging_enabled=defaults.extra_logging_enabled,
            extra_logging_interval=defaults.extra_logging_interval,
        ),
    )


# 2 MiB hugepage size (MAP_HUGE_2MB). MP-mode L1 memory is shared across
# processes, so when hugepages are requested the bytes must come from the
# pre-allocated 2 MiB pool rather than regular 4 KiB pinned memory.
HUGEPAGE_SIZE_BYTES = 2 * 1024 * 1024
_SPDK_DEFAULT_MEM_SIZE_MB = 4096

# mlock keeps pages off the evictable LRU; compaction migrates them anyway
# unless this sysctl is 0.
_COMPACT_UNEVICTABLE_ALLOWED = "/proc/sys/vm/compact_unevictable_allowed"

# Backends whose host registration keeps pages movable (KFD / xe userptr), so a
# migrated L1 page stalls the GPU (ROCm) or makes it drop the mapping (XPU).
_MLOCK_BACKENDS = ("rocm", "xpu")


def unwrap_l2_adapter_config(
    adapter_config: L2AdapterConfigBase,
) -> L2AdapterConfigBase:
    """Return the innermost L2 adapter config.

    Args:
        adapter_config: Config whose ``inner_config`` wrappers to follow.

    Returns:
        The innermost config, or the input if it has no wrapper.
    """
    while isinstance(
        inner_config := getattr(adapter_config, "inner_config", None),
        L2AdapterConfigBase,
    ):
        adapter_config = inner_config
    return adapter_config


def requires_single_l1_memory_region(
    adapter_config: L2AdapterConfigBase,
) -> str | None:
    """Return the adapter type requiring a single L1 memory region, if any."""
    adapter_config = unwrap_l2_adapter_config(adapter_config)
    type_name = get_type_name_for_config(adapter_config)
    return type_name if adapter_config.requires_single_l1_memory_region() else None


def _spdk_requires_hugepages(l2_adapter_config: "L2AdaptersConfig") -> int:
    """Return the SPDK memory (MiB) that must be reserved from the hugepage pool.

    When at least one L2 adapter uses the SPDK I/O engine we force hugepage
    allocation for the L1 memory allocator so the buffer can be registered for
    zero-copy PCIe DMA. SPDK also reserves a fixed block of 2 MiB hugepages from
    the same OS pool that backs the L1 buffer (via ``spdk_env_init``).

    Args:
        l2_adapter_config: The parsed L2 adapter configuration.

    Returns:
        Total SPDK memory reservation in MiB (``0`` when no adapter uses
        ``io_engine == "spdk"``). A truthy value also signals that hugepage
        allocation is required.
    """
    total_mb = 0
    for adapter in l2_adapter_config.adapters:
        if getattr(adapter, "io_engine", None) == "spdk":
            logger.info(
                "SPDK I/O engine detected in L2 adapter; "
                "auto-enabling hugepage allocation for L1 memory"
            )
            total_mb += _SPDK_DEFAULT_MEM_SIZE_MB
    return total_mb


def _check_hugepage_availability(size_in_bytes: int) -> None:
    """Config-time check that the 2 MiB hugepage pool has enough *free* pages
    to back an L1 buffer of ``size_in_bytes``.

    We only use 2 MiB hugepages rather than the system default pool reported
    in ``/proc/meminfo`` (which can be 1 GiB on some hosts). Mirrors
    ``_read_hugepage_info`` from ``lmcache.v1.memory_management``.

    Args:
        size_in_bytes: Byte size of the hugepage-backed L1 buffer.

    Raises:
        RuntimeError: If the pool has fewer free pages than required.
    """
    try:
        with open("/sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages") as f:
            available_pages = int(f.read().strip())
    except (FileNotFoundError, ValueError, OSError) as e:
        logger.warning(
            "Could not read /sys/kernel/mm/hugepages/hugepages-2048kB/"
            "free_hugepages: %s. Skipping hugepage availability check; "
            "allocation will fail with a clear message if the 2 MiB pool is "
            "short.",
            e,
        )
        return

    required_pages = -(-size_in_bytes // HUGEPAGE_SIZE_BYTES)
    if available_pages < required_pages:
        raise RuntimeError(
            f"Insufficient hugepages: {available_pages} free, "
            f"{required_pages} required for a {size_in_bytes} byte L1 buffer. "
            "Grow the 2 MiB hugepage pool (e.g. "
            f"sysctl vm.nr_hugepages={required_pages})."
        )


@dataclass
class L1MemoryManagerConfig:
    """
    The configuration for L1 memory manager.
    """

    size_in_bytes: int
    """ The size of L1 memory in bytes. """

    use_lazy: bool
    """ Whether to use lazy initialization for L1 memory. """

    init_size_in_bytes: int = field(default=20 << 30)
    """ The initial size when using lazy allocation. Default is 20GB. """

    align_bytes: int = field(default=0x1000)
    """ The alignment size in bytes. Default is 4KB. """

    shm_name: str = field(default_factory=lambda: f"lmcache_l1_pool_{os.getpid()}")
    """ POSIX shared-memory segment name for L1 pool. Empty disables SHM. """

    use_hugepages: bool = False
    """ Allocate the L1 pool from the pre-allocated 2 MiB hugepage pool. """

    devdax_path: str | None = None
    """ Optional Device-DAX path to use as the L1 backing arena; the whole
    pool then lives on the device. """

    devdax_offset_in_bytes: int = 0
    """ Page-aligned byte offset into ``devdax_path`` where the L1 mapping
    starts. Lets several servers share one device with disjoint ranges. """

    mlock: bool = False
    """ mlock the L1 buffer so compaction cannot migrate it (ROCm and XPU). """

    def __post_init__(self):
        self.init_size_in_bytes = min(self.init_size_in_bytes, self.size_in_bytes)

        if self.devdax_path is not None:
            self.devdax_path = self.devdax_path.strip()

        if self.devdax_offset_in_bytes < 0:
            raise ValueError("devdax_offset_in_bytes must be >= 0")
        if self.devdax_offset_in_bytes and not self.devdax_path:
            raise ValueError("devdax_offset_in_bytes requires devdax_path")
        if self.devdax_offset_in_bytes % mmap.ALLOCATIONGRANULARITY:
            raise ValueError(
                "devdax_offset_in_bytes must be a multiple of "
                f"{mmap.ALLOCATIONGRANULARITY} bytes"
            )

        if self.devdax_path and self.use_lazy:
            raise ValueError(
                "l1-devdax-path requires lazy allocation to be disabled. "
                "Please set --no-l1-use-lazy."
            )
        if self.devdax_path and self.shm_name:
            raise ValueError(
                'l1-devdax-path requires SHM to be disabled. Please set --shm-name "".'
            )
        if self.use_hugepages and self.shm_name:
            raise ValueError(
                "l1-use-hugepages is incompatible with shared memory. "
                'Please set --shm-name "" to disable SHM when enabling hugepages.'
            )
        if self.use_hugepages and self.use_lazy:
            raise ValueError(
                "l1-use-hugepages requires eager pre-allocation and is "
                "incompatible with lazy allocation. Please set "
                "--no-l1-use-lazy when enabling hugepages."
            )
        if self.mlock:
            if current_device_spec.backend_name not in _MLOCK_BACKENDS:
                supported = ", ".join(_MLOCK_BACKENDS)
                raise ValueError(
                    f"l1-mlock is only supported on these backends: {supported}."
                )
            if self.devdax_path:
                raise ValueError("l1-mlock cannot be used with l1-devdax-path.")
            with open(_COMPACT_UNEVICTABLE_ALLOWED) as f:
                if f.read().strip() != "0":
                    raise RuntimeError(
                        "l1-mlock requires sysctl vm.compact_unevictable_allowed=0 "
                        "on the node."
                    )

        # LazyMemoryAllocator requires pinned memory support.
        # Auto-disable on platforms that don't support it to avoid a RuntimeError.
        if self.use_lazy and not current_device_spec.is_pin_supported:
            logger.warning(
                "LazyMemoryAllocator requires memory pinning which is not "
                "supported on the current backend. Disabling l1-use-lazy."
            )
            self.use_lazy = False


@dataclass
class GdsL1Config:
    """Configuration for the GDS L1 tier.

    The slab is accessed via GPUDirect Storage DMA. cuFile,
    hipFile, phx, and NDS use a filesystem slab; uGDS uses a raw device.
    Phoenix uses a filesystem slab on any VFS-mounted storage: local NVMe
    for the DMA fast path, NFS / NVMe-oF mounts with degraded (non-DMA)
    performance. NDS requires the slab directory on a local block device.
    OpenDS uses a filesystem slab on local NVMe. Carries the slab location,
    capacity, backend, and DMA mode.
    """

    file_location: str
    """Directory for a cuFile/hipFile/phx/nds/opends slab, or an ``ugds_drv``
    character-device path for uGDS."""

    size_in_bytes: int
    """Slab capacity in bytes (from ``--l1-size-gb``). For uGDS, this reserves
    the corresponding leading range of the dedicated raw character device and
    must not exceed its reported namespace capacity."""

    use_direct_io: bool = True
    """Use ``O_DIRECT`` for cuFile/hipFile/phx/nds. Ignored by uGDS; required
    by OpenDS."""

    backend: str = "auto"
    """GPU storage backend. ``auto`` selects cuFile on CUDA, hipFile on
    ROCm, muFile on MUSA, and NDS on Ascend when no earlier backend is the
    default. ``ugds`` can be used on CUDA or ROCm with a matching
    ``libugds.so`` and treats ``file_location`` as a character-device path;
    ``phx`` uses the Phoenix phxfs DMA path with a filesystem slab and a
    matching ``libphoenix.so``; ``nds`` uses openEuler ``libnds.so``;
    ``opends`` uses OpenDS (``libopends_aisio.so``) with a filesystem slab."""

    align_bytes: int = 4096
    """Allocation alignment; cuFile/hipFile and O_DIRECT require 4 KiB."""

    io_concurrency: int = 0
    """Aligned transfers a cache context overlaps, 0 to 4; 0 keeps them in
    order. Needs cuFile and use_direct_io."""

    def __post_init__(self) -> None:
        """Raise ValueError unless io_concurrency is an integer from 0 to 4."""
        if type(self.io_concurrency) is not int or not 0 <= self.io_concurrency <= 4:
            raise ValueError("GDS io_concurrency must be an integer from 0 to 4")


@dataclass(frozen=True)
class SharedDevDaxConfig:
    """The ``shared`` object of a Device-DAX L1.

    A memory orchestrator owns the region's allocation and object readiness;
    each MP server maps the region through its L1's own ``path`` and ``offset_gb``.
    """

    orchestrator: str
    """ ``host:port`` of the region's memory orchestrator. """

    region_id: str
    """ Must equal the orchestrator's region ID. """

    client_id: str
    """ Stable identity of this MP server, unique among the region's servers. """

    rpc_timeout_seconds: float = 5.0
    """ Deadline of each orchestrator RPC attempt. """

    def __post_init__(self) -> None:
        for name in ("orchestrator", "region_id", "client_id"):
            if not getattr(self, name).strip():
                raise ValueError(f"shared.{name} must be a non-empty string")
        if not (
            math.isfinite(self.rpc_timeout_seconds) and self.rpc_timeout_seconds > 0
        ):
            raise ValueError("shared.rpc_timeout_seconds must be finite and positive")


@dataclass
class L1ManagerConfig(ABC):
    """
    Settings and construction hook for one L1 manager.

    Built-ins declare a unique ``TYPE`` in this module and override
    ``create_manager()``. External configs can omit ``TYPE``.
    """

    MEDIUM: ClassVar[str] = "unknown"
    """Wire name used by capacity telemetry."""

    DEFAULT: ClassVar[bool] = False
    """Provide the default legacy pool and the optional unfull-chunk pool."""

    LEGACY_PATH_ARG: ClassVar[str | None] = None
    """Legacy argparse destination that selects this config, if any."""

    SINGLE_REGION: ClassVar[bool] = False
    """Whether a transfer channel can register the entire L1 as one region."""

    memory_config: L1MemoryManagerConfig
    """ The memory manager configuration for L1 cache. """

    write_ttl_seconds: int = field(default=600)
    """ Time to live for each object's write lock. Default is 600s (10 minutes). """

    read_ttl_seconds: int = field(default=300)
    """ Time to live for each object's read lock. Default is 300s (5 minutes). """

    tag: str = "_default"
    """Unique L1 name used for reporting."""

    eviction: "EvictionConfig | None" = None
    """Per-L1 eviction settings; None inherits StorageManagerConfig defaults."""

    @classmethod
    def from_dict(
        cls,
        values: dict[str, object],
        defaults: "EvictionConfig | None",
        read_ttl: int = 300,
        write_ttl: int = 600,
    ) -> Self:
        """Parse common L1 fields without allocating storage.

        Args:
            values: L1 settings after removing the class selector.
            defaults: Global eviction settings, if supplied.
            read_ttl: Default read lock lifetime in seconds.
            write_ttl: Default write lock lifetime in seconds.

        Returns:
            An instance of the selected config class.

        Raises:
            ValueError: A field is unknown or invalid.
        """
        return _parse_l1_common(cls, values, defaults, read_ttl, write_ttl, set())

    @classmethod
    def from_legacy_args(
        cls, args: argparse.Namespace, memory: L1MemoryManagerConfig
    ) -> Self:
        """Build the selected config from the original single-pool flags."""
        return cls(
            memory_config=memory,
            write_ttl_seconds=args.l1_write_ttl_seconds,
            read_ttl_seconds=args.l1_read_ttl_seconds,
        )

    def configured_capacity_bytes(self) -> int:
        """Return the configured capacity before any manager has opened."""
        return self.memory_config.size_in_bytes

    def medium_name(self) -> str:
        """Return the wire name used for capacity telemetry."""
        return self.MEDIUM

    def get_device_ranges(self) -> tuple[L2DeviceRange, ...]:
        """Return the device ranges this config will map at startup."""
        return ()

    def validate_placement(self, index: int, resources: set[str]) -> None:
        """Validate placement and reserve any exclusive process resources."""
        return None

    def require_hugepages(self) -> int:
        """Apply a transfer adapter's requirements and return bytes to reserve."""
        return 0

    def shared_memory_name(self) -> str:
        """Return the registerable shared-memory name, or an empty string."""
        return ""

    @abstractmethod
    def create_manager(self) -> L1ManagerInterface:
        """Open this config's manager after placement and resource validation."""
        raise NotImplementedError


def create_l1_manager(config: L1ManagerConfig) -> L1ManagerInterface:
    """Ask the validated configuration to open its manager.

    Args:
        config: Settings for one L1.

    Returns:
        A new, open L1 manager.

    Raises:
        ValueError: The memory configuration is invalid.
        TypeError: The config returned an incompatible manager.
    """
    manager = config.create_manager()
    if not isinstance(manager, L1ManagerInterface):
        raise TypeError(
            f"{type(config).__name__}.create_manager() must return an "
            "L1ManagerInterface"
        )
    return manager


def get_configured_capacity_bytes(config: L1ManagerConfig) -> int:
    """Return the boot-configured capacity of an L1 in bytes.

    This value excludes any growth of a lazy heap or device ranges
    attached after startup. Use the manager for live capacity.

    Args:
        config: The L1 manager configuration.

    Returns:
        Configured bytes of the medium ``config`` selects.
    """
    return config.configured_capacity_bytes()


def l1_medium_name(config: L1ManagerConfig) -> str:
    """Return the configured memory medium for usage telemetry."""
    return config.medium_name()


@dataclass
class EvictionConfig:
    """
    The configuration for eviction policies (L1 and optionally L2).
    """

    eviction_policy: Literal["LRU", "ARC", "IsolatedLRU", "noop", "FIFO"]
    """ The eviction policy to use. """

    trigger_watermark: float = field(default=0.8)
    """ The memory usage watermark to trigger eviction (0.0 to 1.0). """

    eviction_ratio: float = field(default=0.2)
    """ The fraction of *allocated* memory to evict when triggered (0.0 to 1.0). """

    extra_logging_enabled: bool = field(default=False)
    """ Whether the eviction loop periodically logs L1 memory usage at INFO. """

    extra_logging_interval: float = field(default=10.0)
    """ Seconds between L1 memory usage log lines when extra logging is enabled. """


@dataclass
class DRAML1ManagerConfig(L1ManagerConfig):
    """DRAM configuration parsed from a tagged --l1-manager JSON object."""

    TYPE: ClassVar[str] = "DRAM"
    MEDIUM: ClassVar[str] = L1BackendType.DRAM.value
    DEFAULT: ClassVar[bool] = True
    SINGLE_REGION: ClassVar[bool] = True

    def shared_memory_name(self) -> str:
        """Only a preallocated pool can expose a shared segment."""
        return "" if self.memory_config.use_lazy else self.memory_config.shm_name

    def validate_placement(self, index: int, resources: set[str]) -> None:
        """Require a unique shared-memory name for each named pool."""
        name = self.shared_memory_name()
        if name:
            key = f"shm:{name}"
            if key in resources:
                raise ValueError("DRAM L1 managers require distinct shm_name values")
            resources.add(key)

    def require_hugepages(self) -> int:
        """Preallocate the pool for adapters that require hugepage DMA."""
        self.memory_config = replace(
            self.memory_config, use_hugepages=True, use_lazy=False
        )
        return self.memory_config.size_in_bytes

    def create_manager(self) -> L1ManagerInterface:
        """Open the DRAM manager for this configuration."""
        # First Party
        from lmcache.v1.distributed.l1_manager.dram import DramL1Manager

        return DramL1Manager(self)

    @classmethod
    def from_dict(
        cls,
        values: dict[str, object],
        defaults: EvictionConfig | None,
        read_ttl: int = 300,
        write_ttl: int = 600,
    ) -> Self:
        """Parse a DRAM pool without allocating its memory.

        Args:
            values: JSON fields for this backend, including tag and size_gb.
            defaults: Global eviction settings, or None to require a local policy.
            read_ttl: Default read-lock lifetime in seconds.
            write_ttl: Default write-lock lifetime in seconds.

        Returns:
            A validated DRAML1ManagerConfig.

        Raises:
            ValueError: A field is unknown, malformed, or incompatible.
            RuntimeError: The requested hugepage pool is unavailable, or
                mlock is requested and the node allows compacting mlocked pages.
        """
        config = _parse_l1_common(
            cls,
            values,
            defaults,
            read_ttl,
            write_ttl,
            {"use_lazy", "init_size_gb", "shm_name", "use_hugepages", "mlock"},
        )
        use_lazy = _l1_bool(values, "use_lazy", True)
        hugepages = _l1_bool(values, "use_hugepages", False)
        shm_name = values.get("shm_name", "")
        if not isinstance(shm_name, str):
            raise ValueError("shm_name must be a string")
        if shm_name and use_lazy:
            raise ValueError("shm_name cannot coexist with use_lazy")
        config.memory_config = replace(
            config.memory_config,
            use_lazy=use_lazy,
            init_size_in_bytes=int(_l1_number(values, "init_size_gb", 20) * (1 << 30)),
            shm_name=shm_name,
            use_hugepages=hugepages,
            mlock=_l1_bool(values, "mlock", False),
        )
        if hugepages:
            _check_hugepage_availability(config.memory_config.size_in_bytes)
        return config


@dataclass
class DevDaxL1ManagerConfig(L1ManagerConfig):
    """A Device-DAX L1 whose whole pool lives on the device."""

    TYPE: ClassVar[str] = "DEVDAX"
    MEDIUM: ClassVar[str] = L1BackendType.DEVDAX.value
    LEGACY_PATH_ARG: ClassVar[str] = "l1_devdax_path"

    shared: SharedDevDaxConfig | None = None
    """ Memory orchestrator binding; None keeps the private Device-DAX L1. """

    def get_device_ranges(self) -> tuple[L2DeviceRange, ...]:
        """Describe the initial device arena."""
        memory = self.memory_config
        if not memory.devdax_path:
            raise ValueError("A Device-DAX L1 requires a path")
        return (
            L2DeviceRange(
                memory.devdax_path, memory.devdax_offset_in_bytes, memory.size_in_bytes
            ),
        )

    def validate_placement(self, index: int, resources: set[str]) -> None:
        """Enforce shared-arena ownership and eviction rules."""
        if self.shared is None:
            return
        if "shared-devdax" in resources:
            raise ValueError("Only one shared Device-DAX L1 is supported per MP server")
        resources.add("shared-devdax")
        if self.eviction is not None and self.eviction.eviction_policy != "noop":
            raise ValueError("A shared Device-DAX L1 requires eviction_policy noop")

    def create_manager(self) -> L1ManagerInterface:
        """Open the DEVDAX manager for this configuration."""
        # First Party
        from lmcache.v1.distributed.l1_manager.devdax import DevDaxL1Manager

        return DevDaxL1Manager(self)

    @classmethod
    def from_dict(
        cls,
        values: dict[str, object],
        defaults: EvictionConfig | None,
        read_ttl: int = 300,
        write_ttl: int = 600,
    ) -> Self:
        """Parse a Device-DAX pool without opening its required backing path.

        Args:
            values: JSON fields for this backend, including tag and size_gb.
                An optional ``shared`` object binds the range to a memory
                orchestrator; its eviction policy then defaults to ``noop``.
            defaults: Global eviction settings, or None to require a local policy.
            read_ttl: Default read-lock lifetime in seconds.
            write_ttl: Default write-lock lifetime in seconds.

        Returns:
            A validated DevDaxL1ManagerConfig.

        Raises:
            ValueError: A field is unknown, malformed, or incompatible.
        """
        if "shared" in values and "eviction" not in values:
            values = {**values, "eviction": {"eviction_policy": "noop"}}
        config = _parse_l1_common(
            cls, values, defaults, read_ttl, write_ttl, {"path", "offset_gb", "shared"}
        )
        config.memory_config = replace(
            config.memory_config,
            devdax_path=_l1_path(values),
            devdax_offset_in_bytes=_l1_offset_bytes(values),
        )
        if "shared" in values:
            config.shared = _parse_shared_devdax(values["shared"])
        return config


@dataclass
class GDSL1ManagerConfig(L1ManagerConfig):
    """A GDS L1 whose slab belongs to this manager's process-local owner ID."""

    TYPE: ClassVar[str] = "GDS"
    MEDIUM: ClassVar[str] = L1BackendType.GDS.value
    LEGACY_PATH_ARG: ClassVar[str] = "gds_l1_path"

    gds_l1_config: GdsL1Config | None = None
    """Slab settings populated by either parser before construction."""

    @classmethod
    def from_legacy_args(
        cls, args: argparse.Namespace, memory: L1MemoryManagerConfig
    ) -> Self:
        """Build slab settings from the single-pool GDS flags."""
        config = super().from_legacy_args(args, memory)
        config.gds_l1_config = GdsL1Config(
            file_location=args.gds_l1_path,
            size_in_bytes=memory.size_in_bytes,
            use_direct_io=args.gds_l1_use_direct_io,
            backend=args.gds_l1_backend,
            io_concurrency=args.gds_l1_io_concurrency,
        )
        return config

    def configured_capacity_bytes(self) -> int:
        """Return the slab size, independent of host allocation settings."""
        if self.gds_l1_config is None:
            raise ValueError("GDS requires a slab")
        return self.gds_l1_config.size_in_bytes

    def validate_placement(self, index: int, resources: set[str]) -> None:
        """The slab owns a process-wide context."""
        if "gds" in resources:
            raise ValueError("Only one GDS L1 slab is supported per process")
        resources.add("gds")

    def create_manager(self) -> L1ManagerInterface:
        """Open the GDS manager for this configuration."""
        # First Party
        from lmcache.v1.distributed.l1_manager.gds import GdsL1Manager

        if self.memory_config.devdax_path:
            raise ValueError("GDS and Device-DAX require separate L1 managers")
        return GdsL1Manager(self)

    @classmethod
    def from_dict(
        cls,
        values: dict[str, object],
        defaults: EvictionConfig | None,
        read_ttl: int = 300,
        write_ttl: int = 600,
    ) -> Self:
        """Parse a GDS slab and backend selection without loading its driver.

        Args:
            values: JSON fields for this backend, including tag and size_gb.
            defaults: Global eviction settings, or None to require a local policy.
            read_ttl: Default read-lock lifetime in seconds.
            write_ttl: Default write-lock lifetime in seconds.

        Returns:
            A validated GDSL1ManagerConfig.

        Raises:
            ValueError: A field is unknown, malformed, or incompatible.
        """
        config = _parse_l1_common(
            cls,
            values,
            defaults,
            read_ttl,
            write_ttl,
            {"path", "backend", "direct_io", "io_concurrency"},
        )
        if config.memory_config.align_bytes < 4096:
            raise ValueError("GDS align_bytes must be at least 4096")
        backend = values.get("backend", "auto")
        if not isinstance(backend, str) or not backend:
            raise ValueError("backend must be a non-empty string")
        config.gds_l1_config = GdsL1Config(
            _l1_path(values),
            config.memory_config.size_in_bytes,
            _l1_bool(values, "direct_io", True),
            backend,
            config.memory_config.align_bytes,
            cast(int, values.get("io_concurrency", 0)),
        )
        return config


@dataclass
class ShadowL1ManagerConfig(L1ManagerConfig):
    """A shadow L1: the index a borrowing L2 adapter keeps of a peer's bytes.

    It owns no memory, so it needs no size and evicts nothing; configure one
    per borrowed ``segment``, after the L1s that own memory, since the first
    L1 receives the engine's writes.
    """

    TYPE: ClassVar[str] = "SHADOW"
    MEDIUM: ClassVar[str] = L1BackendType.DRAM.value

    memory_config: L1MemoryManagerConfig = field(
        default_factory=lambda: L1MemoryManagerConfig(
            size_in_bytes=0, use_lazy=False, shm_name=""
        )
    )

    segment: MemorySegment = MemorySegment.DRAM
    """The segment of the peer memory the views point into."""

    def validate_placement(self, index: int, resources: set[str]) -> None:
        """Borrowed views cannot receive the engine's writes."""
        if index == 0:
            raise ValueError(
                "The first L1 receives engine writes: a shadow cannot be first"
            )

    def create_manager(self) -> L1ManagerInterface:
        """Open the SHADOW manager for this configuration."""
        # First Party
        from lmcache.v1.distributed.l1_manager.shadow import ShadowL1Manager

        return ShadowL1Manager(self)

    @classmethod
    def from_dict(
        cls,
        values: dict[str, object],
        defaults: EvictionConfig | None,
        read_ttl: int = 300,
        write_ttl: int = 600,
    ) -> Self:
        """Parse a shadow L1: its tag, borrowed segment and lock TTLs.

        Args:
            values: JSON fields: ``tag``, ``segment`` and optional
                ``read_ttl_seconds`` / ``write_ttl_seconds``.
            defaults: Global eviction settings, kept for the status report.
            read_ttl: Default read-lock lifetime in seconds.
            write_ttl: Default write-lock lifetime in seconds.

        Returns:
            A validated ShadowL1ManagerConfig.

        Raises:
            ValueError: A field is unknown or malformed; ``size_gb`` and
                ``eviction`` are unknown here.
        """
        unknown = set(values) - {
            "type",
            "tag",
            "segment",
            "read_ttl_seconds",
            "write_ttl_seconds",
        }
        if unknown:
            raise ValueError(f"Unknown shadow L1 fields: {sorted(unknown)}")
        tag = values.get("tag")
        if not isinstance(tag, str) or not tag.strip() or tag == "_default":
            raise ValueError("tag must be a non-empty string other than _default")
        segment = values.get("segment")
        if not isinstance(segment, str):
            raise ValueError("segment must be a string")
        ttls = []
        for name, default in (
            ("read_ttl_seconds", read_ttl),
            ("write_ttl_seconds", write_ttl),
        ):
            value = values.get(name, default)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
            ttls.append(value)
        return cls(
            tag=tag,
            segment=MemorySegment(segment),
            read_ttl_seconds=ttls[0],
            write_ttl_seconds=ttls[1],
            eviction=defaults,
        )


def _builtin_l1_configs() -> dict[str, type[L1ManagerConfig]]:
    """Discover only classes that declare their own TYPE in this module."""
    configs: dict[str, type[L1ManagerConfig]] = {}
    for cls in globals().values():
        if not (
            isinstance(cls, type)
            and issubclass(cls, L1ManagerConfig)
            and cls.__module__ == __name__
            and "TYPE" in vars(cls)
        ):
            continue
        name = vars(cls)["TYPE"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{cls.__name__}.TYPE must be a non-empty string")
        if name in configs:
            raise ValueError(f"Duplicate L1 manager type {name}")
        configs[name] = cls
    return configs


def _default_l1_config_class() -> type[L1ManagerConfig]:
    """Find the provider of pools with no explicit selector."""
    defaults = [
        cls for cls in _builtin_l1_configs().values() if vars(cls).get("DEFAULT")
    ]
    if len(defaults) != 1:
        raise ValueError("Exactly one L1 config must provide the default pool")
    return defaults[0]


def _legacy_l1_selector(args: argparse.Namespace) -> type[L1ManagerConfig] | None:
    """Resolve explicit legacy selectors without opening a pool."""
    matches: dict[str, type[L1ManagerConfig]] = {}
    for cls in _builtin_l1_configs().values():
        arg = vars(cls).get("LEGACY_PATH_ARG")
        if arg and getattr(args, arg, None):
            matches[arg] = cls
    if len(matches) > 1:
        flags = ", ".join("--" + arg.replace("_", "-") for arg in matches)
        raise ValueError(f"Conflicting L1 flags: {flags}")
    return next(iter(matches.values()), None)


def _pop_l1_config_class(values: dict[str, object]) -> type[L1ManagerConfig]:
    """Remove the selector and leave only the fields for from_dict()."""
    if "module_path" not in values and "class_name" not in values:
        configs = _builtin_l1_configs()
        name = values.pop("type", None)
        if isinstance(name, str) and name in configs:
            return configs[name]
        raise ValueError(
            f"--l1-manager requires type {', '.join(configs)} "
            "or both module_path and class_name"
        )

    if "type" in values:
        raise ValueError("Use either type or module_path and class_name")
    module_path = values.pop("module_path", None)
    class_name = values.pop("class_name", None)
    if not isinstance(module_path, str) or not module_path.strip():
        raise ValueError("module_path must be a non-empty string")
    if not isinstance(class_name, str) or not class_name.strip():
        raise ValueError("class_name must be a non-empty string")
    config_cls = getattr(importlib.import_module(module_path), class_name)
    if not isinstance(config_cls, type) or not issubclass(config_cls, L1ManagerConfig):
        raise TypeError(f"{module_path}.{class_name} must extend L1ManagerConfig")
    return config_cls


UNFULL_CHUNK_L1_TAG = "_unfull_chunks"
"""Tag of the unfull-chunk L1; reserved, no configured L1 may use it."""

UNFULL_CHUNK_L1_TRIGGER_WATERMARK = 0.95
"""Usage of the unfull-chunk L1 at which its eviction runs."""

UNFULL_CHUNK_L1_EVICTION_RATIO = 0.05
"""Fraction of the unfull-chunk L1's keys one eviction pass deletes."""


@dataclass
class StorageManagerConfig:
    """
    The configuration for the distributed storage manager.
    """

    l1_manager_config: L1ManagerConfig
    """ The configuration for the L1 manager. """

    eviction_config: EvictionConfig
    """ The configuration for eviction policies. """

    l2_adapter_config: L2AdaptersConfig = field(
        default_factory=lambda: L2AdaptersConfig([])
    )
    """ The configuration for L2 adapters. """

    store_policy: str = "default"
    """ The L2 store policy name. """

    prefetch_policy: str = "default"
    """ The L2 prefetch policy name. """

    write_policy: str = "default"
    """ The L1 write-placement policy name. """

    prefetch_inflight_watermark: float = 0.5
    """ Fraction of each L1's capacity, in (0, 1], that L2 prefetches may hold
    (in flight, or loaded but not yet consumed) before new prefetch requests
    wait. """

    periodic_notifier_interval_ms: int = 5
    """ Interval (ms) for the periodic event notifier heartbeat. """

    l1_manager_configs: list[L1ManagerConfig] = field(default_factory=list)
    """All peer L1 configurations. Empty accepts the legacy single-L1 input."""

    unfull_chunk_l1_size_in_bytes: int = 0
    """Size of the unfull-chunk L1, a DRAM pool of its own for the objects of
    unfull chunks (keys for which ``is_unfull_chunk`` is true). Above 0,
    initialization appends its configuration, tagged ``UNFULL_CHUNK_L1_TAG``,
    to ``l1_manager_configs``; the default write policy places the marked
    keys there. 0 creates none, and the server then stores no unfull
    chunks."""

    def __post_init__(self) -> None:
        if self.unfull_chunk_l1_size_in_bytes < 0:
            raise ValueError(
                "unfull_chunk_l1_size_in_bytes must be >= 0, got "
                f"{self.unfull_chunk_l1_size_in_bytes}"
            )
        if not self.l1_manager_configs:
            self.l1_manager_configs = [self.l1_manager_config]
        else:
            self.l1_manager_config = self.l1_manager_configs[0]
        has_unfull_chunk_l1 = any(
            c.tag == UNFULL_CHUNK_L1_TAG for c in self.l1_manager_configs
        )
        if self.unfull_chunk_l1_size_in_bytes == 0 and has_unfull_chunk_l1:
            raise ValueError(
                f"L1 tag {UNFULL_CHUNK_L1_TAG!r} is reserved for the "
                "unfull-chunk L1; set unfull_chunk_l1_size_in_bytes instead"
            )
        # Already present when the config is initialized again (replace()).
        if self.unfull_chunk_l1_size_in_bytes > 0 and not has_unfull_chunk_l1:
            self.l1_manager_configs = [
                *self.l1_manager_configs,
                _unfull_chunk_l1_config(self),
            ]
        tags = [c.tag for c in self.l1_manager_configs]
        if any(not isinstance(tag, str) or not tag.strip() for tag in tags):
            raise ValueError("L1 tags must be non-empty strings")
        if len(set(tags)) != len(tags):
            raise ValueError("L1 tags must be unique")
        for c in self.l1_manager_configs:
            if c.eviction is None:
                c.eviction = self.eviction_config
        if not 0 < self.prefetch_inflight_watermark <= 1:
            raise ValueError(
                "prefetch_inflight_watermark must be in (0, 1], got "
                f"{self.prefetch_inflight_watermark}"
            )
        validate_storage_manager_config(self)
        if self.prefetch_policy == "retain":
            logger.warning(
                "Prefetch policy 'retain' is deprecated; use 'default', which "
                "also keeps loaded keys in L1"
            )
        # Only the built-in prefetch policies are known to keep loaded keys.
        if (
            self.store_policy == "skip_l1"
            and self.prefetch_policy in ("default", "retain")
            and any(
                (c.eviction or self.eviction_config).eviction_policy == "noop"
                for c in self.l1_manager_configs
            )
        ):
            logger.warning(
                "Prefetch policy %r keeps loaded keys in L1, and the noop "
                "eviction policy never frees them; use prefetch policy "
                "'skip_l1' with store policy 'skip_l1'",
                self.prefetch_policy,
            )


def validate_storage_manager_config(config: StorageManagerConfig) -> None:
    """Validate storage manager configuration.

    Args:
        config: Storage manager configuration to validate.

    Returns:
        None.

    Raises:
        ValueError: If placement, resource ownership or adapter requirements
            conflict.
    """
    resources: set[str] = set()
    l1_devices = set()
    for index, l1 in enumerate(config.l1_manager_configs):
        l1.validate_placement(index, resources)
        for region in l1.get_device_ranges():
            l1_devices.add((region.device_path, region.offset_bytes))
    has_hugepage_l1 = any(
        c.memory_config.use_hugepages for c in config.l1_manager_configs
    )
    for adapter_config in config.l2_adapter_config.adapters:
        device_config = unwrap_l2_adapter_config(adapter_config)
        device_config.validate_l1_hugepages(has_hugepage_l1)
        for device_range in device_config.get_device_ranges():
            if (device_range.device_path, device_range.offset_bytes) in l1_devices:
                adapter_type = get_type_name_for_config(device_config)
                raise ValueError(
                    f"Device range {device_range.device_path}"
                    f"@{device_range.offset_bytes} is both an L1 and a "
                    f"{adapter_type} L2 adapter device. Configure the adapter "
                    "to use a different device range."
                )


def l1_exposes_single_memory_region(config: StorageManagerConfig) -> bool:
    """Whether L1 is a single memory region a transfer channel can register.

    Args:
        config: Storage manager configuration to inspect.

    Returns:
        Whether a single configured pool advertises one registerable region.
    """
    return (
        len(config.l1_manager_configs) == 1 and config.l1_manager_config.SINGLE_REGION
    )


def add_storage_manager_args(
    parser: argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    """
    Add storage manager configuration arguments to an existing parser.

    This function allows other modules to integrate storage manager arguments
    into their own argument parsers. Arguments are organized into groups to
    avoid naming conflicts with other modules.

    Args:
        parser: The argument parser to add arguments to.

    Returns:
        argparse.ArgumentParser: The same parser with storage manager
            arguments added.

    Example:
        >>> # In another module that needs its own arguments
        >>> parser = argparse.ArgumentParser(description="My Application")
        >>> parser.add_argument("--my-arg", type=str)
        >>> add_storage_manager_args(parser)
        >>> args = parser.parse_args()
        >>> config = parse_args_to_config(args)
    """
    # First Party
    from lmcache.v1.gpu_connector._gds_backends import available_backends

    parser.add_argument(
        "--l1-manager",
        action="append",
        default=[],
        metavar="JSON",
        help=(
            "Tagged L1 JSON: provide a tag and either a built-in type "
            f"({', '.join(_builtin_l1_configs())}) or module_path and class_name "
            "for an L1 config class. Owned L1s require size_gb; SHADOW takes "
            "segment and must follow an owned L1. Repeat for multiple L1s."
        ),
    )
    # L1 Memory Manager Config
    memory_group = parser.add_argument_group(
        "L1 Memory Manager", "Configuration for L1 memory manager"
    )
    memory_group.add_argument(
        "--l1-size-gb",
        type=float,
        default=None,
        help="The size of L1 memory in GB.",
    )
    memory_group.add_argument(
        "--unfull-chunk-l1-size-gb",
        type=float,
        default=0.0,
        help="Size in GB of a separate host DRAM pool that stores unfull "
        "chunks (the partial last chunk of a prompt, stored when the "
        "connector sets lmcache.mp.save_unfull_chunk), in addition to "
        "--l1-size-gb. 0 (default) stores no unfull chunks.",
    )
    memory_group.add_argument(
        "--l1-use-lazy",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to use lazy loading for L1 memory. (Default is True)",
    )
    memory_group.add_argument(
        "--l1-init-size-gb",
        type=int,
        default=20,
        help="The initial size (GB) when using lazy allocation. Default is 20.",
    )
    memory_group.add_argument(
        "--l1-align-bytes",
        type=int,
        default=4096,
        help="The alignment size in bytes. Default is 4KB (4096 bytes).",
    )
    memory_group.add_argument(
        "--l1-use-hugepages",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Allocate the L1 pool from the pre-allocated 2 MiB hugepage pool "
            "instead of regular pinned memory. Requires pre-allocated "
            "hugepages (sysctl vm.nr_hugepages) and is incompatible with "
            "shared memory (--shm-name) and lazy allocation (--l1-use-lazy). "
            "Default is False."
        ),
    )
    memory_group.add_argument(
        "--l1-devdax-path",
        type=str,
        default=None,
        help=(
            "Optional /dev/dax device or mmap-able file to use as the L1 "
            "backing arena. When set, L1 lazy allocation and SHM transfer "
            "advertising must be disabled because the L1 bytes live in the DAX "
            'map. Set --no-l1-use-lazy and --shm-name "". The whole L1 pool '
            "lives on the device; a dax L2 adapter must use another range."
        ),
    )
    memory_group.add_argument(
        "--l1-devdax-offset-gb",
        type=float,
        default=0.0,
        help=(
            "Byte offset into --l1-devdax-path, in GiB, where the L1 mapping "
            "starts (default 0). Lets several LMCache servers share one CXL "
            "device by mapping disjoint ranges. Must land on a page boundary; "
            "the kernel also enforces the device alignment (usually 2 MiB)."
        ),
    )
    memory_group.add_argument(
        "--l1-mlock",
        action="store_true",
        help=(
            "ROCm and XPU only: mlock the L1 buffer so memory compaction cannot "
            "migrate it. Requires sysctl vm.compact_unevictable_allowed=0 and an "
            "unlimited memlock ulimit (or CAP_IPC_LOCK)."
        ),
    )

    # GDS L1 tier (optional, opt-in via --gds-l1-path)
    gds_group = parser.add_argument_group(
        "GDS L1 tier",
        "Configuration for the GDS L1 tier. Setting --gds-l1-path makes the "
        "L1 medium an NVMe slab accessed via GPUDirect Storage DMA instead of "
        "pinned DRAM; --l1-size-gb then sizes the slab. cuFile, hipFile, phx, "
        "NDS, and OpenDS use a slab file, while uGDS uses a dedicated raw device. "
        "Disable byte-array L2 adapters when this is on.",
    )
    gds_group.add_argument(
        "--gds-l1-path",
        type=str,
        default=None,
        help="NVMe directory for cuFile/hipFile/phx/nds/opends, or "
        "/dev/ugds_drvX for uGDS. Setting this enables GDS L1.",
    )
    gds_group.add_argument(
        "--gds-l1-use-direct-io",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Open the slab file with O_DIRECT (required for the GDS DMA fast "
        "path on ext4, and by opends). Default True.",
    )
    gds_group.add_argument(
        "--gds-l1-backend",
        default="auto",
        choices=("auto", *available_backends()),
        help="GDS backend. auto selects the default for this environment.",
    )
    gds_group.add_argument(
        "--gds-l1-io-concurrency",
        type=int,
        default=0,
        choices=range(5),
        help="Aligned GDS transfers a GPU cache context overlaps, each on its "
        "own stream (cuFile with direct IO). 0 keeps them in order. Default 0.",
    )
    # L1 Manager Config (TTL settings)
    ttl_group = parser.add_argument_group(
        "L1 Manager TTL", "TTL configuration for L1 manager locks"
    )
    ttl_group.add_argument(
        "--l1-write-ttl-seconds",
        type=int,
        default=600,
        help="Time to live for each object's write lock. Default is 600s.",
    )
    ttl_group.add_argument(
        "--l1-read-ttl-seconds",
        type=int,
        default=300,
        help="Time to live for each object's read lock. Default is 300s.",
    )

    # Eviction Config
    eviction_group = parser.add_argument_group(
        "Eviction Policy", "Configuration for eviction policies"
    )
    eviction_group.add_argument(
        "--eviction-policy",
        type=str,
        choices=["LRU", "ARC", "IsolatedLRU", "noop"],
        default=None,
        help="The eviction policy to use ('LRU', 'ARC', 'IsolatedLRU', or 'noop'). "
        "'ARC' balances recent and frequently reused keys adaptively. "
        "'IsolatedLRU' maintains one LRU list per cache_salt and requires "
        "quotas keyed by cache_salt to be configured via the HTTP API.",
    )
    eviction_group.add_argument(
        "--eviction-trigger-watermark",
        type=float,
        default=0.8,
        help="The memory usage watermark to trigger eviction (0.0 to 1.0). "
        "Default is 0.8.",
    )
    eviction_group.add_argument(
        "--eviction-ratio",
        type=float,
        default=0.2,
        help="The fraction of memory to evict when triggered (0.0 to 1.0). "
        "Default is 0.2.",
    )

    # L2 Policies
    # Import here to break circular dependency:
    # config.py <-> storage_controllers (via eviction_controller)
    # Safe because config.py is fully initialized by the time this
    # function is called.
    # First Party
    from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
        get_registered_prefetch_policies,
    )
    from lmcache.v1.distributed.storage_controllers.store_policy import (
        get_registered_store_policies,
    )
    import lmcache.v1.distributed.storage_controllers  # noqa: F401

    policy_group = parser.add_argument_group(
        "L2 Policies", "Store and prefetch policy selection for L2 adapters"
    )
    policy_group.add_argument(
        "--l2-store-policy",
        type=str,
        choices=get_registered_store_policies(),
        default="default",
        help="L2 store policy. Determines which adapters receive each key "
        "and whether keys are deleted from L1 after L2 store. "
        "Default is 'default' (store all keys to all adapters, keep L1).",
    )
    policy_group.add_argument(
        "--l2-prefetch-policy",
        type=str,
        choices=get_registered_prefetch_policies(),
        default="default",
        help="L2 prefetch policy. Determines which adapter loads each key "
        "when multiple adapters have it, and whether loaded keys stay in L1. "
        "Default is 'default' (pick the first adapter by index, keep loaded "
        "keys in L1). 'skip_l1' deletes them after the read. 'retain' is a "
        "deprecated alias of 'default'.",
    )
    policy_group.add_argument(
        "--l2-prefetch-inflight-watermark",
        type=float,
        default=0.5,
        help="Fraction of L1 capacity, in (0, 1], that L2 prefetches may hold "
        "(in flight, or loaded but not yet consumed) before new prefetch "
        "requests wait. Default is 0.5.",
    )
    # Deprecated: released deployers (operator) still render this flag into
    # server args, and rejecting it crashes the pod on startup.
    policy_group.add_argument(
        "--l2-prefetch-max-in-flight",
        type=int,
        default=None,
        help="Deprecated and ignored; prefetch admission follows "
        "--l2-prefetch-inflight-watermark.",
    )
    policy_group.add_argument(
        "--periodic-notifier-interval-ms",
        type=int,
        default=5,
        help="Interval in ms for the periodic event notifier heartbeat. Default is 5.",
    )

    # Adapter config
    add_l2_adapters_args(parser)
    return parser


def get_arg_parser() -> argparse.ArgumentParser:
    """
    Get a standalone argument parser for storage manager configuration.

    This creates a new parser with only storage manager arguments.
    For integrating with other modules' parsers, use add_storage_manager_args()
    instead.

    Returns:
        argparse.ArgumentParser: The argument parser with all storage manager
            configuration options.
    """
    parser = argparse.ArgumentParser(
        description="Distributed Storage Manager Configuration"
    )
    return add_storage_manager_args(parser)


def parse_args_to_config(
    args: argparse.Namespace,
) -> StorageManagerConfig:
    """
    Convert parsed command line arguments to a StorageManagerConfig.

    Args:
        args: Parsed arguments from the argument parser.

    Returns:
        StorageManagerConfig: The configuration object.
    """
    if args.l2_prefetch_max_in_flight is not None:
        logger.warning(
            "--l2-prefetch-max-in-flight is deprecated and ignored; prefetch "
            "admission follows --l2-prefetch-inflight-watermark (%s)",
            args.l2_prefetch_inflight_watermark,
        )
    defaults = (
        EvictionConfig(
            args.eviction_policy,
            args.eviction_trigger_watermark,
            args.eviction_ratio,
            getattr(args, "enable_extra_logging", False),
            getattr(args, "extra_logging_interval", 10.0),
        )
        if args.eviction_policy is not None
        else None
    )
    raw_configs = getattr(args, "l1_manager", [])
    legacy_cls = _legacy_l1_selector(args)
    if raw_configs:
        if args.l1_size_gb is not None or legacy_cls is not None:
            raise ValueError("Use either --l1-manager or legacy L1 flags")
        l1_configs: list[L1ManagerConfig] = []
        for raw in raw_configs:
            values = json.loads(raw)
            if not isinstance(values, dict):
                raise ValueError("--l1-manager requires a JSON object")
            config_cls = _pop_l1_config_class(values)
            l1_config = config_cls.from_dict(
                values, defaults, args.l1_read_ttl_seconds, args.l1_write_ttl_seconds
            )
            if not isinstance(l1_config, config_cls):
                raise TypeError(
                    f"{config_cls.__name__}.from_dict() returned the wrong config type"
                )
            l1_configs.append(l1_config)
        eviction = l1_configs[0].eviction
        if eviction is None:
            raise ValueError("Each L1 requires eviction settings")

        l2_adapter_config = parse_args_to_l2_adapters_config(args)

        # SPDK zero-copy DMA requires pre-allocated hugepage memory, so force
        # hugepage allocation
        spdk_hugepage_mb = _spdk_requires_hugepages(l2_adapter_config)
        if spdk_hugepage_mb:
            pool_bytes = sum(cfg.require_hugepages() for cfg in l1_configs)
            if pool_bytes:
                _check_hugepage_availability(
                    pool_bytes + spdk_hugepage_mb * 1024 * 1024
                )

        return StorageManagerConfig(
            l1_manager_config=l1_configs[0],
            eviction_config=eviction,
            l1_manager_configs=l1_configs,
            l2_adapter_config=l2_adapter_config,
            store_policy=args.l2_store_policy,
            prefetch_policy=args.l2_prefetch_policy,
            prefetch_inflight_watermark=args.l2_prefetch_inflight_watermark,
            periodic_notifier_interval_ms=args.periodic_notifier_interval_ms,
            unfull_chunk_l1_size_in_bytes=_unfull_chunk_l1_size_in_bytes(args),
        )
    if args.l1_size_gb is None or defaults is None:
        raise ValueError(
            "Legacy L1 configuration requires --l1-size-gb and --eviction-policy"
        )
    shm_name = getattr(args, "shm_name", None)
    l2_adapter_config = parse_args_to_l2_adapters_config(args)
    use_hugepages = getattr(args, "l1_use_hugepages", False)

    # SPDK zero-copy DMA requires pre-allocated hugepage memory, so force
    # hugepage allocation when an SPDK L2 adapter is configured even if the
    # caller did not pass --l1-use-hugepages.
    spdk_hugepage_mb = _spdk_requires_hugepages(l2_adapter_config)
    if spdk_hugepage_mb:
        use_hugepages = True

    use_lazy = args.l1_use_lazy and not use_hugepages
    if use_hugepages and args.l1_use_lazy:
        logger.info(
            "Disabling lazy allocation (--no-l1-use-lazy) because hugepage "
            "allocation requires pre-allocated memory"
        )

    if use_hugepages:
        l1_size_bytes = int(args.l1_size_gb * (1 << 30))
        total_hugepage_bytes = l1_size_bytes + spdk_hugepage_mb * 1024 * 1024
        try:
            _check_hugepage_availability(total_hugepage_bytes)
        except RuntimeError as e:
            logger.error("Hugepage availability check failed: %s", e)
            raise

    devdax_offset = int(getattr(args, "l1_devdax_offset_gb", 0.0) * (1 << 30))
    memory_config = L1MemoryManagerConfig(
        size_in_bytes=int(args.l1_size_gb * (1 << 30)),
        use_lazy=use_lazy,
        init_size_in_bytes=int(args.l1_init_size_gb * (1 << 30)),
        align_bytes=args.l1_align_bytes,
        use_hugepages=use_hugepages,
        devdax_path=args.l1_devdax_path,
        devdax_offset_in_bytes=devdax_offset,
        mlock=args.l1_mlock,
        **({"shm_name": shm_name} if shm_name is not None else {}),
    )

    legacy_cls = legacy_cls or _default_l1_config_class()
    l1_manager_config = legacy_cls.from_legacy_args(args, memory_config)

    eviction_config = EvictionConfig(
        eviction_policy=args.eviction_policy,
        trigger_watermark=args.eviction_trigger_watermark,
        eviction_ratio=args.eviction_ratio,
        extra_logging_enabled=getattr(args, "enable_extra_logging", False),
        extra_logging_interval=getattr(args, "extra_logging_interval", 10.0),
    )

    config = StorageManagerConfig(
        l1_manager_config=l1_manager_config,
        eviction_config=eviction_config,
        l2_adapter_config=l2_adapter_config,
        store_policy=args.l2_store_policy,
        prefetch_policy=args.l2_prefetch_policy,
        prefetch_inflight_watermark=args.l2_prefetch_inflight_watermark,
        periodic_notifier_interval_ms=args.periodic_notifier_interval_ms,
        unfull_chunk_l1_size_in_bytes=_unfull_chunk_l1_size_in_bytes(args),
    )
    return config


def parse_args(args: list[str] | None = None) -> StorageManagerConfig:
    """
    Parse command line arguments and return a StorageManagerConfig.

    This is a convenience function that combines get_arg_parser() and
    parse_args_to_config().

    Args:
        args: Optional list of arguments to parse. If None, uses sys.argv.

    Returns:
        StorageManagerConfig: The configuration object.
    """
    parser = get_arg_parser()
    parsed_args = parser.parse_args(args)
    return parse_args_to_config(parsed_args)
