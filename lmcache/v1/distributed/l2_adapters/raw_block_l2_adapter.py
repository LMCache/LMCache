# SPDX-License-Identifier: Apache-2.0
"""Configure the Rust RawBlock connector for the native L2 adapter."""

# Future
from __future__ import annotations

# Standard
from typing import Any, Optional, cast
import json

# First Party
from lmcache import torch_dev
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
    NativeConnectorL2Adapter,
)
from lmcache.v1.distributed.l2_adapters.raw_block.io_engine import (
    DEFAULT_IOURING_QUEUE_DEPTH,
    normalize_raw_block_io_engine,
    normalize_raw_block_placement_ids,
)
from lmcache.v1.distributed.l2_adapters.raw_block.key_codec import (
    decode_object_key,
    object_key_to_string,
)

logger = init_logger(__name__)

_FDP_DATA_PLACEMENT_POLICY_NONE = "none"
_FDP_DATA_PLACEMENT_POLICY_CACHE_SALT_PREFIX = "cache_salt_prefix"
_FDP_DATA_PLACEMENT_POLICY_CACHE_SALT_RANK = "cache_salt_rank"
_FDP_SLOT_REUSE_POLICY_NONE = "none"
_FDP_SLOT_REUSE_POLICY_PID_AFFINITY = "pid_affinity"
_FDP_DATA_PLACEMENT_POLICIES = frozenset(
    {
        _FDP_DATA_PLACEMENT_POLICY_NONE,
        _FDP_DATA_PLACEMENT_POLICY_CACHE_SALT_PREFIX,
        _FDP_DATA_PLACEMENT_POLICY_CACHE_SALT_RANK,
    }
)
_FDP_SLOT_REUSE_POLICIES = frozenset(
    {
        _FDP_SLOT_REUSE_POLICY_NONE,
        _FDP_SLOT_REUSE_POLICY_PID_AFFINITY,
    }
)


def _normalize_fdp_placement_ids(
    placement_ids: Optional[list[int]],
) -> Optional[list[int]]:
    """Validate optional FDP placement identifiers from user configuration."""
    if placement_ids is None:
        return None

    try:
        normalized_placement_ids = normalize_raw_block_placement_ids(
            placement_ids,
            len(placement_ids),
            field_name="fdp_placement_ids",
            allow_none=False,
        )
    except ValueError as e:
        if "placement identifier 0" in str(e):
            logger.warning(
                "raw_block FDP placement identifier 0 is reserved for default "
                "NVMe writes and cannot be configured explicitly"
            )
            raise ValueError("fdp_placement_ids must not contain 0") from e
        raise
    normalized = cast(list[int], normalized_placement_ids)

    if len(normalized) != len(set(normalized)):
        raise ValueError("fdp_placement_ids must not contain duplicates")
    if not normalized:
        raise ValueError("fdp_placement_ids must not be empty")
    return normalized


def _validate_disjoint_fdp_placement_ids(
    *,
    fdp_placement_ids: Optional[list[int]],
    meta_checkpoint_placement_id: int | None,
) -> None:
    """Validate that metadata and KV data FDP placement IDs do not overlap."""
    if meta_checkpoint_placement_id is None or fdp_placement_ids is None:
        return
    if meta_checkpoint_placement_id in fdp_placement_ids:
        raise ValueError(
            "meta_checkpoint_placement_id must not overlap with fdp_placement_ids"
        )


def _default_fdp_data_placement_policy(*, fdp_enabled: bool) -> str:
    """Return the default FDP KV data placement policy."""
    if fdp_enabled:
        return _FDP_DATA_PLACEMENT_POLICY_CACHE_SALT_PREFIX
    return _FDP_DATA_PLACEMENT_POLICY_NONE


def _normalize_fdp_data_placement_policy(
    policy: Any,
    *,
    fdp_enabled: bool,
) -> str:
    """Normalize the FDP KV data placement policy."""
    if policy is None or policy == "":
        return _default_fdp_data_placement_policy(fdp_enabled=fdp_enabled)

    normalized = str(policy).lower()
    if normalized not in _FDP_DATA_PLACEMENT_POLICIES:
        allowed = ", ".join(sorted(_FDP_DATA_PLACEMENT_POLICIES))
        raise ValueError(f"fdp_data_placement_policy must be one of: {allowed}")
    if normalized != _FDP_DATA_PLACEMENT_POLICY_NONE and not fdp_enabled:
        raise ValueError("fdp_data_placement_policy requires fdp_enabled=true")
    return normalized


def _normalize_fdp_slot_reuse_policy(
    policy: Any,
    *,
    fdp_enabled: bool,
) -> str:
    """Normalize the FDP free-slot reuse policy."""
    if policy is None or policy == "":
        if fdp_enabled:
            return _FDP_SLOT_REUSE_POLICY_PID_AFFINITY
        return _FDP_SLOT_REUSE_POLICY_NONE

    normalized = str(policy).lower()
    if normalized not in _FDP_SLOT_REUSE_POLICIES:
        allowed = ", ".join(sorted(_FDP_SLOT_REUSE_POLICIES))
        raise ValueError(f"fdp_slot_reuse_policy must be one of: {allowed}")
    if normalized != _FDP_SLOT_REUSE_POLICY_NONE and not fdp_enabled:
        raise ValueError("fdp_slot_reuse_policy requires fdp_enabled=true")
    return normalized


class RawBlockL2AdapterConfig(L2AdapterConfigBase):
    """Configuration object for the built-in raw-block MP L2 adapter."""

    def __init__(
        self,
        *,
        device_path: str,
        slot_bytes: int,
        capacity_bytes: int = 0,
        use_odirect: bool = True,
        block_align: int = 4096,
        header_bytes: int = 4096,
        meta_total_bytes: int = 256 * 1024 * 1024,
        meta_magic: str = "LMCIDX01",
        meta_version: int = 1,
        meta_checkpoint_interval_sec: int = 60,
        meta_idle_quiet_ms: int = 100,
        meta_enable_periodic: bool = True,
        load_checkpoint_on_init: bool = True,
        meta_verify_on_load: bool = True,
        enable_zero_copy: bool = True,
        io_engine: str = "posix",
        iouring_queue_depth: int = DEFAULT_IOURING_QUEUE_DEPTH,
        use_uring_cmd: bool = False,
        max_data_transfer_size: int = 0,
        fdp_enabled: bool = False,
        fdp_placement_ids: Optional[list[int]] = None,
        fdp_data_placement_policy: str | None = None,
        fdp_slot_reuse_policy: str | None = None,
        meta_checkpoint_placement_id: int | None = None,
        num_store_workers: int = 2,
        num_lookup_workers: int = 1,
        num_load_workers: int = 4,
    ):
        """Initialize raw-block MP adapter configuration.

        Args:
            device_path: Raw device path or pre-sized file path used for L2.
            slot_bytes: Fixed data-slot size in bytes.
            capacity_bytes: Optional cap on usable bytes; zero uses device size.
            use_odirect: Whether to open the raw path with O_DIRECT.
            block_align: Required power-of-two block alignment in bytes.
            header_bytes: Per-slot header reservation in bytes.
            meta_total_bytes: Reserved metadata checkpoint region size.
            meta_magic: Eight-byte ASCII metadata checkpoint magic.
            meta_version: Metadata checkpoint version.
            meta_checkpoint_interval_sec: Periodic checkpoint interval.
            meta_idle_quiet_ms: Quiet period before periodic checkpoints. A
                checkpoint that has waited a full interval does not wait for it.
            meta_enable_periodic: Whether to run the checkpoint thread.
            load_checkpoint_on_init: Whether to load existing checkpoint metadata.
            meta_verify_on_load: Whether recovery verifies slot headers.
            enable_zero_copy: Whether to use aligned direct-buffer I/O.
            io_engine: Raw-block I/O engine: ``"posix"`` or ``"io_uring"``.
            iouring_queue_depth: Queue depth for the Rust io_uring engine.
            use_uring_cmd: Whether to use NVMe io_uring_cmd passthrough.
            max_data_transfer_size: Max data transfer size for a single request.
            fdp_enabled: Enable NVMe Flexible Data Placement discovery and
                non-zero placement-identifier registration. ``cache_salt``
                values with ``":"`` bucket prefixes use FDP placement by
                default.
            fdp_placement_ids: Optional non-zero FDP placement identifier list
                for KV data writes. If omitted, all device-reported identifiers
                except 0 and the metadata checkpoint identifier are registered.
            fdp_data_placement_policy: KV data FDP placement policy. ``None``
                defaults to ``"cache_salt_prefix"`` when FDP is enabled and
                ``"none"`` otherwise.
            fdp_slot_reuse_policy: Evicted-slot reuse policy. ``"pid_affinity"``
                prefers a slot last assigned to the same placement identifier
                before falling back to the global free-slot pool. ``None``
                defaults to ``"pid_affinity"`` when FDP is enabled and ``"none"``
                otherwise.
            meta_checkpoint_placement_id: Optional non-zero placement identifier
                for metadata checkpoint writes.
            num_store_workers: Number of store worker threads.
            num_lookup_workers: Number of lookup worker threads.
            num_load_workers: Number of load worker threads.
        """
        super().__init__()
        self.device_path = device_path
        self.slot_bytes = int(slot_bytes)
        self.capacity_bytes = int(capacity_bytes)
        self.use_odirect = bool(use_odirect)
        self.block_align = int(block_align)
        self.header_bytes = int(header_bytes)
        self.meta_total_bytes = int(meta_total_bytes)
        self.meta_magic = meta_magic
        self.meta_version = int(meta_version)
        self.meta_checkpoint_interval_sec = int(meta_checkpoint_interval_sec)
        self.meta_idle_quiet_ms = int(meta_idle_quiet_ms)
        self.meta_enable_periodic = bool(meta_enable_periodic)
        self.load_checkpoint_on_init = bool(load_checkpoint_on_init)
        self.meta_verify_on_load = bool(meta_verify_on_load)
        self.enable_zero_copy = bool(enable_zero_copy)
        self.io_engine = normalize_raw_block_io_engine(io_engine)
        self.iouring_queue_depth = int(iouring_queue_depth)
        self.use_uring_cmd = bool(use_uring_cmd)
        self.max_data_transfer_size = int(max_data_transfer_size)
        self.fdp_enabled = bool(fdp_enabled)
        if self.fdp_enabled and (
            self.io_engine != "io_uring" or not self.use_uring_cmd
        ):
            raise ValueError(
                "fdp_enabled requires io_engine='io_uring' and use_uring_cmd=true"
            )
        self.fdp_placement_ids = (
            _normalize_fdp_placement_ids(fdp_placement_ids)
            if self.fdp_enabled
            else None
        )
        self.fdp_data_placement_policy = _normalize_fdp_data_placement_policy(
            fdp_data_placement_policy,
            fdp_enabled=self.fdp_enabled,
        )
        self.fdp_slot_reuse_policy = _normalize_fdp_slot_reuse_policy(
            fdp_slot_reuse_policy,
            fdp_enabled=self.fdp_enabled,
        )
        if meta_checkpoint_placement_id is not None and (
            self.io_engine != "io_uring" or not self.use_uring_cmd
        ):
            raise ValueError(
                "meta_checkpoint_placement_id requires "
                "io_engine='io_uring' and use_uring_cmd=true"
            )
        self.meta_checkpoint_placement_id = normalize_raw_block_placement_ids(
            [meta_checkpoint_placement_id],
            1,
            field_name="meta_checkpoint_placement_id",
        )[0]
        _validate_disjoint_fdp_placement_ids(
            fdp_placement_ids=self.fdp_placement_ids,
            meta_checkpoint_placement_id=self.meta_checkpoint_placement_id,
        )
        self.num_store_workers = int(num_store_workers)
        self.num_lookup_workers = int(num_lookup_workers)
        self.num_load_workers = int(num_load_workers)

    @classmethod
    def from_dict(cls, d: dict) -> "RawBlockL2AdapterConfig":
        """Build and validate a raw-block config from ``--l2-adapter`` JSON."""
        device_path = d.get("device_path")
        if not isinstance(device_path, str) or not device_path:
            raise ValueError("device_path must be a non-empty string")
        if "per_tp_device_paths" in d:
            raise ValueError(
                "per_tp_device_paths is not supported in MP raw_block mode"
            )
        if not bool(d.get("persist_enabled", True)):
            raise ValueError("raw_block requires persist_enabled=true")

        slot_bytes = d.get("slot_bytes")
        if not isinstance(slot_bytes, int) or slot_bytes <= 0:
            raise ValueError("slot_bytes must be a positive integer")

        block_align = int(d.get("block_align", 4096))
        header_bytes = int(d.get("header_bytes", 4096))
        meta_total_bytes = int(d.get("meta_total_bytes", 256 * 1024 * 1024))
        capacity_bytes = int(d.get("capacity_bytes", 0))
        io_engine = normalize_raw_block_io_engine(
            d.get("io_engine"),
            use_iouring=d.get("use_iouring"),
            use_uring=d.get("use_uring"),
        )
        iouring_queue_depth = int(
            d.get("iouring_queue_depth", DEFAULT_IOURING_QUEUE_DEPTH)
        )
        use_uring_cmd = bool(d.get("use_uring_cmd", False))
        max_data_transfer_size = int(d.get("max_data_transfer_size", 0))
        fdp_enabled = bool(d.get("fdp_enabled", False))
        meta_checkpoint_placement_id = d.get("meta_checkpoint_placement_id")
        raw_fdp_placement_ids = d.get("fdp_placement_ids")
        if raw_fdp_placement_ids is not None and not isinstance(
            raw_fdp_placement_ids, list
        ):
            raise ValueError("fdp_placement_ids must be a list")
        fdp_placement_ids = raw_fdp_placement_ids if fdp_enabled else None
        fdp_data_placement_policy = d.get("fdp_data_placement_policy")
        fdp_slot_reuse_policy = d.get("fdp_slot_reuse_policy")

        if block_align <= 0 or (block_align & (block_align - 1)) != 0:
            raise ValueError(f"block_align must be a power of 2, got {block_align}")
        if slot_bytes % block_align != 0:
            raise ValueError("slot_bytes must be a multiple of block_align")
        if header_bytes % block_align != 0:
            raise ValueError("header_bytes must be a multiple of block_align")
        if meta_total_bytes % block_align != 0:
            raise ValueError("meta_total_bytes must be a multiple of block_align")
        if slot_bytes < header_bytes + 1:
            raise ValueError("slot_bytes must be >= header_bytes + 1")
        if capacity_bytes > 0 and capacity_bytes <= meta_total_bytes:
            raise ValueError("capacity_bytes must leave space for at least one slot")
        if iouring_queue_depth <= 0:
            raise ValueError("iouring_queue_depth must be > 0")
        if use_uring_cmd and io_engine != "io_uring":
            raise ValueError("use_uring_cmd requires io_uring io_engine")
        if fdp_enabled and (io_engine != "io_uring" or not use_uring_cmd):
            raise ValueError(
                "fdp_enabled requires io_engine='io_uring' and use_uring_cmd=true"
            )
        if meta_checkpoint_placement_id is not None and (
            io_engine != "io_uring" or not use_uring_cmd
        ):
            raise ValueError(
                "meta_checkpoint_placement_id requires "
                "io_engine='io_uring' and use_uring_cmd=true"
            )

        worker_defaults = {
            "num_store_workers": 2,
            "num_lookup_workers": 1,
            "num_load_workers": 4,
        }
        worker_counts: dict[str, int] = {}
        for field_name, default in worker_defaults.items():
            value = int(d.get(field_name, default))
            if value <= 0:
                raise ValueError(f"{field_name} must be > 0")
            worker_counts[field_name] = value

        return cls(
            device_path=device_path,
            slot_bytes=slot_bytes,
            capacity_bytes=capacity_bytes,
            use_odirect=bool(d.get("use_odirect", True)),
            block_align=block_align,
            header_bytes=header_bytes,
            meta_total_bytes=meta_total_bytes,
            meta_magic=str(d.get("meta_magic", "LMCIDX01")),
            meta_version=int(d.get("meta_version", 1)),
            meta_checkpoint_interval_sec=int(d.get("meta_checkpoint_interval_sec", 60)),
            meta_idle_quiet_ms=int(d.get("meta_idle_quiet_ms", 100)),
            meta_enable_periodic=bool(d.get("meta_enable_periodic", True)),
            load_checkpoint_on_init=bool(d.get("load_checkpoint_on_init", True)),
            meta_verify_on_load=bool(d.get("meta_verify_on_load", True)),
            enable_zero_copy=bool(d.get("enable_zero_copy", True)),
            io_engine=io_engine,
            iouring_queue_depth=iouring_queue_depth,
            use_uring_cmd=use_uring_cmd,
            max_data_transfer_size=max_data_transfer_size,
            fdp_enabled=fdp_enabled,
            fdp_placement_ids=fdp_placement_ids,
            fdp_data_placement_policy=fdp_data_placement_policy,
            fdp_slot_reuse_policy=fdp_slot_reuse_policy,
            meta_checkpoint_placement_id=meta_checkpoint_placement_id,
            num_store_workers=worker_counts["num_store_workers"],
            num_lookup_workers=worker_counts["num_lookup_workers"],
            num_load_workers=worker_counts["num_load_workers"],
        )

    @classmethod
    def help(cls) -> str:
        """Return human-readable raw-block adapter configuration help."""
        return (
            "raw_block L2 adapter config fields:\n"
            "- device_path (str): raw device or file path (required)\n"
            "- slot_bytes (int): slot size in bytes, aligned to block_align "
            "(required)\n"
            "- capacity_bytes (int): optional usable capacity cap "
            "(default 0 = device size)\n"
            "- use_odirect (bool): enable O_DIRECT raw I/O (default true)\n"
            "- block_align (int): required power-of-two block alignment in "
            "bytes (default 4096)\n"
            "- header_bytes (int): per-slot header reservation (default 4096)\n"
            "- meta_total_bytes (int): reserved metadata checkpoint region "
            "(default 256MiB)\n"
            "- meta_magic (str): 8-byte metadata magic (default LMCIDX01)\n"
            "- meta_version (int): metadata version (default 1)\n"
            "- meta_checkpoint_interval_sec (int): periodic checkpoint interval "
            "(default 60)\n"
            "- meta_idle_quiet_ms (int): quiet period before checkpoint (default 100)\n"
            "- meta_enable_periodic (bool): enable periodic checkpointing "
            "(default true)\n"
            "- load_checkpoint_on_init (bool): load existing metadata checkpoint "
            "on startup (default true)\n"
            "- meta_verify_on_load (bool): validate slot headers on recovery "
            "(default true)\n"
            "- enable_zero_copy (bool): use aligned direct buffers when possible "
            "(default true)\n"
            "- io_engine (str): posix or io_uring (default posix)\n"
            "- iouring_queue_depth (int): Rust io_uring queue depth "
            f"(default {DEFAULT_IOURING_QUEUE_DEPTH})\n"
            "- use_uring_cmd (bool): enable NVMe io_uring_cmd path "
            "(default false, requires io_uring as the io_engine)\n"
            "- max_data_transfer_size (int): for a single I/O request "
            "(0: (default) auto detect limit splitting, > 0: explicit split, "
            "< 0: auto detect limit splitting)\n"
            "- fdp_enabled (bool): enable FDP discovery/registration; "
            "cache_salt values with ':' bucket prefixes are assigned to FDP "
            "placement identifiers by default when enabled (default false)\n"
            "- fdp_placement_ids (list[int]): non-zero FDP placement "
            "identifiers for KV data writes; omitted registers all "
            "device-reported non-zero identifiers except the metadata "
            "checkpoint identifier\n"
            "- fdp_data_placement_policy (str): none, cache_salt_prefix, or "
            "cache_salt_rank; defaults to cache_salt_prefix when "
            "fdp_enabled=true\n"
            "- fdp_slot_reuse_policy (str): none or pid_affinity; defaults to "
            "pid_affinity when fdp_enabled=true\n"
            "- meta_checkpoint_placement_id (int): non-zero FDP placement "
            "identifier for metadata checkpoints; requires io_uring_cmd\n"
            "- num_store_workers (int): store worker threads (default 2)\n"
            "- num_lookup_workers (int): lookup worker threads (default 1)\n"
            "- num_load_workers (int): load worker threads (default 4)"
        )


class RawBlockL2Adapter(NativeConnectorL2Adapter):
    """Connect the existing RawBlock configuration directly to the Rust lib."""

    def __init__(
        self,
        config: RawBlockL2AdapterConfig,
        l1_memory_desc: L1MemoryDesc | None = None,
    ) -> None:
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockConnector

        if (
            (config.use_odirect or config.use_uring_cmd)
            and l1_memory_desc is not None
            and l1_memory_desc.align_bytes < config.block_align
        ):
            raise ValueError(
                "raw_block requires l1_align_bytes >= block_align for direct I/O"
            )
        region = None
        if l1_memory_desc is not None and l1_memory_desc.stable_registration_size:
            region = l1_memory_desc.ptr, l1_memory_desc.stable_registration_size
        gpu_count = 0
        if config.fdp_data_placement_policy == "cache_salt_rank":
            try:
                if torch_dev.is_available():
                    gpu_count = max(0, torch_dev.device_count())
            except Exception:
                logger.exception("RawBlock could not detect the local GPU count")
        native = RawBlockConnector(
            json.dumps(
                {
                    name: val
                    for name, val in vars(config).items()
                    if name not in {"eviction_config", "persist_config", "serde_config"}
                }
            ),
            object_key_to_string,
            decode_object_key,
            region,
            gpu_count,
        )
        try:
            super().__init__(
                native,
                MemoryTags(
                    MemorySegment.STORAGE,
                    MemoryResidency.REMOTE if config.shared else MemoryResidency.LOCAL,
                ),
                type_name="RawBlockL2Adapter",
                connector_owns_state=True,
            )
        except Exception:
            native.close()
            raise


def _create_raw_block_adapter(
    config: L2AdapterConfigBase, l1_memory_desc: L1MemoryDesc | None = None
) -> L2AdapterInterface:
    if not isinstance(config, RawBlockL2AdapterConfig):
        raise TypeError("Expected RawBlockL2AdapterConfig")
    return RawBlockL2Adapter(config, l1_memory_desc)


register_l2_adapter_type("raw_block", RawBlockL2AdapterConfig)
register_l2_adapter_factory("raw_block", _create_raw_block_adapter)
