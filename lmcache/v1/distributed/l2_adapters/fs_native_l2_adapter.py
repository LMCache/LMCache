# SPDX-License-Identifier: Apache-2.0
"""
Filesystem native L2 adapter config and factory.

Backed by the native C++ filesystem connector wrapped with
``NativeConnectorL2Adapter``.
"""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING, Optional
import os
import tempfile

if TYPE_CHECKING:
    from lmcache.v1.distributed.internal_api import (
        L1MemoryDesc,
    )

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import (
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
)
from lmcache.v1.distributed.key_codec import encode_fs_filename
from lmcache.v1.distributed.l2_adapters.base import (
    L2AdapterInterface,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import (
    register_l2_adapter_factory,
)

logger = init_logger(__name__)

# Enough reader threads for the default 1536 MiB budget to bind at 6 MiB
# objects (chunk_size 256), and for small objects to reach an array's
# ceiling, which takes a few hundred reads in flight.  Idle readers hold no
# file descriptor.
DEFAULT_NUM_READ_WORKERS = 256


def _validate_non_negative_int(name: str, raw: object) -> int:
    """Return ``raw`` if it is a non-negative ``int``.

    ``bool`` is rejected although it subclasses ``int``: ``true`` in a
    config would otherwise mean one.

    Raises:
        ValueError: If ``raw`` is a bool, not an int, or negative.
    """
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {raw!r}")
    return raw


def _warn_odirect_l1_misalignment(
    block_size: int, base_path: str, l1_memory_desc: L1MemoryDesc
) -> None:
    """Warn when O_DIRECT transfers from the L1 arena cannot all be aligned.

    O_DIRECT transfers whole L1 slots, which start at the arena base plus a
    multiple of the L1 alignment and span a multiple of it.  Unless the
    connector's block size divides both, some transfers fail and others
    silently skip O_DIRECT.
    """
    if l1_memory_desc.align_bytes % block_size:
        logger.warning(
            "fs_native use_odirect=true: --l1-align-bytes (%d) is not a "
            "multiple of the block size of %s (%d), so some transfers fail "
            "and others skip O_DIRECT. Raise --l1-align-bytes or set "
            "use_odirect: false.",
            l1_memory_desc.align_bytes,
            base_path,
            block_size,
        )
    elif l1_memory_desc.ptr % block_size:
        logger.warning(
            "fs_native use_odirect=true: the L1 base address (%#x) is not a "
            "multiple of the block size of %s (%d), so some transfers fail. "
            "Only the lazy L1 allocator (--l1-use-lazy) aligns the base to "
            "--l1-align-bytes; otherwise set use_odirect: false.",
            l1_memory_desc.ptr,
            base_path,
            block_size,
        )


class FSNativeL2AdapterConfig(L2AdapterConfigBase):
    """
    Config for an L2 adapter backed by the native C++
    filesystem connector.

    Fields:
    - base_path: directory for storing KV cache files.
    - num_workers: C++ worker threads for I/O (default 4).
    - relative_tmp_dir: relative sub-dir for temp files.
    - use_odirect: bypass page cache via O_DIRECT.
    - num_read_workers: threads that run lookups and reads, and so the
      maximum reads in flight (default 256).  0 keeps the legacy path,
      where both run on the worker threads and the read depth against the
      device therefore equals num_workers.
    - read_max_bytes_in_flight: bytes the connector may keep outstanding
      against the device.  0 selects 1536 MiB when num_read_workers is
      positive; ignored otherwise.
      See docs/source/mp/l2_storage/fs_native.rst for how to size both.
    - read_ahead_size: trigger filesystem readahead by
      reading this many bytes first (optional).
    - max_capacity_gb: declared L2 capacity in GB, used for usage
      accounting. ``0`` (default) disables it. A value ``> 0`` does
      **not** bound disk usage on its own -- eviction runs only when
      the adapter spec also carries an ``eviction`` block, e.g.
      ``{"eviction": {"eviction_policy": "LRU"}}``. Without one,
      files accumulate past the declared capacity.
    - per_op_workers: optional per-lane worker counts, e.g.
      ``{"delete": 2}``. Valid lane keys: lookup / retrieve / store /
      delete; unlisted lanes share the num_workers pool. The lookup /
      retrieve lanes only run on the legacy path (num_read_workers=0):
      with a read pool the connector dispatches lookups and reads
      directly to the pool, so configuring them is rejected rather
      than spawning idle threads.
    """

    def __init__(
        self,
        base_path: str,
        num_workers: int = 4,
        relative_tmp_dir: str = "",
        use_odirect: bool = False,
        read_ahead_size: Optional[int] = None,
        max_capacity_gb: float = 0,
        num_read_workers: int = DEFAULT_NUM_READ_WORKERS,
        read_max_bytes_in_flight: int = 0,
        per_op_workers: Optional[dict[str, int]] = None,
    ):
        """Build the config; see the class docstring for each field.

        Raises:
            ValueError: If ``num_read_workers`` or
                ``read_max_bytes_in_flight`` is not a non-negative
                integer, or if ``per_op_workers`` configures the
                ``lookup`` / ``retrieve`` lanes while ``num_read_workers``
                is positive (those lanes only run on the legacy path).
        """
        self.base_path = base_path
        self.num_workers = num_workers
        self.relative_tmp_dir = relative_tmp_dir
        self.use_odirect = use_odirect
        self.read_ahead_size = read_ahead_size
        self.max_capacity_gb = max_capacity_gb
        self.num_read_workers = _validate_non_negative_int(
            "num_read_workers", num_read_workers
        )
        self.read_max_bytes_in_flight = _validate_non_negative_int(
            "read_max_bytes_in_flight", read_max_bytes_in_flight
        )
        self.per_op_workers = L2AdapterConfigBase._validate_per_op_workers(
            per_op_workers
        )
        if num_read_workers == 0 and read_max_bytes_in_flight > 0:
            logger.warning(
                "fs_native: read_max_bytes_in_flight=%d is ignored because "
                "num_read_workers=0 selects the legacy read path.",
                read_max_bytes_in_flight,
            )
        if self.per_op_workers and self.num_read_workers > 0:
            inactive_lanes = sorted(
                {"lookup", "retrieve"}.intersection(self.per_op_workers)
            )
            if inactive_lanes:
                raise ValueError(
                    "fs_native: per_op_workers lanes "
                    f"{inactive_lanes} would only spawn idle threads "
                    f"while the read pool serves lookups and reads "
                    f"(num_read_workers={self.num_read_workers}). "
                    "Set num_read_workers=0 (legacy path) to use "
                    "per-op lookup/retrieve lanes, or drop those keys."
                )

    @classmethod
    def from_dict(cls, d: dict) -> "FSNativeL2AdapterConfig":
        base_path = d.get("base_path")
        if not isinstance(base_path, str) or not base_path:
            raise ValueError("base_path must be a non-empty string")

        num_workers = d.get("num_workers", 4)
        if not isinstance(num_workers, int) or num_workers <= 0:
            raise ValueError("num_workers must be a positive integer")

        relative_tmp_dir = d.get("relative_tmp_dir", "")
        if not isinstance(relative_tmp_dir, str):
            raise ValueError("relative_tmp_dir must be a string")

        use_odirect = d.get("use_odirect", False)
        if not isinstance(use_odirect, bool):
            raise ValueError("use_odirect must be a boolean")

        read_ahead_size = d.get("read_ahead_size", None)
        if read_ahead_size is not None:
            if not isinstance(read_ahead_size, int) or read_ahead_size <= 0:
                raise ValueError("read_ahead_size must be a positive integer")

        max_capacity_gb = d.get("max_capacity_gb", 0)
        if not isinstance(max_capacity_gb, (int, float)) or max_capacity_gb < 0:
            raise ValueError("max_capacity_gb must be a non-negative number")
        if max_capacity_gb > 0 and d.get("eviction") is None:
            logger.warning(
                "fs_native: max_capacity_gb=%s is declared for %s but no "
                "'eviction' block is configured, so it is used for usage "
                "accounting only and will NOT bound disk usage. Add an "
                "eviction block to enforce it, e.g. "
                '"eviction": {"eviction_policy": "LRU"}.',
                max_capacity_gb,
                base_path,
            )

        per_op_workers = L2AdapterConfigBase._parse_per_op_workers_from_dict(d)

        return cls(
            base_path=base_path,
            num_workers=num_workers,
            relative_tmp_dir=str(relative_tmp_dir),
            use_odirect=use_odirect,
            read_ahead_size=read_ahead_size,
            max_capacity_gb=float(max_capacity_gb),
            num_read_workers=d.get("num_read_workers", DEFAULT_NUM_READ_WORKERS),
            read_max_bytes_in_flight=d.get("read_max_bytes_in_flight", 0),
            per_op_workers=per_op_workers,
        )

    def get_borrowed_l1_memory_tags(self) -> tuple[MemoryTags, ...]:
        """Return the STORAGE shadow; none with a serde, whose files are not
        the raw bytes a view stands for."""
        if self.serde_config is not None:
            return ()
        return (MemoryTags(MemorySegment.STORAGE, MemoryResidency.SHADOW),)

    def validate_l1_borrowing(self) -> None:
        """Open a temporary file in base_path with O_DIRECT, as FILE_DMA does.

        Raises:
            ValueError: If that fails.
        """
        try:
            os.makedirs(self.base_path, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=self.base_path) as file:
                os.close(os.open(file.name, os.O_RDONLY | os.O_DIRECT))
        except OSError as e:
            raise ValueError(
                "A storage shadow L1 needs O_DIRECT, which failed in "
                f"{self.base_path}; remove the shadow L1 or move base_path: {e}"
            ) from e

    @classmethod
    def help(cls) -> str:
        return (
            "FS native L2 adapter config fields:\n"
            "- base_path (str): directory for KV "
            "cache files (required)\n"
            "- num_workers (int): C++ worker threads "
            "for I/O (default 4, >0)\n"
            "- relative_tmp_dir (str): relative "
            "sub-dir for temp files (default empty)\n"
            "- use_odirect (bool): bypass page cache "
            "via O_DIRECT (default false)\n"
            "- num_read_workers (int): threads dedicated to "
            "reads, decoupling device queue depth from "
            "num_workers (default 256, 0 = legacy path)\n"
            "- read_max_bytes_in_flight (int): bytes kept "
            "outstanding against the device (default 0 = "
            "1536 MiB when num_read_workers > 0)\n"
            "- read_ahead_size (int): trigger fs "
            "readahead by reading this many bytes "
            "first (optional)\n"
            "- max_capacity_gb (float): declared L2 capacity in GB "
            "for usage accounting (default 0 = disabled). Does not "
            "bound disk usage by itself; add an 'eviction' block "
            "to enforce it\n"
            "- per_op_workers (dict[str, int]): optional per-lane "
            'worker counts, e.g. {"delete": 2}. Valid lane keys: '
            "lookup / retrieve / store / delete. Unlisted lanes share "
            'the num_workers pool; configuring the "delete" lane '
            "isolates eviction storms from the request serving path. "
            "lookup / retrieve lanes require num_read_workers=0 "
            "(legacy path): with a read pool they are rejected "
            "instead of spawning idle threads."
        )


def _create_fs_native_l2_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: "Optional[L1MemoryDesc]" = None,
) -> L2AdapterInterface:
    """Create a NativeConnectorL2Adapter backed by the
    C++ filesystem connector."""
    try:
        # First Party
        from lmcache.lmcache_fs import (
            LMCacheFSClient,
        )
    except ImportError as e:
        raise RuntimeError(
            "FS native L2 adapter requires the C++ FS "
            "extension. Build with: pip install -e ."
        ) from e

    # Lazy import to avoid circular dependency
    # First Party
    from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (  # noqa: E501
        NativeConnectorL2Adapter,
    )

    assert isinstance(config, FSNativeL2AdapterConfig)
    native_client = LMCacheFSClient(
        config.base_path,
        config.num_workers,
        config.relative_tmp_dir,
        config.use_odirect,
        config.read_ahead_size or 0,
        config.num_read_workers,
        config.read_max_bytes_in_flight,
        per_op_workers=config.per_op_workers,
    )
    if config.use_odirect and l1_memory_desc is not None:
        _warn_odirect_l1_misalignment(
            native_client.disk_block_size(), config.base_path, l1_memory_desc
        )
    effective_read_budget = native_client.read_budget_bytes()
    logger.info(
        "Created FS native L2 adapter: %s (workers=%d, odirect=%s, "
        "read_ahead=%s, num_read_workers=%d, "
        "read_max_bytes_in_flight=%d, per_op_workers=%s)",
        config.base_path,
        config.num_workers,
        config.use_odirect,
        config.read_ahead_size,
        config.num_read_workers,
        effective_read_budget,
        config.per_op_workers,
    )
    residency = MemoryResidency.REMOTE if config.shared else MemoryResidency.LOCAL
    memory_tags = MemoryTags(MemorySegment.STORAGE, residency)

    def file_path(key: ObjectKey) -> str:
        return os.path.join(config.base_path, encode_fs_filename(key))

    return NativeConnectorL2Adapter(
        native_client,
        memory_tags,
        max_capacity_gb=config.max_capacity_gb,
        type_name="FSNativeL2Adapter",
        pad_buffers_to_alignment=config.use_odirect,
        extra_status={
            "base_path": config.base_path,
            "use_odirect": config.use_odirect,
            "num_workers": config.num_workers,
            "read_ahead_size": config.read_ahead_size,
            "num_read_workers": config.num_read_workers,
            "read_max_bytes_in_flight": effective_read_budget,
            "pad_buffers_to_alignment": config.use_odirect,
        },
        file_path=file_path,
    )


register_l2_adapter_type("fs_native", FSNativeL2AdapterConfig)
register_l2_adapter_factory("fs_native", _create_fs_native_l2_adapter)
