# SPDX-License-Identifier: Apache-2.0
"""
Mooncake Store native L2 adapter config and factory.
"""

# Future
from __future__ import annotations

# Standard
from importlib import import_module
from types import ModuleType
from typing import (
    TYPE_CHECKING,
    cast,
)

if TYPE_CHECKING:
    # First Party
    from lmcache.lmcache_mooncake import L1Requirements
    from lmcache.v1.distributed.internal_api import (
        L1MemoryDesc,
    )
    from lmcache.v1.distributed.l2_adapters.base import (
        L2AdapterInterface,
    )

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import (
    register_l2_adapter_factory,
)

logger = init_logger(__name__)

# Keys consumed only by LMCache (never sent to mooncake).
_LMCACHE_ONLY_KEYS = {
    "type",
    "num_workers",
    "eviction",
    "serde",
    "per_op_workers",
}


def _load_mooncake_extension() -> ModuleType:
    """Load the native module or raise RuntimeError with build and loader details."""
    try:
        return import_module("lmcache.lmcache_mooncake")
    except ImportError as e:
        raise RuntimeError(
            "Mooncake Store L2 adapter failed to import the C++ Mooncake "
            f"extension (lmcache.lmcache_mooncake): {e}. "
            "Build the Mooncake Store shared library first, then rebuild LMCache "
            "with matching Mooncake headers and libraries in an environment "
            "with PyTorch and the build dependencies installed: "
            "BUILD_MOONCAKE=1 MOONCAKE_INCLUDE_DIR=/path/to/mooncake/include "
            "MOONCAKE_LIB_DIR=/path/to/mooncake/lib "
            "python -m pip install -e . --no-build-isolation --verbose. "
            "If the extension is already built, check its shared-library "
            "dependencies and ABI compatibility. See "
            "https://docs.lmcache.ai/mp/l2_storage/mooncake_store.html"
        ) from e


class MooncakeStoreL2AdapterConfig(L2AdapterConfigBase):
    """Config for an L2 adapter backed by the native
    C++ Mooncake Store connector.

    The native connector uses replica counts for writes and forwards the
    remaining SDK settings to ``RealClient::setup_internal(ConfigDict)``.

    Fields:
        setup_config: SDK setup settings and optional write replica counts.
        num_workers: Shared worker thread count (default 4,
            must be > 0).  Used for any op whose lane key
            is not present in ``per_op_workers``.
        per_op_workers: Optional dict mapping lane keys
            (``"lookup"``, ``"retrieve"``, ``"store"``,
            ``"delete"``) to dedicated worker counts.  Ops
            not mentioned use the shared ``num_workers`` pool.
    """

    def __init__(
        self,
        setup_config: dict[str, str],
        num_workers: int = 4,
        per_op_workers: dict[str, int] | None = None,
    ):
        super().__init__()
        self.num_workers = L2AdapterConfigBase._validate_num_workers(num_workers)
        self.per_op_workers = L2AdapterConfigBase._validate_per_op_workers(
            per_op_workers
        )
        self.setup_config: dict[str, str] = dict(setup_config)

    @property
    def l1_requirements(self) -> L1Requirements:
        """Resolve the L1 requirements before allocating the pool."""
        return _load_mooncake_extension().get_l1_requirements(self.setup_config)

    def requires_single_l1_memory_region(self) -> bool:
        """Return whether Mooncake needs to preregister a single L1 region."""
        return self.l1_requirements.requires_registration

    def validate_l1_hugepages(self, use_hugepages: bool) -> None:
        """Raise ValueError if SSD-only placement lacks a hugepage-enabled L1."""
        if self.l1_requirements.requires_hugepages and not use_hugepages:
            raise ValueError("Mooncake SSD-only placement requires --l1-use-hugepages")

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "MooncakeStoreL2AdapterConfig":
        """Construct a config from a raw configuration dict.

        LMCache-only keys (``type``, ``num_workers``, ``eviction``,
        ``per_op_workers``, ``serde``) are consumed locally.  All other keys are
        passed to the native connector as string values.

        Args:
            d: Raw configuration dict (typically from JSON/CLI).

        Returns:
            A validated ``MooncakeStoreL2AdapterConfig``.

        Raises:
            ValueError: If worker settings are invalid.
        """
        num_workers = cast(int, d.get("num_workers", 4))  # validated in __init__

        per_op_workers = L2AdapterConfigBase._parse_per_op_workers_from_dict(d)
        # Everything except LMCache-only keys is
        # passed to the native connector as str values.
        setup: dict[str, str] = {}
        for k, v in d.items():
            if k in _LMCACHE_ONLY_KEYS:
                continue
            if v is not None:
                setup[k] = str(v)

        return cls(
            setup_config=setup,
            num_workers=num_workers,
            per_op_workers=per_op_workers,
        )

    @classmethod
    def help(cls) -> str:
        return (
            "Mooncake Store L2 adapter config.\n"
            "replica_num and nof_replica_num set memory and NVMe-oF replica counts "
            "per write (defaults: 1 and 0). Other SDK keys are forwarded to "
            "setup_internal(ConfigDict). SSD-only placement requires "
            "--l1-use-hugepages. RDMA or any NoF replicas require an L1 "
            "memory descriptor for preregistration.\n"
            "Refer to mooncake documentation for "
            "available setup keys.\n"
            "- num_workers (int): C++ worker threads "
            "(default 4, >0). Used for ops not in "
            "per_op_workers.\n"
            "- per_op_workers (dict[str, int]): Optional "
            "dict mapping lane keys to dedicated worker "
            "counts. Valid keys: lookup, retrieve, "
            "store, delete. Ops not mentioned use the "
            "shared num_workers pool."
        )


def _create_mooncake_store_l2_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: "L1MemoryDesc | None" = None,
) -> L2AdapterInterface:
    """Create a NativeConnectorL2Adapter backed by the
    C++ Mooncake Store connector.

    RDMA transport and NVMe-oF replicas both require a contiguous L1
    region that the native Mooncake client can preregister.

    Raises:
        RuntimeError: If the native C++ Mooncake extension
            is unavailable.
        ValueError: If L1 registration is required but
            ``l1_memory_desc`` is missing or invalid, or SSD-only placement
            is requested without a hugepage-enabled L1.
    """
    # First Party
    from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (  # noqa: E501
        NativeConnectorL2Adapter,
    )

    if not isinstance(config, MooncakeStoreL2AdapterConfig):
        raise ValueError(f"Expected MooncakeStoreL2AdapterConfig, got {type(config)}")
    extension = _load_mooncake_extension()
    l1_registration = extension.L1RegistrationConfig()
    requirements = config.l1_requirements
    if requirements.requires_registration:
        if l1_memory_desc is None:
            raise ValueError(
                "Mooncake requires L1 registration, but no L1 memory descriptor "
                "was provided; cannot create Mooncake Store L2 adapter."
            )
        elif l1_memory_desc.ptr == 0 or l1_memory_desc.size <= 0:
            raise ValueError(
                "Mooncake requires L1 registration, but the L1 memory descriptor "
                "is invalid (ptr=%d, size=%d); cannot create Mooncake Store L2 adapter."
                % (l1_memory_desc.ptr, l1_memory_desc.size)
            )
        else:
            config.validate_l1_hugepages(l1_memory_desc.use_hugepages)
            l1_registration.enabled = True
            l1_registration.base = l1_memory_desc.ptr
            l1_registration.size = l1_memory_desc.size

    native_client = extension.LMCacheMooncakeClient(
        config=config.setup_config,
        num_workers=config.num_workers,
        l1_registration=l1_registration,
        per_op_workers=config.per_op_workers,
    )
    logger.info(
        "Created Mooncake Store L2 adapter "
        "(workers=%d, per_op_workers=%s, preregister_l1_memory=%s)",
        config.num_workers,
        config.per_op_workers,
        l1_registration.enabled and l1_registration.size > 0,
    )
    tags = MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)
    if requirements.pad_buffers_to_alignment:
        alignment = native_client.nof_alignment
        if not alignment:
            logger.warning(
                "NoF namespace sector sizes unavailable; using full L1 slots. "
                "Ensure --l1-align-bytes is a multiple of every SSD sector size."
            )
        assert l1_memory_desc is not None
        if alignment and (
            l1_memory_desc.ptr % alignment
            or l1_memory_desc.align_bytes <= 0
            or l1_memory_desc.align_bytes % alignment
        ):
            native_client.close()
            raise ValueError(
                f"Mooncake NoF requires an L1 base and --l1-align-bytes "
                f"aligned to {alignment} bytes"
            )
        return NativeConnectorL2Adapter(
            native_client,
            tags,
            extra_status={"nof_sector_alignment": alignment},
            pad_buffers_to_alignment=True,
            store_alignment=alignment,
        )
    return NativeConnectorL2Adapter(native_client, tags)


# Self-register config type and adapter factory
register_l2_adapter_type("mooncake_store", MooncakeStoreL2AdapterConfig)
register_l2_adapter_factory("mooncake_store", _create_mooncake_store_l2_adapter)
