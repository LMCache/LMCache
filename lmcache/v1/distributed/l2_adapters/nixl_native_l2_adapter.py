# SPDX-License-Identifier: Apache-2.0
"""Configuration and factory for the native NIXL L2 adapter."""

# Future
from __future__ import annotations

# Standard
from typing import TYPE_CHECKING, Any
import re

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.internal_api import L1MemoryDesc

# First Party
from lmcache.v1.common.logging import init_logger
from lmcache.v1.distributed.api import MemoryResidency, MemorySegment, MemoryTags
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory

logger = init_logger(__name__)

_BACKEND_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]*$")
# The lmcache_nixl Python API this adapter is written against. It must equal the
# module's API_VERSION (csrc/storage_backends/nixl/pybind.cpp); bump both
# together.
NIXL_CONNECTOR_API_VERSION = 1
# lmcache-nixl is published only at release versions, at lmcache's version.
_INSTALL_HINT = (
    'on a release, install it with `pip install "lmcache[nixl]==<lmcache version>"`'
)
# GDS backends still load through the host L1 buffers, so they are plain
# local storage like POSIX.
_LOCAL_BACKENDS = ("GDS", "GDS_MT", "POSIX")


def nixl_backend_memory_tags(backend: str, shared: bool) -> MemoryTags:
    """Return the memory tags of a NIXL storage backend.

    Args:
        backend: NIXL backend plugin name, such as ``POSIX`` or ``GDS``.
        shared: Whether the adapter mounts a domain shared with other hosts.

    Returns:
        ``(STORAGE, LOCAL)`` for an unshared GDS or POSIX backend, and
        ``(STORAGE, REMOTE)`` otherwise.
    """
    if shared or backend not in _LOCAL_BACKENDS:
        return MemoryTags(MemorySegment.STORAGE, MemoryResidency.REMOTE)
    return MemoryTags(MemorySegment.STORAGE, MemoryResidency.LOCAL)


def nixl_backend_params(backend: str, backend_params: dict[str, str]) -> dict[str, str]:
    """Return the parameters a NIXL adapter creates its backend with.

    HF3FS zero-copy registration (``mem_config`` ``dram_zc``, or ``auto``
    when zero-copy succeeds) copies the registered range into a new
    shared-memory file and maps that file over the range with ``MAP_FIXED``.
    The L1 arena is already in use when an adapter registers it, and whatever
    holds its old pages keeps using them: the GPU on hosts where it does not
    translate host addresses through the CPU page tables (x86 servers with
    PCIe GPUs) and for ``cudaHostAlloc`` L1, another process that maps a
    shared-memory L1 in engine-driven mode, and an earlier NIXL registration
    of the same arena (one per ``nixl_native`` worker). Their data and the
    data 3FS stores then diverge while every transfer reports success. HF3FS
    therefore always registers L1 with ``mem_config`` ``dram``, which copies
    through the plugin's own buffer.

    Args:
        backend: NIXL backend plugin name.
        backend_params: Parameters forwarded to the NIXL backend.

    Returns:
        A copy of ``backend_params``. For ``HF3FS``, an unset or ``auto``
        ``mem_config`` becomes ``dram``.

    Raises:
        ValueError: If ``backend`` is ``HF3FS`` and ``mem_config`` is
            ``dram_zc``.
    """
    params = dict(backend_params)
    if backend != "HF3FS":
        return params
    mem_config = params.get("mem_config")
    if mem_config == "dram_zc":
        raise ValueError(
            "HF3FS mem_config 'dram_zc' is not supported: zero-copy "
            "registration maps a new shared-memory file over the L1 arena, "
            "which CUDA or another process already uses"
        )
    if mem_config == "auto":
        logger.warning(
            "Using HF3FS mem_config 'dram' instead of 'auto': zero-copy "
            "registration would map a new shared-memory file over the L1 arena"
        )
    if mem_config in (None, "auto"):
        params["mem_config"] = "dram"
    return params


def load_nixl_client_class() -> type:
    """Import ``LMCacheNixlClient`` from the native NIXL connector.

    Returns:
        The client class from the source build (``lmcache.lmcache_nixl``) or,
        failing that, from the ``lmcache-nixl`` wheel (``lmcache_nixl``).

    Raises:
        RuntimeError: If neither module loads, or if the ``lmcache-nixl``
            wheel's ``API_VERSION`` differs from
            ``NIXL_CONNECTOR_API_VERSION``; the message says how to install the
            matching connector.
    """
    # A source build (BUILD_WITH_NIXL=1) has lmcache.lmcache_nixl, linked to
    # its NIXL SDK through a RUNPATH. The lmcache-nixl wheel's lmcache_nixl has
    # no RUNPATH: it links libnixl by SONAME, so import nixl first, which loads
    # the libnixl matching torch's CUDA, and the loader reuses that copy.
    try:
        # First Party
        from lmcache.lmcache_nixl import LMCacheNixlClient
    except ImportError as exc:
        source_error = exc
    else:
        return LMCacheNixlClient

    try:
        # Third Party
        import nixl  # noqa: F401

        # isort: split
        # Third Party
        import lmcache_nixl
    except ImportError as exc:
        raise RuntimeError(
            f"nixl_native requires LMCache's NIXL connector: {_INSTALL_HINT}; "
            "otherwise build LMCache from source with BUILD_WITH_NIXL=1, "
            "NIXL_INCLUDE_DIR, and NIXL_LIBRARY_DIR set. Importing "
            "lmcache.lmcache_nixl failed "
            f"with: {source_error}; importing nixl and lmcache_nixl failed "
            f"with: {exc}"
        ) from exc
    # lmcache-nixl is a separate package, and the extra's pin applies only when
    # [nixl] is requested, so it can be older or newer than this lmcache.
    api_version = getattr(lmcache_nixl, "API_VERSION", None)
    if api_version != NIXL_CONNECTOR_API_VERSION:
        raise RuntimeError(
            f"lmcache_nixl provides connector API {api_version}, but this "
            f"lmcache needs {NIXL_CONNECTOR_API_VERSION}. Install the matching "
            f"connector: {_INSTALL_HINT}; otherwise rebuild lmcache-nixl from "
            "this LMCache checkout (csrc/storage_backends/nixl)."
        )
    return lmcache_nixl.LMCacheNixlClient


class NixlNativeL2AdapterConfig(L2AdapterConfigBase):
    """Configure the built-in native NIXL connector.

    Args:
        backend: NIXL backend plugin name, such as ``POSIX`` or ``OBJ``.
        backend_params: String-to-string parameters forwarded to NIXL. For
            ``HF3FS``, see :func:`nixl_backend_params`.
        num_workers: Number of native connector workers and NIXL agents.
        max_capacity_gb: Capacity used for L2 accounting. Zero disables the
            capacity limit.

    Raises:
        ValueError: If ``backend`` is ``HF3FS`` and ``mem_config`` is
            ``dram_zc``.
    """

    def __init__(
        self,
        backend: str,
        backend_params: dict[str, str],
        num_workers: int = 4,
        max_capacity_gb: float = 0,
    ) -> None:
        self.backend = backend
        self.backend_params = nixl_backend_params(backend, backend_params)
        self.num_workers = num_workers
        self.max_capacity_gb = max_capacity_gb

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "NixlNativeL2AdapterConfig":
        """Parse and validate a ``nixl_native`` JSON object.

        Args:
            d: Adapter configuration mapping.

        Returns:
            A validated native NIXL configuration.

        Raises:
            ValueError: If a generic or storage-specific field is invalid, or
                if ``backend`` is ``HF3FS`` and ``mem_config`` is ``dram_zc``.
        """
        backend = d.get("backend")
        if not isinstance(backend, str) or not _BACKEND_PATTERN.fullmatch(backend):
            raise ValueError(
                "backend must be an uppercase NIXL plugin identifier "
                "(for example 'POSIX' or 'OBJ')"
            )

        if "storage_type" in d:
            raise ValueError(
                "storage_type is not configurable; the NIXL backend's "
                "FILE_SEG or OBJ_SEG capability selects the storage strategy"
            )

        raw_params = d.get("backend_params", {})
        if not isinstance(raw_params, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in raw_params.items()
        ):
            raise ValueError("backend_params must be a dict of string key-value pairs")
        backend_params = dict(raw_params)

        num_workers = d.get("num_workers", 4)
        if isinstance(num_workers, bool) or not isinstance(num_workers, int):
            raise ValueError("num_workers must be a positive integer")
        if num_workers <= 0:
            raise ValueError("num_workers must be a positive integer")

        max_capacity_gb = d.get("max_capacity_gb", 0)
        if (
            isinstance(max_capacity_gb, bool)
            or not isinstance(max_capacity_gb, (int, float))
            or max_capacity_gb < 0
        ):
            raise ValueError("max_capacity_gb must be a non-negative number")

        return cls(
            backend=backend,
            backend_params=backend_params,
            num_workers=num_workers,
            max_capacity_gb=float(max_capacity_gb),
        )

    @classmethod
    def help(cls) -> str:
        """Return command-line help for the adapter configuration."""
        return (
            "Native NIXL L2 adapter fields:\n"
            "- backend (str): uppercase NIXL plugin name (required)\n"
            "- backend_params (dict[str, str]): parameters forwarded to NIXL; "
            "FILE_SEG backends require file_path and accept use_direct_io\n"
            "- num_workers (int): worker/agent count (default 4, >0)\n"
            "- max_capacity_gb (float): accounting capacity (default 0)"
        )


def _create_nixl_native_l2_adapter(
    config: L2AdapterConfigBase,
    l1_memory_desc: "L1MemoryDesc | None" = None,
) -> L2AdapterInterface:
    """Create a native NIXL adapter and register the complete L1 arena.

    Args:
        config: Validated :class:`NixlNativeL2AdapterConfig`.
        l1_memory_desc: Base address, size, and alignment of the L1 arena.

    Returns:
        The native connector wrapped as an L2 adapter.

    Raises:
        ValueError: If the L1 descriptor is invalid or configured eviction is
            unsupported by the inferred storage strategy.
        RuntimeError: If the optional C++ extension is unavailable.
    """
    if l1_memory_desc is None:
        raise ValueError("nixl_native requires an L1MemoryDesc")
    if l1_memory_desc.ptr <= 0 or l1_memory_desc.size <= 0:
        raise ValueError("nixl_native requires a non-empty L1 memory arena")
    if l1_memory_desc.align_bytes <= 0:
        raise ValueError("nixl_native requires a positive L1 alignment")

    client_class = load_nixl_client_class()

    # First Party
    from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
        NativeConnectorL2Adapter,
    )

    if not isinstance(config, NixlNativeL2AdapterConfig):
        raise TypeError("config must be NixlNativeL2AdapterConfig")
    native_client = client_class(
        backend=config.backend,
        backend_params=config.backend_params,
        num_workers=config.num_workers,
        l1_base=l1_memory_desc.ptr,
        l1_size=l1_memory_desc.size,
        l1_alignment=l1_memory_desc.align_bytes,
    )
    try:
        if config.eviction_config is not None and not native_client.supports_delete:
            raise ValueError(
                f"{native_client.storage_type} storage does not support eviction"
            )
        # Pad transfers to the L1 alignment exactly when direct I/O is in
        # effect (FILE storage with use_direct_io="true"): unaligned chunk
        # sizes would otherwise fail validate_direct_io() at transfer time.
        # OBJ storage never pads — use_direct_io is meaningless there.
        pad_buffers_to_alignment = bool(native_client.supports_direct_io)
        status: dict[str, Any] = {
            "backend": config.backend,
            "storage_type": native_client.storage_type,
            "num_workers": config.num_workers,
            "supports_query": native_client.supports_query,
            "supports_delete": native_client.supports_delete,
            "supports_direct_io": native_client.supports_direct_io,
            "atomic_publication": native_client.atomic_publication,
            "pad_buffers_to_alignment": pad_buffers_to_alignment,
        }
        if native_client.storage_type == "FILE":
            status["file_path"] = config.backend_params["file_path"]
            status["use_direct_io"] = native_client.supports_direct_io
    except Exception:
        native_client.close()
        raise
    logger.info(
        "Created native NIXL adapter (backend=%s, storage_type=%s, workers=%d, "
        "pad_buffers_to_alignment=%s)",
        config.backend,
        native_client.storage_type,
        config.num_workers,
        pad_buffers_to_alignment,
    )
    return NativeConnectorL2Adapter(
        native_client,
        nixl_backend_memory_tags(config.backend, config.shared),
        max_capacity_gb=config.max_capacity_gb,
        type_name="nixl_native",
        extra_status=status,
        pad_buffers_to_alignment=pad_buffers_to_alignment,
    )


register_l2_adapter_type("nixl_native", NixlNativeL2AdapterConfig)
register_l2_adapter_factory("nixl_native", _create_nixl_native_l2_adapter)
