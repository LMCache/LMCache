# SPDX-License-Identifier: Apache-2.0
"""Configure the Rust RawBlock connector for the native L2 adapter."""

# Future
from __future__ import annotations

# Standard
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
from lmcache.v1.distributed.l2_adapters.raw_block.key_codec import (
    decode_object_key,
    object_key_to_string,
)

logger = init_logger(__name__)

_LMCACHE_ONLY_KEYS = {
    "type",
    "shared",
    "persist_enabled",
    "eviction",
    "serde",
    "num_workers",
    "per_op_workers",
    "setup_config",
}


class RawBlockL2AdapterConfig(L2AdapterConfigBase):
    """RawBlock setup options and common L2 worker settings."""

    def __init__(
        self,
        setup_config: dict[str, object],
        num_workers: int | None = None,
        per_op_workers: dict[str, int] | None = None,
    ) -> None:
        super().__init__()
        self.setup_config = dict(setup_config)
        self.num_workers = (
            self._validate_num_workers(num_workers) if num_workers is not None else None
        )
        self.per_op_workers = self._validate_per_op_workers(per_op_workers)

    @classmethod
    def from_dict(cls, d: dict[str, object]) -> "RawBlockL2AdapterConfig":
        if not bool(d.get("persist_enabled", True)):
            raise ValueError("raw_block requires persist_enabled=true")
        setup = {
            key: value for key, value in d.items() if key not in _LMCACHE_ONLY_KEYS
        }
        nested = d.get("setup_config", {})
        if not isinstance(nested, dict):
            raise ValueError("setup_config must be a JSON object")
        if _LMCACHE_ONLY_KEYS.intersection(nested):
            raise ValueError("common L2 settings must be outside setup_config")
        if "num_workers" in d:
            num_workers = cls._validate_num_workers(d["num_workers"])
        else:
            num_workers = None
        return cls(
            setup | nested,
            num_workers,
            cls._parse_per_op_workers_from_dict(d),
        )

    @classmethod
    def help(cls) -> str:
        return (
            "raw_block L2 adapter config. RawBlock settings are forwarded to Rust "
            "as JSON. You can supply them in setup_config or use the existing "
            "flat form. setup_config takes precedence if both specify a key. "
            "See the RawBlock storage guide for backend settings.\n"
            "- num_workers (int): optional worker count for all operations\n"
            "- per_op_workers (dict[str, int]): optional worker counts for "
            "lookup, retrieve, store, and delete"
        )


def _visible_gpu_count() -> int:
    try:
        return max(0, torch_dev.device_count()) if torch_dev.is_available() else 0
    except Exception:
        logger.exception("RawBlock could not detect the local GPU count")
        return 0


class RawBlockL2Adapter(NativeConnectorL2Adapter):
    """Connect the existing RawBlock configuration directly to the Rust lib."""

    def __init__(
        self,
        config: RawBlockL2AdapterConfig,
        l1_memory_desc: L1MemoryDesc | None = None,
    ) -> None:
        # Third Party
        from lmcache_rust_raw_block_io import RawBlockConnector

        l1 = (
            None
            if l1_memory_desc is None
            else (
                l1_memory_desc.ptr,
                l1_memory_desc.stable_registration_size or 0,
                l1_memory_desc.align_bytes,
            )
        )
        native = RawBlockConnector(
            setup_config=json.dumps(config.setup_config),
            encode_key=object_key_to_string,
            decode_key=decode_object_key,
            l1=l1,
            gpu_count=_visible_gpu_count,
            num_workers=config.num_workers,
            per_op_workers=config.per_op_workers,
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
