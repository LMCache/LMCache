# SPDX-License-Identifier: Apache-2.0
"""Configuration and registration for the native RawBlock L2 adapter."""

# Future
from __future__ import annotations

# First Party
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    register_l2_adapter_type,
)
from lmcache.v1.distributed.l2_adapters.factory import register_l2_adapter_factory
from lmcache.v1.distributed.l2_adapters.native_connector_l2_adapter import (
    NativeConnectorL2Adapter,
)
from lmcache.v1.distributed.l2_adapters.raw_block.connector import RawBlockConnector
from lmcache.v1.distributed.l2_adapters.raw_block_l2_adapter import (
    RawBlockL2AdapterConfig,
)


class RawBlockNativeL2AdapterConfig(RawBlockL2AdapterConfig):
    """RawBlock configuration for the native adapter."""


def create_raw_block_native_l2_adapter(
    config: L2AdapterConfigBase, l1_memory_desc: L1MemoryDesc | None = None
) -> NativeConnectorL2Adapter:
    """Create a native adapter backed by the RawBlock connector."""
    if not isinstance(config, RawBlockL2AdapterConfig):
        raise ValueError(f"Expected RawBlockL2AdapterConfig, got {type(config)}")
    connector = RawBlockConnector(config, l1_memory_desc)
    try:
        return NativeConnectorL2Adapter(
            connector,
            connector.get_memory_tags(),
            type_name="RawBlockL2Adapter",
            connector_owns_state=True,
        )
    except Exception:
        connector.close()
        raise


register_l2_adapter_type("raw_block_native", RawBlockNativeL2AdapterConfig)
register_l2_adapter_factory("raw_block_native", create_raw_block_native_l2_adapter)
