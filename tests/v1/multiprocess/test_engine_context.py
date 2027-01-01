# SPDX-License-Identifier: Apache-2.0
"""Tests for MPCacheServerContext construction."""

# First Party
from lmcache.v1.common.json_utils import safe_asdict
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext


def test_context_leaves_the_callers_storage_config_serializable() -> None:
    """The context hands its layout registry's group-kind lookup to its own
    copy of the storage config. The caller's config, which runtime plugins
    and trace headers serialize, keeps no resolver and still serializes."""
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=1024 * 1024, use_lazy=False
            )
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )

    context = MPCacheServerContext(config)
    try:
        assert config.object_group_kind_resolver is None
        assert safe_asdict(config)["object_group_kind_resolver"] is None
    finally:
        context.close()
