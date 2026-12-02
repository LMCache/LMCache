# SPDX-License-Identifier: Apache-2.0
"""Construct a scheduler connector with real initialization and mocked transport."""

# Standard
from types import SimpleNamespace
from typing import cast

# Third Party
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import KVCacheConfig
import pytest

# First Party
from lmcache.integration.vllm import lmcache_mp_connector as connector_module
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from lmcache.integration.vllm.vllm_multi_process_adapter import (
    LMCacheMPSchedulerAdapter,
)


def make_scheduler_connector(
    adapter: LMCacheMPSchedulerAdapter,
    block_size: int,
    *,
    extra_config: dict[str, object] | None = None,
    mamba_cache_mode: str = "none",
    kv_cache_config: KVCacheConfig | None = None,
    hash_block_size: int | None = None,
) -> LMCacheMPConnector:
    """Create a single-rank connector, replacing only its transport adapter.

    Args:
        adapter: Scheduler adapter or test double.
        block_size: Native token capacity per block.
        extra_config: Engine connector options.
        mamba_cache_mode: Engine cache policy for tests of recurrent lookup.
        kv_cache_config: Resolved native groups for hybrid geometry tests.
        hash_block_size: Native prefix hash granularity, when specified.

    Returns:
        Initialized scheduler connector with native configuration defaults.
    """
    config = cast(
        VllmConfig,
        SimpleNamespace(
            kv_transfer_config=KVTransferConfig(
                kv_connector="LMCacheMPConnector",
                kv_role="kv_both",
                kv_connector_extra_config=extra_config or {},
            ),
            cache_config=SimpleNamespace(
                enable_prefix_caching=True,
                block_size=block_size,
                mamba_cache_mode=mamba_cache_mode,
                hash_block_size=hash_block_size,
                prefix_match_unit=hash_block_size,
            ),
            parallel_config=SimpleNamespace(
                world_size=1,
                rank=0,
                tensor_parallel_size=1,
                pipeline_parallel_size=1,
                data_parallel_size=1,
                decode_context_parallel_size=1,
                prefill_context_parallel_size=1,
            ),
            model_config=SimpleNamespace(
                model="test-model", use_mla=False, is_hybrid=False
            ),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=block_size),
        ),
    )
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(
            connector_module, "LMCacheMPSchedulerAdapter", lambda **kwargs: adapter
        )
        return LMCacheMPConnector(config, KVConnectorRole.SCHEDULER, kv_cache_config)
