# SPDX-License-Identifier: Apache-2.0
"""PCP object folding, keying and topology validation; no live server required."""

# Standard
from dataclasses import dataclass
from types import SimpleNamespace
import importlib.util

# Third Party
import pytest
import torch

# First Party
from lmcache.integration.vllm.kv_cache_groups import (
    create_engine_group_infos_from_vllm,
    tokens_per_group_block,
)
from lmcache.integration.vllm.vllm_multi_process_adapter import ParallelStrategy
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.group_view import is_kv_writer
from lmcache.v1.distributed.api import _lookup_kv_ranks, get_kv_worker_ids

requires_vllm = pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None, reason="requires vLLM"
)


@dataclass
class MLAAttentionSpec:
    block_size: int = 64
    max_tp_shards: int = 1


def _config(tp=4, pcp=2, dcp=8, interleave=1):
    return SimpleNamespace(
        model_config=SimpleNamespace(model="test-model"),
        cache_config=SimpleNamespace(block_size=64),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=tp,
            prefill_context_parallel_size=pcp,
            decode_context_parallel_size=dcp,
            pipeline_parallel_size=1,
            world_size=tp * pcp,
            rank=0,
            cp_kv_cache_interleave_size=interleave,
        ),
    )


def _groups():
    return SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(
                layer_names=[name],
                kv_cache_specs={name: MLAAttentionSpec()},
                distinct_specs=[MLAAttentionSpec()],
                manager_config=SimpleNamespace(
                    manager_cls=object, params=SimpleNamespace()
                ),
                prefix_cacheable=True,
                block_size=64,
                dcp_sharded=sharded,
            )
            for name, sharded in (("main", True), ("draft", False))
        ]
    )


def _caches():
    return {
        name: torch.zeros(2, 64, 128, dtype=torch.bfloat16)
        for name in ("main", "draft")
    }


def _writers(infos, world_size):
    return [rank for rank in range(world_size) if is_kv_writer(infos, rank)]


# (tp, pcp, dcp) -> expected (tp_replicas, dcp_shards) for a TP-replicated group.
# vLLM orders PCP ranks as ``pcp_idx * tp + tp_idx``.
_GEOMETRIES = [
    # DCP spans the whole TP x PCP block: every rank owns a distinct shard.
    pytest.param(4, 2, 8, (1, 1), id="dcp-spans-world"),
    pytest.param(1, 8, 8, (1, 1), id="dcp-spans-world-tp1"),
    # DCP spans the PCP axis: only one partition's TP ranks share bytes.
    pytest.param(2, 4, 4, (2, 1), id="dcp-spans-pcp"),
    pytest.param(4, 2, 2, (4, 1), id="dcp-spans-pcp-tp4"),
    # PCP-only replicates the KV cache: one object for the whole world.
    pytest.param(4, 2, 1, (8, 1), id="pcp-only"),
    pytest.param(1, 8, 1, (8, 1), id="pcp-only-tp1"),
]


@pytest.mark.parametrize("tp,pcp,dcp,geometry", _GEOMETRIES)
def test_pcp_groups_fold_tp_inside_a_partition(tp, pcp, dcp, geometry):
    world_size = tp * pcp
    config = _groups()
    infos = create_engine_group_infos_from_vllm(
        config,
        _caches(),
        dcp_size=dcp,
        kv_tp_size=tp,
        pcp_size=pcp,
    )
    # Token coverage still follows the DCP layout.
    assert [info.tokens_per_block for info in infos] == [64 * dcp, 64]
    assert [tokens_per_group_block(group, dcp) for group in config.kv_cache_groups] == [
        64 * dcp,
        64,
    ]
    # Both groups are TP-replicated MLA, so both get the same folding.
    assert [(info.tp_replicas, info.dcp_shards) for info in infos] == [
        geometry,
        geometry,
    ]
    tp_replicas, dcp_shards = geometry
    writers = _writers(infos, world_size)
    assert writers == [
        rank for rank in range(world_size) if rank % tp_replicas < dcp_shards
    ]
    assert get_kv_worker_ids(world_size, tp_replicas, dcp_shards) == writers


@pytest.mark.parametrize("tp,pcp,dcp,geometry", _GEOMETRIES)
def test_lookup_addresses_one_key_per_writer(tp, pcp, dcp, geometry):
    world_size = tp * pcp
    tp_replicas, dcp_shards = geometry
    key = IPCCacheServerKey.from_token_ids("test-model", world_size, None, [1, 2, 3])
    lookup_ranks = _lookup_kv_ranks(key, tp_replicas, dcp_shards)
    assert len(lookup_ranks) == world_size // tp_replicas * dcp_shards
    assert len(set(lookup_ranks)) == len(lookup_ranks)
    # Every rank resolves its own shard to one of the looked-up keys.
    for rank in range(world_size):
        worker_key = IPCCacheServerKey.from_token_ids(
            "test-model", world_size, rank, [1, 2, 3]
        )
        resolved = _lookup_kv_ranks(worker_key, tp_replicas, dcp_shards)
        assert len(resolved) == 1
        assert resolved[0] in lookup_ranks


@pytest.mark.parametrize("tp,pcp", [(4, 2), (2, 4), (1, 8)])
def test_physical_rank_strategy_covers_the_pcp_world(tp, pcp):
    world_size = tp * pcp
    strategies = [
        ParallelStrategy(world_size, rank, tp, 1, 1, 1, pcp)
        for rank in range(world_size)
    ]
    assert all(strategy.pcp_size == pcp for strategy in strategies)
    assert all(strategy.kv_world_size == world_size for strategy in strategies)
    assert [strategy.kv_worker_id for strategy in strategies] == list(range(world_size))


def test_without_pcp_replication_behavior_is_unchanged():
    caches = {"main": torch.zeros(2, 64, 128, dtype=torch.bfloat16)}
    config = SimpleNamespace(kv_cache_groups=[_groups().kv_cache_groups[0]])
    infos = create_engine_group_infos_from_vllm(
        config, caches, dcp_size=2, kv_tp_size=8
    )
    assert [(info.tp_replicas, info.dcp_shards) for info in infos] == [(8, 2)]
    assert get_kv_worker_ids(8, 8, 2) == [0, 1]


@requires_vllm
@pytest.mark.parametrize("tp,pcp,dcp", [(4, 2, 8), (1, 8, 8), (1, 8, 1), (4, 2, 2)])
def test_supported_topologies_build_pcp_strategy(tp, pcp, dcp):
    # First Party
    from lmcache.integration.vllm.lmcache_mp_connector import (
        build_parallel_strategy_from_vllm_config,
        validate_dcp_support,
    )

    config = _config(tp, pcp, dcp)
    validate_dcp_support(config, 1, _groups())
    strategy = build_parallel_strategy_from_vllm_config(config, 1)
    assert strategy.pcp_size == pcp
    assert strategy.dcp_size == dcp
    assert strategy.kv_world_size == tp * pcp


@requires_vllm
def test_lmcache_does_not_recheck_the_vllm_dcp_set():
    """vLLM's ParallelConfig already rejects DCP not in {1, PCP, TP * PCP}."""
    # First Party
    from lmcache.integration.vllm.lmcache_mp_connector import validate_dcp_support

    validate_dcp_support(_config(tp=4, pcp=2, dcp=4), 1, _groups())


@requires_vllm
@pytest.mark.parametrize(
    "field,value",
    [
        ("pipeline_parallel_size", 2),
        ("cp_kv_cache_interleave_size", 3),
        ("cp_kv_cache_interleave_size", 0),
    ],
)
def test_invalid_topologies_and_layouts_fail_closed(field, value):
    # First Party
    from lmcache.integration.vllm.lmcache_mp_connector import validate_dcp_support

    config = _config()
    setattr(config.parallel_config, field, value)
    with pytest.raises(ValueError):
        validate_dcp_support(config, 1, _groups())


@requires_vllm
def test_pcp_multiple_servers_are_not_advertised_as_supported():
    # First Party
    from lmcache.integration.vllm.lmcache_mp_connector import validate_dcp_support

    with pytest.raises(ValueError, match="one LMCache server"):
        validate_dcp_support(_config(), 2, _groups())


@requires_vllm
def test_namespaces_separate_topology_and_interleave():
    # First Party
    from lmcache.integration.vllm.lmcache_mp_connector import (
        get_dcp_decorated_model_name,
    )

    configs = [_config(), _config(1, 8), _config(interleave=2), _config(dcp=1)]
    names = [get_dcp_decorated_model_name(config) for config in configs]
    assert len(set(names)) == len(names)
    assert all("::cp-local:" in name for name in names)
    assert get_dcp_decorated_model_name(_config(8, 1, 1)) == "test-model"
    assert get_dcp_decorated_model_name(_config(8, 1, 2)) == "test-model"
