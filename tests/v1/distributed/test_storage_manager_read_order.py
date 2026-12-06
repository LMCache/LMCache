# SPDX-License-Identifier: Apache-2.0
"""Read-order reservations at server startup and during adapter changes."""

# Standard
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Barrier
from unittest.mock import patch
import uuid

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import StorageManagerConfig, parse_args
from lmcache.v1.distributed.internal_api import L1MemoryDesc
from lmcache.v1.distributed.l2_adapters import create_l2_adapter
from lmcache.v1.distributed.l2_adapters.base import L2AdapterInterface
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    L2AdaptersConfig,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.storage_controllers.prefetch_policy import (
    DefaultPrefetchPolicy,
    register_prefetch_policy,
)
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.mp_observability.config import ObservabilityConfig
from lmcache.v1.multiprocess.config import MPServerConfig, P2PConfig
from lmcache.v1.multiprocess.server import run_cache_server


@pytest.fixture
def config() -> StorageManagerConfig:
    return parse_args(
        ["--l1-size-gb", "0.01", "--no-l1-use-lazy", "--eviction-policy", "noop"]
    )


def _adapter(order: int) -> MockL2AdapterConfig:
    adapter = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10)
    adapter.read_order = order
    return adapter


def test_peer_order_is_reserved_before_discovery(config: StorageManagerConfig) -> None:
    with closing(StorageManager(replace(config, p2p_read_order=3))) as manager:
        with pytest.raises(ValueError, match="Duplicate read_order 3"):
            manager.add_l2_adapter(_adapter(3))
        assert manager.l2_adapters() == []
        index = manager.add_l2_adapter(_adapter(2))
        assert [d.index for d, _ in manager.l2_adapters()] == [index]


def test_concurrent_adds_claim_one_order_and_removal_releases_it(
    config: StorageManagerConfig,
) -> None:
    with closing(StorageManager(config)) as manager:
        barrier = Barrier(2)

        def add() -> int | str:
            barrier.wait(timeout=5)
            try:
                return manager.add_l2_adapter(_adapter(2))
            except ValueError as exc:
                return str(exc)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(add) for _ in range(2)]
            outcomes = [f.result(timeout=10) for f in futures]
        [(descriptor, _)] = manager.l2_adapters()
        assert descriptor.index in outcomes
        assert any(
            isinstance(result, str) and "Duplicate read_order 2" in result
            for result in outcomes
        )
        manager.delete_l2_adapter(descriptor.index)
        new_index = manager.add_l2_adapter(_adapter(2))
        assert [d.index for d, _ in manager.l2_adapters()] == [new_index]


def test_runtime_order_cannot_duplicate_startup_adapter(
    config: StorageManagerConfig,
) -> None:
    configured = replace(config, l2_adapter_config=L2AdaptersConfig([_adapter(5)]))
    with closing(StorageManager(configured)) as manager:
        [(original, _)] = manager.l2_adapters()
        with pytest.raises(ValueError, match="Duplicate read_order 5"):
            manager.add_l2_adapter(_adapter(5))
        assert [d.index for d, _ in manager.l2_adapters()] == [original.index]


def test_discovery_cannot_bypass_explicit_orders(config: StorageManagerConfig) -> None:
    peer = P2PL2AdapterConfig("peer:8500", "peer:8501")
    peer.read_order = 3
    with closing(StorageManager(replace(config, p2p_read_order=3))) as manager:
        for invalid in (peer, MockL2AdapterConfig(0.01, 10)):
            with pytest.raises(ValueError, match="inherit"):
                manager.add_l2_adapter(invalid, discovered_peer=True)
        assert manager.l2_adapters() == []


def test_startup_validates_the_final_adapter_list(config: StorageManagerConfig) -> None:
    config.l2_adapter_config.adapters.extend([_adapter(4), _adapter(4)])
    with pytest.raises(ValueError, match="Duplicate read_order 4"):
        with closing(StorageManager(config)):
            pass


def test_reusing_config_cannot_change_a_registered_order(
    config: StorageManagerConfig,
) -> None:
    adapter = _adapter(2)
    with closing(StorageManager(config)) as manager:
        manager.add_l2_adapter(adapter)
        adapter.read_order = 5
        with pytest.raises(ValueError, match="Duplicate read_order 2"):
            manager.add_l2_adapter(_adapter(2))
        manager.add_l2_adapter(adapter)
        with pytest.raises(ValueError, match="Duplicate read_order 5"):
            manager.add_l2_adapter(_adapter(5))


@pytest.mark.parametrize("at_startup", [True, False], ids=["startup", "runtime"])
def test_read_order_is_fixed_before_backend_construction(
    config: StorageManagerConfig, at_startup: bool
) -> None:
    """An edit during construction cannot reclaim another adapter's order."""
    first, second = _adapter(1), _adapter(2)
    config.l2_adapter_config.adapters = [first, second] if at_startup else [first]

    def build(
        cfg: L2AdapterConfigBase, memory: L1MemoryDesc | None
    ) -> L2AdapterInterface:
        if at_startup or cfg.read_order == 2:
            second.read_order = 1
        return create_l2_adapter(cfg, memory)

    with (
        patch("lmcache.v1.distributed.storage_manager.create_l2_adapter", build),
        closing(StorageManager(config)) as manager,
    ):
        if not at_startup:
            manager.add_l2_adapter(second)
        assert [desc.read_order for desc, _ in manager.l2_adapters()] == [1, 2]
        with pytest.raises(ValueError, match="Duplicate read_order 2"):
            manager.add_l2_adapter(_adapter(2))


def test_external_policy_rejects_runtime_order(config: StorageManagerConfig) -> None:
    name = f"external-{uuid.uuid4().hex}"
    register_prefetch_policy(name, DefaultPrefetchPolicy)
    with closing(StorageManager(replace(config, prefetch_policy=name))) as manager:
        with pytest.raises(ValueError, match=f"External prefetch policy {name!r}"):
            manager.add_l2_adapter(_adapter(2))
        assert manager.l2_adapters() == []
        index = manager.add_l2_adapter(MockL2AdapterConfig(0.01, 10))
        assert [d.index for d, _ in manager.l2_adapters()] == [index]


@pytest.mark.parametrize(
    "external_policy", [False, True], ids=["storage-conflict", "external-policy"]
)
def test_server_validates_peer_order_before_startup(
    config: StorageManagerConfig, external_policy: bool
) -> None:
    if external_policy:
        name = f"external-{uuid.uuid4().hex}"
        register_prefetch_policy(name, DefaultPrefetchPolicy)
        config = replace(config, prefetch_policy=name)
        error = f"External prefetch policy {name!r}"
    else:
        config = replace(config, l2_adapter_config=L2AdaptersConfig([_adapter(2)]))
        error = "Duplicate read_order 2"

    with patch(
        "lmcache.v1.multiprocess.server.init_observability",
        side_effect=AssertionError("unexpected server startup"),
    ):
        with pytest.raises(ValueError, match=error):
            run_cache_server(
                MPServerConfig(
                    p2p_config=P2PConfig(advertise_url="localhost:8500", read_order=2)
                ),
                config,
                ObservabilityConfig(),
                return_engine=True,
            )
