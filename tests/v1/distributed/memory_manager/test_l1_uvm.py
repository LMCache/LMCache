# SPDX-License-Identifier: Apache-2.0
"""Configuration and external registration of CPU-preferred managed DRAM."""

# Standard
from unittest.mock import patch
import json

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import (
    l1_exposes_single_memory_region,
    parse_args,
)
from lmcache.v1.distributed.l1_manager.dram import DramL1Manager
from lmcache.v1.mp_observability.config import ObservabilityConfig
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.server import run_cache_server

_BASE = ["--eviction-policy", "LRU"]
_POOL = [*_BASE, "--l1-size-gb", "1"]
_TAGGED = {"type": "DRAM", "tag": "_default", "size_gb": 1, "use_uvm": True}


def test_uvm_cli_and_tagged_dram_select_private_eager_pool() -> None:
    """Both forms select UVM without requiring a HugeTLB reservation."""
    tail = ["--unfull-chunk-l1-size-gb", "0.25"]
    assert not any(
        l1.memory_config.use_uvm for l1 in parse_args(_POOL + tail).l1_manager_configs
    )
    for args in (
        [*_POOL, "--l1-use-uvm"],
        [*_BASE, "--l1-manager", json.dumps(_TAGGED)],
    ):
        primary, unfull = parse_args(args + tail).l1_manager_configs
        for memory in (primary.memory_config, unfull.memory_config):
            assert memory.use_uvm
            assert not memory.use_lazy
            assert not memory.shm_name
            assert not memory.use_hugepages


@pytest.mark.parametrize(
    "flags",
    [
        ["--l1-use-hugepages"],
        ["--l1-devdax-path", "/dev/dax0.0"],
        ["--gds-l1-path", "/tmp/slab"],
        ["--l1-mlock"],
    ],
)
def test_uvm_rejects_conflicting_backing(flags: list[str]) -> None:
    """Reject incompatible policies before opening devices or checking huge pages."""
    with pytest.raises(ValueError, match="l1-use-uvm"):
        parse_args([*_POOL, "--l1-use-uvm", *flags])


@pytest.mark.parametrize("extra", [{"shm_name": "pool"}, {"use_lazy": True}])
def test_tagged_uvm_requires_private_eager_dram(extra: dict[str, object]) -> None:
    """Explicit SHM and lazy settings cannot silently override UVM."""
    with pytest.raises(ValueError, match="l1-use-uvm"):
        parse_args([*_BASE, "--l1-manager", json.dumps({**_TAGGED, **extra})])


def test_uvm_does_not_advertise_external_registration() -> None:
    """P2P validation and the L2 registration interface must agree."""
    config = parse_args([*_POOL, "--l1-use-uvm"])
    assert not l1_exposes_single_memory_region(config)
    with patch("lmcache.v1.distributed.l1_manager.dram.L1MemoryManager"):
        manager = DramL1Manager(config.l1_manager_config)
        try:
            assert manager.get_l1_memory_desc() is None
        finally:
            manager.close()


def test_tagged_uvm_rejects_server_shm_override() -> None:
    """An MP override must not turn a tagged managed arena into shared memory."""
    config = parse_args([*_BASE, "--l1-manager", json.dumps(_TAGGED)])
    mp = MPServerConfig(supported_transfer_mode="auto", shm_name="pool")
    with (
        patch("lmcache.v1.multiprocess.server.init_observability"),
        patch(
            "lmcache.v1.multiprocess.server.MPCacheServerContext",
            side_effect=AssertionError,
        ),
        pytest.raises(ValueError, match="l1-use-uvm"),
    ):
        run_cache_server(mp, config, ObservabilityConfig(), return_engine=True)
    assert not config.l1_manager_config.memory_config.shm_name
