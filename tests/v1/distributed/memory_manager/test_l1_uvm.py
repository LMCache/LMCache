# SPDX-License-Identifier: Apache-2.0
"""Configuration and external registration of CPU-preferred managed DRAM."""

# Standard
from unittest.mock import patch
import json

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import (
    get_arg_parser,
    l1_exposes_single_memory_region,
    parse_args,
    parse_args_to_config,
)
from lmcache.v1.distributed.l1_manager.dram import DramL1Manager
from lmcache.v1.distributed.memory_manager import create_memory_allocator
from lmcache.v1.multiprocess.config import add_mp_server_args

_BASE = ["--eviction-policy", "LRU"]
_POOL = [*_BASE, "--l1-size-gb", "1"]
_TAGGED = {"type": "DRAM", "tag": "_default", "size_gb": 1, "use_uvm": True}


def test_uvm_cli_and_tagged_dram_select_private_eager_pool() -> None:
    """Both forms select UVM without requiring a HugeTLB reservation."""
    assert not parse_args(_POOL).l1_manager_config.memory_config.use_uvm
    for args in (
        [*_POOL, "--l1-use-uvm"],
        [*_BASE, "--l1-manager", json.dumps(_TAGGED)],
    ):
        memory = parse_args(args).l1_manager_config.memory_config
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
    parser = get_arg_parser()
    add_mp_server_args(parser)
    args = parser.parse_args(
        [*_BASE, "--l1-manager", json.dumps(_TAGGED), "--shm-name", "pool"]
    )
    with pytest.raises(ValueError, match="l1-use-uvm"):
        parse_args_to_config(args)


def test_late_shm_override_cannot_unlink_a_managed_pool() -> None:
    """Recheck mutable settings before any stale shared-memory cleanup."""
    memory = parse_args([*_POOL, "--l1-use-uvm"]).l1_manager_config.memory_config
    memory.shm_name = "pool"
    with (
        patch(
            "lmcache.v1.distributed.memory_manager.l1_memory_manager._unlink_stale_shm"
        ) as unlink,
        patch(
            "lmcache.v1.distributed.memory_manager.l1_memory_manager.MixedMemoryAllocator"
        ),
        pytest.raises(ValueError, match="l1-use-uvm"),
    ):
        create_memory_allocator(memory)
    unlink.assert_not_called()
