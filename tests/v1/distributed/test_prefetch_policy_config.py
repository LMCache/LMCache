# SPDX-License-Identifier: Apache-2.0

"""Tests for the L2 prefetch policy command line options."""

# Standard
from unittest.mock import patch
import argparse
import json
import logging
import uuid

# Third Party
import pytest

# First Party
from lmcache.v1.distributed import config
from lmcache.v1.distributed.config import parse_args
from lmcache.v1.distributed.l2_adapters.fault_inject_l2_adapter import (
    FaultInjectL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import FSL2AdapterConfig
from lmcache.v1.distributed.l2_adapters.mooncake_store_l2_adapter import (
    MooncakeStoreL2AdapterConfig,
)
from lmcache.v1.distributed.storage_controllers import prefetch_policy
from lmcache.v1.multiprocess.config import (
    P2PConfig,
    add_p2p_args,
    parse_args_to_p2p_config,
)

_BUFFER_ONLY = ["--eviction-policy", "noop", "--l2-store-policy", "skip_l1"]


def _config_warnings(args: list[str]) -> list[str]:
    """Parse ``args`` and return the warnings the config module logs."""
    config_logger = logging.getLogger(config.__name__)
    with patch.object(config_logger, "warning") as warning:
        parse_args(["--l1-size-gb", "1"] + args)
    return [c.args[0] for c in warning.call_args_list]


@pytest.mark.parametrize(("policy", "warns"), [("retain", True), ("default", False)])
def test_retain_logs_a_deprecation_warning(policy, warns):
    """``retain`` is still accepted, with a deprecation warning."""
    messages = _config_warnings(
        ["--eviction-policy", "LRU", "--l2-prefetch-policy", policy]
    )
    assert any("deprecated" in m for m in messages) is warns


@pytest.mark.parametrize(
    ("args", "warns"),
    [
        (_BUFFER_ONLY, True),
        (_BUFFER_ONLY + ["--l2-prefetch-policy", "retain"], True),
        (_BUFFER_ONLY + ["--l2-prefetch-policy", "skip_l1"], False),
        (["--eviction-policy", "LRU", "--l2-store-policy", "skip_l1"], False),
        (["--eviction-policy", "noop"], False),
    ],
)
def test_buffer_only_mode_warns_unless_prefetch_policy_is_skip_l1(args, warns):
    """With store policy ``skip_l1`` and noop eviction, a prefetch policy that
    keeps loaded keys in L1 logs a warning; nothing else does."""
    messages = _config_warnings(args)
    assert any("skip_l1" in m for m in messages) is warns


@pytest.mark.parametrize(
    "l1_args",
    [
        ["--l1-size-gb", "1"],
        ["--l1-manager", '{"type":"DRAM","size_gb":1,"tag":"test"}'],
    ],
)
@pytest.mark.parametrize("policy", ["default", "skip_l1", "retain"])
def test_static_adapter_read_order(l1_args: list[str], policy: str) -> None:
    cfg = parse_args(
        [
            *l1_args,
            "--l2-prefetch-policy",
            policy,
            "--eviction-policy",
            "LRU",
            "--l2-adapter",
            '{"type":"fs","base_path":"/ssd","read_order":2}',
            "--l2-adapter",
            '{"type":"fs","base_path":"/mnt/shared"}',
        ]
    )
    assert [a.read_order for a in cfg.l2_adapter_config.adapters] == [2, -1]


@pytest.mark.parametrize("invalid", [-1, 0, -2, False, True, 1.5, "2", None])
def test_invalid_static_read_order(invalid: object) -> None:
    spec = {"type": "fs", "base_path": "/cache", "read_order": invalid}
    with pytest.raises(ValueError, match="read_order"):
        parse_args(
            [
                "--l1-size-gb",
                "1",
                "--eviction-policy",
                "LRU",
                "--l2-adapter",
                json.dumps(spec),
            ]
        )


@pytest.mark.parametrize(
    "duplicate",
    [
        '{"type":"fs","base_path":"/other","read_order":2}',
        '{"type":"mooncake_store","read_order":2}',
    ],
    ids=["same-backend", "different-backend"],
)
def test_explicit_adapter_orders_must_be_distinct(duplicate: str) -> None:
    """An explicit order is unique across all adapter types."""
    options = ["--l1-size-gb", "1", "--eviction-policy", "LRU"]
    for path, order in (
        ("/ssd", 2),
        ("/cache-a", None),
        ("/cache-b", None),
        ("/shared", 5),
    ):
        spec: dict[str, object] = {"type": "fs", "base_path": path}
        if order is not None:
            spec["read_order"] = order
        options.extend(["--l2-adapter", json.dumps(spec)])
    assert [a.read_order for a in parse_args(options).l2_adapter_config.adapters] == [
        2,
        -1,
        -1,
        5,
    ]
    with pytest.raises(ValueError, match="Duplicate read_order 2"):
        parse_args([*options, "--l2-adapter", duplicate])


def test_python_adapter_read_order() -> None:
    adapter = FSL2AdapterConfig(base_path="/ssd")
    assert adapter.read_order == -1
    adapter.read_order = 3
    with pytest.raises(ValueError, match="read_order"):
        adapter.read_order = -1
    assert adapter.read_order == 3


def test_mooncake_read_order_stays_local() -> None:
    cfg = parse_args(
        [
            "--l1-size-gb",
            "1",
            "--eviction-policy",
            "LRU",
            "--l2-adapter",
            '{"type":"mooncake_store","read_order":2}',
        ]
    )
    adapter = cfg.l2_adapter_config.adapters[0]
    assert adapter.read_order == 2
    assert isinstance(adapter, MooncakeStoreL2AdapterConfig)
    assert "read_order" not in adapter.setup_config


@pytest.mark.parametrize("order", [2, 0, True, None])
def test_fault_inject_rejects_read_order_on_inner_adapter(order: object) -> None:
    inner = {"type": "mooncake_store", "read_order": order}
    spec = {"type": "fault_inject", "inner": inner}
    with pytest.raises(ValueError, match="inner.*read_order"):
        parse_args(
            [
                "--l1-size-gb",
                "1",
                "--eviction-policy",
                "noop",
                "--l2-adapter",
                json.dumps(spec),
            ]
        )


def test_fault_inject_order_stays_on_the_outer_adapter() -> None:
    spec = {
        "type": "fault_inject",
        "read_order": 3,
        "inner": {"type": "mooncake_store"},
    }
    cfg = parse_args(
        [
            "--l1-size-gb",
            "1",
            "--eviction-policy",
            "noop",
            "--l2-adapter",
            json.dumps(spec),
        ]
    )
    [adapter] = cfg.l2_adapter_config.adapters
    assert isinstance(adapter, FaultInjectL2AdapterConfig)
    assert adapter.read_order == 3
    assert isinstance(adapter.inner_config, MooncakeStoreL2AdapterConfig)
    assert adapter.inner_config.setup_config == {}


def test_mooncake_from_dict_consumes_read_order() -> None:
    adapter = MooncakeStoreL2AdapterConfig.from_dict(
        {"read_order": 2, "protocol": "tcp"}
    )
    assert adapter.read_order == 2
    assert adapter.setup_config == {"protocol": "tcp"}
    with pytest.raises(ValueError, match="read_order"):
        MooncakeStoreL2AdapterConfig.from_dict({"read_order": True})


def test_external_policy_with_adapter_read_order() -> None:
    name = f"external-{uuid.uuid4().hex}"
    prefetch_policy.register_prefetch_policy(
        name, prefetch_policy.DefaultPrefetchPolicy
    )
    args = [
        "--l1-size-gb",
        "1",
        "--eviction-policy",
        "LRU",
        "--l2-prefetch-policy",
        name,
    ]
    assert parse_args(args).prefetch_policy == name
    with pytest.raises(ValueError, match=f"External prefetch policy {name!r}"):
        parse_args(
            [*args, "--l2-adapter", '{"type":"fs","base_path":"/cache","read_order":1}']
        )


def test_p2p_read_order_cli() -> None:
    parser = add_p2p_args(argparse.ArgumentParser())
    assert parse_args_to_p2p_config(parser.parse_args([])).read_order is None
    assert (
        parse_args_to_p2p_config(
            parser.parse_args(["--p2p-read-order", "3"])
        ).read_order
        == 3
    )
    for value in ("-1", "0", "1.5", "abc"):
        with pytest.raises(SystemExit):
            parser.parse_args(["--p2p-read-order", value])


@pytest.mark.parametrize("value", [-1, 0, -2, True, 1.5])
def test_invalid_python_peer_order(value: int) -> None:
    with pytest.raises(ValueError, match="read_order"):
        P2PConfig(read_order=value)
