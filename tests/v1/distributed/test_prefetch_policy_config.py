# SPDX-License-Identifier: Apache-2.0

"""Tests for the L2 prefetch policy command line options."""

# Standard
from dataclasses import replace
from typing import cast
from unittest.mock import patch
import logging
import uuid

# Third Party
import pytest

# First Party
from lmcache.v1.distributed import config
from lmcache.v1.distributed.config import parse_args
from lmcache.v1.distributed.storage_controllers import prefetch_policy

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
@pytest.mark.parametrize("priority", ["p2p_first", "storage_first"])
def test_l2_prefetch_source_priority(l1_args: list[str], priority: str) -> None:
    cfg = parse_args(
        [
            *l1_args,
            "--eviction-policy",
            "LRU",
            "--l2-prefetch-source-priority",
            priority,
        ]
    )
    assert cfg.l2_prefetch_source_priority == priority


def test_invalid_l2_prefetch_source_priority() -> None:
    cfg = parse_args(["--l1-size-gb", "1", "--eviction-policy", "LRU"])
    assert cfg.l2_prefetch_source_priority is None
    with pytest.raises(ValueError, match="p2p_frist"):
        typo = cast(config.L2PrefetchSourcePriority, "p2p_frist")
        replace(cfg, l2_prefetch_source_priority=typo)
    with pytest.raises(ValueError, match="Unknown prefetch policy 'unknown_policy'"):
        replace(
            cfg,
            prefetch_policy="unknown_policy",
            l2_prefetch_source_priority="p2p_first",
        )


def test_create_prefetch_policy_rejects_invalid_source_priority() -> None:
    typo = cast(config.L2PrefetchSourcePriority, "p2p_frist")
    with pytest.raises(ValueError, match="p2p_frist"):
        prefetch_policy.create_prefetch_policy("default", source_priority=typo)


@pytest.mark.parametrize("priority", ["p2p_first", "storage_first"])
def test_external_policy_source_priority(
    priority: config.L2PrefetchSourcePriority,
) -> None:
    # Plugins can register an existing policy class under their own name.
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
    cfg = parse_args(args)
    assert cfg.l2_prefetch_source_priority is None
    assert isinstance(
        prefetch_policy.create_prefetch_policy(name),
        prefetch_policy.DefaultPrefetchPolicy,
    )
    error = f"External prefetch policy {name!r}"
    with pytest.raises(ValueError, match=error):
        parse_args([*args, "--l2-prefetch-source-priority", priority])
    with pytest.raises(ValueError, match=error):
        prefetch_policy.create_prefetch_policy(name, source_priority=priority)
