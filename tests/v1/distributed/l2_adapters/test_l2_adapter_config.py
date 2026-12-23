# SPDX-License-Identifier: Apache-2.0
"""Tests for L2 adapter configuration."""

# Standard
from dataclasses import replace
import argparse
import json
import re

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import parse_args
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdaptersConfig,
    add_l2_adapters_args,
    parse_args_to_l2_adapters_config,
)
from lmcache.v1.distributed.l2_adapters.fault_inject_l2_adapter import (
    FaultInjectL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import MockL2AdapterConfig


def test_l2_adapter_help_example_is_valid() -> None:
    """The JSON example shown in ``--help`` parses as an adapter config."""
    parser = argparse.ArgumentParser()
    add_l2_adapters_args(parser)

    match = re.search(
        r"e\.g\.\s+'(?P<spec>\{.*?\})'",
        parser.format_help(),
        flags=re.DOTALL,
    )
    assert match is not None

    args = parser.parse_args(
        [
            "--l2-adapter",
            match.group("spec"),
        ]
    )
    config = parse_args_to_l2_adapters_config(args)

    assert len(config.adapters) == 1


def test_wrapped_adapter_can_require_a_hugepage_l1() -> None:
    """A wrapped adapter can require any one of the configured L1s to use hugepages."""

    class HugepageAdapterConfig(MockL2AdapterConfig):
        def validate_l1_hugepages(self, use_hugepages: bool) -> None:
            if not use_hugepages:
                raise ValueError("adapter requires a hugepage L1")

    inner = HugepageAdapterConfig(max_size_gb=1, mock_bandwidth_gb=1)
    wrapper = FaultInjectL2AdapterConfig(
        inner_config=inner, rate=0, seed=0, gap_indices=()
    )
    adapters = L2AdaptersConfig([wrapper])
    config = parse_args(["--l1-size-gb", "1", "--eviction-policy", "LRU"])
    with pytest.raises(ValueError, match="adapter requires a hugepage L1"):
        replace(config, l2_adapter_config=adapters)

    plain = config.l1_manager_config
    huge = replace(
        plain,
        tag="huge",
        memory_config=replace(
            plain.memory_config, use_lazy=False, shm_name="", use_hugepages=True
        ),
    )
    replace(config, l1_manager_configs=[plain, huge], l2_adapter_config=adapters)


@pytest.mark.parametrize("bad_eviction", ["LRU", True, 123, ["LRU"]])
def test_non_dict_eviction_raises_value_error(bad_eviction: object) -> None:
    """Non-dict ``eviction`` values raise ValueError instead of AttributeError."""
    spec = {
        "type": "mock",
        "max_size_gb": 1,
        "mock_bandwidth_gb": 1,
        "eviction": bad_eviction,
    }
    args = argparse.Namespace(l2_adapter=[json.dumps(spec)])
    with pytest.raises(ValueError, match="'eviction' must be a dict"):
        parse_args_to_l2_adapters_config(args)

    with pytest.raises(ValueError, match="'eviction' must be a dict"):
        FaultInjectL2AdapterConfig.from_dict({"inner": spec})


@pytest.mark.parametrize("bad_type", [[], {}, 123, True, ""])
def test_non_string_or_empty_adapter_type_raises_value_error(
    bad_type: object,
) -> None:
    """Non-string or empty ``type`` values raise ValueError cleanly."""
    args = argparse.Namespace(l2_adapter=[json.dumps({"type": bad_type})])
    with pytest.raises(ValueError, match="'type' must be a non-empty string"):
        parse_args_to_l2_adapters_config(args)
