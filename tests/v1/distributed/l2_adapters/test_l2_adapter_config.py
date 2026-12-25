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


MOCK_SPEC = {"type": "mock", "max_size_gb": 1, "mock_bandwidth_gb": 1}


def _parse_adapter(spec: dict[str, object]) -> L2AdaptersConfig:
    parser = argparse.ArgumentParser()
    add_l2_adapters_args(parser)
    args = parser.parse_args(["--l2-adapter", json.dumps(spec)])
    return parse_args_to_l2_adapters_config(args)


def test_l2_adapter_json_booleans_are_read_as_given() -> None:
    """``persist_enabled`` and ``shared`` keep the JSON booleans they are given."""
    spec = {**MOCK_SPEC, "persist_enabled": False, "shared": True}
    adapter = _parse_adapter(spec).adapters[0]

    assert adapter.persist_config.persist_enabled is False
    assert adapter.shared is True


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (
            {**MOCK_SPEC, "persist_enabled": "false"},
            "persist_enabled must be a boolean",
        ),
        ({**MOCK_SPEC, "shared": "false"}, "shared must be a boolean"),
        ({**MOCK_SPEC, "shared": 0}, "shared must be a boolean"),
        (
            {"type": "fault_inject", "inner": {**MOCK_SPEC, "shared": "false"}},
            "shared must be a boolean",
        ),
        ({**MOCK_SPEC, "eviction": "LRU"}, "'eviction' must be a dict, got str"),
    ],
)
def test_l2_adapter_rejects_mistyped_generic_fields(
    spec: dict[str, object], message: str
) -> None:
    """A mistyped generic field is a ValueError, not a silent coercion or crash."""
    with pytest.raises(ValueError, match=message):
        _parse_adapter(spec)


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
