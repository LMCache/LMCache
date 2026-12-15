# SPDX-License-Identifier: Apache-2.0
"""Tests for L2 adapter command-line configuration."""

# Standard
import argparse
import json
import re

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.config import (
    add_l2_adapters_args,
    parse_args_to_l2_adapters_config,
)


def _help_example(parser: argparse.ArgumentParser) -> str:
    """Return the adapter JSON example shown in ``--help``."""
    match = re.search(
        r"e\.g\.\s+'(?P<spec>\{.*?\})'",
        parser.format_help(),
        flags=re.DOTALL,
    )
    assert match is not None
    return match.group("spec")


def test_l2_adapter_help_example_is_valid() -> None:
    """The JSON example shown in ``--help`` parses as an adapter config."""
    parser = argparse.ArgumentParser()
    add_l2_adapters_args(parser)

    args = parser.parse_args(["--l2-adapter", _help_example(parser)])
    config = parse_args_to_l2_adapters_config(args)

    assert len(config.adapters) == 1


@pytest.mark.parametrize(
    "fraction",
    [
        {"trigger_watermark": 80},
        {"trigger_watermark": -0.1},
        {"eviction_ratio": 20},
        {"eviction_ratio": float("nan")},
    ],
)
def test_l2_eviction_fractions_outside_zero_to_one_are_rejected(
    fraction: dict[str, float],
) -> None:
    """A percent such as 80 would otherwise keep usage below the watermark,
    so L2 eviction would never run."""
    parser = argparse.ArgumentParser()
    add_l2_adapters_args(parser)
    spec = json.loads(_help_example(parser))
    spec["eviction"] = {"eviction_policy": "LRU", **fraction}
    args = parser.parse_args(["--l2-adapter", json.dumps(spec)])

    with pytest.raises(ValueError, match="between zero and one"):
        parse_args_to_l2_adapters_config(args)
