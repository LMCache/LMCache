# SPDX-License-Identifier: Apache-2.0

"""Eviction watermark and ratio must be fractions on every config path."""

# Standard
import json

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import EvictionConfig, parse_args

_BASE_ARGS = ["--l1-size-gb", "1", "--eviction-policy", "LRU"]


@pytest.mark.parametrize(
    "flag, value",
    [
        ("--eviction-trigger-watermark", "80"),
        ("--eviction-trigger-watermark", "-0.1"),
        ("--eviction-ratio", "5"),
        ("--eviction-ratio", "-1"),
    ],
)
def test_legacy_flags_reject_out_of_range(flag: str, value: str) -> None:
    with pytest.raises(ValueError, match="between zero and one"):
        parse_args([*_BASE_ARGS, flag, value])


def test_legacy_flags_accept_bounds() -> None:
    config = parse_args(
        [*_BASE_ARGS, "--eviction-trigger-watermark", "1", "--eviction-ratio", "0"]
    )
    assert config.eviction_config.trigger_watermark == 1.0
    assert config.eviction_config.eviction_ratio == 0.0


@pytest.mark.parametrize("field", ["trigger_watermark", "eviction_ratio"])
def test_l2_adapter_eviction_rejects_out_of_range(field: str) -> None:
    spec = {
        "type": "mock",
        "max_size_gb": 1,
        "mock_bandwidth_gb": 10,
        "eviction": {"eviction_policy": "LRU", field: 80},
    }
    with pytest.raises(ValueError, match="between zero and one"):
        parse_args([*_BASE_ARGS, "--l2-adapter", json.dumps(spec)])


@pytest.mark.parametrize("value", [True, "0.5", float("nan")])
def test_eviction_config_rejects_non_fractions(value: object) -> None:
    with pytest.raises(ValueError, match="between zero and one"):
        EvictionConfig("LRU", trigger_watermark=value)  # type: ignore[arg-type]
