# SPDX-License-Identifier: Apache-2.0

"""Tests for the eviction watermark and ratio command line flags."""

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import parse_args

_BASE_ARGS = ["--l1-size-gb", "1", "--eviction-policy", "LRU"]


def test_eviction_fractions_accept_zero_and_one() -> None:
    config = parse_args(
        _BASE_ARGS + ["--eviction-trigger-watermark", "1", "--eviction-ratio", "0"]
    )

    assert config.eviction_config.trigger_watermark == 1.0
    assert config.eviction_config.eviction_ratio == 0.0


@pytest.mark.parametrize(
    "flag, value",
    [
        ("--eviction-trigger-watermark", "80"),
        ("--eviction-trigger-watermark", "-0.1"),
        ("--eviction-ratio", "20"),
        ("--eviction-ratio", "nan"),
    ],
)
def test_eviction_fractions_outside_zero_to_one_are_rejected(
    flag: str, value: str
) -> None:
    with pytest.raises(ValueError, match="between zero and one"):
        parse_args(_BASE_ARGS + [flag, value])
