# SPDX-License-Identifier: Apache-2.0
"""--eviction-check-interval: seconds between two L1 eviction checks."""

# Standard
from unittest.mock import MagicMock
import math

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import EvictionConfig, parse_args
from lmcache.v1.distributed.storage_controllers.eviction_controller import (
    L1EvictionController,
)

_ARGS = ["--l1-size-gb", "1", "--eviction-policy", "noop"]


def test_default_is_one_second():
    assert parse_args(_ARGS).eviction_config.eviction_check_interval == 1.0


def test_flag_sets_the_interval():
    config = parse_args([*_ARGS, "--eviction-check-interval", "0.25"])
    assert config.eviction_config.eviction_check_interval == 0.25


@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf])
def test_a_non_positive_or_non_finite_interval_is_rejected(bad):
    with pytest.raises(ValueError, match="eviction_check_interval must be > 0"):
        EvictionConfig(eviction_policy="noop", eviction_check_interval=bad)


def test_the_loop_waits_the_interval():
    controller = L1EvictionController(
        l1_manager=MagicMock(),
        eviction_config=EvictionConfig(
            eviction_policy="noop", eviction_check_interval=0.05
        ),
    )
    waits: list[float] = []
    # Record the wait and stop the loop after its first check.
    controller._stop_flag.wait = lambda timeout: waits.append(timeout) or True
    controller._eviction_loop()
    assert waits == [0.05]
