# SPDX-License-Identifier: Apache-2.0

"""Tests for selecting the storage controller implementation."""

# Standard
import sys

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import parse_args
from lmcache.v1.distributed.storage_controllers.controller_state import (
    create_store_budget,
)

_BASE_ARGS = ["--l1-size-gb", "1", "--eviction-policy", "noop"]


def test_python_is_the_default():
    assert parse_args(_BASE_ARGS).controller_implementation == "python"


@pytest.mark.parametrize("value", ["python", "rust-state", "rust"])
def test_flag_is_plumbed(value):
    config = parse_args(_BASE_ARGS + ["--storage-controllers", value])
    assert config.controller_implementation == value


def test_unknown_value_is_rejected():
    with pytest.raises(SystemExit):
        parse_args(_BASE_ARGS + ["--storage-controllers", "native"])


def test_rust_without_the_extension_fails_clearly(monkeypatch):
    monkeypatch.setitem(sys.modules, "lmcache.v1.distributed._rust_core", None)
    with pytest.raises(RuntimeError, match="Rust core extension"):
        create_store_budget("rust-state")
