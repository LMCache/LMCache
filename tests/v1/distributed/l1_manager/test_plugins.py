# SPDX-License-Identifier: Apache-2.0
"""Direct L1 manager loading through the MP configuration and factory."""

# Standard
import json

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import L1ManagerConfig, parse_args
from lmcache.v1.distributed.l1_manager import create_l1_manager


def _parse(**fields: object) -> L1ManagerConfig:
    """Parse one manager with a global eviction policy."""
    spec = {"tag": "hot", "size_gb": 1, **fields}
    return parse_args(
        ["--eviction-policy", "LRU", "--l1-manager", json.dumps(spec)]
    ).l1_manager_config


@pytest.mark.parametrize(
    "fields, error",
    [
        ({"module_path": "vendor.l1"}, "class_name"),
        ({"class_name": "CustomManager"}, "module_path"),
        ({"module_path": " ", "class_name": "CustomManager"}, "module_path"),
        ({"module_path": "vendor.l1", "class_name": 1}, "class_name"),
        (
            {"module_path": "vendor.l1", "class_name": "CustomManager", "type": "DRAM"},
            "type",
        ),
        (
            {"module_path": "vendor.l1", "class_name": "CustomManager", "params": []},
            "params",
        ),
    ],
)
def test_invalid_manager_reference(fields: dict[str, object], error: str) -> None:
    """Reject incomplete or ambiguous references during parsing."""
    with pytest.raises(ValueError, match=error):
        _parse(**fields)


def test_import_is_deferred_until_construction() -> None:
    """A missing dependency only fails when the factory opens the manager."""
    config = _parse(module_path="missing_l1_package", class_name="CustomManager")
    with pytest.raises(ImportError, match="missing_l1_package"):
        create_l1_manager(config)


def test_wrong_manager_interface() -> None:
    """An importable class accepting a config still needs the L1 contract."""
    config = _parse(module_path="builtins", class_name="str")
    with pytest.raises(TypeError, match="L1ManagerInterface"):
        create_l1_manager(config)
