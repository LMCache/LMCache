# SPDX-License-Identifier: Apache-2.0
"""Config class selection for tagged L1 managers."""

# Standard
from typing import ClassVar
import argparse
import json

# Third Party
import pytest

# First Party
from lmcache.v1.distributed import config as config_module
from lmcache.v1.distributed.config import (
    DRAML1ManagerConfig,
    L1ManagerConfig,
    parse_args,
)
from lmcache.v1.distributed.l1_manager import create_l1_manager


def _parse(**fields: object) -> L1ManagerConfig:
    """Put an owner first so the same helper also accepts a shadow."""
    return parse_args(
        [
            "--eviction-policy",
            "LRU",
            "--l1-manager",
            '{"type":"DRAM","tag":"first","size_gb":1}',
            "--l1-manager",
            json.dumps(fields),
        ]
    ).l1_manager_configs[1]


def test_discover_local_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only configs defined in config.py can introduce a built-in type."""

    class NewConfig(DRAML1ManagerConfig):
        TYPE: ClassVar[str] = "NEW"

    monkeypatch.setattr(config_module, "NewConfig", NewConfig, raising=False)
    with pytest.raises(ValueError, match="type DRAM"):
        _parse(type="NEW", tag="new", size_gb=1)

    monkeypatch.setattr(NewConfig, "__module__", config_module.__name__)
    parser = config_module.add_storage_manager_args(argparse.ArgumentParser())
    assert "NEW" in parser.format_help()
    parsed = _parse(type="NEW", tag="new", size_gb=1)
    assert isinstance(parsed, NewConfig)


def test_duplicate_builtin_type(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not let a second config silently replace an existing type."""

    class DuplicateConfig(DRAML1ManagerConfig):
        TYPE: ClassVar[str] = "DRAM"

    monkeypatch.setattr(DuplicateConfig, "__module__", config_module.__name__)
    monkeypatch.setattr(
        config_module, "DuplicateConfig", DuplicateConfig, raising=False
    )
    with pytest.raises(ValueError, match="Duplicate.*DRAM"):
        _parse(type="DRAM", tag="hot", size_gb=1)


@pytest.mark.parametrize(
    "name, config_class, fields",
    [
        (
            "DRAM",
            "DRAML1ManagerConfig",
            {"tag": "_default", "size_gb": 1, "use_lazy": False},
        ),
        (
            "DEVDAX",
            "DevDaxL1ManagerConfig",
            {"tag": "dax", "size_gb": 1, "path": "/dev/dax0.0", "offset_gb": 2},
        ),
        (
            "GDS",
            "GDSL1ManagerConfig",
            {"tag": "ssd", "size_gb": 1, "path": "/tmp", "backend": "cufile"},
        ),
        ("SHADOW", "ShadowL1ManagerConfig", {"tag": "peer", "segment": "dram"}),
    ],
)
def test_builtin_config_by_path(
    name: str, config_class: str, fields: dict[str, object]
) -> None:
    """Both selectors produce the same typed config, including backend fields."""
    assert _parse(
        module_path="lmcache.v1.distributed.config", class_name=config_class, **fields
    ) == _parse(type=name, **fields)


@pytest.mark.parametrize(
    "fields, error",
    [
        ({"module_path": "vendor.l1"}, "class_name"),
        ({"class_name": "CustomConfig"}, "module_path"),
        ({"module_path": " ", "class_name": "CustomConfig"}, "module_path"),
        ({"module_path": "vendor.l1", "class_name": 1}, "class_name"),
        (
            {"module_path": "vendor.l1", "class_name": "CustomConfig", "type": "DRAM"},
            "type",
        ),
    ],
)
def test_invalid_config_reference(fields: dict[str, object], error: str) -> None:
    """Reject incomplete or ambiguous references before importing."""
    with pytest.raises(ValueError, match=error):
        _parse(**fields)


def test_manager_class_is_not_a_config() -> None:
    """Catch the common mistake of naming a manager instead of its config."""
    with pytest.raises(TypeError, match="L1ManagerConfig"):
        _parse(
            module_path="lmcache.v1.distributed.l1_manager", class_name="DramL1Manager"
        )


def test_wrong_manager_interface(monkeypatch: pytest.MonkeyPatch) -> None:
    """A custom factory still has to return an L1 manager."""
    config = _parse(type="DRAM", tag="hot", size_gb=1)
    monkeypatch.setattr(config, "create_manager", object)
    with pytest.raises(TypeError, match="L1ManagerInterface"):
        create_l1_manager(config)
