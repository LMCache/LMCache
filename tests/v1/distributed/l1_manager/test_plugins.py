# SPDX-License-Identifier: Apache-2.0
"""L1 manager discovery and construction contracts."""

# Standard
from pathlib import Path
import json

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.config import L1ManagerPluginConfig, parse_args
from lmcache.v1.distributed.l1_manager import create_l1_manager
import lmcache.v1.distributed.l1_manager as managers


def _parse(name: str) -> L1ManagerPluginConfig:
    """Parse one plugin selected by its public CLI name."""
    spec = {"type": name, "tag": "hot", "size_gb": 1}
    config = parse_args(["--eviction-policy", "LRU", "--l1-manager", json.dumps(spec)])
    result = config.l1_manager_config
    assert isinstance(result, L1ManagerPluginConfig)
    return result


def test_in_tree_manager(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A module in the manager package needs no central registration."""
    (tmp_path / "sample_l1.py").write_text(
        "from lmcache.v1.distributed.config import L1ManagerPluginConfig\n"
        "class SampleConfig(L1ManagerPluginConfig):\n"
        "    type_name = 'SAMPLE'\n"
        "    def create_manager(self):\n"
        "        raise RuntimeError('pool unavailable')\n"
    )
    monkeypatch.setattr(managers, "__path__", [str(tmp_path)])
    config = _parse("SAMPLE")
    assert config.memory_config.size_in_bytes == 1 << 30
    with pytest.raises(RuntimeError, match="pool unavailable"):
        create_l1_manager(config)


@pytest.mark.parametrize(
    "entries, error",
    [
        ("", "Unknown.*CUSTOM"),
        ("CUSTOM = builtins:str", "L1ManagerPluginConfig"),
        ("CUSTOM = missing:One\nCUSTOM = missing:Two", "Multiple.*CUSTOM"),
    ],
)
def test_invalid_entry_points(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, entries: str, error: str
) -> None:
    """Invalid selections fail at parse time, before any manager opens."""
    metadata = tmp_path / "invalid_l1-1.0.dist-info"
    metadata.mkdir()
    (metadata / "entry_points.txt").write_text(f"[lmcache.l1_managers]\n{entries}\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ValueError, match=error):
        _parse("CUSTOM")


def test_plugin_cannot_fall_back_to_dram(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Returning a built-in config would silently bypass the selected factory."""
    (tmp_path / "wrong_config.py").write_text(
        "from lmcache.v1.distributed.config import (\n"
        "    DRAML1ManagerConfig, L1ManagerPluginConfig,\n"
        ")\n"
        "class WrongConfig(L1ManagerPluginConfig):\n"
        "    type_name = 'WRONG'\n"
        "    from_dict = DRAML1ManagerConfig.from_dict\n"
        "    def create_manager(self):\n"
        "        raise AssertionError\n"
    )
    monkeypatch.setattr(managers, "__path__", [str(tmp_path)])
    with pytest.raises(TypeError, match="WrongConfig"):
        _parse("WRONG")
