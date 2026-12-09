# SPDX-License-Identifier: Apache-2.0
"""Exercise the standalone Core device import gate."""

# Standard
from pathlib import Path
import subprocess
import sys

# Third Party
import pytest
import yaml

_REPO = Path(__file__).resolve().parents[1]
_RULES = "tools/module_deps.yaml"
_CHECKER = _REPO / "tools/check_core_device_imports.py"


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    rules = yaml.safe_load((_REPO / _RULES).read_text(encoding="utf-8"))
    rules["parts"]["platform"].append("lmcache.sample_ops")
    rules["modules"]["lmcache.sample_module_ops"] = "platform"
    rules["modules"]["lmcache.device_ops"] = "platform"
    rules["core_device_native_modules"].extend(
        ["lmcache.sample_ops", "lmcache.sample_module_ops"]
    )
    rules["core_device_assembly"] = {
        "lmcache.v1.server_common.assemble": [
            "lmcache.v1.platform.devices.sample.backend"
        ]
    }
    files = {
        _RULES: yaml.safe_dump(rules),
        "lmcache/v1/platform/devices/__init__.py": "",
        "lmcache/v1/platform/devices/sample/__init__.py": "",
        "lmcache/v1/platform/devices/sample/backend.py": "",
        "lmcache/v1/platform/devices/other/backend.py": "",
    }
    for name, content in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(
    ("module", "statement", "expected_target"),
    [
        (
            "multiprocess/worker",
            "from lmcache.v1.platform.devices.sample.backend import Transfer",
            "lmcache.v1.platform.devices.sample.backend",
        ),
        (
            "distributed/worker",
            "from ..platform import devices",
            "lmcache.v1.platform.devices",
        ),
        (
            "multiprocess/worker",
            "from lmcache import sample_ops",
            "lmcache.sample_ops",
        ),
        (
            "multiprocess/worker",
            "from lmcache import sample_module_ops",
            "lmcache.sample_module_ops",
        ),
        (
            "multiprocess/worker",
            "from importlib import import_module\n"
            "import_module('lmcache.v1.platform.devices.sample.backend')",
            "lmcache.v1.platform.devices.sample.backend",
        ),
        (
            "multiprocess/worker",
            "from lmcache import device_ops\n"
            "from lmcache.v1.platform.cache_context import create_cache_context",
            None,
        ),
        (
            "platform/registry",
            "from lmcache.v1.platform.devices.sample.backend import Transfer",
            None,
        ),
        (
            "server_common/assemble",
            "from lmcache.v1.platform.devices.sample.backend import Transfer",
            None,
        ),
        (
            "server_common/assemble",
            "from lmcache.v1.platform.devices.other.backend import Transfer",
            "lmcache.v1.platform.devices.other.backend",
        ),
    ],
)
def test_core_device_import_gate(
    checkout: Path, module: str, statement: str, expected_target: str | None
) -> None:
    relative = f"lmcache/v1/{module}.py"
    path = checkout / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(statement + "\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(_CHECKER), "--root", str(checkout)],
        capture_output=True,
        text=True,
        check=False,
    )

    if expected_target is None:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode == 1, result.stdout + result.stderr
        assert relative in result.stdout
        assert expected_target in result.stdout


@pytest.mark.parametrize("compiled_only", [False, True])
def test_core_device_import_gate_rejects_namespace_package(
    checkout: Path, compiled_only: bool
) -> None:
    devices = checkout / "lmcache/v1/platform/devices"
    (devices / "__init__.py").unlink()
    if compiled_only:
        for source in devices.rglob("*.py"):
            source.unlink()
        (devices / "sample/backend.so").touch()
    relative = "lmcache/v1/distributed/worker.py"
    path = checkout / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("from ..platform import devices\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(_CHECKER), "--root", str(checkout)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert (
        f"{relative}:1: Core imports lmcache.v1.platform.devices." in result.stdout
    )


def test_core_device_import_gate_rejects_scalar_target(checkout: Path) -> None:
    path = checkout / _RULES
    rules = yaml.safe_load(path.read_text(encoding="utf-8"))
    importer = "lmcache.v1.server_common.assemble"
    rules["core_device_assembly"][importer] = "lmcache.v1.platform.devices.sample.backend"
    path.write_text(yaml.safe_dump(rules), encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(_CHECKER), "--root", str(checkout)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0, result.stdout + result.stderr
    assert (
        f"core_device_assembly targets for {importer!r} must be a list of strings"
        in result.stderr
    )
