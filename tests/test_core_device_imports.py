# SPDX-License-Identifier: Apache-2.0
"""Exercise the standalone Core device import gate."""

# Standard
from importlib.machinery import EXTENSION_SUFFIXES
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


@pytest.mark.parametrize("allow_backend", [False, True])
@pytest.mark.parametrize(
    "suffix",
    [
        ".so",
        ".pyd",
        ".abi3.so",
        EXTENSION_SUFFIXES[0],
        ".cpython-312-x86_64-linux-gnu.so"
        if sys.version_info[:2] == (3, 13)
        else ".cpython-313-x86_64-linux-gnu.so",
    ],
)
def test_core_device_import_gate_resolves_compiled_backend(
    checkout: Path, allow_backend: bool, suffix: str
) -> None:
    sample = checkout / "lmcache/v1/platform/devices/sample"
    (sample / "__init__.py").unlink()
    (sample / "backend.py").unlink()
    (sample / f"backend{suffix}").touch()

    if not allow_backend:
        rules_path = checkout / _RULES
        rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
        del rules["core_device_assembly"]["lmcache.v1.server_common.assemble"]
        rules_path.write_text(yaml.safe_dump(rules), encoding="utf-8")

    relative = "lmcache/v1/server_common/assemble.py"
    path = checkout / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "from lmcache.v1.platform.devices.sample import backend\n", encoding="utf-8"
    )

    result = subprocess.run(
        [sys.executable, str(_CHECKER), "--root", str(checkout)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == (0 if allow_backend else 1), result.stdout + result.stderr
    if not allow_backend:
        target = "lmcache.v1.platform.devices.sample.backend"
        assert f"{relative}:1: Core imports {target}. Use" in result.stdout


def test_core_device_import_gate_resolves_declared_unbuilt_backend(
    checkout: Path,
) -> None:
    (checkout / "lmcache/v1/platform/devices/sample/backend.py").unlink()
    package = "lmcache.v1.platform.devices.sample"
    target = f"{package}.backend"
    importer = "lmcache.v1.server_common.assemble"
    rules_path = checkout / _RULES
    rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    rules["core_device_native_modules"].append(target)
    rules["core_device_assembly"][importer] = [package]
    rules_path.write_text(yaml.safe_dump(rules), encoding="utf-8")

    relative = "lmcache/v1/server_common/assemble.py"
    path = checkout / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"from {package} import backend\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(_CHECKER), "--root", str(checkout)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert f"{relative}:1: Core imports {target}. Use" in result.stdout


def test_core_device_import_gate_rejects_unbuilt_device_packages(tmp_path: Path) -> None:
    rules = yaml.safe_load((_REPO / _RULES).read_text(encoding="utf-8"))
    devices = "lmcache.v1.platform.devices"
    rules["core_device_native_modules"].append(f"{devices}.vendor.backend")
    rules_path = tmp_path / _RULES
    rules_path.parent.mkdir(parents=True)
    rules_path.write_text(yaml.safe_dump(rules), encoding="utf-8")

    relative = "lmcache/v1/distributed/worker.py"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_text(
        "from lmcache.v1.platform import devices\n"
        "from lmcache.v1.platform.devices import vendor\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, str(_CHECKER), "--root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1, result.stdout + result.stderr
    assert f"{relative}:1: Core imports {devices}. Use" in result.stdout
    assert f"{relative}:2: Core imports {devices}.vendor. Use" in result.stdout


def test_core_device_import_gate_ignores_dotted_shared_library(checkout: Path) -> None:
    sample = checkout / "lmcache/v1/platform/devices/sample"
    (sample / "backend.py").unlink()
    (sample / "backend.helper.so").touch()
    (sample / "__init__.py").write_text("backend = object()\n", encoding="utf-8")

    rules_path = checkout / _RULES
    rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    importer = "lmcache.v1.server_common.assemble"
    rules["core_device_assembly"][importer] = ["lmcache.v1.platform.devices.sample"]
    rules_path.write_text(yaml.safe_dump(rules), encoding="utf-8")

    path = checkout / "lmcache/v1/server_common/assemble.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "from lmcache.v1.platform.devices.sample import backend\n", encoding="utf-8"
    )

    result = subprocess.run(
        [sys.executable, str(_CHECKER), "--root", str(checkout)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("allow_package", [False, True])
def test_core_device_import_gate_prefers_package_attribute(
    checkout: Path, allow_package: bool
) -> None:
    sample = checkout / "lmcache/v1/platform/devices/sample"
    (sample / "__init__.py").write_text("backend = object()\n", encoding="utf-8")

    package = "lmcache.v1.platform.devices.sample"
    importer = "lmcache.v1.server_common.assemble"
    if allow_package:
        rules_path = checkout / _RULES
        rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
        rules["core_device_assembly"][importer] = [package]
        rules_path.write_text(yaml.safe_dump(rules), encoding="utf-8")

    relative = "lmcache/v1/server_common/assemble.py"
    path = checkout / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"from {package} import backend\n", encoding="utf-8")

    result = subprocess.run(
        [sys.executable, str(_CHECKER), "--root", str(checkout)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == (0 if allow_package else 1), result.stdout + result.stderr
    if not allow_package:
        assert f"{relative}:1: Core imports {package}. Use" in result.stdout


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
