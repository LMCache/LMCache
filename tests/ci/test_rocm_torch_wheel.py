# SPDX-License-Identifier: Apache-2.0
"""Contract tests for the ROCm wheels bound to one exact AMD torch build.

Covers .github/scripts/validate_rocm_torch_wheel.py, the offload-arch check
in .github/scripts/rocm_wheel_common.sh, and the workflows that use them.

Run without loading the torch-dependent tests/conftest.py:
    uv run --no-sync --python 3.12 python -m pytest -q \
        --confcutdir=tests/ci tests/ci/test_rocm_torch_wheel.py
"""

# Standard
from pathlib import Path
from typing import Any
import os
import stat
import subprocess
import sys
import zipfile

# Third Party
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / ".github/scripts"
VALIDATOR = SCRIPTS / "validate_rocm_torch_wheel.py"
TORCH210_WORKFLOW = ".github/workflows/build_rocm_torch210_artifacts.yml"
TORCH215_WORKFLOW = ".github/workflows/build_rocm_torch215_artifacts.yml"

# The torch build the stub below reports, as the validator's expectations.
ABI = {
    "EXPECTED_TORCH_VERSION": "2.15.0+rocm10.2.0",
    "EXPECTED_TORCH_GIT_VERSION": "cac467815a8fc2062c5a9be323ce3580e689c1c3",
    "EXPECTED_HIP_VERSION": "7.17.26434",
    "EXPECTED_ROCM_VERSION": "10.2.0",
    "EXPECTED_PYTHON_ABI": f"cp{sys.version_info.major}{sys.version_info.minor}",
    "EXPECTED_CXX11_ABI": "1",
}

TORCH_STUB = f"""
from types import SimpleNamespace

__version__ = "{ABI["EXPECTED_TORCH_VERSION"]}"
version = SimpleNamespace(
    git_version="{ABI["EXPECTED_TORCH_GIT_VERSION"]}",
    hip="{ABI["EXPECTED_HIP_VERSION"]}",
    rocm="{ABI["EXPECTED_ROCM_VERSION"]}",
)
_C = SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True)
"""


def _load_workflow(relative_path: str) -> dict[str, Any]:
    """Load a GitHub Actions workflow without YAML 1.1 key coercion."""
    return yaml.load((ROOT / relative_path).read_text(), Loader=yaml.BaseLoader)


def _step(job: dict[str, Any], name: str) -> dict[str, Any]:
    """Return the step of ``job`` called ``name``."""
    return next(step for step in job["steps"] if step.get("name") == name)


def _validate_runtime(
    tmp_path: Path, expectations: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run the validator's runtime check against a stub torch."""
    package = tmp_path / "torch"
    package.mkdir()
    (package / "__init__.py").write_text(TORCH_STUB)
    env = {k: v for k, v in os.environ.items() if not k.startswith("EXPECTED_")}
    env.update(expectations, PYTHONPATH=str(tmp_path))
    return subprocess.run(
        [sys.executable, str(VALIDATOR), "--runtime-only"],
        env=env,
        capture_output=True,
        text=True,
    )


def test_validator_accepts_the_exact_abi_tuple(tmp_path: Path) -> None:
    """A runtime that matches every expectation passes."""
    result = _validate_runtime(tmp_path, ABI)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("name", sorted(ABI))
def test_validator_rejects_a_single_mismatch(tmp_path: Path, name: str) -> None:
    """One field that differs from the runtime fails the check and is named."""
    result = _validate_runtime(tmp_path, {**ABI, name: "mismatch"})
    assert result.returncode != 0
    assert "mismatch" in result.stderr


@pytest.mark.parametrize("name", sorted(ABI))
def test_validator_has_no_built_in_expectation(tmp_path: Path, name: str) -> None:
    """Each expectation must come from the caller: none defaults to one variant."""
    expectations = {key: value for key, value in ABI.items() if key != name}
    result = _validate_runtime(tmp_path, expectations)
    assert result.returncode != 0
    assert name in result.stderr


@pytest.mark.parametrize(
    ("expected_arches", "passes"),
    [("gfx942;gfx950", True), ("gfx942;gfx1250", False)],
)
def test_offload_arch_check_uses_the_named_objdump(
    tmp_path: Path, expected_arches: str, passes: bool
) -> None:
    """The check reads code objects with ROCM_LLVM_OBJDUMP and needs every arch."""
    wheel = tmp_path / "lmcache-0-cp312-cp312-linux_x86_64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("lmcache/cuda_ops.cpython-312-x86_64-linux-gnu.so", "")
    objdump = tmp_path / "llvm-objdump"
    objdump.write_text("#!/bin/sh\necho 'amdgcn gfx942'\necho 'amdgcn gfx950'\n")
    objdump.chmod(0o755)

    result = subprocess.run(
        [
            "bash",
            "-c",
            'source "$1" && assert_rocm_offload_arches "$2" "$3" "$4"',
            "bash",
            str(SCRIPTS / "rocm_wheel_common.sh"),
            sys.executable,
            str(wheel),
            expected_arches,
        ],
        env={**os.environ, "ROCM_LLVM_OBJDUMP": str(objdump)},
        capture_output=True,
        text=True,
    )
    assert "gfx950" in result.stdout, result.stderr
    assert (result.returncode == 0) is passes, result.stderr


def test_torch215_workflow_pins_one_abi_tuple() -> None:
    """The install specs, the validated versions and the wheel label must agree."""
    env = _load_workflow(TORCH215_WORKFLOW)["env"]
    torch_version = env["EXPECTED_TORCH_VERSION"]
    rocm_version = env["EXPECTED_ROCM_VERSION"]
    torch_minor = ".".join(torch_version.split(".")[:2])

    assert env["TORCH_ROCM_SPEC"] == f"torch=={torch_version}"
    assert env["ROCM_SDK_DEVEL_SPEC"] == f"rocm[devel]=={rocm_version}"
    assert torch_version.endswith(f"+rocm{rocm_version}")
    assert (
        env["ROCM_TORCH215_LOCAL_VERSION"] == f"rocm{rocm_version}.torch{torch_minor}"
    )


def test_torch215_workflow_builds_and_smoke_tests_each_python() -> None:
    """Each CPython gets a wheel, checked where only the runtime is installed."""
    job = _load_workflow(TORCH215_WORKFLOW)["jobs"]["build-rocm-torch215-artifacts"]
    legs = {leg["python"]: leg["abi"] for leg in job["strategy"]["matrix"]["include"]}
    assert legs == {"3.12": "cp312", "3.14": "cp314"}

    build = _step(job, "Build ROCm torch 2.15 wheel")["run"]
    assert "ROCM_SDK_DEVEL_SPEC" in build
    assert "build_rocm_torch215_wheel.sh" in build

    smoke = _step(job, "Smoke-test wheel in a clean container")["run"]
    assert "ROCM_SDK_DEVEL_SPEC" not in smoke
    assert "--no-deps" in smoke
    assert VALIDATOR.name in smoke

    upload = next(s for s in job["steps"] if "upload-artifact" in s.get("uses", ""))
    assert upload["with"]["name"] == "release-rocm-torch215-artifacts-${{ matrix.abi }}"


def test_torch215_scripts_are_executable() -> None:
    """The container entrypoints must be runnable."""
    for name in ("build_rocm_torch215_wheel.sh", "setup_rocm_torch_env.sh"):
        assert stat.S_IMODE((SCRIPTS / name).stat().st_mode) & stat.S_IXUSR, name


def test_pr_full_build_runs_the_torch215_build() -> None:
    """The pre-merge full build must cover the new wheel."""
    jobs = _load_workflow(".github/workflows/pr_full_build.yml")["jobs"]
    assert jobs["build-rocm-torch215"]["uses"] == f"./{TORCH215_WORKFLOW}"


def test_rocm_torch_wheels_share_one_validator() -> None:
    """Both variants, and the publish path filter, name the shared validator."""
    users = (
        TORCH210_WORKFLOW,
        TORCH215_WORKFLOW,
        ".github/workflows/publish.yml",
        ".github/scripts/build_rocm_torch210_wheel.sh",
        ".github/scripts/build_rocm_torch215_wheel.sh",
    )
    for relative_path in users:
        assert VALIDATOR.name in (ROOT / relative_path).read_text(), relative_path
