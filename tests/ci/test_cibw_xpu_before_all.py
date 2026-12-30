# SPDX-License-Identifier: Apache-2.0
"""Tests for the cibuildwheel before-all step of the XPU wheel build.

The step runs once in the PyTorch XPU builder container. It refuses a DPC++
compiler newer than, or from another release than, the SYCL runtime that the
runtime image's torch pins. It then points cibuildwheel's copy of the torch
build pin, and the pip constraint for every build and test environment, at that
torch. A fake ``icpx`` stands in for the compiler.
"""

# Standard
from pathlib import Path
import os
import shutil
import subprocess

# Third Party
import pytest

# First Party
from tests.import_utils import repo_path

SCRIPT = repo_path(".github/scripts/cibw_xpu_before_all.sh")
PYPROJECT = repo_path("pyproject.toml")
TORCH = "2.15.0+xpu"
RUNTIME = "2026.1.2"


def _before_all(
    tmp_path: Path,
    pyproject: str,
    compiler: str | None = RUNTIME,
    **env: str | None,
) -> subprocess.CompletedProcess[str]:
    """Run the step on a project holding ``pyproject``; ``None`` unsets a variable."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text(pyproject)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if compiler is not None:
        icpx = bin_dir / "icpx"
        # First two lines of `icpx --version` in the PyTorch XPU builder image.
        icpx.write_text(
            "#!/bin/sh\n"
            f"echo 'Intel(R) oneAPI DPC++/C++ Compiler {compiler} "
            f"({compiler}.20260724)'\n"
            "echo 'Target: x86_64-unknown-linux-gnu'\n"
        )
        icpx.chmod(0o755)
    variables = {
        "PATH": f"{bin_dir}{os.pathsep}{os.defpath}",
        "TORCH_XPU_VERSION": TORCH,
        "XPU_SYCL_RUNTIME_VERSION": RUNTIME,
        **env,
    }
    bash = shutil.which("bash")
    assert bash is not None
    return subprocess.run(
        [bash, str(SCRIPT), str(project)],
        env={name: value for name, value in variables.items() if value is not None},
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("compiler", ["2026.1.1", RUNTIME], ids=["older-patch", "same"])
def test_retargets_the_torch_build_pin_and_writes_its_constraint(
    tmp_path: Path, compiler: str
) -> None:
    """Only the torch line of the real pyproject.toml changes, to the XPU torch."""
    original = PYPROJECT.read_text()

    result = _before_all(tmp_path, original, compiler)

    assert result.returncode == 0, result.stderr
    project = tmp_path / "project"
    before = original.splitlines()
    after = (project / "pyproject.toml").read_text().splitlines()
    assert len(after) == len(before)
    changed = [(old, new) for old, new in zip(before, after, strict=True) if old != new]
    assert len(changed) == 1
    old, new = changed[0]
    assert old.strip().rstrip(",").startswith('"torch==')
    assert new.strip().rstrip(",") == f'"torch=={TORCH}"'
    assert new[: len(new) - len(new.lstrip())] == old[: len(old) - len(old.lstrip())]
    constraints = (project / "cibw-xpu-constraints.txt").read_text()
    assert constraints.split() == [f"torch=={TORCH}"]


@pytest.mark.parametrize(
    "compiler",
    ["2026.1.3", "2026.2.0", "2026.0.4"],
    ids=["newer-patch", "newer-minor", "older-minor"],
)
def test_refuses_a_compiler_that_does_not_match_the_sycl_runtime(
    tmp_path: Path, compiler: str
) -> None:
    """Code from a newer or other-release DPC++ may need symbols torch's lacks."""
    result = _before_all(tmp_path, PYPROJECT.read_text(), compiler)

    assert result.returncode != 0
    assert compiler in result.stderr
    assert RUNTIME in result.stderr


def test_requires_the_dpcpp_compiler(tmp_path: Path) -> None:
    """Outside the builder image there is no icpx, so the build must not start."""
    result = _before_all(tmp_path, PYPROJECT.read_text(), None)

    assert result.returncode != 0
    assert "icpx" in result.stderr


@pytest.mark.parametrize(
    "pyproject",
    [
        '[build-system]\nrequires = [\n    "wheel",\n]\n',
        # Both pins share one line: counting lines instead of pins would miss one.
        '[build-system]\nrequires = [\n    "wheel", "torch==2.14.0", "torch==2.14.0"\n'
        "]\n",
        # A runtime dependency is not the build pin.
        '[build-system]\nrequires = ["wheel"]\n\n'
        '[project]\ndependencies = ["torch==2.14.0"]\n',
    ],
    ids=["no-pin", "two-pins", "pin-outside-build-system"],
)
def test_requires_exactly_one_torch_build_pin(tmp_path: Path, pyproject: str) -> None:
    """An ambiguous or missing pin would build against the wrong torch."""
    result = _before_all(tmp_path, pyproject)

    assert result.returncode != 0
    assert "torch==" in result.stderr


@pytest.mark.parametrize(
    "other_table",
    [
        '[project]\ndependencies = ["torch==2.14.0"]\n',
        '[[tool.example]]\nrequires = ["torch==1.0"]\n',
        '  [tool.indented]\n  pins = ["torch==2.14.0"]\n',
    ],
    ids=["table", "array-of-tables", "indented-table"],
)
def test_leaves_torch_strings_outside_build_system_alone(
    tmp_path: Path, other_table: str
) -> None:
    """Only the [build-system] pin is counted and retargeted."""
    build_system = '[build-system]\nrequires = ["wheel", "torch==2.14.0"]\n'

    result = _before_all(tmp_path, f"{build_system}\n{other_table}")

    assert result.returncode == 0, result.stderr
    retargeted = (tmp_path / "project" / "pyproject.toml").read_text()
    pinned = build_system.replace("torch==2.14.0", f"torch=={TORCH}")
    assert retargeted == f"{pinned}\n{other_table}"


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("TORCH_XPU_VERSION", None),
        ("TORCH_XPU_VERSION", "2.15.0"),
        ("XPU_SYCL_RUNTIME_VERSION", None),
    ],
    ids=["no-torch", "non-xpu-torch", "no-sycl-runtime"],
)
def test_requires_the_resolved_xpu_toolchain(
    tmp_path: Path, variable: str, value: str | None
) -> None:
    """The workflow must pass the XPU torch and its SYCL runtime version."""
    result = _before_all(tmp_path, PYPROJECT.read_text(), **{variable: value})

    assert result.returncode != 0
    assert variable in result.stderr
