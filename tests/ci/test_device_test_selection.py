# SPDX-License-Identifier: Apache-2.0
"""Check MUSA pytest selection without accelerator hardware."""

# Standard
from pathlib import Path
import subprocess
import sys

SELECTION_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / ".buildkite/k3_tests/musa/unittests/select-tests.py"
)


def test_musa_selection_collects_common_and_local_tests(tmp_path: Path) -> None:
    """Collect common and MUSA cases, excluding CUDA and XPU cases."""
    (tmp_path / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    cuda\n    musa\n    xpu\n", encoding="utf-8"
    )
    sources = {
        "tests/test_common.py": "def test_common(): pass\n",
        "tests/cli/commands/test_cli.py": "def test_cli(): pass\n",
        "tests/v1/platform/test_device.py": (
            "import pytest\n"
            "@pytest.mark.cuda\n"
            "def test_cuda(): pass\n"
            "@pytest.mark.musa\n"
            "def test_musa(): pass\n"
            "@pytest.mark.xpu\n"
            "def test_xpu(): pass\n"
        ),
        "tests/skipped/test_outside_scope.py": "raise RuntimeError('not in scope')\n",
    }
    for path, source in sources.items():
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(source, encoding="utf-8")

    selection = subprocess.check_output(
        [sys.executable, str(SELECTION_SCRIPT)], cwd=tmp_path, text=True
    ).splitlines()
    collected = subprocess.check_output(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", *selection],
        cwd=tmp_path,
        text=True,
    )
    assert "::test_common" in collected
    assert "::test_cli" in collected
    assert "::test_musa" in collected
    assert "::test_xpu" not in collected
    assert "::test_cuda" not in collected
