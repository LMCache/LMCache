# SPDX-License-Identifier: Apache-2.0
"""Exercise the production assertion hook against staged and committed changes."""

# Standard
from pathlib import Path
import os
import subprocess
import sys

HOOK = Path(__file__).resolve().parents[2] / "tools/check_production_asserts.py"


def test_production_asserts(tmp_path: Path) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True)

    def check(**refs: str) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ, GITHUB_BASE_REF="", PRE_COMMIT_FROM_REF="")
        return subprocess.run(
            [sys.executable, str(HOOK), "old.py", "new.py"],
            cwd=tmp_path,
            env=env | refs,
            capture_output=True,
            text=True,
        )

    git("init", "-q")
    git("config", "user.name", "test")
    git("config", "user.email", "test@example.org")
    git("config", "commit.gpgsign", "false")
    old = tmp_path / "old.py"
    old.write_text("assert valid\n")
    git("add", ".")
    git("commit", "-qm", "base")
    git("update-ref", "refs/remotes/origin/dev", "HEAD")
    old.write_text("# assert ignored\nassert (valid)\n")
    (tmp_path / "new.py").write_text('message = "assert ignored"\n')
    git("add", ".")
    assert check().returncode == 0

    old.write_text("assert valid\nassert valid\n")
    (tmp_path / "new.py").write_text("if enabled: assert (\n    valid\n)\n")
    git("add", ".")
    assert check().returncode == 1
    git("commit", "-qm", "change")
    result = check(GITHUB_BASE_REF="dev")
    assert result.returncode == 1
    assert "old.py:2:" in result.stdout
    assert "new.py:1:" in result.stdout
