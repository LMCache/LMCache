# SPDX-License-Identifier: Apache-2.0

# Standard
from pathlib import Path
import os
import subprocess

# Third Party
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "tools" / "ensure_rust.sh"


@pytest.mark.parametrize("compiler_override", ["RUSTC", "CARGO_BUILD_RUSTC"])
def test_bare_rustc_uses_validated_compiler(
    tmp_path: Path, compiler_override: str
) -> None:
    crate = tmp_path / "rust" / "core"
    crate.mkdir(parents=True)
    (crate / "Cargo.toml").write_text('[package]\nrust-version = "1.90"\n')

    path_bin = tmp_path / "path-bin"
    path_bin.mkdir()
    selected_bin = tmp_path / "selected-bin"
    selected_bin.mkdir()
    selected_rustc = selected_bin / "rustc"
    for executable, body in (
        (path_bin / "cargo", "echo 'cargo 1.90.0'"),
        (path_bin / "rustc", "echo 'rustc 1.70.0'"),
        (selected_rustc, "echo 'rustc 1.90.0'"),
        (path_bin / "rustup", "exit 1"),
    ):
        executable.write_text(f"#!/bin/sh\n{body}\n")
        executable.chmod(0o755)

    result = subprocess.run(
        [
            "/bin/sh",
            "-ec",
            """rustc -V
            . "$1"
            sh -ec 'rustc -V; "$RUSTC" -V'
            """,
            "sh",
            str(SCRIPT),
        ],
        cwd=tmp_path,
        env={
            "PATH": f"{path_bin}{os.pathsep}{os.defpath}",
            "CARGO_HOME": str(tmp_path / "cargo-home"),
            compiler_override: str(selected_rustc),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "rustc 1.70.0",
        "rustc 1.90.0",
        "rustc 1.90.0",
    ]
