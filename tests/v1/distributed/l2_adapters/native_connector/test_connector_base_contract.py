# SPDX-License-Identifier: Apache-2.0
"""Native regression tests for ConnectorBase's worker-death contract."""

# Standard
from pathlib import Path
import shutil
import subprocess
import sys

# Third Party
import pytest


def test_connector_base_worker_death_contract(tmp_path: Path) -> None:
    """Compile and run connector_base.h against a fake connector.

    Covers queued-tile failure when every worker dies in ``create_connection``,
    lane and shared pools, partial worker death, unknown per-tile exceptions,
    and rejecting submissions after ``close()``.
    """
    compiler = shutil.which("g++")
    if sys.platform != "linux" or compiler is None:
        pytest.skip("Requires Linux and g++")
        return
    root = Path(__file__).resolve().parents[5]
    fixture = root / "tests/native/storage_backends/connector/test_connector_base.cpp"
    binary = tmp_path / "test_connector_base"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-UNDEBUG",
            "-pthread",
            f"-I{root / 'csrc/storage_backends'}",
            str(fixture),
            "-o",
            str(binary),
        ],
        check=True,
        timeout=60,
    )
    subprocess.run([str(binary)], check=True, timeout=60)
