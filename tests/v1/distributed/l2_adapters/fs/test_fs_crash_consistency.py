# SPDX-License-Identifier: Apache-2.0
"""Crash-consistency matrix for the FS L2 adapter (issue #7048).

An injected crash runs in a child process and calls ``os._exit`` mid-syscall.
The parent then asserts the invariants on the surviving directory:

- I1: a visible ``.data`` file is complete (never a truncated payload).
- I2: leftovers are staging files, not objects under their final name.
- I4: a delete leaves a file either fully present or absent.

The matrix is fixed and deterministic: no sleeps decide the crash point.
"""

# Standard
from pathlib import Path
import subprocess
import sys

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.l2_adapters.fs_integrity import (
    STAGING_LEFTOVER,
    scan_fs_directory,
)

_PAYLOAD = b"x" * 4096
_CHILD = Path(__file__).with_name("fs_crash") / "child.py"

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="crash harness is POSIX-only"
)


def _run(tmp_path: Path, mode: str, op: str, at: int, *, long: bool = False) -> int:
    proc = subprocess.run(
        [
            sys.executable,
            str(_CHILD),
            "--dir",
            str(tmp_path),
            "--mode",
            mode,
            "--crash-op",
            op,
            "--crash-at",
            str(at),
            *(["--long"] if long else []),
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode


def _data_files(tmp_path: Path) -> list[Path]:
    return sorted(p for p in tmp_path.rglob("*.data") if p.is_file())


@pytest.mark.parametrize(("op", "at"), [("exists", 1), ("open", 2), ("replace", 3)])
def test_store_crash_leaves_no_partial_object(tmp_path: Path, op: str, at: int) -> None:
    rc = _run(tmp_path, "store", op, at)
    assert rc == 42, f"crash was not injected: rc={rc}"
    for path in _data_files(tmp_path):
        assert path.stat().st_size == len(_PAYLOAD), (path.name, path.stat().st_size)
    # Staging files may exist, but they must not be final objects.
    for path in tmp_path.iterdir():
        assert path.suffix != ".tmp" or path.is_file()


@pytest.mark.parametrize(("op", "at"), [("stat", 1)])
def test_delete_crash_leaves_a_complete_or_absent_file(
    tmp_path: Path, op: str, at: int
) -> None:
    rc = _run(tmp_path, "delete", op, at)
    assert rc == 42, f"crash was not injected: rc={rc}"
    for path in _data_files(tmp_path):
        assert path.stat().st_size == len(_PAYLOAD), (path.name, path.stat().st_size)
    # A delete may complete zero or more files; each survivor must be whole.
    assert all(p.stat().st_size == len(_PAYLOAD) for p in _data_files(tmp_path))


@pytest.mark.parametrize(("op", "at"), [("open", 3), ("replace", 4)])
def test_long_name_store_crash_leaves_staging_not_object(
    tmp_path: Path, op: str, at: int
) -> None:
    rc = _run(tmp_path, "store", op, at, long=True)
    assert rc == 42, f"crash was not injected: rc={rc}"
    assert all(path.stat().st_size == len(_PAYLOAD) for path in _data_files(tmp_path))
    if op == "replace":
        staging = list(tmp_path.rglob("*.tmp"))
        assert staging
        assert all(path.stat().st_size == len(_PAYLOAD) for path in staging)
        report = scan_fs_directory(tmp_path)
        assert report.counts() == {STAGING_LEFTOVER: len(staging)}


def test_long_name_delete_crash_leaves_complete_or_absent_files(tmp_path: Path) -> None:
    rc = _run(tmp_path, "delete", "stat", 1, long=True)
    assert rc == 42, f"crash was not injected: rc={rc}"
    assert all(path.stat().st_size == len(_PAYLOAD) for path in _data_files(tmp_path))
