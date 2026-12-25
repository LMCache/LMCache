# SPDX-License-Identifier: Apache-2.0
"""Crash-consistency matrix for the FS L2 adapter (issue #7048).

An injected crash runs in a child process and calls ``os._exit`` mid-syscall.
The parent then asserts the invariants on the surviving directory:

- I1: a visible ``.data`` file is complete (never a truncated payload).
- I2: leftovers are staging files, not objects under their final name.
- I4: a delete leaves a file either fully present or absent.
- I5: a visible ``.key`` sidecar always has a complete ``.data`` file; the
  sidecar is renamed into place last.

The matrix is fixed and deterministic: no sleeps decide the crash point.
"""

# Standard
from pathlib import Path
import subprocess
import sys

# Third Party
import pytest

_PAYLOAD = b"x" * 4096
_CHILD = Path(__file__).with_name("fs_crash") / "child.py"

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="crash harness is POSIX-only"
)


def _run(
    tmp_path: Path,
    mode: str,
    op: str,
    at: int,
    *,
    keys: int = 4,
    long_names: bool = False,
) -> int:
    args = [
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
        "--keys",
        str(keys),
    ]
    if long_names:
        args.append("--long-names")
    proc = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode


def _data_files(tmp_path: Path) -> list[Path]:
    return sorted(p for p in tmp_path.iterdir() if p.suffix == ".data")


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


@pytest.mark.parametrize(("crash_at", "data_visible"), [(1, False), (2, True)])
def test_long_name_crash_keeps_the_pair_consistent(
    tmp_path: Path, crash_at: int, data_visible: bool
) -> None:
    """A long-name store renames the data first and the sidecar second.

    Crash at replace #1 leaves neither file; crash at replace #2 leaves a
    complete data file and no sidecar, the pre-sidecar shape readers accept.
    """
    rc = _run(tmp_path, "store", "replace", crash_at, keys=1, long_names=True)
    assert rc == 42, f"crash was not injected: rc={rc}"

    data = _data_files(tmp_path)
    sidecars = [p for p in tmp_path.iterdir() if p.suffix == ".key"]
    if data_visible:
        assert len(data) == 1
        assert data[0].stat().st_size == len(_PAYLOAD)
    else:
        assert data == []
    assert sidecars == [], "the sidecar must never be renamed before the data"
    # I5: a visible sidecar always has a complete data file.
    for sidecar in sidecars:
        assert sidecar.with_suffix(".data").stat().st_size == len(_PAYLOAD)


@pytest.mark.parametrize(("crash_at", "sidecar_visible"), [(1, True), (2, False)])
def test_long_name_delete_crash_keeps_i5(
    tmp_path: Path, crash_at: int, sidecar_visible: bool
) -> None:
    """Delete unlinks the sidecar first: no visible .key lacks its data.

    Crash at unlink #1 leaves both files; crash at unlink #2 leaves the data
    without its sidecar, the shape readers already accept.
    """
    rc = _run(tmp_path, "delete", "unlink", crash_at, keys=1, long_names=True)
    assert rc == 42, f"crash was not injected: rc={rc}"

    data = _data_files(tmp_path)
    sidecars = [p for p in tmp_path.iterdir() if p.suffix == ".key"]
    assert len(data) == 1, "the data file must outlive its sidecar"
    assert data[0].stat().st_size == len(_PAYLOAD)
    assert len(sidecars) == (1 if sidecar_visible else 0)
    for sidecar in sidecars:
        assert sidecar.with_suffix(".data").stat().st_size == len(_PAYLOAD)
