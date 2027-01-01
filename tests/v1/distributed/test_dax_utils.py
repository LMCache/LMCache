# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Device-DAX range validation in ``lmcache.v1.distributed.utils``."""

# Standard
from pathlib import Path
from types import SimpleNamespace
import os
import stat

# Third Party
import pytest

# First Party
from lmcache.v1.distributed import utils as lmcache_utils
from lmcache.v1.distributed.utils import check_dax_range

_FAKE_RDEV = 0x1FE0001


def _fake_devdax_node(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    backing: Path,
    *,
    size: int,
    align: int = 1 << 20,
) -> None:
    """Redirect sysfs Device-DAX lookups for ``backing`` to fake files."""
    sysfs_root = tmp_path / "sysfs"
    node = sysfs_root / f"{os.major(_FAKE_RDEV)}:{os.minor(_FAKE_RDEV)}"
    node.mkdir(parents=True, exist_ok=True)
    (node / "size").write_text(f"{size}\n", encoding="ascii")
    (node / "align").write_text(f"{align}\n", encoding="ascii")

    identity = (backing.stat().st_dev, backing.stat().st_ino)
    real_fstat = os.fstat

    def fake_fstat(fd: int) -> object:
        info = real_fstat(fd)
        if (info.st_dev, info.st_ino) == identity:
            return SimpleNamespace(st_mode=stat.S_IFCHR, st_rdev=_FAKE_RDEV)
        return info

    monkeypatch.setattr(lmcache_utils, "DAX_SYSFS_CHAR_ROOT", str(sysfs_root))
    monkeypatch.setattr(os, "fstat", fake_fstat)


class TestCheckDaxRange:
    """Boundary and type validation tests for :func:`check_dax_range`."""

    @pytest.mark.parametrize(
        "offset,size",
        [
            (-(1 << 20), 2 << 20),
            (-4096, 4096),
        ],
    )
    def test_negative_offset_is_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        offset: int,
        size: int,
    ) -> None:
        backing = tmp_path / "dax0.0"
        backing.touch()
        _fake_devdax_node(monkeypatch, tmp_path, backing, size=8 << 20)
        fd = os.open(backing, os.O_RDWR)
        try:
            with pytest.raises(RuntimeError, match="offset.*must be non-negative"):
                check_dax_range("/dev/dax0.0", fd, offset, size)
        finally:
            os.close(fd)

    @pytest.mark.parametrize(
        "offset,size",
        [
            (0, 0),
            (0, -4096),
            (16 << 20, -(8 << 20)),
        ],
    )
    def test_non_positive_size_is_rejected(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        offset: int,
        size: int,
    ) -> None:
        backing = tmp_path / "dax0.0"
        backing.touch()
        _fake_devdax_node(monkeypatch, tmp_path, backing, size=8 << 20)
        fd = os.open(backing, os.O_RDWR)
        try:
            with pytest.raises(RuntimeError, match="size.*must be positive"):
                check_dax_range("/dev/dax0.0", fd, offset, size)
        finally:
            os.close(fd)

    @pytest.mark.parametrize(
        "offset,size",
        [
            (False, 1),
            (0, True),
            (True, 1),
            (0.0, 1),
            (0, 1.0),
            ("0", 1),
        ],
    )
    def test_non_integer_or_boolean_bounds_are_rejected(
        self,
        tmp_path: Path,
        offset: object,
        size: object,
    ) -> None:
        backing = tmp_path / "dax.bin"
        backing.write_bytes(b"\0" * 8192)
        fd = os.open(backing, os.O_RDWR)
        try:
            with pytest.raises(RuntimeError, match="must be integers"):
                check_dax_range(
                    str(backing),
                    fd,
                    offset,  # type: ignore[arg-type]
                    size,  # type: ignore[arg-type]
                )
        finally:
            os.close(fd)

    def test_exact_capacity_range_is_accepted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        backing = tmp_path / "dax0.0"
        backing.touch()
        _fake_devdax_node(monkeypatch, tmp_path, backing, size=8 << 20, align=1 << 20)
        fd = os.open(backing, os.O_RDWR)
        try:
            check_dax_range("/dev/dax0.0", fd, 0, 8 << 20)
            check_dax_range("/dev/dax0.0", fd, 7 << 20, 1 << 20)
        finally:
            os.close(fd)
