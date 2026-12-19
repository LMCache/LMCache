# SPDX-License-Identifier: Apache-2.0
"""FSL2Adapter ``relative_tmp_dir`` validation and temp-path invariants."""

# Standard
from pathlib import Path

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.l2_adapters.fs_l2_adapter import (
    FSL2Adapter,
    FSL2AdapterConfig,
)

_KEY = ObjectKey(chunk_hash=b"\xde\xad\xbe\xef", model_name="llama", kv_rank=0)


def test_empty_relative_tmp_dir_falls_back_to_tmp_suffix(tmp_path: Path) -> None:
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path), relative_tmp_dir=""))
    try:
        final, tmp = adp._key_to_file_and_tmp_path(_KEY)
        assert tmp != final
        assert tmp == final.with_suffix(".tmp")
    finally:
        adp.close()


def test_valid_relative_tmp_dir_uses_subdir(tmp_path: Path) -> None:
    adp = FSL2Adapter(
        FSL2AdapterConfig(base_path=str(tmp_path), relative_tmp_dir=".tmp")
    )
    try:
        final, tmp = adp._key_to_file_and_tmp_path(_KEY)
        assert tmp != final
        assert tmp.parent == tmp_path / ".tmp"
        assert (tmp_path / ".tmp").is_dir()
    finally:
        adp.close()


@pytest.mark.parametrize("bad_dir", [".", "./", ".//", "..", "a/../b", "/tmp"])
def test_invalid_relative_tmp_dir_rejected(tmp_path: Path, bad_dir: str) -> None:
    with pytest.raises(ValueError, match="Invalid relative_tmp_dir"):
        FSL2Adapter(
            FSL2AdapterConfig(base_path=str(tmp_path), relative_tmp_dir=bad_dir)
        )


def test_symlink_to_base_path_rejected(tmp_path: Path) -> None:
    link = tmp_path / "self_link"
    link.symlink_to(tmp_path)
    with pytest.raises(ValueError, match="Invalid relative_tmp_dir"):
        FSL2Adapter(
            FSL2AdapterConfig(base_path=str(tmp_path), relative_tmp_dir="self_link")
        )


def test_key_to_file_and_tmp_path_rejects_equal_paths(tmp_path: Path) -> None:
    adp = FSL2Adapter(FSL2AdapterConfig(base_path=str(tmp_path)))
    try:
        adp._relative_tmp_dir = Path(".")
        with pytest.raises(ValueError, match="must differ from final path"):
            adp._key_to_file_and_tmp_path(_KEY)
    finally:
        adp.close()
