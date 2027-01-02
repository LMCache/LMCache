# SPDX-License-Identifier: Apache-2.0
"""Cross-language parity for the FS L2 long-name fallback.

Python's adapter and the native connectors both turn an ObjectKey into a
filename. A name that no longer fits NAME_MAX must become the same digest on
both sides, or a cache directory stops being readable across them.
"""

# Standard
from pathlib import Path
import shutil
import subprocess

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey, ObjectKeyIdentity
from lmcache.v1.distributed.key_codec import (
    encode_fs_filename,
    encode_fs_path,
    encode_storage_key,
)


def _long_key() -> ObjectKey:
    """A key whose legacy name exceeds NAME_MAX: 47-char path, real hash, salt."""
    return ObjectKey(
        identity=ObjectKeyIdentity(
            chunk_hash=bytes(range(32)),
            kv_rank=1,
            model_name="models--Qwen--Qwen3-1.7B/snapshots/" + "a" * 12,
            cache_salt="s" * 64,
            tags={"kv_dtype": "f8pth", "revision": "abc123"},
        )
    )


def _key_to_filename_program(tmp_path: Path) -> Path:
    """Compile the native filename helper."""
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("C++ compiler required for native filename parity")
    assert compiler is not None
    root = Path(__file__).resolve().parents[3]
    source = tmp_path / "key-filename.cpp"
    source.write_text(
        """
#include <iostream>
#include "csrc/storage_backends/keys.h"
int main(int argc, char** argv) {
  const std::string mode = argc > 2 ? argv[2] : "";
  const bool shard = mode == "shard" || mode == "shard-hierarchical";
  const bool hierarchical =
      mode == "hierarchical" || mode == "shard-hierarchical";
  auto filename =
      lmcache::connector::key_to_filename(argv[1], shard, hierarchical);
  if (argc > 3 && std::string(argv[3]) == "reverse") {
    std::cout << lmcache::connector::path_to_key(filename) << "\\n";
  } else {
    std::cout << filename << "\\n";
  }
}
"""
    )
    executable = tmp_path / "key-filename"
    subprocess.run(
        [compiler, "-std=c++17", "-I", str(root), str(source), "-o", str(executable)],
        check=True,
        capture_output=True,
    )
    return executable


def test_native_and_python_pick_the_same_digest(tmp_path: Path) -> None:
    """A 47-character path cannot carry the tag, so both sides hash the name."""
    executable = _key_to_filename_program(tmp_path)
    key = _long_key()

    native = subprocess.check_output(
        [str(executable), encode_storage_key(key)], text=True
    ).strip()
    python = encode_fs_filename(key)

    assert native == python
    assert len(native.encode()) <= 255
    assert native.startswith("l-") and native.endswith(".data")


def test_a_normal_name_is_still_the_legacy_encoding(tmp_path: Path) -> None:
    """The fallback must not touch names that already fit."""
    executable = _key_to_filename_program(tmp_path)
    key = ObjectKey(
        identity=ObjectKeyIdentity(
            chunk_hash=b"\xde\xad\xbe\xef", kv_rank=1, model_name="llama"
        )
    )

    native = subprocess.check_output(
        [str(executable), encode_storage_key(key)], text=True
    ).strip()

    assert native == encode_fs_filename(key)
    assert native == encode_fs_filename(key)


def test_sharding_keeps_the_same_digest(tmp_path: Path) -> None:
    """The shard prefix must wrap the digest, not change it."""
    executable = _key_to_filename_program(tmp_path)
    key = _long_key()

    native = subprocess.check_output(
        [str(executable), encode_storage_key(key), "shard"], text=True
    ).strip()
    digest = encode_fs_filename(key)
    chunk_hex = key.chunk_hash.hex()

    assert native == f"{chunk_hex[:2]}/{chunk_hex[2:4]}/{digest}"
    assert len(native.encode()) <= 255


def test_a_non_ascii_model_hashes_the_same_bytes(tmp_path: Path) -> None:
    """The digest is over UTF-8 bytes on both sides, not characters."""
    executable = _key_to_filename_program(tmp_path)
    key = ObjectKey(
        identity=ObjectKeyIdentity(
            chunk_hash=bytes(range(32)),
            kv_rank=1,
            model_name="models--" + "\u6a21\u578b" * 20,
            cache_salt="s" * 64,
            tags={"kv_dtype": "f8pth", "revision": "abc123"},
        )
    )

    native = subprocess.check_output(
        [str(executable), encode_storage_key(key)], text=True
    ).strip()

    assert native == encode_fs_filename(key)
    assert native.startswith("l-")


def test_native_and_python_pick_the_same_hierarchical_path(
    tmp_path: Path,
) -> None:
    executable = _key_to_filename_program(tmp_path)
    key = _long_key()
    wire = encode_storage_key(key)

    native = subprocess.check_output(
        [str(executable), wire, "hierarchical"], text=True
    ).strip()

    assert native == encode_fs_path(key)
    assert len(native.encode()) <= 4096


def test_native_sharded_hierarchical_path_matches_python(
    tmp_path: Path,
) -> None:
    executable = _key_to_filename_program(tmp_path)
    key = _long_key()
    wire = encode_storage_key(key)
    chunk_hex = key.chunk_hash.hex()

    native = subprocess.check_output(
        [str(executable), wire, "shard-hierarchical"], text=True
    ).strip()

    assert native == f"{chunk_hex[:2]}/{chunk_hex[2:4]}/{encode_fs_path(key)}"


def test_native_path_to_key_recovers_hierarchical_key(tmp_path: Path) -> None:
    executable = _key_to_filename_program(tmp_path)
    key = _long_key()
    wire = encode_storage_key(key)

    decoded = subprocess.check_output(
        [str(executable), wire, "hierarchical", "reverse"], text=True
    ).strip()

    assert decoded == wire


@pytest.mark.parametrize("salt", [".", ".."])
def test_dot_chunks_fall_back_to_digest_in_python_and_native(
    tmp_path: Path, salt: str
) -> None:
    """A split ending in a dot segment must use the digest on both sides."""
    executable = _key_to_filename_program(tmp_path)
    key = ObjectKey(
        identity=ObjectKeyIdentity(
            chunk_hash=bytes(range(32)),
            kv_rank=1,
            model_name="m" * 171,
            cache_salt=salt,
        )
    )
    wire = encode_storage_key(key)

    native = subprocess.check_output(
        [str(executable), wire, "hierarchical"], text=True
    ).strip()

    assert encode_fs_path(key) == encode_fs_filename(key)
    assert native == encode_fs_filename(key)
    assert native.startswith("l-") and "/" not in native
