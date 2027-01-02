# SPDX-License-Identifier: Apache-2.0
"""Tests for the read-only FS L2 integrity scan."""

# Standard
from pathlib import Path
import os
import subprocess
import sys

# Third Party
import pytest

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import (
    encode_fs_filename,
    encode_fs_path,
)
from lmcache.v1.distributed.l2_adapters.fs_integrity import (
    NON_CANONICAL_NAME,
    STAGING_LEFTOVER,
    UNDECODABLE_NAME,
    ZERO_BYTE_FILE,
    scan_fs_directory,
)


def _key(hash_byte: int = 1) -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes([hash_byte]) * 32,
        model_name="org/model",
        kv_rank=1,
        object_group_id=0,
    )


def _write(root, name: str, payload: bytes = b"payload"):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def test_clean_directory_has_no_findings(tmp_path):
    _write(tmp_path, encode_fs_filename(_key()))
    _write(tmp_path, encode_fs_filename(_key(2)))

    report = scan_fs_directory(tmp_path)

    assert report.clean
    assert report.files_scanned == 2
    assert report.counts() == {}


def test_foreign_file_is_undecodable(tmp_path):
    _write(tmp_path, "README.txt")

    report = scan_fs_directory(tmp_path)

    assert [item.kind for item in report.findings] == [UNDECODABLE_NAME]
    assert report.findings[0].path == "README.txt"


def test_digest_name_is_a_healthy_long_key(tmp_path):
    _write(tmp_path, "l-" + "a" * 64 + ".data")

    report = scan_fs_directory(tmp_path)

    assert report.clean
    assert report.files_scanned == 1


def test_non_canonical_name_is_reported(tmp_path):
    key = _key(0xAB)
    canonical = encode_fs_filename(key)
    non_canonical = canonical.replace(
        key.chunk_hash.hex(), key.chunk_hash.hex().upper()
    )
    assert non_canonical != canonical
    _write(tmp_path, non_canonical)

    report = scan_fs_directory(tmp_path)

    assert [item.kind for item in report.findings] == [NON_CANONICAL_NAME]


def test_subdirectories_are_not_objects(tmp_path):
    _write(tmp_path / "nested", encode_fs_filename(_key()))
    _write(tmp_path / "nested", "README.txt")

    report = scan_fs_directory(tmp_path)

    assert report.clean
    assert report.files_scanned == 0


def test_zero_byte_object_is_reported(tmp_path):
    _write(tmp_path, encode_fs_filename(_key()), payload=b"")

    report = scan_fs_directory(tmp_path)

    assert [item.kind for item in report.findings] == [ZERO_BYTE_FILE]


def test_tmp_suffix_is_a_staging_leftover(tmp_path):
    _write(tmp_path, "half-written.tmp")

    report = scan_fs_directory(tmp_path)

    assert [item.kind for item in report.findings] == [STAGING_LEFTOVER]


def test_files_under_the_configured_tmp_dir_are_leftovers(tmp_path):
    name = encode_fs_filename(_key())
    _write(tmp_path / "staging", name)

    without = scan_fs_directory(tmp_path)
    with_tmp_dir = scan_fs_directory(tmp_path, tmp_dir="staging")

    assert without.clean
    assert [item.kind for item in with_tmp_dir.findings] == [STAGING_LEFTOVER]
    assert with_tmp_dir.findings[0].path == f"staging/{name}"


def test_a_legacy_duplicate_name_is_reported_as_non_canonical(tmp_path):
    encoded = encode_fs_filename(_key(0xAB))
    legacy = encoded[: -len(".data")] + "@.data"
    _write(tmp_path, encoded)
    _write(tmp_path, legacy)

    report = scan_fs_directory(tmp_path)

    # The canonical file stays clean; the legacy name is the only finding.
    assert [item.kind for item in report.findings] == [NON_CANONICAL_NAME]
    assert report.findings[0].path == legacy


def test_zero_byte_digest_name_is_reported(tmp_path):
    _write(tmp_path, "l-" + "a" * 64 + ".data", payload=b"")

    report = scan_fs_directory(tmp_path)

    assert [item.kind for item in report.findings] == [ZERO_BYTE_FILE]


def test_a_decodable_non_utf8_name_is_a_finding(tmp_path):
    """A surrogate-escaped name must not abort the scan.

    ``encode_fs_filename`` cannot encode it, which used to surface as a
    ``ValueError`` and a usage exit.
    """
    name = os.fsdecode(b"\xff") + "@0x00000000@0@" + "ab" * 32 + ".data"
    _write(tmp_path, name)

    report = scan_fs_directory(tmp_path)

    assert [item.kind for item in report.findings] == [NON_CANONICAL_NAME]


def test_missing_directory_is_an_error(tmp_path):
    with pytest.raises(NotADirectoryError):
        scan_fs_directory(tmp_path / "missing")


@pytest.mark.parametrize("tmp_dir", ["/abs/staging", "../staging", ".", "missing"])
def test_invalid_tmp_dir_is_rejected(tmp_path, tmp_dir):
    _write(tmp_path, encode_fs_filename(_key()))

    with pytest.raises(ValueError):
        scan_fs_directory(tmp_path, tmp_dir=tmp_dir)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can read every directory")
def test_an_unreadable_tmp_dir_is_an_error(tmp_path):
    staging = tmp_path / "staging"
    _write(staging, "leftover.tmp")
    staging.chmod(0o000)
    try:
        with pytest.raises(OSError):
            scan_fs_directory(tmp_path, tmp_dir="staging")
    finally:
        staging.chmod(0o755)


@pytest.mark.parametrize(
    "key",
    [
        ObjectKey(
            chunk_hash=b"\x02" * 32,
            model_name="org/model",
            kv_rank=2,
            cache_salt="tenant",
        ),
        ObjectKey(
            chunk_hash=b"\x03" * 32,
            model_name="llama",
            kv_rank=3,
            tags={"kv_dtype": "f16"},
        ),
        ObjectKey(
            chunk_hash=b"\x04" * 32,
            model_name="model",
            kv_rank=4,
            object_group_id=7,
        ),
        ObjectKey(chunk_hash=b"\x05" * 32, model_name="m" * 240, kv_rank=5),
    ],
    ids=["salted", "tagged", "group", "digest"],
)
def test_objects_the_adapter_writes_scan_clean(tmp_path, key):
    """A healthy directory must never produce a finding.

    False positives are the dangerous failure: an operator could act on a
    report that blames live data, so every name shape the adapter writes is
    pinned to a clean scan.
    """
    _write(tmp_path, encode_fs_filename(key))

    assert scan_fs_directory(tmp_path).clean


# ------------------------------------------------------------------ P1-C
_CHILD = Path(__file__).parent / "fs" / "fs_crash" / "child.py"

_crash_only = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="crash harness is POSIX-only"
)


def _run_crash(tmp_path: Path, mode: str, op: str, at: int) -> int:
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
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    return proc.returncode


@_crash_only
def test_a_crashed_store_scans_as_staging_only(tmp_path):
    # replace@3 is the first data rename: exists and open consume calls 1 and 2.
    rc = _run_crash(tmp_path, "store", "replace", 3)
    assert rc == 42, f"crash was not injected: rc={rc}"

    report = scan_fs_directory(tmp_path)

    # The checker must classify the real crash artifacts, and must not blame
    # them as objects.
    assert {item.kind for item in report.findings} == {STAGING_LEFTOVER}


@_crash_only
def test_a_crashed_delete_scans_clean(tmp_path):
    rc = _run_crash(tmp_path, "delete", "stat", 1)
    assert rc == 42, f"crash was not injected: rc={rc}"

    # A delete is either fully applied or not applied at all.
    assert scan_fs_directory(tmp_path).clean


def _long_key() -> ObjectKey:
    return ObjectKey(
        chunk_hash=bytes(range(32)),
        model_name="models--Qwen--Qwen3-1.7B/snapshots/" + "a" * 12,
        kv_rank=1,
        cache_salt="s" * 64,
        tags={"kv_dtype": "f8pth", "revision": "abc123"},
    )


def test_hierarchical_long_name_object_is_clean(tmp_path):
    key = _long_key()
    relative = encode_fs_path(key)
    assert "/" in relative
    _write(tmp_path, relative)

    report = scan_fs_directory(tmp_path)

    assert report.clean
    assert report.files_scanned == 1


def test_malformed_hierarchical_name_is_undecodable(tmp_path):
    _write(tmp_path, "_long/not-a-key.data")

    report = scan_fs_directory(tmp_path)

    assert [item.kind for item in report.findings] == [UNDECODABLE_NAME]


def test_non_canonical_hierarchical_segmentation_is_reported(tmp_path):
    key = _long_key()
    parts = encode_fs_path(key).split("/")
    assert len(parts) == 3 and parts[0] == "_long" and len(parts[1]) > 1
    non_canonical = f"{parts[0]}/{parts[1][-1]}/{parts[1][:-1]}/{parts[2]}"
    _write(tmp_path, non_canonical)

    report = scan_fs_directory(tmp_path)

    assert [item.kind for item in report.findings] == [NON_CANONICAL_NAME]


def test_nested_staging_file_is_reported(tmp_path):
    relative = encode_fs_path(_long_key())
    _write(tmp_path / "staging", relative)

    report = scan_fs_directory(tmp_path, tmp_dir="staging")

    assert [item.kind for item in report.findings] == [STAGING_LEFTOVER]
    assert report.findings[0].path == f"staging/{relative}"
