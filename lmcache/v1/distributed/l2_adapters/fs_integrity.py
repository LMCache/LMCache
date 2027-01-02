# SPDX-License-Identifier: Apache-2.0
"""Read-only integrity scan for an FS L2 cache directory.

The FS adapters write ``<base_path>/<encoded-key>.data`` and stage each write
next to the final name, or under ``relative_tmp_dir`` when one is configured.
A process that crashed, a half-finished copy or a foreign file leaves the
directory in a state nobody can inspect afterwards, so this module reports the
structural problems an operator can act on without mutating anything.

Run the scan against a quiesced cache (server stopped or writes drained): an
in-flight store's staging file looks exactly like a leftover.
"""

# Standard
from dataclasses import dataclass, field
from pathlib import Path
import os
import re

# First Party
from lmcache.v1.distributed.key_codec import (
    FS_LONG_PATH_DIR,
    encode_fs_path,
    try_decode_fs_path,
)

DATA_SUFFIX = ".data"
"""Suffix of a committed FS object."""

STAGING_SUFFIX = ".tmp"
"""Suffix of a staging file written without ``relative_tmp_dir``."""

UNDECODABLE_NAME = "undecodable_name"
"""A file whose name is not a recoverable object key."""

ZERO_BYTE_FILE = "zero_byte_file"
"""An object file with no bytes."""

STAGING_LEFTOVER = "staging_leftover"
"""A staging file that the writer did not rename into place."""

NON_CANONICAL_NAME = "non_canonical_name"
"""A decodable name that is not the canonical encoding of its key."""

#: A long name replaced by its digest: ``l-<sha256>.data``. It carries no key
#: but is a healthy object when non-empty, so a directory of long keys can be
#: clean.
_DIGEST_FS_NAME_RE = re.compile(r"l-[0-9a-f]{64}\.data")


@dataclass(frozen=True)
class Finding:
    """One problem found in a cache directory.

    Attributes:
        kind: One of the module-level finding kinds.
        path: File path relative to the scanned root.
        detail: Human-readable explanation of the finding.
    """

    kind: str
    path: str
    detail: str = ""


@dataclass
class FsckReport:
    """Result of scanning one cache directory.

    Attributes:
        root: The scanned directory, as given by the caller.
        files_scanned: Number of files inspected.
        findings: Problems found, ordered by ``(kind, path)``.
    """

    root: str
    files_scanned: int = 0
    findings: list[Finding] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        """Whether the scan found no problems."""
        return not self.findings

    def counts(self) -> dict[str, int]:
        """Return the number of findings per kind."""
        counts: dict[str, int] = {}
        for finding in self.findings:
            counts[finding.kind] = counts.get(finding.kind, 0) + 1
        return counts


def _size_finding(path: Path, relative: str) -> Finding | None:
    """Report an empty object file, skipping one evicted mid-scan."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return None
    if size == 0:
        return Finding(ZERO_BYTE_FILE, relative, "file is empty")
    return None


def _inspect(path: Path, root: Path, tmp_root: Path | None) -> Finding | None:
    """Classify one file.

    Args:
        path: File to inspect.
        root: Directory being scanned.
        tmp_root: Configured staging directory, if any.

    Returns:
        The problem found, if any.
    """
    relative = path.relative_to(root).as_posix()
    if tmp_root is not None and path.is_relative_to(tmp_root):
        return Finding(
            STAGING_LEFTOVER, relative, "staging file under the configured tmp dir"
        )
    if path.name.endswith(STAGING_SUFFIX):
        return Finding(STAGING_LEFTOVER, relative, "staging file with a .tmp suffix")

    if path.parent == root and _DIGEST_FS_NAME_RE.fullmatch(path.name):
        # A legacy long key stored under its digest: healthy while non-empty;
        # the key is just not in the name.
        return _size_finding(path, relative)

    key = try_decode_fs_path(relative) if path.name.endswith(DATA_SUFFIX) else None
    if key is None:
        return Finding(
            UNDECODABLE_NAME, relative, "name does not decode to an object key"
        )
    try:
        canonical = encode_fs_path(key)
    except UnicodeEncodeError:
        # A name decoded with surrogate escapes cannot be re-encoded: a
        # non-UTF-8 byte in model_name.
        return Finding(
            NON_CANONICAL_NAME,
            relative,
            "name cannot be encoded as its canonical name",
        )
    if canonical != relative:
        return Finding(
            NON_CANONICAL_NAME,
            relative,
            "name is not the canonical encoding of its key",
        )
    return _size_finding(path, relative)


def _walk_staging(tmp_root: Path) -> list[Path]:
    """Return every file under the staging directory, raising on walk errors.

    ``Path.rglob`` swallows permission errors, which would report an unreadable
    staging directory as a clean scan.
    """

    def _raise(error: OSError) -> None:
        raise error

    staged: list[Path] = []
    for dirpath, _dirnames, filenames in os.walk(tmp_root, onerror=_raise):
        staged.extend(Path(dirpath) / name for name in filenames)
    return staged


def scan_fs_directory(
    root: str | Path,
    *,
    tmp_dir: str | None = None,
) -> FsckReport:
    """Scan an FS L2 ``base_path`` without modifying it.

    Committed objects are direct children and files below the reserved
    ``_long/`` hierarchy. Files under the configured staging directory are
    reported as leftovers, and other subdirectories are not part of the cache.

    Args:
        root: Directory to scan.
        tmp_dir: The adapter's ``relative_tmp_dir``, when configured; files
            under it are reported as staging leftovers. Absolute paths,
            ``..``, the root itself and a missing directory are rejected.

    Returns:
        The scan report.

    Raises:
        NotADirectoryError: If ``root`` is not a directory.
        ValueError: If ``tmp_dir`` is absolute, escapes ``root``, names the
            root itself, or does not exist.
        OSError: If a directory cannot be read while scanning.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise NotADirectoryError(f"not a directory: {root_path}")
    tmp_root = None
    if tmp_dir:
        relative_tmp = Path(tmp_dir)
        if relative_tmp.is_absolute() or ".." in relative_tmp.parts:
            raise ValueError("tmp_dir must be a relative path without '..'")
        tmp_root = root_path / relative_tmp
        if tmp_root == root_path:
            raise ValueError("tmp_dir must name a subdirectory, not the root")
        if not tmp_root.is_dir():
            raise ValueError(f"tmp_dir is not a directory: {tmp_dir}")

    def _raise(error: OSError) -> None:
        raise error

    # ``scandir`` uses the directory entry type, so a regular file needs no
    # extra stat before the size check.
    with os.scandir(root_path) as entries:
        files = sorted(Path(entry.path) for entry in entries if entry.is_file())

    long_root = root_path / FS_LONG_PATH_DIR
    if long_root.is_dir():
        for dirpath, _dirnames, filenames in os.walk(long_root, onerror=_raise):
            for name in filenames:
                path = Path(dirpath) / name
                if tmp_root is not None and path.is_relative_to(tmp_root):
                    continue
                files.append(path)
        files.sort()
    if tmp_root is not None:
        files.extend(sorted(_walk_staging(tmp_root)))

    findings = [
        finding
        for path in files
        if (finding := _inspect(path, root_path, tmp_root)) is not None
    ]
    findings.sort(key=lambda item: (item.kind, item.path))
    return FsckReport(root=str(root_path), files_scanned=len(files), findings=findings)
