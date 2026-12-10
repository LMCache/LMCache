# SPDX-License-Identifier: Apache-2.0
"""Read-only integrity scan for an FS L2 cache directory.

The FS adapters write ``<base_path>/<encoded-key>.data`` and stage each write
next to the final name, or under ``relative_tmp_dir`` when one is configured.
A process that crashed, a half-finished copy or a foreign file leaves the
directory in a state nobody can inspect afterwards, so this module reports the
structural problems an operator can act on without mutating anything.
"""

# Standard
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import re

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.key_codec import (
    encode_fs_filename,
    try_decode_fs_filename,
)

DATA_SUFFIX = ".data"
"""Suffix of a committed FS object."""

STAGING_SUFFIX = ".tmp"
"""Suffix of a staging file written without ``relative_tmp_dir``."""

UNDECODABLE_NAME = "undecodable_name"
"""A file whose name is not a recoverable object key."""

ZERO_BYTE_FILE = "zero_byte_file"
"""A decodable object file with no bytes."""

STAGING_LEFTOVER = "staging_leftover"
"""A staging file that the writer did not rename into place."""

DUPLICATE_KEY = "duplicate_key"
"""One object key reachable through more than one file name."""

NON_CANONICAL_NAME = "non_canonical_name"
"""A decodable name that is not the canonical encoding of its key."""

#: A long name replaced by its digest: ``l-<sha256>.data``. It carries no key
#: but is a healthy object, so a directory of long keys can be clean.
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


def _inspect(
    path: Path, root: Path, tmp_root: Path | None
) -> tuple[Finding | None, ObjectKey | None]:
    """Classify one file.

    Args:
        path: File to inspect.
        root: Directory being scanned.
        tmp_root: Configured staging directory, if any.

    Returns:
        ``(finding, key)``: the problem found, if any, and the decoded key of a
        committed object file.
    """
    relative = path.relative_to(root).as_posix()
    if tmp_root is not None and path.is_relative_to(tmp_root):
        return Finding(
            STAGING_LEFTOVER, relative, "staging file under the configured tmp dir"
        ), None
    if path.name.endswith(STAGING_SUFFIX):
        return Finding(
            STAGING_LEFTOVER, relative, "staging file with a .tmp suffix"
        ), None

    if _DIGEST_FS_NAME_RE.fullmatch(path.name):
        # A long key stored under its digest: healthy, the key is just not in
        # the name. #7047 adds the sidecar that makes it recoverable.
        return None, None

    key = try_decode_fs_filename(path.name) if path.name.endswith(DATA_SUFFIX) else None
    if key is None:
        return Finding(
            UNDECODABLE_NAME, relative, "name does not decode to an object key"
        ), None
    if encode_fs_filename(key) != path.name:
        return Finding(
            NON_CANONICAL_NAME,
            relative,
            "name is not the canonical encoding of its key",
        ), None

    try:
        size = path.stat().st_size
    except FileNotFoundError:
        # Evicted between the directory walk and the stat.
        return None, None
    if size == 0:
        return Finding(ZERO_BYTE_FILE, relative, "file is empty"), None
    return None, key


def scan_fs_directory(
    root: str | Path,
    *,
    tmp_dir: str | None = None,
    workers: int = 1,
) -> FsckReport:
    """Scan an FS L2 ``base_path`` without modifying it.

    Args:
        root: Directory to scan.
        tmp_dir: The adapter's ``relative_tmp_dir``, when configured; files
            under it are reported as staging leftovers. Absolute paths and
            ``..`` are rejected.
        workers: Number of threads used to inspect files. ``1`` scans
            sequentially.

    Returns:
        The scan report.

    Raises:
        NotADirectoryError: If ``root`` is not a directory.
        ValueError: If ``tmp_dir`` is absolute or escapes ``root``.
        OSError: If the directory cannot be read while scanning.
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

    # Only direct children are committed objects: the FS layout is flat. Files
    # under the configured staging directory are leftovers, and other
    # subdirectories are not part of the cache.
    files = sorted(path for path in root_path.iterdir() if path.is_file())
    if tmp_root is not None and tmp_root.is_dir():
        files.extend(sorted(path for path in tmp_root.rglob("*") if path.is_file()))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            inspected = list(
                pool.map(lambda path: _inspect(path, root_path, tmp_root), files)
            )
    else:
        inspected = [_inspect(path, root_path, tmp_root) for path in files]

    findings: list[Finding] = []
    seen: dict[ObjectKey, str] = {}
    for path, (finding, key) in zip(files, inspected, strict=True):
        if finding is not None:
            findings.append(finding)
        if key is None:
            continue
        previous = seen.get(key)
        if previous is None:
            seen[key] = path.relative_to(root_path).as_posix()
        else:
            findings.append(
                Finding(
                    DUPLICATE_KEY,
                    path.relative_to(root_path).as_posix(),
                    f"same object as {previous}",
                )
            )

    findings.sort(key=lambda item: (item.kind, item.path))
    return FsckReport(root=str(root_path), files_scanned=len(files), findings=findings)
