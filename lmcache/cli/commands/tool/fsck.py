# SPDX-License-Identifier: Apache-2.0
"""``lmcache tool fsck`` — read-only integrity check for an FS L2 directory.

Usage::

    lmcache tool fsck /mnt/cache --json
    lmcache tool fsck /mnt/cache --tmp-dir staging
"""

# Future
from __future__ import annotations

# Standard
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING
import argparse
import errno
import json
import os
import stat
import sys
import tempfile

# First Party
from lmcache.cli.commands.base import BaseCommand

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.l2_adapters.fs_integrity import FsckReport

EXIT_PROBLEMS = 1
EXIT_USAGE = 2
EXIT_IO_ERROR = 3

_MAX_SYMLINK_HOPS = 40


def _dir_identity(path: Path) -> tuple[int, int]:
    """Return the ``(st_dev, st_ino)`` filesystem identity of ``path``."""
    st = path.stat()
    return (st.st_dev, st.st_ino)


def _matching_protected_root(
    path: Path,
    protected: list[tuple[tuple[int, int], str]],
) -> str | None:
    """Return the label of a protected root matching ``path`` or an ancestor.

    Compares filesystem ``(st_dev, st_ino)`` identities rather than path
    strings so case-insensitive filesystems (such as macOS APFS) and bind or
    symlink aliases are handled accurately.

    Args:
        path: Resolved target path whose own entry or parent directory exists.
        protected: Sequence of ``((st_dev, st_ino), label)`` pairs for the
            scanned directory and any valid ``--tmp-dir``.

    Returns:
        The matching root label if ``path`` equals or lies inside a protected
        root, or ``None`` otherwise.
    """
    identities = dict(protected)
    try:
        st = path.stat()
    except FileNotFoundError:
        candidate = path.parent
    else:
        label = identities.get((st.st_dev, st.st_ino))
        if label is not None:
            return label
        candidate = path.parent

    for ancestor in (candidate, *candidate.parents):
        st = ancestor.stat()
        label = identities.get((st.st_dev, st.st_ino))
        if label is not None:
            return label
    return None


def _split_path_components(raw: str) -> tuple[bool, list[str]]:
    """Split a path string into ``(is_absolute, components)`` preserving dots.

    A trailing separator appends ``"."`` so strict traversal enforces that the
    preceding component resolves to an existing directory.

    Args:
        raw: Raw path string.

    Returns:
        A ``(is_absolute, components)`` tuple.
    """
    is_abs = os.path.isabs(raw)
    trailing_sep = raw.endswith(os.sep) or (
        os.altsep is not None and raw.endswith(os.altsep)
    )
    normalized = raw.replace(os.altsep, os.sep) if os.altsep else raw
    parts = [part for part in normalized.split(os.sep) if part]
    if trailing_sep:
        parts.append(".")
    return is_abs, parts


def _validate_output_path(
    output: str | Path,
    scan_root: str | Path,
    tmp_dir: str | None = None,
) -> Path:
    """Strictly resolve ``output`` and verify it lies outside the scanned tree.

    Traverses every directory component like POSIX ``open()`` without
    collapsing ``..`` across missing, non-directory, or cyclic-symlink
    segments. Containment is checked by ``(st_dev, st_ino)`` identity against
    ``scan_root`` and any valid ``tmp_dir`` so symlinks and case-insensitive
    aliases cannot write inside the scanned directory or staging directory.

    Args:
        output: Requested ``--output`` file path.
        scan_root: Existing FS L2 directory passed to ``fsck``.
        tmp_dir: Optional relative staging directory passed to ``--tmp-dir``.

    Returns:
        The strictly resolved destination path outside the scanned tree.

    Raises:
        ValueError: If ``output`` resolves to ``scan_root``, inside
            ``scan_root``, or inside a valid ``tmp_dir``.
        OSError: If an intermediate path component is missing, is not a
            directory, or encounters a symlink loop.
    """
    output_path = Path(output)
    raw = os.fspath(output_path)
    if not raw:
        raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), raw)

    root_path = Path(scan_root)
    root_id = _dir_identity(root_path)
    protected: list[tuple[tuple[int, int], str]] = [(root_id, "scanned directory")]
    if tmp_dir:
        relative_tmp = Path(tmp_dir)
        if not relative_tmp.is_absolute() and ".." not in relative_tmp.parts:
            candidate_tmp = root_path / relative_tmp
            if candidate_tmp != root_path and candidate_tmp.is_dir():
                tmp_id = _dir_identity(candidate_tmp)
                if tmp_id != root_id:
                    protected.append((tmp_id, "scanned tmp directory"))

    is_abs, parts = _split_path_components(raw)
    current = Path(os.sep) if is_abs else Path.cwd().resolve(strict=True)
    queue: deque[str] = deque(parts)
    symlink_hops = 0

    while queue:
        part = queue.popleft()
        if part == ".":
            continue
        if part == "..":
            current = current.parent
            continue

        next_path = current / part
        try:
            st = next_path.lstat()
        except FileNotFoundError:
            if not queue:
                current = next_path
                break
            if ".." not in queue:
                matched = _matching_protected_root(current, protected)
                if matched is not None:
                    raise ValueError(
                        f"--output path must be outside the {matched}: {output_path}"
                    ) from None
            raise

        if stat.S_ISLNK(st.st_mode):
            symlink_hops += 1
            if symlink_hops > _MAX_SYMLINK_HOPS:
                raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(output_path))
            link_is_abs, link_parts = _split_path_components(os.readlink(next_path))
            if link_is_abs:
                current = Path(os.sep)
            queue.extendleft(reversed(link_parts))
            continue

        if queue:
            if not stat.S_ISDIR(st.st_mode):
                raise NotADirectoryError(
                    errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(next_path)
                )
            current = next_path
            continue

        current = next_path

    matched = _matching_protected_root(current, protected)
    if matched is not None:
        raise ValueError(f"--output path must be outside the {matched}: {output_path}")
    return current


def _write_report_file(output_path: Path, text: str) -> None:
    """Write ``text`` to ``output_path`` without truncating shared hardlinks.

    Regular and newly created report files are written to a sibling temporary
    file and moved into place with ``os.replace``. This prevents an external
    hardlink from truncating a cached object's shared inode and avoids leaving
    a partial report on failure. Non-regular special targets (such as
    ``/dev/null`` or a FIFO) are written directly.

    Args:
        output_path: Validated destination path outside the scanned tree.
        text: Report body without the trailing newline.

    Raises:
        OSError: If ``output_path`` is a directory or writing fails.
    """
    payload = text + "\n"
    try:
        st = output_path.stat()
    except FileNotFoundError:
        is_special = False
    else:
        if stat.S_ISDIR(st.st_mode):
            raise IsADirectoryError(
                errno.EISDIR, os.strerror(errno.EISDIR), str(output_path)
            )
        is_special = not stat.S_ISREG(st.st_mode)

    if is_special:
        # A non-UTF-8 filename arrives surrogate-escaped; strict UTF-8 would
        # raise and leave a truncated report. Render escaped bytes as \xff.
        output_path.write_text(payload, encoding="utf-8", errors="backslashreplace")
        return

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            errors="backslashreplace",
            dir=output_path.parent,
            prefix=".lmcache-fsck-report-",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _escape_surrogates(text: str) -> str:
    """Render surrogate-escaped filename bytes as ``\\xff`` escapes.

    ``os.listdir`` decodes a non-UTF-8 name with ``surrogateescape``, and those
    code points cannot be encoded as UTF-8 by a strict writer or by captured
    stdout. Rendering each escaped byte back as ``\\xNN`` keeps the report
    writable and still shows the operator the raw bytes.
    """
    chars: list[str] = []
    for char in text:
        code = ord(char)
        if 0xDC80 <= code <= 0xDCFF:
            chars.append(f"\\x{code - 0xDC00:02x}")
        else:
            chars.append(char)
    return "".join(chars)


def render_report(report: FsckReport) -> str:
    """Render a human-readable report.

    Args:
        report: The scan report.

    Returns:
        The report text, one line per finding.
    """
    lines = [f"Scanned {report.files_scanned} files under {report.root}"]
    if report.clean:
        lines.append("No problems found.")
        return _escape_surrogates("\n".join(lines))
    counts = ", ".join(
        f"{count} {kind}" for kind, count in sorted(report.counts().items())
    )
    lines.append(f"Found {len(report.findings)} problems: {counts}")
    lines.extend(
        f"  [{item.kind}] {item.path}: {item.detail}" for item in report.findings
    )
    return _escape_surrogates("\n".join(lines))


def report_payload(report: FsckReport) -> dict[str, object]:
    """Return the JSON-safe form of a report.

    Args:
        report: The scan report.

    Returns:
        A JSON-serializable dictionary.
    """
    return {
        "root": report.root,
        "files_scanned": report.files_scanned,
        "clean": report.clean,
        "counts": report.counts(),
        "findings": [
            {"kind": item.kind, "path": item.path, "detail": item.detail}
            for item in report.findings
        ],
    }


class FsckCommand(BaseCommand):
    """Check an FS L2 cache directory for integrity problems (read-only)."""

    def name(self) -> str:
        return "fsck"

    def help(self) -> str:
        return "Check an FS L2 cache directory for integrity problems (read-only)."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "path",
            metavar="PATH",
            help="FS L2 base_path to scan.",
        )
        parser.add_argument(
            "--tmp-dir",
            default=None,
            metavar="REL",
            help=(
                "Configured relative_tmp_dir; its files are reported as "
                "staging leftovers."
            ),
        )
        parser.add_argument(
            "--json",
            action="store_true",
            help="Print a machine-readable JSON report.",
        )

    def execute(self, args: argparse.Namespace) -> None:
        """Run the read-only FS L2 integrity scan and emit the report.

        Validates ``--output`` before scanning when ``args.path`` is an
        existing directory so report writes cannot mutate or pollute the
        scanned directory or a configured staging directory.

        Args:
            args: Parsed CLI namespace containing ``path``, ``tmp_dir``,
                ``json``, and optional common output flags (``format``,
                ``output``, ``quiet``).

        Raises:
            SystemExit: Exits with ``1`` when integrity problems are found,
                ``2`` on usage or invalid ``--output``/``--tmp-dir`` errors,
                or ``3`` when path resolution, scanning, or writing fails.
        """
        try:
            # First Party
            from lmcache.v1.distributed.l2_adapters.fs_integrity import (
                scan_fs_directory,
            )
        except ImportError as exc:
            print(
                f"The 'lmcache fsck' command requires the full LMCache package: {exc}",
                "Install it with: pip install lmcache",
                sep="\n",
                file=sys.stderr,
            )
            sys.exit(EXIT_USAGE)

        output = getattr(args, "output", None)
        output_path: Path | None = None
        if output and Path(args.path).is_dir():
            try:
                output_path = _validate_output_path(
                    output, args.path, tmp_dir=args.tmp_dir
                )
            except ValueError as exc:
                print(f"fsck: {exc}", file=sys.stderr)
                sys.exit(EXIT_USAGE)
            except OSError as exc:
                print(f"fsck: cannot write report: {exc}", file=sys.stderr)
                sys.exit(EXIT_IO_ERROR)

        try:
            report = scan_fs_directory(args.path, tmp_dir=args.tmp_dir)
        except (NotADirectoryError, ValueError) as exc:
            print(f"fsck: {exc}", file=sys.stderr)
            sys.exit(EXIT_USAGE)
        except OSError as exc:
            print(f"fsck: scan failed: {exc}", file=sys.stderr)
            sys.exit(EXIT_IO_ERROR)

        as_json = args.json or getattr(args, "format", None) == "json"
        text = (
            json.dumps(report_payload(report), indent=2)
            if as_json
            else render_report(report)
        )
        if not getattr(args, "quiet", False):
            print(text)
        if output_path is not None:
            try:
                _write_report_file(output_path, text)
            except OSError as exc:
                print(f"fsck: cannot write report: {exc}", file=sys.stderr)
                sys.exit(EXIT_IO_ERROR)
        if not report.clean:
            sys.exit(EXIT_PROBLEMS)
