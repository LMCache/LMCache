# SPDX-License-Identifier: Apache-2.0
"""``lmcache tool fsck`` — read-only integrity check for an FS L2 directory.

Usage::

    lmcache tool fsck /mnt/cache --json
    lmcache tool fsck /mnt/cache --tmp-dir staging
"""

# Future
from __future__ import annotations

# Standard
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


def _reject_if_protected(
    path: Path,
    output_display: str,
    protected: list[tuple[tuple[int, int], str]],
) -> None:
    """Raise ``ValueError`` if ``path`` or an ancestor matches a protected root."""
    matched = _matching_protected_root(path, protected)
    if matched is not None:
        raise ValueError(
            f"--output path must be outside the {matched}: {output_display}"
        )


def _has_non_leaf_tail(raw: str) -> bool:
    """Return whether ``raw`` ends with a separator, ``.``, or ``..``."""
    if raw.endswith(os.sep) or (os.altsep is not None and raw.endswith(os.altsep)):
        return True
    return os.path.basename(raw) in ("", ".", "..")


def _raise_if_missing_under_protected(
    missing_raw: str,
    output_display: str,
    protected: list[tuple[tuple[int, int], str]],
) -> None:
    """Raise ``ValueError`` if a missing suffix under a protected root has no ``..``.

    Walks upward from ``missing_raw`` until an existing directory is reached.
    If ``..`` appears in the missing suffix (for example ``missing/../report``),
    returns so the caller preserves ``FileNotFoundError``. Valid ``..`` segments
    before the missing suffix (for example ``cache/sub/../nested/report``) are
    resolved by the OS and checked against ``protected``.

    Args:
        missing_raw: Path whose ``os.stat`` raised ``FileNotFoundError``.
        output_display: Original user-supplied ``--output`` path for errors.
        protected: Sequence of ``((st_dev, st_ino), label)`` pairs for the
            scanned directory and any valid ``--tmp-dir``.

    Raises:
        ValueError: If the nearest existing ancestor matches a protected root
            and no ``..`` appears in the missing tail.
    """
    probe = missing_raw.rstrip(os.sep)
    if os.altsep:
        probe = probe.rstrip(os.altsep)
    missing_tail: list[str] = []
    while True:
        candidate = probe or "."
        try:
            st = os.stat(candidate)
        except FileNotFoundError:
            try:
                lst = os.lstat(candidate)
            except FileNotFoundError:
                pass
            except OSError:
                return
            else:
                if stat.S_ISLNK(lst.st_mode):
                    # Leave unresolvable dangling intermediate symlinks as
                    # FileNotFoundError (exit 3) rather than attributing them
                    # to the symlink's parent directory.
                    return
            missing_tail.append(os.path.basename(probe))
            parent = os.path.dirname(probe)
            if parent == probe:
                return
            probe = parent
            continue
        except OSError:
            return

        if ".." in missing_tail or not stat.S_ISDIR(st.st_mode):
            return
        resolved = Path(os.path.realpath(candidate, strict=True))
        _reject_if_protected(resolved, output_display, protected)
        return


def _validate_output_path(
    output: str | Path,
    scan_root: str | Path,
    tmp_dir: str | None = None,
) -> Path:
    """Resolve ``output`` via the OS and verify it lies outside the scanned tree.

    First probes the full raw path with ``os.stat`` so OS-wide limits (such as
    total symlink depth, trailing-slash semantics, and search permissions) are
    enforced identically to ``open()``. Only when ``os.stat`` raises
    ``FileNotFoundError`` does it inspect the parent directory to allow a
    missing leaf filename (or follow a dangling leaf symlink up to
    ``_MAX_SYMLINK_HOPS``). Containment is checked by ``(st_dev, st_ino)``
    identity against ``scan_root`` and any valid ``tmp_dir``.

    Args:
        output: Requested ``--output`` file path (raw string or ``Path``).
        scan_root: Existing FS L2 directory passed to ``fsck``.
        tmp_dir: Optional relative staging directory passed to ``--tmp-dir``.

    Returns:
        The resolved destination path outside the scanned tree.

    Raises:
        ValueError: If ``output`` resolves to ``scan_root``, inside
            ``scan_root``, or inside a valid ``tmp_dir``.
        OSError: If traversal fails (missing/non-directory component,
            permission denied, or symlink limit exceeded).
    """
    raw = os.fspath(output)
    output_display = raw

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

    for _ in range(_MAX_SYMLINK_HOPS + 1):
        try:
            os.stat(raw)
        except FileNotFoundError:
            pass
        else:
            resolved = Path(os.path.realpath(raw, strict=True))
            _reject_if_protected(resolved, output_display, protected)
            return resolved

        if _has_non_leaf_tail(raw):
            _raise_if_missing_under_protected(raw, output_display, protected)
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), raw)

        parent_raw, leaf = os.path.split(raw)
        parent_dir = parent_raw or "."
        try:
            parent_st = os.stat(parent_dir)
        except FileNotFoundError:
            _raise_if_missing_under_protected(parent_dir, output_display, protected)
            raise
        if not stat.S_ISDIR(parent_st.st_mode):
            raise NotADirectoryError(
                errno.ENOTDIR, os.strerror(errno.ENOTDIR), parent_dir
            )
        resolved_parent = Path(os.path.realpath(parent_dir, strict=True))
        candidate = resolved_parent / leaf

        try:
            leaf_st = candidate.lstat()
        except FileNotFoundError:
            _reject_if_protected(resolved_parent, output_display, protected)
            return candidate

        if stat.S_ISLNK(leaf_st.st_mode):
            link_target = os.readlink(candidate)
            raw = (
                link_target
                if os.path.isabs(link_target)
                else os.path.join(str(resolved_parent), link_target)
            )
            continue

        _reject_if_protected(candidate, output_display, protected)
        return candidate

    raise OSError(errno.ELOOP, os.strerror(errno.ELOOP), output_display)


def _write_report_file(output_path: Path, text: str) -> None:
    """Write ``text`` to ``output_path`` without truncating shared hardlinks.

    Regular and newly created report files are written to a sibling temporary
    file and moved into place with ``os.replace``. Existing regular files must
    be writable and keep their original permission bits. Non-regular special
    targets (such as ``/dev/null`` or a FIFO) are written directly.

    Args:
        output_path: Validated destination path outside the scanned tree.
        text: Report body without the trailing newline.

    Raises:
        OSError: If ``output_path`` is a directory, is not writable, or
            writing fails.
    """
    payload = text + "\n"
    existing_mode: int | None = None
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
        if not is_special:
            if not os.access(output_path, os.W_OK):
                raise PermissionError(
                    errno.EACCES, os.strerror(errno.EACCES), str(output_path)
                )
            existing_mode = stat.S_IMODE(st.st_mode)

    if is_special:
        # A non-UTF-8 filename arrives surrogate-escaped; strict UTF-8 would
        # raise and leave a truncated report. Render escaped bytes as \xff.
        output_path.write_text(payload, encoding="utf-8", errors="backslashreplace")
        return

    tmp_path: Path | None = None
    replaced = False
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
            if existing_mode is not None:
                os.fchmod(handle.fileno(), existing_mode)
            handle.write(payload)
        os.replace(tmp_path, output_path)
        replaced = True
    finally:
        if tmp_path is not None and not replaced:
            try:
                tmp_path.unlink()
            except FileNotFoundError:
                pass
            except OSError as cleanup_exc:
                print(
                    f"fsck: failed to remove temporary report {tmp_path}: "
                    f"{cleanup_exc}",
                    file=sys.stderr,
                )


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

        if not os.fspath(args.path):
            print("fsck: path must not be empty", file=sys.stderr)
            sys.exit(EXIT_USAGE)

        try:
            root_st = os.stat(args.path)
        except (FileNotFoundError, NotADirectoryError):
            scan_root_is_dir = False
        except OSError as exc:
            print(f"fsck: scan failed: {exc}", file=sys.stderr)
            sys.exit(EXIT_IO_ERROR)
        else:
            scan_root_is_dir = stat.S_ISDIR(root_st.st_mode)

        output = getattr(args, "output", None)
        output_path: Path | None = None
        if output and scan_root_is_dir:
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
