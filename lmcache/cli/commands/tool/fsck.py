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
import json
import sys

# First Party
from lmcache.cli.commands.base import BaseCommand

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.l2_adapters.fs_integrity import FsckReport

EXIT_PROBLEMS = 1
EXIT_USAGE = 2
EXIT_IO_ERROR = 3


def _resolve_path(path: Path) -> Path:
    """Resolve symlinks and relative segments, converting loop errors to OSError.

    Args:
        path: Filesystem path to resolve.

    Returns:
        The resolved absolute path.

    Raises:
        OSError: If resolution fails, including symlink loops.
    """
    try:
        return path.resolve()
    except RuntimeError as exc:
        # Path.resolve() raises RuntimeError rather than OSError on symlink loops.
        raise OSError(str(exc)) from exc


def _validate_output_path(
    output: str | Path,
    scan_root: str | Path,
    tmp_dir: str | None = None,
) -> Path:
    """Validate that the report output path lies outside the scanned tree.

    Resolves symlinks and relative segments on both paths so writing the
    report cannot overwrite cache objects or add files inside the scanned
    directory (or an external staging directory reached via ``--tmp-dir``).

    Args:
        output: Requested ``--output`` file path.
        scan_root: FS L2 directory passed to ``fsck``.
        tmp_dir: Optional relative staging directory passed to ``--tmp-dir``.

    Returns:
        The resolved output path outside the scanned tree.

    Raises:
        ValueError: If ``output`` resolves to ``scan_root``, inside
            ``scan_root``, or inside a valid ``tmp_dir``.
        OSError: If a path cannot be resolved (for example a symlink loop).
    """
    output_path = Path(output)
    resolved_output = _resolve_path(output_path)
    root_path = Path(scan_root)
    resolved_root = _resolve_path(root_path)
    if resolved_output.is_relative_to(resolved_root):
        raise ValueError(
            f"--output path must be outside the scanned directory: {output_path}"
        )

    if tmp_dir:
        relative_tmp = Path(tmp_dir)
        if not relative_tmp.is_absolute() and ".." not in relative_tmp.parts:
            candidate_tmp = root_path / relative_tmp
            if candidate_tmp.is_dir():
                resolved_tmp = _resolve_path(candidate_tmp)
                if resolved_output.is_relative_to(resolved_tmp):
                    raise ValueError(
                        "--output path must be outside the scanned tmp directory: "
                        f"{output_path}"
                    )

    return resolved_output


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
        if output:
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
            # A non-UTF-8 filename arrives surrogate-escaped; strict UTF-8
            # would raise and leave a truncated report. Render those bytes as
            # \xff escapes instead, so the operator can still find the file.
            # The JSON path is safe because json.dumps keeps ensure_ascii=True.
            try:
                output_path.write_text(
                    text + "\n", encoding="utf-8", errors="backslashreplace"
                )
            except OSError as exc:
                print(f"fsck: cannot write report: {exc}", file=sys.stderr)
                sys.exit(EXIT_IO_ERROR)
        if not report.clean:
            sys.exit(EXIT_PROBLEMS)
