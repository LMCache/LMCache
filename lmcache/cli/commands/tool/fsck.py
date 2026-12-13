# SPDX-License-Identifier: Apache-2.0
"""``lmcache tool fsck`` — read-only integrity check for an FS L2 directory.

Usage::

    lmcache tool fsck /mnt/cache --json
    lmcache tool fsck /mnt/cache --tmp-dir staging --workers 8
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
from lmcache.cli.commands.base import BaseCommand, positive_int

if TYPE_CHECKING:
    # First Party
    from lmcache.v1.distributed.l2_adapters.fs_integrity import FsckReport

EXIT_PROBLEMS = 1
EXIT_USAGE = 2
EXIT_SCAN_ERROR = 3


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
        parser.add_argument(
            "--workers",
            type=positive_int,
            default=1,
            metavar="N",
            help="Number of scan workers (default: 1).",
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

        try:
            report = scan_fs_directory(
                args.path, tmp_dir=args.tmp_dir, workers=args.workers
            )
        except (NotADirectoryError, ValueError) as exc:
            print(f"fsck: {exc}", file=sys.stderr)
            sys.exit(EXIT_USAGE)
        except OSError as exc:
            print(f"fsck: scan failed: {exc}", file=sys.stderr)
            sys.exit(EXIT_SCAN_ERROR)

        as_json = args.json or getattr(args, "format", None) == "json"
        text = (
            json.dumps(report_payload(report), indent=2)
            if as_json
            else render_report(report)
        )
        output = getattr(args, "output", None)
        if output:
            # A non-UTF-8 filename arrives surrogate-escaped; strict UTF-8
            # would raise and leave a truncated report. Render those bytes as
            # \xff escapes instead, so the operator can still find the file.
            # The JSON path is safe because json.dumps keeps ensure_ascii=True.
            Path(output).write_text(
                text + "\n", encoding="utf-8", errors="backslashreplace"
            )
        if not getattr(args, "quiet", False):
            print(text)
        if not report.clean:
            sys.exit(EXIT_PROBLEMS)
