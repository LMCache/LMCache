# SPDX-License-Identifier: Apache-2.0
"""Reject new Python assertions without requiring a cleanup of existing ones."""

# Standard
from collections import Counter
from pathlib import Path
import ast
import os
import subprocess
import sys


def _git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def _base() -> str:
    # A local commit checks the staged tree against HEAD. PR CI checks the
    # entire branch, even when pre-commit runs on a clean checkout.
    ref = os.getenv("PRE_COMMIT_FROM_REF")
    if not ref and os.getenv("GITHUB_BASE_REF"):
        ref = "origin/" + os.environ["GITHUB_BASE_REF"]
    if ref:
        return _git("merge-base", ref, "HEAD").decode().strip()
    return "HEAD"


def _assertions(source: bytes, filename: str) -> list[ast.Assert]:
    return [
        n for n in ast.walk(ast.parse(source, filename)) if isinstance(n, ast.Assert)
    ]


def _main(files: list[str]) -> int:
    if not files:
        return 0
    base = _base()
    changes = _git(
        "diff",
        "--name-status",
        "-z",
        "--no-renames",
        "--diff-filter=AM",
        base,
        "--",
        *files,
    ).split(b"\0")[:-1]
    failed = False
    for status, raw_path in zip(changes[::2], changes[1::2], strict=True):
        path = os.fsdecode(raw_path)
        current = _assertions(Path(path).read_bytes(), path)
        if not current:
            continue
        old = _git("show", f"{base}:{path}") if status == b"M" else b""
        # Ignore line shifts and formatting, but catch a second identical assert.
        remaining = Counter(ast.dump(n) for n in _assertions(old, path))
        for node in sorted(current, key=lambda n: n.lineno):
            key = ast.dump(node)
            if remaining[key]:
                remaining[key] -= 1
                continue
            print(
                f"{path}:{node.lineno}: avoid assert in production code. "
                "Use an explicit check and raise an appropriate exception."
            )
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
