# SPDX-License-Identifier: Apache-2.0
"""Every benchmark CLI must be able to print ``--help``.

argparse expands a help string with ``help % params`` when it formats the help
text, so a literal ``%`` that is not written ``%%`` raises ``ValueError`` and
``--help`` fails instead of printing. These scripts carry percentages in their
help text, so the whole ``benchmarks/`` tree is checked rather than one script.
"""

# Standard
from pathlib import Path
import ast

# Third Party
import pytest

_BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"


class _AnyKey(dict):
    """Stands in for argparse's params, which supply ``%(default)s`` and friends."""

    def __missing__(self, key: str) -> str:
        return ""


def _help_literals(path: Path) -> list[tuple[int, str]]:
    """The line and value of every literal ``help=`` passed to add_argument."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
        if name != "add_argument":
            continue
        for keyword in node.keywords:
            if keyword.arg != "help":
                continue
            value = keyword.value
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                found.append((value.lineno, value.value))
    return found


def _scripts() -> list[Path]:
    return sorted(p for p in _BENCHMARKS.rglob("*.py") if p.is_file())


@pytest.mark.parametrize("script", _scripts(), ids=lambda p: p.name)
def test_help_strings_survive_argparse_expansion(script: Path) -> None:
    """A help string that argparse cannot expand breaks ``--help`` entirely."""
    broken = []
    for lineno, text in _help_literals(script):
        try:
            text % _AnyKey()
        except ValueError as exc:
            broken.append(f"{script.name}:{lineno}: {exc} in {text!r}")
    assert not broken, "write a literal percent as %%:\n" + "\n".join(broken)
