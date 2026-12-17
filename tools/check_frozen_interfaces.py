# SPDX-License-Identifier: Apache-2.0
"""Check that frozen interfaces match tools/frozen_interfaces.lock.

A class decorated with ``@frozen_interface`` or ``@deprecated_interface(...)``
(``lmcache/v1/common/frozen_interface.py``) is a frozen interface. This script
reads every module under ``lmcache/`` with ``ast`` (nothing is imported), renders
the public surface of each frozen class as text, and compares the result with the
committed snapshot. ``--update`` rewrites the snapshot instead. A pull request
that changes the snapshot needs the ``allow-interface-change`` label; see
``docs/design/FROZEN_INTERFACES.md``.

The snapshot has one section per module that defines a frozen class:

    module lmcache/v1/example.py
      frozen class Store(ABC) doc=1f0c3a9d2b77
        decorators: @dataclass(frozen=True)
        LIMIT: int = 8
        @abstractmethod def put(self, key: str, ttl: int=30) -> bool doc=9e1b...
      non-frozen class Helper
      non-frozen def make_store

- ``frozen class`` lines give the name, the bases and a hash of the docstring.
  The lines below give the other decorators, then the public class attributes in
  source order (they are the fields of a dataclass and the members of an enum),
  then the public methods and nested classes by name. A method line holds its
  decorators (so ``@property``, ``@abstractmethod`` and
  ``@deprecated_interface('...')`` are part of the surface), the full signature
  with annotations and defaults, and a hash of its docstring.
- ``non-frozen`` lines are the explicit exceptions: the other public classes and
  functions defined at the top level of the same module. A new public class or
  function in such a module must either be decorated or be recorded here with
  ``--update``, which makes it visible in the snapshot diff. Only the name is
  recorded, so a non-frozen class can change freely.

Inside a frozen class, deprecation is written ``@deprecated_interface(...)``,
which emits the ``lmcache_deprecate`` warning itself; the check fails on
``@lmcache_deprecate`` there, and on ``@deprecated_interface`` without
parentheses anywhere.

Public means: the name does not start with an underscore. Methods with a dunder
name (``__init__``, ``__call__``) are public as well. Not covered: attributes
assigned on ``self``, members defined inside ``if`` or ``try`` blocks, inherited
members (freeze the base class too), and module-level constants and aliases.
"""

# Standard
from pathlib import Path
import argparse
import ast
import difflib
import hashlib
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCK = "tools/frozen_interfaces.lock"
DOC = "docs/design/FROZEN_INTERFACES.md"
LABEL = "allow-interface-change"
_FROZEN = "frozen_interface"
_DEPRECATED = "deprecated_interface"
_LEGACY = "lmcache_deprecate"
_HEADER = (
    "# Public surface of every frozen interface. Generated; do not edit by hand.\n"
    "# Update: python tools/check_frozen_interfaces.py --update\n"
    f"# A pull request that changes this file needs the `{LABEL}` label.\n"
    f"# See {DOC}.\n"
)
_FunctionDef = (ast.FunctionDef, ast.AsyncFunctionDef)


def _unparse(node: ast.AST) -> str:
    # Python 3.10 writes "lambda : x"; later versions write "lambda: x".
    return ast.unparse(node).replace("lambda :", "lambda:")


def _decorator_name(decorator: ast.expr) -> str:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Attribute):
        return target.attr
    return target.id if isinstance(target, ast.Name) else ""


def _is_frozen(node: ast.ClassDef) -> bool:
    return any(
        _decorator_name(d) in (_FROZEN, _DEPRECATED) for d in node.decorator_list
    )


def _other_decorators(
    node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef,
) -> str:
    return "".join(
        f"@{_unparse(d)} " for d in node.decorator_list if _decorator_name(d) != _FROZEN
    )


def _doc_hash(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    doc = ast.get_docstring(node)
    if doc is None:
        return "doc=-"
    return "doc=" + hashlib.sha256(doc.encode("utf-8")).hexdigest()[:12]


def _is_public_method(name: str) -> bool:
    return not name.startswith("_") or (name.startswith("__") and name.endswith("__"))


def _class_header(node: ast.ClassDef) -> str:
    bases = [_unparse(base) for base in node.bases]
    bases += [_unparse(keyword) for keyword in node.keywords]
    suffix = f"({', '.join(bases)})" if bases else ""
    return f"class {node.name}{suffix} {_doc_hash(node)}"


def _class_lines(node: ast.ClassDef, indent: str) -> list[str]:
    """Render the lines below the header of one frozen class."""
    lines = []
    decorators = _other_decorators(node).strip()
    if decorators:
        lines.append(f"{indent}decorators: {decorators}")
    members: list[tuple[str, list[str]]] = []
    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if not stmt.target.id.startswith("_"):
                lines.append(indent + _unparse(stmt))
        elif isinstance(stmt, ast.Assign):
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if any(not name.startswith("_") for name in names):
                lines.append(indent + _unparse(stmt))
        elif isinstance(stmt, _FunctionDef) and _is_public_method(stmt.name):
            prefix = "async def" if isinstance(stmt, ast.AsyncFunctionDef) else "def"
            returns = f" -> {_unparse(stmt.returns)}" if stmt.returns else ""
            signature = (
                f"{indent}{_other_decorators(stmt)}{prefix} {stmt.name}"
                f"({_unparse(stmt.args)}){returns} {_doc_hash(stmt)}"
            )
            members.append((stmt.name, [signature]))
        elif isinstance(stmt, ast.ClassDef) and not stmt.name.startswith("_"):
            nested = [indent + _class_header(stmt)]
            members.append((stmt.name, nested + _class_lines(stmt, indent + "  ")))
    for _, member_lines in sorted(members, key=lambda member: member[0]):
        lines += member_lines
    return lines


def _module_lines(tree: ast.Module) -> list[str]:
    """Render one module's section, or nothing if it has no frozen class."""
    entries: list[tuple[str, list[str]]] = []
    has_frozen = False
    for stmt in tree.body:
        if not isinstance(stmt, (ast.ClassDef, *_FunctionDef)):
            continue
        if stmt.name.startswith("_"):
            continue
        if isinstance(stmt, ast.ClassDef) and _is_frozen(stmt):
            has_frozen = True
            lines = [f"  frozen {_class_header(stmt)}"]
            entries.append((stmt.name, lines + _class_lines(stmt, "    ")))
        else:
            kind = "class" if isinstance(stmt, ast.ClassDef) else "def"
            entries.append((stmt.name, [f"  non-frozen {kind} {stmt.name}"]))
    if not has_frozen:
        return []
    return [line for _, lines in sorted(entries, key=lambda e: e[0]) for line in lines]


def _bare_deprecations(tree: ast.Module, path: str) -> list[str]:
    return [
        f"{path}:{decorator.lineno}: write @{_DEPRECATED}() or "
        f"@{_DEPRECATED}('replacement'), with parentheses"
        for node in ast.walk(tree)
        if isinstance(node, (ast.ClassDef, *_FunctionDef))
        for decorator in node.decorator_list
        if not isinstance(decorator, ast.Call)
        and _decorator_name(decorator) == _DEPRECATED
    ]


def _lmcache_deprecations(tree: ast.Module, path: str) -> list[str]:
    def inside(node: ast.ClassDef) -> list[ast.expr]:
        found = [d for d in node.decorator_list if _decorator_name(d) == _LEGACY]
        for stmt in node.body:
            if isinstance(stmt, _FunctionDef):
                found += [
                    d for d in stmt.decorator_list if _decorator_name(d) == _LEGACY
                ]
            elif isinstance(stmt, ast.ClassDef):
                found += inside(stmt)
        return found

    return [
        f"{path}:{decorator.lineno}: use @{_DEPRECATED}(...) instead of "
        f"@{_LEGACY} in a frozen class; it emits the same warning"
        for node in tree.body
        if isinstance(node, ast.ClassDef) and _is_frozen(node)
        for decorator in inside(node)
    ]


def scan(root: Path) -> tuple[dict[str, list[str]], list[str]]:
    """Render the snapshot section of every module that has a frozen class.

    Args:
        root: Repository root that contains ``lmcache/``.

    Returns:
        The section lines by module path (relative to ``root``, with forward
        slashes), and one message per decorator the check cannot read.

    Raises:
        OSError: If a source file cannot be read.
        SyntaxError: If a source file cannot be parsed.
    """
    sections: dict[str, list[str]] = {}
    problems: list[str] = []
    for path in sorted((root / "lmcache").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if _FROZEN not in source and _DEPRECATED not in source:
            continue
        name = path.relative_to(root).as_posix()
        tree = ast.parse(source, filename=name)
        problems += _bare_deprecations(tree, name)
        problems += _lmcache_deprecations(tree, name)
        lines = _module_lines(tree)
        if lines:
            sections[name] = lines
    return sections, problems


def render(sections: dict[str, list[str]]) -> str:
    """Return the snapshot file for ``sections``.

    Args:
        sections: The section lines by module path, as ``scan`` returns them.

    Returns:
        The full text of the snapshot file.
    """
    parts = [_HEADER]
    for module in sorted(sections):
        parts.append("\n".join([f"module {module}", *sections[module]]) + "\n")
    return "\n".join(parts)


def parse(text: str) -> dict[str, list[str]]:
    """Split a snapshot file into its module sections.

    Args:
        text: The text of a snapshot file.

    Returns:
        The section lines by module path.
    """
    sections: dict[str, list[str]] = {}
    current: list[str] = []
    for line in text.splitlines():
        if line.startswith("module "):
            current = sections.setdefault(line.removeprefix("module "), [])
        elif line.startswith("  "):
            current.append(line)
    return sections


def differences(locked: dict[str, list[str]], found: dict[str, list[str]]) -> list[str]:
    """Describe how the sources differ from the snapshot.

    Args:
        locked: The sections of the committed snapshot.
        found: The sections rendered from the sources.

    Returns:
        Output lines: per changed module a diff (``-`` is the snapshot, ``+`` is
        the source) and a note for each new undecorated public name. Empty when
        the two agree.
    """
    report: list[str] = []
    for module in sorted(locked.keys() | found.keys()):
        old, new = locked.get(module, []), found.get(module, [])
        if old == new:
            continue
        report.append(f"{module}: frozen interface differs from {LOCK}")
        diff = difflib.unified_diff(old, new, lineterm="", n=1)
        report += [line for line in diff if not line.startswith(("---", "+++"))]
        for line in new:
            kind, _, name = line.strip().partition(" ")[2].partition(" ")
            if line.startswith("  non-frozen ") and line not in old:
                what = "class" if kind == "class" else "function"
                report.append(
                    f"{module}: new public {what} {name} in a module with frozen "
                    f"interfaces; decorate it with @{_FROZEN} or record it as "
                    "non-frozen with --update"
                )
    return report


def main(argv: list[str] | None = None) -> int:
    """Return nonzero when the sources and the snapshot differ.

    Args:
        argv: Command line; ``--root DIR`` selects the repository and
            ``--update`` rewrites the snapshot instead of comparing.

    Returns:
        0 when the snapshot matches or was rewritten, otherwise 1.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument(
        "--update", action="store_true", help=f"rewrite {LOCK} from the sources"
    )
    args = parser.parse_args(argv)
    lock = args.root / LOCK
    sections, problems = scan(args.root)
    for problem in problems:
        print(problem)
    if problems:
        return 1
    expected = render(sections)
    if args.update:
        lock.write_text(expected, encoding="utf-8")
        return 0
    text = lock.read_text(encoding="utf-8") if lock.exists() else ""
    if text == expected:
        return 0
    report = differences(parse(text), sections)
    for line in report:
        print(line)
    if not report:
        print(f"{LOCK} is not in the generated format.")
    print(
        f"Frozen interfaces may not change without an approved design change. If "
        f"this one is approved, run `python tools/check_frozen_interfaces.py "
        f"--update`, commit {LOCK} and ask a maintainer for the `{LABEL}` label. "
        f"See {DOC}."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
