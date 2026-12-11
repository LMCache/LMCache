# SPDX-License-Identifier: Apache-2.0
"""Keep server Core on the public platform interface and factory boundary."""

# Standard
from functools import cache
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import argparse
import ast
import re
import sys

# Third Party
from check_module_deps import (
    ROOT,
    RULES,
    collect_modules,
    load_rules,
    module_imports,
    part_of,
)

_DEVICE_PACKAGE = "lmcache.v1.platform.devices"
_EXTENSION_SUFFIXES = {".so", ".pyd", ".abi3.so", *EXTENSION_SUFFIXES}
_TAGGED_EXTENSION_SUFFIX = re.compile(
    r"\.cpython-[0-9]{2,}[a-z]*(?:-[A-Za-z0-9_]+)*\.so"
    r"|\.cp[0-9]{2,}t?-win(?:32|_[a-z0-9_]+)\.pyd"
)


def _initializer_bindings(path: Path) -> set[str]:
    """Find names bound by direct assignments or definitions in an initializer."""
    bindings: set[str] = set()
    for statement in ast.parse(path.read_bytes(), str(path)).body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del):
                bindings.discard(node.id)
            elif isinstance(node, ast.ExceptHandler) and node.name is not None:
                # Python clears the exception name when the handler exits.
                bindings.discard(node.name)
        if isinstance(statement, ast.Assign):
            bindings.update(
                target.id for target in statement.targets if isinstance(target, ast.Name)
            )
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            if isinstance(statement.target, ast.Name):
                bindings.add(statement.target.id)
        elif isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bindings.add(statement.name)
    return bindings


def main(argv: list[str] | None = None) -> int:
    """Report direct imports of concrete devices from server Core."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    rules = load_rules(args.root / RULES)
    modules = collect_modules(args.root)
    known_modules = set(modules).union(rules.core_device_native_modules)
    for native_module in rules.core_device_native_modules:
        parent = native_module.rpartition(".")[0]
        while parent == _DEVICE_PACKAGE or parent.startswith(_DEVICE_PACKAGE + "."):
            known_modules.add(parent)
            parent = parent.rpartition(".")[0]
    device_root = args.root.joinpath(*_DEVICE_PACKAGE.split("."))
    if device_root.is_dir():
        known_modules.add(_DEVICE_PACKAGE)
        for path in device_root.rglob("*"):
            if path.is_dir():
                known_modules.add(".".join(path.relative_to(args.root).parts))
            elif path.suffix in (".so", ".pyd") and path.is_file():
                module_name, dot, suffix = path.name.partition(".")
                extension_suffix = dot + suffix
                if not module_name or (
                    extension_suffix not in _EXTENSION_SUFFIXES
                    and not _TAGGED_EXTENSION_SUFFIX.fullmatch(extension_suffix)
                ):
                    continue
                module_path = path.with_name(module_name).relative_to(args.root)
                known_modules.add(".".join(module_path.parts))
    @cache
    def package_bindings(package: str) -> set[str]:
        path = modules.get(package)
        if path is None or path.name != "__init__.py":
            return set()
        return _initializer_bindings(path)

    implementations = (_DEVICE_PACKAGE, *rules.core_device_native_modules)
    failed = False
    for module, path in modules.items():
        if part_of(module, rules) != "server":
            continue
        allowed = rules.core_device_assembly.get(module, [])
        imports = module_imports(
            module, path, known_modules, rules, package_bindings=package_bindings
        )
        for line, target in dict.fromkeys(imports):
            if target in allowed or not any(
                target == package or target.startswith(package + ".")
                for package in implementations
            ):
                continue
            print(
                f"{path.relative_to(args.root).as_posix()}:{line}: "
                f"Core imports {target}. Use a platform interface or factory."
            )
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
