# SPDX-License-Identifier: Apache-2.0
"""Keep server Core on the public platform interface and factory boundary."""

# Standard
from pathlib import Path
import argparse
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


def main(argv: list[str] | None = None) -> int:
    """Report direct imports of concrete devices from server Core."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    rules = load_rules(args.root / RULES)
    modules = collect_modules(args.root)
    known_modules = set(modules).union(rules.core_device_native_modules)
    device_root = args.root.joinpath(*_DEVICE_PACKAGE.split("."))
    if device_root.is_dir():
        known_modules.add(_DEVICE_PACKAGE)
        for path in device_root.rglob("*"):
            if path.is_dir():
                known_modules.add(".".join(path.relative_to(args.root).parts))
            elif path.suffix in (".so", ".pyd") and path.is_file():
                # The filename can include an ABI tag after the module name.
                module_name = path.name.split(".", 1)[0]
                module_path = path.with_name(module_name).relative_to(args.root)
                known_modules.add(".".join(module_path.parts))
    implementations = (_DEVICE_PACKAGE, *rules.core_device_native_modules)
    failed = False
    for module, path in modules.items():
        if part_of(module, rules) != "server":
            continue
        allowed = rules.core_device_assembly.get(module, [])
        imports = module_imports(module, path, known_modules, rules)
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
