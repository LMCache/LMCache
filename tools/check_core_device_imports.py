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
    device_prefix = _DEVICE_PACKAGE + "."
    for module in modules:
        if not module.startswith(device_prefix):
            continue
        package = module.rpartition(".")[0]
        while package == _DEVICE_PACKAGE or package.startswith(device_prefix):
            known_modules.add(package)
            package = package.rpartition(".")[0]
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
