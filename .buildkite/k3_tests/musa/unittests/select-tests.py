# SPDX-License-Identifier: Apache-2.0
"""Print MUSA pytest selection arguments, one per line."""

# Standard
from pathlib import Path
import sys

# Mirror the XPU unit lane's file scopes without depending on its runner.
TEST_PATTERNS = (
    "tests/test_*.py",
    "tests/cli/**/test_*.py",
    "tests/v1/**/test_*.py",
)


def discover_tests(root: Path) -> list[str]:
    """Return sorted test paths matching the shared accelerator allowlist.

    Args:
        root: Repository root from which the test patterns are resolved.

    Returns:
        Relative POSIX paths for all regular files matching the allowlist.
    """
    selected = {
        path.relative_to(root).as_posix()
        for pattern in TEST_PATTERNS
        for path in root.glob(pattern)
        if path.is_file()
    }
    return sorted(selected)


def main() -> None:
    """Emit the MUSA marker expression and the discovered test files."""
    paths = discover_tests(Path.cwd())
    if not paths:
        sys.exit("no MUSA unit-test files found under tests")

    print("-m")
    print("not cuda and not xpu")
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
