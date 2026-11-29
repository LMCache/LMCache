# SPDX-License-Identifier: Apache-2.0
"""Exercise per-entry polling and old-SDK fallback without a NIXL installation."""

# Standard
from pathlib import Path
import os
import shlex
import subprocess
import tempfile


def main() -> None:
    """Compile and run both SDK contracts with address/undefined sanitizers.

    Raises:
        subprocess.CalledProcessError: Compilation or a regression fails.
        subprocess.TimeoutExpired: Compilation or execution exceeds its bound.
    """
    tests = Path(__file__).resolve().parent
    source = tests.parents[3] / "csrc/storage_backends/nixl"
    with tempfile.TemporaryDirectory(prefix="lmcache-nixl-entries-") as directory:
        for legacy in (False, True):
            binary = Path(directory) / ("legacy" if legacy else "entries")
            subprocess.run(
                [
                    *shlex.split(os.environ.get("CXX", "c++")),
                    "-std=c++20",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsanitize=address,undefined",
                    "-DTEST_LEGACY_NIXL"
                    if legacy
                    else "-DLMCACHE_NIXL_HAS_XFER_EVENTS",
                    f"-I{tests}",
                    f"-I{source}",
                    str(tests / "test_entry_tracking.cpp"),
                    "-o",
                    str(binary),
                ],
                check=True,
                timeout=120,
            )
            subprocess.run([str(binary)], check=True, timeout=30)


if __name__ == "__main__":
    main()
