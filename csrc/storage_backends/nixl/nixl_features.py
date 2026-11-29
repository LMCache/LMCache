# SPDX-License-Identifier: Apache-2.0
"""Compile-time detection of the optional NIXL #1274 tracking API."""

# Standard
from collections.abc import Sequence
import os
import shlex
import subprocess


def tracking_macros(include_dirs: Sequence[str]) -> list[tuple[str, str]]:
    """Return the tracking define only when the installed SDK compiles its API.

    Args:
        include_dirs: NIXL development-header search directories.

    Returns:
        Extension macros; empty for SDKs without per-entry tracking.

    Raises:
        OSError: If the configured C++ compiler cannot be executed.
        subprocess.TimeoutExpired: If the compiler probe exceeds 30 seconds.
    """
    source = r"""
#include <nixl.h>
static_assert(requires(nixlAgent &agent, nixlXferReqH *handle,
                      nixl_xfer_entry_events_t &events, nixl_opt_args_t &options) {
    agent.getXferStatus(handle, events);
    options.trackFlags;
});
int main() {
    return NIXL_IN_PROG_WITH_ERR + NIXL_XFER_TRACK_ERRORS + NIXL_XFER_TRACK_SUCCESSES;
}
"""
    result = subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++20",
            "-fsyntax-only",
            "-x",
            "c++",
            *(f"-I{directory}" for directory in include_dirs),
            "-",
        ],
        input=source,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    return [("LMCACHE_NIXL_HAS_XFER_EVENTS", "1")] if result.returncode == 0 else []
