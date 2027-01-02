# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for lmcache bench engine --workload long-doc-replay."""

# Standard
import argparse
import sys

# First Party
from lmcache.cli.main import main as cli_main


def main() -> None:
    """Run the engine benchmark using the original script arguments."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--base-url", "--engine-url")
    opts, remaining = parser.parse_known_args(sys.argv[1:])
    if opts.base_url and (opts.host or opts.port):
        parser.error("Cannot use --host/--port and --base-url together.")
    url = opts.base_url or f"http://{opts.host or 'localhost'}:{opts.port or 8000}/v1"
    cli_main(
        [
            "bench",
            "engine",
            "--workload",
            "long-doc-replay",
            "--engine-url",
            url,
            *remaining,
        ]
    )


if __name__ == "__main__":
    main()
