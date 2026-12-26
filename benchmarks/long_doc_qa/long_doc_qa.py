# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for lmcache bench engine long-doc-replay."""

# Standard
import sys

# First Party
from lmcache.cli.main import main as cli_main


def main() -> None:
    """Run the engine benchmark using the original script arguments."""
    cli_main(["bench", "engine", "long-doc-replay", *sys.argv[1:]])


if __name__ == "__main__":
    main()
