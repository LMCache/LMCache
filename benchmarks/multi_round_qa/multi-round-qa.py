# SPDX-License-Identifier: Apache-2.0
"""Compatibility entry point for lmcache bench engine --workload multi-round-qa."""

# Standard
import argparse
import sys

# First Party
from lmcache.cli.main import main as cli_main


def main() -> None:
    """Run the engine benchmark using the original script arguments."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--process-summary")
    options, _ = parser.parse_known_args()
    if options.process_summary:
        # First Party
        from lmcache.cli.commands.bench.engine_bench.workloads.chat_replay import (
            process_output,
        )

        process_output(options.process_summary)
        return
    cli_main(["bench", "engine", "--workload", "multi-round-qa", *sys.argv[1:]])


if __name__ == "__main__":
    main()
