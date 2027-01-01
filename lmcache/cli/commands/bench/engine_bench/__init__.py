# SPDX-License-Identifier: Apache-2.0
"""``lmcache bench engine`` subpackage.

Exposes :class:`EngineBenchCommand` for auto-discovery by
:class:`~lmcache.cli.commands.base.CompositeCommand`.
"""

# Standard
from collections.abc import Sequence
import argparse

# First Party
from lmcache.cli.commands.base import BaseCommand


class EngineBenchCommand(BaseCommand):
    """Benchmark an inference engine."""

    def name(self) -> str:
        return "engine"

    def help(self) -> str:
        return "Benchmark an inference engine."

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        # First Party
        from lmcache.cli.commands.bench.engine_bench.command import (
            add_engine_arguments,
        )

        add_engine_arguments(parser)

    def register(self, subparsers: argparse._SubParsersAction) -> None:
        """Register without the common output args (--format/--output).

        The engine bench manages its own output lifecycle (CSV/JSON export,
        --quiet) so the generic _add_output_args flags are not applicable
        and would only clutter ``-h`` output.
        """
        self._register_engine(subparsers, ())

    def register_path(
        self, subparsers: argparse._SubParsersAction, route: Sequence[str]
    ) -> None:
        """Keep explicit engine options for validation when a replay is selected."""
        if route and route[0] == self.name():
            self._register_engine(subparsers, route[1:])
        else:
            super().register_path(subparsers, route)

    def execute(self, args: argparse.Namespace) -> None:
        # First Party
        from lmcache.cli.commands.bench.engine_bench.command import (
            run_engine_bench,
        )

        run_engine_bench(self, args)

    def _register_engine(
        self, subparsers: argparse._SubParsersAction, tokens: Sequence[str]
    ) -> None:
        parser = subparsers.add_parser(self.name(), help=self.help())
        self.add_arguments(parser)

        def execute(args: argparse.Namespace) -> None:
            if args.replay_profile:
                # The merged namespace cannot distinguish an explicitly supplied
                # engine default (e.g. --seed 42) from an omitted option.
                index = 0
                while index < len(tokens) and tokens[index] != args.replay_profile:
                    option = tokens[index].partition("=")[0]
                    if option != "--model":
                        parser.error(
                            f"{option} cannot be used with {args.replay_profile}"
                        )
                    index += 1 if "=" in tokens[index] else 2
                if args.model is None:
                    if args.replay_profile == "multi-round-qa":
                        parser.error("multi-round-qa requires --model")
                    args.model = "auto"
            self.execute(args)

        parser.set_defaults(func=execute)
