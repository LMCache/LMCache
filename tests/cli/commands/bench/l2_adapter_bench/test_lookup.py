# SPDX-License-Identifier: Apache-2.0
"""Exercise lookup key selection against a persistent L2 adapter."""

# Standard
from pathlib import Path
import argparse
import json

# First Party
from lmcache.cli.commands.bench.l2_adapter_bench import L2AdapterBenchCommand


def test_lookup_misses_do_not_hit_an_earlier_store(tmp_path: Path) -> None:
    """An earlier, larger store must not turn the miss slice into hits."""
    command = L2AdapterBenchCommand()
    parser = argparse.ArgumentParser()
    command.register(parser.add_subparsers())
    common = [
        "l2",
        "--l2-adapter",
        json.dumps({"type": "fs", "base_path": str(tmp_path / "cache")}),
        "--warmup-rounds",
        "0",
        "--data-size-kb",
        "1",
        "--quiet",
        "--format",
        "json",
    ]

    def run(operation: str, num_keys: int) -> int:
        output = tmp_path / f"{operation}.json"
        args = parser.parse_args(
            common
            + [
                "--only",
                operation,
                "--num-keys",
                str(num_keys),
                "--lookup-max-hit-rate",
                "0.5",
                "--output",
                str(output),
            ]
        )
        command.execute(args)
        return json.loads(output.read_text())["metrics"]["op_0"]["total_success"]

    assert run("store", 16) == 16
    assert run("lookup", 8) == 4
