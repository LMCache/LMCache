# SPDX-License-Identifier: Apache-2.0
"""Check that L2 benchmark throughput counts only the data that moved."""

# Standard
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock
import argparse
import json

# Third Party
import pytest

# First Party
from lmcache.cli.commands.bench.l2_adapter_bench import L2AdapterBenchCommand
from lmcache.v1.distributed.internal_api import L2StoreResult

_MB = 1024 * 1024


def _run_bench(
    output: Path, adapter: str, operation: str, *options: str
) -> dict[str, Any]:
    """Run one operation through the public command and return its metrics."""
    command = L2AdapterBenchCommand()
    parser = argparse.ArgumentParser()
    command.register(parser.add_subparsers())
    command.execute(
        parser.parse_args(
            [
                "l2",
                "--l2-adapter",
                adapter,
                "--only",
                operation,
                "--quiet",
                "--format",
                "json",
                "--output",
                str(output),
                *options,
            ]
        )
    )
    return json.loads(output.read_text())["metrics"]["op_0"]


def test_store_rerun_over_existing_files_reports_no_throughput(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A second run skips every key, so it has no store throughput to report."""
    adapter = json.dumps({"type": "fs", "base_path": str(tmp_path / "l2")})
    output = tmp_path / "result.json"
    options = ("--num-keys", "4", "--data-size-kb", "256")

    first = _run_bench(output, adapter, "store", *options)
    first_err = capsys.readouterr().err
    second = _run_bench(output, adapter, "store", *options)
    second_err = capsys.readouterr().err

    assert first["throughput_avg_mbps"] > 0.0
    assert second["throughput_avg_mbps"] == 0.0
    assert first["data_moved_mb"] == 1.0
    assert second["data_moved_mb"] == 0.0
    assert first["total_success"] == second["total_success"] == 4
    assert "Warning: store moved" not in first_err
    assert "Warning: store moved 0.00 of 1.00 MB" in second_err


# Every round submits two 1 MB keys and lasts 0.5 s. A completion is the number
# of keys loaded, or the bytes the adapter reports for a store.
@pytest.mark.parametrize(
    ("operation", "completions", "expected_mbps", "expected_moved_mb"),
    [
        pytest.param("load", [0], 0.0, 0.0, id="load-finds-nothing"),
        pytest.param("load", [1, 0], 2.0, 1.0, id="load-finds-one-key"),
        pytest.param("store", [_MB], 2.0, 1.0, id="store-skips-one-key"),
        pytest.param("store", [4 * _MB], 4.0, 2.0, id="store-pads-to-slots"),
    ],
)
def test_throughput_counts_only_moved_payload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    operation: str,
    completions: list[int],
    expected_mbps: float,
    expected_moved_mb: float,
) -> None:
    """Skipped, missing and padding bytes never count as throughput."""
    rounds = len(completions)
    adapter = Mock()
    adapter.submit_store_task.side_effect = range(rounds)
    adapter.submit_load_task.side_effect = range(rounds)
    adapter.pop_completed_store_tasks.side_effect = [
        {task_id: L2StoreResult(True, size)} for task_id, size in enumerate(completions)
    ]
    adapter.query_load_result.side_effect = [
        Mock(popcount=Mock(return_value=loaded)) for loaded in completions
    ]
    monkeypatch.setattr(
        "lmcache.v1.distributed.l2_adapters.create_l2_adapter",
        Mock(return_value=adapter),
    )
    monkeypatch.setattr(
        "lmcache.cli.commands.bench.l2_adapter_bench.runner.wait_eventfd",
        Mock(return_value=True),
    )
    monkeypatch.setattr(
        "lmcache.cli.commands.bench.l2_adapter_bench.runner.time",
        SimpleNamespace(perf_counter=Mock(side_effect=[0.0, 0.5] * rounds)),
    )

    metrics = _run_bench(
        tmp_path / "result.json",
        '{"type":"mock","max_size_gb":0.01,"mock_bandwidth_gb":1}',
        operation,
        "--num-keys",
        "2",
        "--data-size-kb",
        "1024",
        "--rounds",
        str(rounds),
        "--warmup-rounds",
        "0",
    )

    assert metrics["throughput_avg_mbps"] == expected_mbps
    assert metrics["data_moved_mb"] == expected_moved_mb
    warned = f"Warning: {operation} moved" in capsys.readouterr().err
    assert warned == (expected_moved_mb < 2.0 * rounds)
