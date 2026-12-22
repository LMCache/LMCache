# SPDX-License-Identifier: Apache-2.0
"""Tests for the ``lmcache bench trace-analyze`` CLI command."""

# Standard
from pathlib import Path
import argparse
import json
import subprocess
import sys

# Third Party
import pytest

# First Party
from lmcache.cli.commands.bench import BenchCommand
from tests.import_utils import lmcache_subprocess_env

FIXTURE = (
    Path(__file__).parents[3] / "tools" / "data" / "trace_formats" / "lmcache.jsonl"
)


def _parse(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    BenchCommand().register(parser.add_subparsers(dest="command"))
    return parser.parse_args(["bench", "trace-analyze", *argv])


def test_registered_under_bench() -> None:
    args = _parse(["-i", str(FIXTURE)])
    assert args.bench_target == "trace-analyze"
    assert args.chunk_size == [256]
    assert args.capacity is None
    assert args.trace_format == "lmcache"
    assert args.html == "trace_analysis.html"


def test_capacity_accepts_size_suffixes() -> None:
    args = _parse(["-i", str(FIXTURE), "--capacity", "64k", "1M"])
    assert args.capacity == [64 * 1024, 2**20]


@pytest.mark.parametrize("value", ["0", "-16"])
def test_chunk_size_rejects_non_positive(
    value: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _parse(["-i", str(FIXTURE), "--chunk-size", "4", value])
    assert exc.value.code == 2
    assert "--chunk-size" in capsys.readouterr().err


def test_end_to_end_ignores_extra_structured_attributes(tmp_path: Path) -> None:
    lines = FIXTURE.read_text(encoding="utf-8").splitlines()
    batch = json.loads(lines[0])
    spans = batch["resourceSpans"][0]["scopeSpans"][0]["spans"]
    span = next(span for span in spans if span["name"] == "mp.request.trace")
    span["attributes"].append(
        {
            "key": "example.context",
            "value": {
                "kvlistValue": {
                    "values": [{"key": "source", "value": {"stringValue": "collector"}}]
                }
            },
        }
    )
    lines[0] = json.dumps(batch)
    trace = tmp_path / "enriched.jsonl"
    trace.write_text("\n".join(lines) + "\n", encoding="utf-8")

    html = tmp_path / "report.html"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "lmcache.cli.main",
            "bench",
            "trace-analyze",
            "-i",
            str(trace),
            "--chunk-size",
            "4",
            "--capacity",
            "8",
            "16",
            "--html",
            str(html),
            "--format",
            "json",
        ],
        cwd=tmp_path,
        env=lmcache_subprocess_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    out = json.loads(result.stdout)["metrics"]
    assert out["trace"]["requests"] == 4
    assert out["trace"]["total_tokens"] == 38
    rows = out["grid"]
    assert [(r["chunk_size"], r["capacity_tokens"]) for r in rows] == [
        (4, 8),
        (4, 16),
    ]
    assert rows[1]["prefix_hit_tokens"] == 12

    page = html.read_text()
    assert '"4:16"' in page and '"4:8"' in page


def test_empty_trace_exits(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    args = _parse(["-i", str(empty), "--html", str(tmp_path / "r.html"), "-q"])
    with pytest.raises(SystemExit):
        args.func(args)


def test_reinserted_chunk_counts_in_cli_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A resident suffix remains a blend hit after an oversize replay."""
    trace = tmp_path / "trace.jsonl"
    prompts = [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [1, 2, 3, 4, 5, 6, 7, 8],
        [9, 5, 6, 7, 8],
    ]
    spans = [
        {
            "name": "mp.request.trace",
            "startTimeUnixNano": str(i + 1),
            "attributes": [
                {"key": "session_id", "value": {"stringValue": str(i)}},
                {"key": "lmcache.model", "value": {"stringValue": "m"}},
                {
                    "key": "lmcache.input_ids",
                    "value": {"stringValue": json.dumps(tokens)},
                },
            ],
        }
        for i, tokens in enumerate(prompts)
    ]
    trace.write_text(
        json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": spans}]}]}) + "\n"
    )
    report = tmp_path / "report.html"
    args = _parse(
        [
            "-i",
            str(trace),
            "--chunk-size",
            "4",
            "--capacity",
            "4",
            "--html",
            str(report),
            "--format",
            "json",
        ]
    )
    args.func(args)

    row = json.loads(capsys.readouterr().out)["metrics"]["grid"][0]
    assert row["prefix_hit_tokens"] == 0
    assert row["non_prefix_hit_tokens"] == 8
