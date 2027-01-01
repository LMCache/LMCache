# SPDX-License-Identifier: Apache-2.0
"""Replay a small serving workload against deterministic OpenAI streams."""

# Standard
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import Mock
import csv
import json
import subprocess
import sys

# Third Party
import pytest

# First Party
from lmcache.cli.commands.bench.engine_bench.runner import RequestRunner
from lmcache.cli.commands.bench.engine_bench.workloads.chat_replay import (
    UserSessionManager,
    WorkloadConfig,
)

ROOT = Path(__file__).resolve().parents[5]
CLI = ["-m", "lmcache.cli.main", "bench", "engine"]


def _run_chat(
    tmp_path: Path, url: str, command: list[str], rounds: int, qps: int, *options: str
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            *command,
            "--base-url",
            url,
            "--model",
            "test",
            "--num-users",
            "1",
            "--num-rounds",
            str(rounds),
            "--qps",
            str(qps),
            "--shared-system-prompt",
            "2",
            "--user-history-prompt",
            "2",
            "--answer-len",
            "5",
            *options,
            "--disable-ramp-up",
            "--enforce-strict-concurrent-users",
            "--time",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def engine() -> Iterator[tuple[str, list[dict]]]:
    """Serve chat and completion chunks, recording request bodies in order."""
    requests: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            payload["user_header"] = self.headers.get("x-user-id")
            requests.append(payload)
            answer = f"answer-{len(requests)}"
            choices: list[dict[str, object]]
            if self.path.endswith("/chat/completions"):
                choices = [
                    {"delta": {"role": "assistant"}},
                    {"delta": {"content": answer}},
                ]
            else:
                choices = [{"text": ""}, {"text": answer}]
            chunks: list[dict[str, object]] = [
                {"choices": [choice]} for choice in choices
            ]
            chunks.append(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 8,
                        "completion_tokens": 1,
                        "total_tokens": 9,
                    },
                }
            )
            if payload["model"] == "empty-stream":
                chunks.clear()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in chunks:
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", requests
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


@pytest.mark.parametrize(
    "command",
    [CLI + ["long-doc-replay"], [str(ROOT / "benchmarks/long_doc_qa/long_doc_qa.py")]],
)
def test_document_replay(
    command: list[str], engine: tuple[str, list[dict]], tmp_path: Path
) -> None:
    """Both entry points prime once, replay in order, and emit CI artifacts."""
    url, requests = engine
    result = subprocess.run(
        [
            sys.executable,
            *command,
            "--base-url",
            url,
            "--model",
            "test",
            "--num-documents",
            "2",
            "--document-length",
            "2",
            "--output-len",
            "3",
            "--repeat-count",
            "2",
            "--repeat-mode",
            "tile",
            "--max-inflight-requests",
            "1",
            "--hit-miss-ratio",
            "1:1",
            "--completions",
            "--eos-token-id",
            "7",
            "--trim-fraction",
            "0.25",
            "--json-output",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert len(requests) == 5 + 2 + 4
    assert all(request["logit_bias"] == {"7": -100} for request in requests)
    assert [request["prompt"] for request in requests[5:8]] == [
        "0 hi hi",
        "1 hi hi",
        "0 hi hi",
    ]
    summary = json.loads(result.stdout.splitlines()[-1])
    assert set(summary) == {
        "query_ttft_per_prompt",
        "query_round_time_per_prompt",
        "warmup_round_time_per_prompt",
    }
    assert all(value > 0 for value in summary.values())
    with (tmp_path / "query_round.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert list(rows[0]) == [
        "prompt_id",
        "request_start",
        "ttft",
        "request_end",
        "successful",
        "is_miss",
        "ttft_time",
    ]
    assert [row["is_miss"] for row in rows] == ["False", "True"] * 2
    assert all(row["successful"] == "True" for row in rows)
    middle = sorted(float(row["ttft"]) for row in rows)[1:-1]
    assert summary["query_ttft_per_prompt"] == pytest.approx(sum(middle) / 2)
    with (tmp_path / "warmup_round.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 2


@pytest.mark.parametrize("sharegpt", [False, True])
def test_chat_replay(
    engine: tuple[str, list[dict]], tmp_path: Path, sharegpt: bool
) -> None:
    """The second turn includes the first answer and both appear in the CSV."""
    url, requests = engine
    if sharegpt:
        conversations = [{"value": f"turn-{i}", "num_tokens": 3} for i in range(4)]
        (tmp_path / "ShareGPT.json").write_text(
            json.dumps([{"num_round": 4, "conversations": conversations}])
        )
    command = (
        CLI + ["multi-round-qa"]
        if sharegpt
        else [str(ROOT / "benchmarks/multi_round_qa/multi-round-qa.py")]
    )
    options = ["--sharegpt", "--request-with-user-id"] if sharegpt else []
    _run_chat(tmp_path, url, command, 2, 10, *options)
    assert requests[10]["user_header"] == ("1" if sharegpt else None)
    assert requests[11]["messages"][1] == {"role": "assistant", "content": "answer-11"}
    if sharegpt:
        assert requests[11]["messages"][-1]["content"] == "turn-2"
        assert requests[11]["max_tokens"] == 3
    with (tmp_path / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [row["question_id"] for row in rows[:2]] == ["1", "2"]


def test_document_rejects_empty_stream(
    engine: tuple[str, list[dict]], tmp_path: Path
) -> None:
    """A stream without content or token usage must fail before reporting TTFT."""
    url, _ = engine
    result = subprocess.run(
        [
            sys.executable,
            *CLI,
            "long-doc-replay",
            "--base-url",
            url,
            "--model",
            "empty-stream",
            "--json-output",
            "--max-inflight-requests",
            "1",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 1
    assert "Request 0 failed" in result.stderr
    assert not (tmp_path / "query_round.csv").exists()


def test_fast_chat_replay(engine: tuple[str, list[dict]], tmp_path: Path) -> None:
    """A fast local user can exceed ten turns per second without overlapping turns."""
    url, requests = engine
    _run_chat(tmp_path, url, CLI + ["multi-round-qa"], 100, 50)
    assert len(requests[10:]) > 10
    assert requests[-1]["messages"][-2]["content"] == f"answer-{len(requests) - 1}"


def test_pending_turn_counted_only_in_launch_window(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A long-running turn contributes to submitted QPS once while still pending."""
    config = WorkloadConfig(
        num_users=1,
        system_prompt_len=1,
        user_info_len=1,
        answer_len=1,
        num_rounds=2,
        qps=1,
        model="test",
        enable_user_id=False,
        disable_ramp_up=True,
        enforce_strict_concurrent_users=True,
    )
    manager = UserSessionManager(config)
    manager.step(100.0, Mock(spec=RequestRunner))
    for start, expected in [(100.0, "1.0000"), (101.0, "0.0000")]:
        manager.summary(start, start + 1)
        lines = capsys.readouterr().out.splitlines()
        actual = next(line for line in lines if "Actual QPS" in line)
        assert f"{expected} reqs/s" in actual


def test_incomplete_sharegpt_session(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject inconsistent turn counts before any HTTP traffic."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ShareGPT.json").write_text(
        json.dumps([{"num_round": 6, "conversations": []}])
    )
    config = WorkloadConfig(
        num_users=1,
        system_prompt_len=1,
        user_info_len=1,
        answer_len=1,
        num_rounds=2,
        qps=1,
        model="test",
        enable_user_id=False,
    )
    with pytest.raises(ValueError, match="ShareGPT"):
        UserSessionManager(config, use_sharegpt=True)


def test_new_conversation_respects_target_rate() -> None:
    """Two turns at one QPS leave the next user due two seconds after the first."""
    config = WorkloadConfig(
        num_users=1,
        system_prompt_len=1,
        user_info_len=1,
        answer_len=1,
        num_rounds=2,
        qps=1,
        model="test",
        enable_user_id=False,
        disable_ramp_up=True,
    )
    manager = UserSessionManager(config)
    manager.step(100.0, None)
    manager.step(101.0, None)
    assert len(manager.sessions) == 1
    manager.step(102.0, None)
    assert len(manager.sessions) == 1
    assert manager.sessions[0].question_id == 1


_CHAT_OPTIONS = [
    "--num-users",
    "1",
    "--num-rounds",
    "2",
    "--qps",
    "1",
    "--shared-system-prompt",
    "2",
    "--user-history-prompt",
    "2",
    "--answer-len",
    "2",
    "--time",
    "1",
    "--disable-ramp-up",
]


@pytest.mark.parametrize("profile", ["long-doc-replay", "multi-round-qa"])
@pytest.mark.parametrize("before", [True, False])
def test_replay_model_position(
    profile: str, before: bool, engine: tuple[str, list[dict]], tmp_path: Path
) -> None:
    """A model name that looks like a profile is still forwarded as a value."""
    url, requests = engine
    model = ["--model", "long-doc-replay"]
    options = (
        ["--num-documents", "1", "--document-length", "2", "--repeat-count", "1"]
        if profile == "long-doc-replay"
        else _CHAT_OPTIONS
    )
    args = [*model, profile] if before else [profile, *model]
    result = subprocess.run(
        [sys.executable, *CLI, *args, "--base-url", url, *options],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert requests and all(r["model"] == "long-doc-replay" for r in requests)


@pytest.mark.parametrize(
    "args, invalid",
    [
        (["--export-config", "out.json", "long-doc-replay"], "--export-config"),
        (["--config", "missing.json", "long-doc-replay"], "--config"),
        (["--no-warmup", "long-doc-replay"], "--no-warmup"),
        (["--seed", "42", "long-doc-replay"], "--seed"),
        (["--quiet", "long-doc-replay"], "--quiet"),
        (["--json", "long-doc-replay"], "--json"),
        (["long-doc-replay", "--json"], "--json"),
        (
            ["--model=test", "--no-warmup", "multi-round-qa", *_CHAT_OPTIONS],
            "--no-warmup",
        ),
        (["multi-round-qa", *_CHAT_OPTIONS], "--model"),
    ],
)
def test_replay_rejects_invalid_options(
    args: list[str],
    invalid: str,
    engine: tuple[str, list[dict]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An invalid mixed invocation is a usage error without traffic or artifacts."""
    # First Party
    from lmcache.cli.main import main

    url, requests = engine
    monkeypatch.chdir(tmp_path)
    options = (
        ["--model", "test", "--num-documents", "1", "--document-length", "2"]
        if "long-doc-replay" in args
        else []
    )
    with pytest.raises(SystemExit) as error:
        main(["bench", "engine", *args, "--base-url", url, *options])
    assert error.value.code == 2
    assert invalid in capsys.readouterr().err
    assert not requests
    assert not list(tmp_path.iterdir())
