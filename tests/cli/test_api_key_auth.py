# SPDX-License-Identifier: Apache-2.0
"""Checks that CLI commands authenticate to LMCache services.

Commands run against a loopback HTTP server that, like the MP server with API
keys configured, answers 401 to any request without the expected
``Authorization: Bearer`` header, or against an in-process coordinator with
authentication on. Most cases drive ``lmcache.cli.main.main``; the bench
cases start from the parsed command line and stop before any engine traffic.
"""

# Standard
from pathlib import Path
from unittest.mock import MagicMock, patch
import argparse
import asyncio
import json

# Third Party
import httpx
import pytest

# First Party
from lmcache.cli.commands import register_commands
from lmcache.cli.commands.bench.engine_bench import command as engine_bench_command
from lmcache.cli.commands.bench.engine_bench import config as engine_bench_config
from lmcache.cli.commands.bench.engine_bench import (
    interactive as engine_bench_interactive,
)
from lmcache.cli.commands.bench.engine_bench.workloads import (
    create_workload,
)
from lmcache.cli.commands.bench.engine_bench.workloads import kv_tier_pressure as ktp
from lmcache.cli.commands.bench.server_bench import client as server_bench_client
from lmcache.cli.commands.bench.server_bench import config as server_bench_config
from lmcache.cli.commands.bench.server_bench.helpers import _query_checksum
from lmcache.cli.main import main
from lmcache.v1.common.security.api_key import APIKeyVerifier
from lmcache.v1.mp_coordinator.app import create_app
from lmcache.v1.mp_coordinator.config import MPCoordinatorConfig
from lmcache.v1.mp_coordinator.http_auth import CoordinatorAuthenticationConfig
from lmcache.v1.multiprocess.request_handler import request_handler
from lmcache.v1.multiprocess.transport.grpc_impl.server import (
    GrpcMultiprocessServer,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2 as management_pb,
)

# Local
from .commands.bench.engine_bench.fake_tokenizer import make_fake_tokenizer
from .commands.bench.engine_bench.workloads.test_kv_tier_pressure import (
    _make_mock_sender,
)
from .commands.trace.test_replay_events_command import _events_file
from .lmcache_auth import (
    API_KEY,
    BEARER,
    KEY_ENV_VARS,
    AuthServer,
    LogRecorder,
    write_key_file,
)

# One invocation per command that talks to an LMCache server or coordinator.
# ``{url}`` is replaced with the loopback server's URL.
LMCACHE_COMMANDS = [
    pytest.param(["describe", "kvcache", "--url", "{url}"], id="describe-kvcache"),
    pytest.param(["kvcache", "clear", "--url", "{url}"], id="kvcache-clear"),
    pytest.param(["quota", "list", "--url", "{url}"], id="quota-list"),
    pytest.param(
        ["query", "coordinator", "--url", "{url}", "--api", "directory"],
        id="query-coordinator",
    ),
]

# What ``bench engine`` reads from the server: one model's KV layout, and the
# blend module's marker.
_MODEL = "fake-model"
_BYTES_PER_TOKEN = 1024 * 1024
_ENGINE_BENCH_STATUS = json.dumps(
    {
        "cache_context_meta": {
            "0": {
                "model_name": _MODEL,
                "world_size": 1,
                "kv_cache_layout": {"cache_size_per_token": _BYTES_PER_TOKEN},
            }
        },
        "active_cb_lookups": 0,
    }
).encode()

# An engine URL nothing listens on: reaching it would fail the test.
_ENGINE_URL = "http://127.0.0.1:1"


class _StopBeforeEngine(Exception):
    """Ends a ``bench engine`` run before it contacts the engine."""


class _StopBeforeTransfers(Exception):
    """Ends ``bench server`` startup before it registers KV caches."""


class _ChunkSizeModule:
    """Answers the first RPC ``bench server`` sends and counts the calls."""

    def __init__(self) -> None:
        self.calls = 0

    @request_handler()
    def get_chunk_size(
        self, request: management_pb.GetChunkSizeRequest
    ) -> management_pb.GetChunkSizeResponse:
        self.calls += 1
        return management_pb.GetChunkSizeResponse(chunk_size=256)


# Captured before the coordinator fixture patches ``httpx.AsyncClient``.
_REAL_ASYNC_CLIENT = httpx.AsyncClient


def _key_source(
    source: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> list[str]:
    """Configure the test key from *source*; return the flags that pass it."""
    if source == "env":
        monkeypatch.setenv("LMCACHE_API_KEY", API_KEY)
        return []
    return ["--api-key-file", str(write_key_file(tmp_path))]


KEY_SOURCES = pytest.mark.parametrize("source", ["env", "api-key-file"])


def _parse(argv: list[str]) -> argparse.Namespace:
    """Parse *argv* with the same parser ``lmcache`` builds."""
    parser = argparse.ArgumentParser(prog="lmcache")
    register_commands(parser.add_subparsers(dest="command"), argv)
    return parser.parse_args(argv)


def _run(argv: list[str], url: str) -> int:
    """Run the CLI and return its exit status."""
    try:
        main([token.replace("{url}", url) for token in argv])
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    return 0


def _output(capfd: pytest.CaptureFixture[str], lmcache_logs: LogRecorder) -> str:
    """Everything the command reported, whether printed or logged."""
    captured = capfd.readouterr()
    return "\n".join([captured.out, captured.err, *lmcache_logs.messages])


@pytest.mark.parametrize("argv", LMCACHE_COMMANDS)
def test_key_from_environment_is_sent(
    argv: list[str], auth_server: AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``LMCACHE_API_KEY`` authenticates the command, as it does for clients."""
    monkeypatch.setenv("LMCACHE_API_KEY", API_KEY)

    assert _run(argv, auth_server.url) == 0
    assert auth_server.authorizations
    assert set(auth_server.authorizations) == {BEARER}


@pytest.mark.parametrize("argv", LMCACHE_COMMANDS)
def test_key_from_api_key_file_is_sent(
    argv: list[str], auth_server: AuthServer, tmp_path: Path
) -> None:
    """``--api-key-file`` authenticates without exporting the key."""
    key_file = write_key_file(tmp_path)

    assert _run([*argv, "--api-key-file", str(key_file)], auth_server.url) == 0
    assert set(auth_server.authorizations) == {BEARER}


@pytest.mark.parametrize("argv", LMCACHE_COMMANDS)
def test_unauthorized_names_how_to_supply_a_key(
    argv: list[str],
    auth_server: AuthServer,
    capfd: pytest.CaptureFixture[str],
    lmcache_logs: LogRecorder,
) -> None:
    """Without a key nothing is sent, and the 401 says how to configure one."""
    assert _run(argv, auth_server.url) == 1
    assert set(auth_server.authorizations) == {None}

    output = _output(capfd, lmcache_logs)
    assert "LMCACHE_API_KEY" in output
    assert "--api-key-file" in output


@pytest.mark.parametrize("argv", LMCACHE_COMMANDS)
def test_unreadable_api_key_file_is_a_usage_error(
    argv: list[str],
    auth_server: AuthServer,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    lmcache_logs: LogRecorder,
) -> None:
    """A missing key file stops the command before any request is sent."""
    missing = tmp_path / "missing.txt"

    assert _run([*argv, "--api-key-file", str(missing)], auth_server.url) == 2
    assert auth_server.authorizations == []
    assert "No such file" in _output(capfd, lmcache_logs)


def test_engine_requests_never_carry_the_lmcache_key(
    auth_server: AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The LMCache key is not leaked to the inference engine."""
    monkeypatch.setenv("LMCACHE_API_KEY", API_KEY)

    _run(["describe", "engine", "--url", "{url}"], auth_server.url)

    assert auth_server.authorizations
    assert set(auth_server.authorizations) == {None}


@KEY_SOURCES
def test_bench_engine_reads_the_kv_layout_with_the_key(
    source: str,
    auth_server: AuthServer,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """``bench engine --lmcache-url`` sizes the run from an authenticated server.

    The key goes to the LMCache URL only; the engine URL is never contacted.
    """
    auth_server.responses["/status"] = _ENGINE_BENCH_STATUS
    flags = _key_source(source, monkeypatch, tmp_path)
    args = _parse(
        [
            "bench", "engine",
            "--engine-url", _ENGINE_URL,
            "--lmcache-url", auth_server.url,
            "--model", _MODEL,
            "--workload", "long-doc-qa",
            *flags,
        ]
    )  # fmt: skip

    config = engine_bench_config.parse_args_to_config(args)

    assert config.tokens_per_gb_kvcache == 1024
    assert auth_server.requests == [("/status", BEARER)]


def test_bench_engine_unauthorized_names_how_to_supply_a_key(
    auth_server: AuthServer,
) -> None:
    """A 401 is reported as a missing key, not as an unreachable server."""
    args = _parse(
        [
            "bench", "engine",
            "--engine-url", _ENGINE_URL,
            "--lmcache-url", auth_server.url,
            "--model", _MODEL,
            "--workload", "long-doc-qa",
        ]
    )  # fmt: skip

    with pytest.raises(RuntimeError) as error:
        engine_bench_config.parse_args_to_config(args)

    assert "LMCACHE_API_KEY" in str(error.value)
    assert "--api-key-file" in str(error.value)
    assert "Cannot connect" not in str(error.value)


def test_bench_engine_config_replay_keeps_the_api_key_file(
    auth_server: AuthServer, tmp_path: Path
) -> None:
    """``bench engine --config`` still sends the key from ``--api-key-file``.

    Replaying a config rebuilds the arguments from the file; the key file is a
    command-line flag only and must survive that. The run stops once the
    workload would be built, before any engine traffic.
    """
    auth_server.responses["/status"] = _ENGINE_BENCH_STATUS
    replay = tmp_path / "replay.json"
    replay.write_text(json.dumps({"model": _MODEL, "workload": "long-doc-qa"}))
    args = _parse(
        [
            "bench", "engine",
            "--config", str(replay),
            "--engine-url", _ENGINE_URL,
            "--lmcache-url", auth_server.url,
            "--api-key-file", str(write_key_file(tmp_path)),
        ]
    )  # fmt: skip

    with (
        patch.object(
            engine_bench_command, "create_workload", side_effect=_StopBeforeEngine
        ),
        pytest.raises(_StopBeforeEngine),
    ):
        engine_bench_command.run_engine_bench(MagicMock(), args)

    assert auth_server.requests == [("/status", BEARER)]


def _answer_interactive_setup(
    monkeypatch: pytest.MonkeyPatch,
    answers: dict[str, object],
    action: str,
    export_path: Path | None = None,
) -> None:
    """Script the ``bench engine`` interactive setup without a terminal.

    Each question is answered from *answers* by config key (an unexpected
    question fails the test), every optional section keeps its defaults, and
    the final menu picks *action*. An export is saved to *export_path*.
    """
    monkeypatch.setattr(
        engine_bench_interactive,
        "_prompt_for_item",
        lambda item, allow_back: answers[item.key],
    )
    monkeypatch.setattr(
        engine_bench_interactive,
        "_prompt_gate",
        lambda name, detail, allow_back: "use defaults",
    )
    monkeypatch.setattr(
        engine_bench_interactive, "_prompt_action", lambda allow_back: action
    )
    monkeypatch.setattr(engine_bench_interactive, "_print_summary", lambda state: None)
    monkeypatch.setattr(
        engine_bench_interactive,
        "prompt_text",
        lambda *args, **kwargs: str(export_path),
    )


def test_bench_engine_interactive_setup_keeps_the_api_key_file(
    auth_server: AuthServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The arguments interactive setup returns still carry ``--api-key-file``."""
    auth_server.responses["/status"] = _ENGINE_BENCH_STATUS
    _answer_interactive_setup(monkeypatch, {}, action="start")
    args = _parse(
        [
            "bench", "engine",
            "--engine-url", _ENGINE_URL,
            "--lmcache-url", auth_server.url,
            "--model", _MODEL,
            "--workload", "long-doc-qa",
            "--api-key-file", str(write_key_file(tmp_path)),
        ]
    )  # fmt: skip

    resolved = engine_bench_interactive.run_interactive(args)
    engine_bench_config.parse_args_to_config(resolved)

    assert auth_server.requests == [("/status", BEARER)]


@pytest.mark.parametrize(
    "both_env_vars", [False, True], ids=["missing-file", "both-env-vars"]
)
def test_bench_engine_interactive_setup_without_lmcache_ignores_the_key(
    both_env_vars: bool,
    auth_server: AuthServer,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Interactive setup with no LMCache URL never loads the key.

    A key setting a client cannot load (an unreadable file, or both variables
    set as during a server key rotation) only matters for a run that contacts
    LMCache; without one the user can still type tokens per GB by hand.
    """
    if both_env_vars:
        monkeypatch.setenv("LMCACHE_API_KEY", API_KEY)
        monkeypatch.setenv("LMCACHE_API_KEY_FILE", str(write_key_file(tmp_path)))
    else:
        monkeypatch.setenv("LMCACHE_API_KEY_FILE", str(tmp_path / "missing"))
    _answer_interactive_setup(
        monkeypatch,
        {"has_lmcache": False, "tokens_per_gb_kvcache": 1000},
        action="start",
    )
    args = _parse(
        [
            "bench", "engine",
            "--engine-url", _ENGINE_URL,
            "--model", _MODEL,
            "--workload", "long-doc-qa",
        ]
    )  # fmt: skip

    resolved = engine_bench_interactive.run_interactive(args)

    assert resolved.tokens_per_gb_kvcache == 1000
    assert auth_server.requests == []


def test_bench_engine_interactive_export_reads_the_kv_layout_with_the_key(
    auth_server: AuthServer, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exporting from interactive setup sizes the config from LMCache with the key.

    The key file itself is not written to the exported config.
    """
    auth_server.responses["/status"] = _ENGINE_BENCH_STATUS
    exported = tmp_path / "exported.json"
    key_file = write_key_file(tmp_path)
    _answer_interactive_setup(monkeypatch, {}, action="export", export_path=exported)
    args = _parse(
        [
            "bench", "engine",
            "--engine-url", _ENGINE_URL,
            "--lmcache-url", auth_server.url,
            "--model", _MODEL,
            "--workload", "long-doc-qa",
            "--api-key-file", str(key_file),
        ]
    )  # fmt: skip

    with pytest.raises(SystemExit) as exit_info:
        engine_bench_interactive.run_interactive(args)

    assert exit_info.value.code == 0
    assert auth_server.requests == [("/status", BEARER)]
    assert json.loads(exported.read_text())["tokens_per_gb_kvcache"] == 1024
    assert str(key_file) not in exported.read_text()


def test_kv_tier_pressure_reads_lmcache_counters_with_the_key(
    auth_server: AuthServer, tmp_path: Path
) -> None:
    """The workload's ``/status`` check and ``/metrics`` scrapes authenticate.

    A scrape without the key would read as "no counters" and report a run
    that cached nothing, so every request must carry it.
    """
    auth_server.responses["/status"] = _ENGINE_BENCH_STATUS
    auth_server.responses["/metrics"] = (
        b"lmcache_blend_lookup_hit_tokens_total 10.0\n"
        b"lmcache_blend_lookup_requested_tokens_total 20.0\n"
    )
    args = _parse(
        [
            "bench", "engine",
            "--engine-url", _ENGINE_URL,
            "--lmcache-url", auth_server.url,
            "--model", _MODEL,
            "--workload", "kv-tier-pressure",
            "--tokens-per-gb-kvcache", "1000",
            "--ktp-pool-size", "12",
            "--ktp-docs-per-request", "3",
            "--ktp-context-length", "20",
            "--ktp-system-prompt-length", "10",
            "--ktp-num-requests", "6",
            "--ktp-num-inflight-requests", "2",
            "--ktp-max-output-length", "1",
            "--api-key-file", str(write_key_file(tmp_path)),
        ]
    )  # fmt: skip
    config = engine_bench_config.parse_args_to_config(args)

    with patch.object(
        ktp, "try_load_tokenizer", return_value=make_fake_tokenizer(num_words=8000)
    ):
        workload = create_workload(
            config, args, _make_mock_sender(), MagicMock(), MagicMock()
        )
    asyncio.run(workload.warmup())
    workload.extra_metric_sections()

    assert auth_server.paths == {"/status", "/metrics"}
    assert set(auth_server.authorizations) == {BEARER}


def test_bench_server_checksums_carry_the_key(
    auth_server: AuthServer, tmp_path: Path
) -> None:
    """``bench server`` checksum verification authenticates.

    The query is called directly: reaching it through the command needs a
    running MP server and a transfer context.
    """
    auth_server.responses["/cache/checksums"] = json.dumps(
        {"status": "success", "checksums": {"layer_0": ["d"]}}
    ).encode()
    args = _parse(
        [
            "bench", "server",
            "--url", auth_server.url,
            "--api-key-file", str(write_key_file(tmp_path)),
        ]
    )  # fmt: skip
    config = server_bench_config.parse_args_to_config(args)

    _query_checksum(config.http_url, [0], 1, 1000, config.http_headers)

    assert auth_server.requests == [("/cache/checksums", BEARER)]
    assert API_KEY not in repr(config)


@KEY_SOURCES
def test_bench_server_rpcs_carry_the_key(
    source: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``bench server`` store/retrieve RPCs authenticate to the MP server.

    A gRPC MP server that requires the key answers ``get_chunk_size``, the
    first RPC of startup; startup then stops before KV cache registration.
    Without the key the server rejects the call before it reaches the module.
    """
    for name in KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    flags = _key_source(source, monkeypatch, tmp_path)
    module = _ChunkSizeModule()
    server = GrpcMultiprocessServer(
        "grpc://127.0.0.1:0",
        max_cpu_workers=1,
        max_gpu_workers=1,
        grpc_server_workers=2,
        authentication=APIKeyVerifier([API_KEY]),
    )
    server.add_modules([module])
    server.start()
    try:
        args = _parse(
            [
                "bench", "server",
                "--rpc-url", f"grpc://127.0.0.1:{server.bound_port}",
                "--mode", "cpu",
                "--transfer-mode", "lmcache_driven",
                *flags,
            ]
        )  # fmt: skip
        config = server_bench_config.parse_args_to_config(args)
        monkeypatch.setattr(
            server_bench_client,
            "create_transfer_context",
            MagicMock(side_effect=_StopBeforeTransfers),
        )
        client = server_bench_client.ServerBenchClient(config, lambda message: None)

        with pytest.raises(_StopBeforeTransfers):
            client.start()
    finally:
        server.close()

    assert module.calls == 1
    assert API_KEY not in repr(config)


@pytest.fixture
def coordinator(monkeypatch: pytest.MonkeyPatch):
    """Route the command's HTTP client to an in-process coordinator with auth.

    Whatever options the command gives its client are kept; only the
    transport is replaced.
    """
    app = create_app(
        MPCoordinatorConfig(health_check_interval=0.0, eviction_check_interval=0.0),
        CoordinatorAuthenticationConfig([API_KEY]),
    )
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kwargs: _REAL_ASYNC_CLIENT(
            transport=httpx.ASGITransport(app=app), **kwargs
        ),
    )
    for name in KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    return app


def _placements(app) -> int:
    """Placements the coordinator holds, read with the key."""

    async def read() -> int:
        async with _REAL_ASYNC_CLIENT(
            transport=httpx.ASGITransport(app=app),
            base_url="http://coordinator",
            headers={"Authorization": BEARER},
        ) as client:
            return (await client.get("/directory/stats")).json()["num_placements"]

    return asyncio.run(read())


@KEY_SOURCES
def test_replay_events_authenticates_to_the_coordinator(
    source: str, coordinator, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``trace replay-events`` delivers the stream to a coordinator with auth."""
    trace = _events_file(str(tmp_path / "events.lct"))
    flags = _key_source(source, monkeypatch, tmp_path)

    status = _run(
        ["trace", "replay-events", trace, "--coordinator-url", "{url}", *flags],
        "http://coordinator",
    )

    assert status == 0
    assert _placements(coordinator) == 1


def test_replay_events_unauthorized_names_how_to_supply_a_key(
    coordinator,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    lmcache_logs: LogRecorder,
) -> None:
    """Without a key the replay stops at the first call and says why."""
    trace = _events_file(str(tmp_path / "events.lct"))

    status = _run(
        ["trace", "replay-events", trace, "--coordinator-url", "{url}"],
        "http://coordinator",
    )

    assert status == 1
    assert _placements(coordinator) == 0
    output = _output(capfd, lmcache_logs)
    assert "LMCACHE_API_KEY" in output
    assert "--api-key-file" in output
