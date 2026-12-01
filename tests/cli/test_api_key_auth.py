# SPDX-License-Identifier: Apache-2.0
"""End-to-end checks that CLI commands authenticate to LMCache services.

Each case drives ``lmcache.cli.main.main`` against a loopback HTTP server that,
like the MP server and coordinator with API keys configured, answers 401 to
any request without the expected ``Authorization: Bearer`` header.
"""

# Standard
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import json
import logging

# Third Party
import pytest

# First Party
from lmcache.cli.main import main

API_KEY = "test-key-123"

# Minimal bodies that let each command render a report.
_RESPONSES: dict[str, bytes] = {
    "/status": json.dumps({"is_healthy": True}).encode(),
    "/metrics": b"",
    "/cache/clear": json.dumps({"status": "ok"}).encode(),
    "/quota": json.dumps({"users": {}}).encode(),
    "/directory/stats": json.dumps({"num_keys": 0, "num_placements": 0}).encode(),
    "/v1/models": json.dumps({"data": []}).encode(),
    "/health": b"",
}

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


class _AuthServer:
    """Loopback server recording the ``Authorization`` header of each request."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.authorizations: list[str | None] = []


@pytest.fixture
def auth_server() -> Iterator[_AuthServer]:
    """Serve canned LMCache responses behind Bearer authentication.

    Yields:
        The server's URL and the ``Authorization`` headers it received.
    """
    server_state = _AuthServer("")

    class Handler(BaseHTTPRequestHandler):
        def _respond(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            authorization = self.headers.get("Authorization")
            server_state.authorizations.append(authorization)
            path = self.path.split("?", 1)[0]
            if authorization != f"Bearer {API_KEY}":
                status, body = 401, json.dumps({"detail": "Unauthorized"}).encode()
            else:
                status, body = 200, _RESPONSES.get(path, b"{}")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = _respond
        do_POST = _respond
        do_PUT = _respond
        do_DELETE = _respond

        def log_message(self, format: str, *args: object) -> None:
            """Suppress access logs."""

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        server_state.url = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield server_state
        finally:
            server.shutdown()
            thread.join(timeout=5)


@pytest.fixture(autouse=True)
def no_ambient_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every case without API-key environment variables."""
    for name in (
        "LMCACHE_API_KEY",
        "LMCACHE_API_KEY_FILE",
        "LMCACHE_HTTP_API_KEY",
        "LMCACHE_HTTP_API_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)


class _LogRecorder(logging.Handler):
    """Keep the message of every record logged to the LMCache loggers."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def lmcache_logs() -> Iterator[_LogRecorder]:
    """Record what the command logs, whatever the test order.

    ``init_logger`` disables propagation and binds its handler to the
    ``sys.stderr`` of the moment the module was first imported, which in a
    full run can be an earlier test's capture stream. Neither ``caplog`` nor
    ``capfd`` then sees the message, so a handler is attached directly.

    Yields:
        The recorder holding each logged message.
    """
    recorder = _LogRecorder()
    loggers = [
        candidate
        for name, candidate in logging.root.manager.loggerDict.items()
        if name.startswith("lmcache") and isinstance(candidate, logging.Logger)
    ]
    for lmcache_logger in loggers:
        lmcache_logger.addHandler(recorder)
    try:
        yield recorder
    finally:
        for lmcache_logger in loggers:
            lmcache_logger.removeHandler(recorder)


def _run(argv: list[str], url: str) -> int:
    """Run the CLI and return its exit status."""
    try:
        main([token.replace("{url}", url) for token in argv])
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 1
    return 0


def _output(capfd: pytest.CaptureFixture[str], lmcache_logs: _LogRecorder) -> str:
    """Everything the command reported, whether printed or logged."""
    captured = capfd.readouterr()
    return "\n".join([captured.out, captured.err, *lmcache_logs.messages])


@pytest.mark.parametrize("argv", LMCACHE_COMMANDS)
def test_key_from_environment_is_sent(
    argv: list[str], auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``LMCACHE_API_KEY`` authenticates the command, as it does for clients."""
    monkeypatch.setenv("LMCACHE_API_KEY", API_KEY)

    assert _run(argv, auth_server.url) == 0
    assert auth_server.authorizations
    assert set(auth_server.authorizations) == {f"Bearer {API_KEY}"}


@pytest.mark.parametrize("argv", LMCACHE_COMMANDS)
def test_key_from_api_key_file_is_sent(
    argv: list[str], auth_server: _AuthServer, tmp_path: Path
) -> None:
    """``--api-key-file`` authenticates without exporting the key."""
    key_file = tmp_path / "key.txt"
    key_file.write_text(f"{API_KEY}\n", encoding="utf-8")

    assert _run([*argv, "--api-key-file", str(key_file)], auth_server.url) == 0
    assert set(auth_server.authorizations) == {f"Bearer {API_KEY}"}


@pytest.mark.parametrize("argv", LMCACHE_COMMANDS)
def test_unauthorized_names_how_to_supply_a_key(
    argv: list[str],
    auth_server: _AuthServer,
    capfd: pytest.CaptureFixture[str],
    lmcache_logs: _LogRecorder,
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
    auth_server: _AuthServer,
    tmp_path: Path,
    capfd: pytest.CaptureFixture[str],
    lmcache_logs: _LogRecorder,
) -> None:
    """A missing key file stops the command before any request is sent."""
    missing = tmp_path / "missing.txt"

    assert _run([*argv, "--api-key-file", str(missing)], auth_server.url) == 2
    assert auth_server.authorizations == []
    assert "No such file" in _output(capfd, lmcache_logs)


def test_engine_requests_never_carry_the_lmcache_key(
    auth_server: _AuthServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The LMCache key is not leaked to the inference engine."""
    monkeypatch.setenv("LMCACHE_API_KEY", API_KEY)

    _run(["describe", "engine", "--url", "{url}"], auth_server.url)

    assert auth_server.authorizations
    assert set(auth_server.authorizations) == {None}
