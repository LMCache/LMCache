# SPDX-License-Identifier: Apache-2.0
"""Test doubles for CLI commands that authenticate to LMCache services.

The fixtures are registered in ``tests/cli/conftest.py`` so tests anywhere
under ``tests/cli`` can use them.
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

API_KEY = "test-key-123"
BEARER = f"Bearer {API_KEY}"

# Environment variables an LMCache client reads its key from.
KEY_ENV_VARS = (
    "LMCACHE_API_KEY",
    "LMCACHE_API_KEY_FILE",
    "LMCACHE_HTTP_API_KEY",
    "LMCACHE_HTTP_API_KEY_FILE",
)

# Minimal bodies that let each command render a report.
_DEFAULT_RESPONSES: dict[str, bytes] = {
    "/status": json.dumps({"is_healthy": True}).encode(),
    "/metrics": b"",
    "/cache/clear": json.dumps({"status": "ok"}).encode(),
    "/quota": json.dumps({"users": {}}).encode(),
    "/directory/stats": json.dumps({"num_keys": 0, "num_placements": 0}).encode(),
    "/v1/models": json.dumps({"data": []}).encode(),
    "/health": b"",
}


class AuthServer:
    """Loopback LMCache server that answers 401 without the test key.

    Attributes:
        url: Base URL the server listens on.
        requests: ``(path, Authorization header)`` of each request received.
        responses: Body served for each path once authenticated; tests may
            replace entries before running a command.
    """

    def __init__(self) -> None:
        self.url = ""
        self.requests: list[tuple[str, str | None]] = []
        self.responses: dict[str, bytes] = dict(_DEFAULT_RESPONSES)

    @property
    def authorizations(self) -> list[str | None]:
        """The ``Authorization`` header of each request, in order."""
        return [authorization for _, authorization in self.requests]

    @property
    def paths(self) -> set[str]:
        """Every path requested."""
        return {path for path, _ in self.requests}


def write_key_file(directory: Path) -> Path:
    """Write the test key to a file in *directory* and return its path."""
    key_file = directory / "key.txt"
    key_file.write_text(f"{API_KEY}\n", encoding="utf-8")
    return key_file


@pytest.fixture
def auth_server(monkeypatch: pytest.MonkeyPatch) -> Iterator[AuthServer]:
    """Serve canned LMCache responses behind Bearer authentication.

    The key environment variables are cleared, so a test starts with no key
    configured and sets one explicitly.

    Yields:
        The running server.
    """
    for name in KEY_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    state = AuthServer()

    class Handler(BaseHTTPRequestHandler):
        def _respond(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            authorization = self.headers.get("Authorization")
            path = self.path.split("?", 1)[0]
            state.requests.append((path, authorization))
            if authorization != BEARER:
                status, body = 401, json.dumps({"detail": "Unauthorized"}).encode()
            else:
                status, body = 200, state.responses.get(path, b"{}")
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
        state.url = f"http://127.0.0.1:{server.server_port}"
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield state
        finally:
            server.shutdown()
            thread.join(timeout=5)


class LogRecorder(logging.Handler):
    """Keep the message of every record logged to the LMCache loggers."""

    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def lmcache_logs() -> Iterator[LogRecorder]:
    """Record what the command logs, whatever the test order.

    ``init_logger`` disables propagation and binds its handler to the
    ``sys.stderr`` of the moment the module was first imported, which in a
    full run can be an earlier test's capture stream. Neither ``caplog`` nor
    ``capfd`` then sees the message, so a handler is attached directly.

    Yields:
        The recorder holding each logged message.
    """
    recorder = LogRecorder()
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
