# SPDX-License-Identifier: Apache-2.0
"""Exercise SDK initialization through the MP server's HTTP authentication."""

# Standard
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from unittest.mock import patch
import socket

# Third Party
from fastapi import FastAPI, Request
from requests import HTTPError
import pytest
import uvicorn

# First Party
from lmcache import sdk
from lmcache.sdk.context import LMCacheSDKError
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.multiprocess.http_auth import (
    HTTPAuthenticationConfig,
    HTTPAuthenticationMiddleware,
)

TEST_API_KEY = "test-sdk-key"
GRPC_URL = "grpc://127.0.0.1:1"
MODEL_NAME = "test-model"


@contextmanager
def _serve_http(
    api_key: str | None,
    *,
    on_config: Callable[[], None] | None = None,
    status_code: int = 200,
) -> Iterator[tuple[str, list[str | None]]]:
    """Serve SDK metadata over loopback and record its Authorization headers.

    Args:
        api_key: Key accepted by the server, or None to disable authentication.
        on_config: Optional callback before returning the configuration.
        status_code: HTTP response code for the status endpoint.

    Yields:
        The server URL and the headers seen by the two handlers in order.
    """
    app = FastAPI()
    app.state.http_authentication = HTTPAuthenticationConfig(
        [api_key] if api_key else []
    )
    app.add_middleware(HTTPAuthenticationMiddleware)
    headers: list[str | None] = []

    @app.get("/config")
    async def config(request: Request) -> dict[str, dict[str, int]]:
        headers.append(request.headers.get("authorization"))
        if on_config is not None:
            on_config()
        return {"mp": {"chunk_size": 256}}

    @app.get("/status", status_code=status_code)
    async def status(request: Request) -> dict[str, object]:
        headers.append(request.headers.get("authorization"))
        # Omit the layouts so SDK registration stops before any GPU or gRPC work.
        return {
            "cache_context_meta": {"1": {"model_name": MODEL_NAME}},
            "q_context_meta": {"2": {"model_name": f"{MODEL_NAME}##query"}},
        }

    server = uvicorn.Server(uvicorn.Config(app, log_level="error", ws="none"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{listener.getsockname()[1]}", headers
        finally:
            server.should_exit = True
            thread.join(timeout=5)
            assert not thread.is_alive()


@pytest.fixture(autouse=True)
def clear_client_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Isolate SDK and HTTP credentials from the test runner's environment."""
    for name in (
        "LMCACHE_API_KEY",
        "LMCACHE_API_KEY_FILE",
        "LMCACHE_HTTP_API_KEY",
        "LMCACHE_HTTP_API_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NETRC", str(tmp_path / "netrc"))


@pytest.mark.parametrize("key", [TEST_API_KEY, None], ids=["env-key", "no-key"])
def test_connect_reads_config_and_status(
    key: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both metadata requests send the configured key or omit Authorization."""
    if key is not None:
        monkeypatch.setenv("LMCACHE_API_KEY", key)

    with _serve_http(key) as (http_url, headers):
        with pytest.raises(LMCacheSDKError, match="no registered KV layout"):
            sdk.kvcache.connect(GRPC_URL, http_url, MODEL_NAME, timeout=5)

    expected = f"Bearer {key}" if key is not None else None
    assert headers == [expected, expected]


def test_connect_reuses_the_file_key_if_it_rotates_during_initialization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One connection keeps the original key when the key file is replaced."""
    key_file = tmp_path / "api-key"
    key_file.write_text(f"{TEST_API_KEY}\n", encoding="utf-8")
    next_key_file = tmp_path / "next-key"
    next_key_file.write_text("test-sdk-next-key\n", encoding="utf-8")
    monkeypatch.setenv("LMCACHE_API_KEY_FILE", str(key_file))

    def rotate_key() -> None:
        next_key_file.replace(key_file)

    with (
        _serve_http(TEST_API_KEY, on_config=rotate_key) as (http_url, _),
        patch.object(RequestClientFactory, "create", autospec=True) as create,
    ):
        with pytest.raises(LMCacheSDKError, match="no registered QUERY layout"):
            sdk.qcache.connect(GRPC_URL, http_url, MODEL_NAME, timeout=5)

    create.assert_called_once_with(GRPC_URL, api_key=TEST_API_KEY)


@pytest.mark.parametrize(
    ("client_key", "status_code", "expected_error"),
    [
        pytest.param(None, 200, 401, id="missing-key"),
        pytest.param("wrong-key", 200, 401, id="wrong-key"),
        pytest.param(TEST_API_KEY, 503, 503, id="status-unavailable"),
    ],
)
def test_connect_skips_request_client_when_metadata_fetch_fails(
    client_key: str | None,
    status_code: int,
    expected_error: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Preserve HTTP failures without opening a request client."""
    if client_key is not None:
        monkeypatch.setenv("LMCACHE_API_KEY", client_key)
    with (
        _serve_http(TEST_API_KEY, status_code=status_code) as (http_url, _),
        patch.object(RequestClientFactory, "create", autospec=True) as create,
    ):
        with pytest.raises(LMCacheSDKError) as error:
            sdk.kvcache.connect(GRPC_URL, http_url, MODEL_NAME, timeout=5)

    cause = error.value.__cause__
    assert isinstance(cause, HTTPError)
    assert cause.response is not None
    assert cause.response.status_code == expected_error
    create.assert_not_called()
