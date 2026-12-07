# SPDX-License-Identifier: Apache-2.0
"""Exercise SDK initialization through the MP server's HTTP authentication."""

# Standard
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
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
from lmcache.v1.client.transport.grpc_impl.client import GrpcMultiprocessClient
from lmcache.v1.multiprocess.http_auth import (
    HTTPAuthenticationConfig,
    HTTPAuthenticationMiddleware,
)
from lmcache.v1.transport.request_client import RequestClient

TEST_API_KEY = "test-sdk-key"
GRPC_URL = "grpc://127.0.0.1:1"
MODEL_NAME = "test-model"


@contextmanager
def _serve_http(api_key: str | None) -> Iterator[tuple[str, list[str | None]]]:
    """Serve SDK metadata over loopback and record its Authorization headers."""
    app = FastAPI()
    app.state.http_authentication = HTTPAuthenticationConfig(
        [api_key] if api_key else []
    )
    app.add_middleware(HTTPAuthenticationMiddleware)
    headers: list[str | None] = []

    @app.get("/config")
    async def config(request: Request) -> dict[str, dict[str, int]]:
        headers.append(request.headers.get("authorization"))
        return {"mp": {"chunk_size": 256}}

    @app.get("/status")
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
    create = RequestClientFactory.create

    with _serve_http(TEST_API_KEY) as (http_url, _), ExitStack() as cleanup:

        def create_and_rotate(
            server_url: str, *, api_key: str | None = None
        ) -> RequestClient:
            client = create(server_url, api_key=api_key)
            cleanup.callback(client.close)
            next_key_file.replace(key_file)
            return client

        monkeypatch.setattr(
            RequestClientFactory, "create", staticmethod(create_and_rotate)
        )
        with pytest.raises(LMCacheSDKError, match="no registered QUERY layout"):
            sdk.qcache.connect(GRPC_URL, http_url, MODEL_NAME, timeout=5)


@pytest.mark.parametrize("client_key", [None, "wrong-key"], ids=["missing", "wrong"])
def test_connect_closes_the_request_client_when_http_rejects_the_key(
    client_key: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An HTTP 401 preserves the cause and closes the created request client."""
    if client_key is not None:
        monkeypatch.setenv("LMCACHE_API_KEY", client_key)
    with (
        _serve_http(TEST_API_KEY) as (http_url, _),
        patch.object(
            GrpcMultiprocessClient,
            "close",
            autospec=True,
            side_effect=GrpcMultiprocessClient.close,
        ) as close,
    ):
        with pytest.raises(LMCacheSDKError) as error:
            sdk.kvcache.connect(GRPC_URL, http_url, MODEL_NAME, timeout=5)

    cause = error.value.__cause__
    assert isinstance(cause, HTTPError)
    assert cause.response is not None
    assert cause.response.status_code == 401
    close.assert_called_once()
