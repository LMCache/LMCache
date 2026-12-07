# SPDX-License-Identifier: Apache-2.0
"""Exercise SDK initialization through the MP server's HTTP authentication."""

# Standard
from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path
from queue import Queue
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


def _make_app(accepted_keys: Sequence[str]) -> tuple[FastAPI, Queue[str | None]]:
    """Serve SDK metadata and record the Authorization header on each route."""
    app = FastAPI()
    app.state.http_authentication = HTTPAuthenticationConfig(accepted_keys)
    app.add_middleware(HTTPAuthenticationMiddleware)
    received_auth: Queue[str | None] = Queue()

    @app.get("/config")
    def config(request: Request) -> dict[str, dict[str, int]]:
        received_auth.put(request.headers.get("authorization"))
        return {"mp": {"chunk_size": 256}}

    @app.get("/status")
    def status(request: Request) -> dict[str, object]:
        received_auth.put(request.headers.get("authorization"))
        # Omit the layouts so SDK registration stops before any GPU or gRPC work.
        return {
            "cache_context_meta": {"1": {"model_name": "test-model"}},
            "q_context_meta": {"2": {"model_name": "test-model##query"}},
        }

    return app, received_auth


@contextmanager
def _serve_http(app: FastAPI) -> Iterator[str]:
    """Yield a loopback URL for the app and shut down the server on exit."""
    server = uvicorn.Server(uvicorn.Config(app, log_level="error", ws="none"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{listener.getsockname()[1]}"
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


@pytest.mark.parametrize(
    ("key_source", "kind"),
    [
        ("LMCACHE_API_KEY", sdk.LMCacheSDKCacheKind.KV),
        ("LMCACHE_API_KEY_FILE", sdk.LMCacheSDKCacheKind.QUERY),
        (None, sdk.LMCacheSDKCacheKind.KV),
    ],
    ids=["kv-env-key", "query-key-file", "kv-no-key"],
)
def test_connect_reads_config_and_status_with_configured_auth(
    key_source: str | None,
    kind: sdk.LMCacheSDKCacheKind,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """SDK connections read both HTTP routes before validating the cache layout."""
    if key_source == "LMCACHE_API_KEY":
        monkeypatch.setenv(key_source, TEST_API_KEY)
    elif key_source == "LMCACHE_API_KEY_FILE":
        key_file = tmp_path / "api-key"
        key_file.write_text(f"{TEST_API_KEY}\n", encoding="utf-8")
        monkeypatch.setenv(key_source, str(key_file))

    app, received_auth = _make_app([TEST_API_KEY] if key_source else [])
    with _serve_http(app) as http_url:
        with pytest.raises(LMCacheSDKError, match=f"no registered {kind.name} layout"):
            sdk.connect(kind, "grpc://127.0.0.1:1", http_url, "test-model", timeout=5)

    if key_source is None:
        assert received_auth.get_nowait() is None
        assert received_auth.get_nowait() is None


def test_connect_reuses_the_file_key_if_it_rotates_during_initialization(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """One connection keeps the original key when the key file is replaced."""
    key_file = tmp_path / "api-key"
    key_file.write_text(f"{TEST_API_KEY}\n", encoding="utf-8")
    next_key_file = tmp_path / "next-key"
    next_key_file.write_text("test-sdk-next-key\n", encoding="utf-8")
    monkeypatch.setenv("LMCACHE_API_KEY_FILE", str(key_file))
    app, _ = _make_app([TEST_API_KEY])
    create = RequestClientFactory.create

    with _serve_http(app) as http_url, ExitStack() as cleanup:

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
        with pytest.raises(LMCacheSDKError, match="no registered KV layout"):
            sdk.connect(
                sdk.LMCacheSDKCacheKind.KV,
                "grpc://127.0.0.1:1",
                http_url,
                "test-model",
                timeout=5,
            )


@pytest.mark.parametrize("client_key", [None, "wrong-key"], ids=["missing", "wrong"])
def test_connect_closes_the_request_client_when_http_rejects_the_key(
    client_key: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An HTTP 401 preserves the cause and closes the created request client."""
    if client_key is not None:
        monkeypatch.setenv("LMCACHE_API_KEY", client_key)
    app, _ = _make_app([TEST_API_KEY])

    with (
        _serve_http(app) as http_url,
        patch.object(
            GrpcMultiprocessClient,
            "close",
            autospec=True,
            side_effect=GrpcMultiprocessClient.close,
        ) as close,
    ):
        with pytest.raises(LMCacheSDKError) as error:
            sdk.connect(
                sdk.LMCacheSDKCacheKind.KV,
                "grpc://127.0.0.1:1",
                http_url,
                "test-model",
                timeout=5,
            )

    cause = error.value.__cause__
    assert isinstance(cause, HTTPError)
    assert cause.response is not None
    assert cause.response.status_code == 401
    close.assert_called_once()
