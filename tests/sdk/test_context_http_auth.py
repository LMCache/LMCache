# SPDX-License-Identifier: Apache-2.0
"""Exercise SDK initialization through the MP server's HTTP authentication."""

# Standard
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
import socket

# Third Party
from fastapi import FastAPI
import pytest
import uvicorn

# First Party
from lmcache import sdk
from lmcache.sdk.context import LMCacheSDKError
from lmcache.v1.multiprocess.http_auth import (
    HTTPAuthenticationConfig,
    HTTPAuthenticationMiddleware,
)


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
    for name in (
        "LMCACHE_API_KEY",
        "LMCACHE_API_KEY_FILE",
        "LMCACHE_HTTP_API_KEY",
        "LMCACHE_HTTP_API_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    key = "test-sdk-key"
    if key_source == "LMCACHE_API_KEY":
        monkeypatch.setenv(key_source, key)
    elif key_source == "LMCACHE_API_KEY_FILE":
        key_file = tmp_path / "api-key"
        key_file.write_text(f"{key}\n", encoding="utf-8")
        monkeypatch.setenv(key_source, str(key_file))

    app = FastAPI()
    app.state.http_authentication = HTTPAuthenticationConfig(
        [key] if key_source else []
    )
    app.add_middleware(HTTPAuthenticationMiddleware)

    @app.get("/config")
    def config() -> dict[str, dict[str, int]]:
        return {"mp": {"chunk_size": 256}}

    @app.get("/status")
    def status() -> dict[str, object]:
        # Omit the layouts so SDK registration stops before any GPU or gRPC work.
        return {
            "cache_context_meta": {"1": {"model_name": "test-model"}},
            "q_context_meta": {"2": {"model_name": "test-model##query"}},
        }

    with _serve_http(app) as http_url:
        with pytest.raises(LMCacheSDKError, match=f"no registered {kind.name} layout"):
            sdk.connect(kind, "grpc://127.0.0.1:1", http_url, "test-model", timeout=5)
