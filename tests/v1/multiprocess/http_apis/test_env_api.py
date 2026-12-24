# SPDX-License-Identifier: Apache-2.0
"""Tests for the common environment endpoint."""

# Third Party
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

# First Party
from lmcache.v1.multiprocess.http_apis.common.env_api import router


def test_http_authentication_environment_is_redacted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The environment endpoint never returns HTTP authentication secrets."""
    monkeypatch.setenv("LMCACHE_HTTP_API_KEY", "top-secret")
    monkeypatch.setenv("LMCACHE_API_KEY", "shared-secret")
    monkeypatch.setenv("LMCACHE_API_KEY_FILE", "/run/secrets/shared-key")
    monkeypatch.setenv("LMCACHE_HTTP_API_KEY_FILE", "/run/secrets/http-key")
    monkeypatch.setenv("LMCACHE_SAFE_TEST_VALUE", "visible")
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        response = client.get("/env")

    assert response.status_code == 200
    environment = response.json()
    assert environment["LMCACHE_HTTP_API_KEY"] == "<redacted>"
    assert environment["LMCACHE_API_KEY"] == "<redacted>"
    assert environment["LMCACHE_API_KEY_FILE"] == "/run/secrets/shared-key"
    assert environment["LMCACHE_HTTP_API_KEY_FILE"] == "/run/secrets/http-key"
    assert environment["LMCACHE_SAFE_TEST_VALUE"] == "visible"


@pytest.mark.parametrize(
    "name",
    [
        "LMCACHE_RESP_PASSWORD",
        "LMCACHE_VALKEY_PASSWORD",
        "LMCACHE_AEROSPIKE_PASSWORD",
        "LMCACHE_JUDGE_API_KEY",
        "LMCACHE_FRONTEND_BACKEND_API_KEY",
        "OPENAI_API_KEY",
        "HF_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "AZURE_CLIENT_SECRET",
    ],
)
def test_backend_credentials_are_redacted(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """Credentials read by L2 adapters and bench tools are redacted too."""
    monkeypatch.setenv(name, "backend-secret")
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        environment = client.get("/env").json()

    assert environment[name] == "<redacted>"


def test_names_that_only_contain_a_secret_word_stay_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Paths and templates whose names mention a key are not secrets."""
    monkeypatch.setenv("BT_ROW_KEY_TEMPLATE", "{model}:{chunk}")
    monkeypatch.setenv("BT_CREDENTIALS_PATH", "/run/secrets/bigtable.json")
    monkeypatch.setenv("LMCACHE_VALKEY_HOST", "valkey.local")
    app = FastAPI()
    app.include_router(router)

    with TestClient(app) as client:
        environment = client.get("/env").json()

    assert environment["BT_ROW_KEY_TEMPLATE"] == "{model}:{chunk}"
    assert environment["BT_CREDENTIALS_PATH"] == "/run/secrets/bigtable.json"
    assert environment["LMCACHE_VALKEY_HOST"] == "valkey.local"
