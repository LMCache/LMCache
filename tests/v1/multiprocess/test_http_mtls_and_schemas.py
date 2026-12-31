# SPDX-License-Identifier: Apache-2.0
"""MP HTTP client certificates, bearer access control and typed JSON requests."""

# Standard
from pathlib import Path
from threading import Thread
from unittest.mock import AsyncMock, MagicMock, patch
import argparse
import socket
import ssl
import subprocess
import time

# Third Party
from fastapi.testclient import TestClient
from starlette.datastructures import State
import httpx
import pytest
import uvicorn

# First Party
from lmcache.v1.mp_observability.config import ObservabilityConfig
from lmcache.v1.multiprocess import http_server
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    HTTPFrontendConfig,
    MPServerConfig,
    add_http_frontend_args,
    parse_args_to_http_frontend_config,
)
from lmcache.v1.multiprocess.http_auth import HTTPAuthenticationConfig


@pytest.fixture
def certificates(tmp_path: Path) -> Path:
    """Issue short-lived server and client certificates from a temporary CA."""

    def openssl(*args: str) -> None:
        subprocess.run(
            ["openssl", *args], cwd=tmp_path, check=True, capture_output=True
        )

    for name in ("ca", "server", "client"):
        options = (
            ["-x509", "-days", "1", "-addext", "basicConstraints=critical,CA:TRUE"]
            if name == "ca"
            else []
        )
        openssl(
            "req",
            "-new",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:P-256",
            "-nodes",
            "-subj",
            f"/CN={name}",
            "-keyout",
            f"{name}.key",
            "-out",
            "ca.pem" if name == "ca" else f"{name}.csr",
            *options,
        )
    (tmp_path / "server.ext").write_text(
        "subjectAltName=IP:127.0.0.1\nextendedKeyUsage=serverAuth\n"
    )
    (tmp_path / "client.ext").write_text("extendedKeyUsage=clientAuth\n")
    for name in ("server", "client"):
        openssl(
            "x509",
            "-req",
            "-in",
            f"{name}.csr",
            "-CA",
            "ca.pem",
            "-CAkey",
            "ca.key",
            "-CAcreateserial",
            "-days",
            "1",
            "-extfile",
            f"{name}.ext",
            "-out",
            f"{name}.pem",
        )
    return tmp_path


def _mtls(directory: Path) -> HTTPFrontendConfig:
    parser = add_http_frontend_args(argparse.ArgumentParser())
    return parse_args_to_http_frontend_config(
        parser.parse_args(
            [
                "--ssl-certfile",
                str(directory / "server.pem"),
                "--ssl-keyfile",
                str(directory / "server.key"),
                "--ssl-ca-certs",
                str(directory / "ca.pem"),
                "--require-client-cert",
            ]
        )
    )


@pytest.fixture
def frontend(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """Isolate application state and leave the MP engine lifespan off."""
    monkeypatch.setattr(http_server, "_configs", {})
    state = State()
    state.http_authentication = HTTPAuthenticationConfig()
    state.engine = MagicMock()
    state.context = MagicMock()
    state.context.object_service.delete_objects = AsyncMock(return_value={"ok": True})
    state.engine.storage_manager.get_l2_adapter_reconfigure_status.return_value = {
        "adapters": []
    }
    monkeypatch.setattr(http_server.app, "state", state)
    return TestClient(http_server.app)


def _server(config: HTTPFrontendConfig, bearer: bool = False) -> uvicorn.Server:
    with patch.object(uvicorn.Server, "run", autospec=True) as run:
        http_server.run_http_server(
            config,
            MPServerConfig(),
            MagicMock(),
            ObservabilityConfig(),
            CoordinatorConfig(),
            HTTPAuthenticationConfig(["test-key"] if bearer else []),
        )
    return run.call_args.args[0]


@pytest.mark.parametrize("bearer", [False, True])
def test_mtls_access_control(
    frontend: TestClient, certificates: Path, bearer: bool
) -> None:
    """The TLS handshake precedes the independent HTTP bearer check."""
    server = _server(_mtls(certificates), bearer)
    server.config.lifespan = "off"
    context = ssl.create_default_context(cafile=str(certificates / "ca.pem"))
    # TLS 1.2 reports a missing client certificate during wrap_socket itself.
    context.maximum_version = ssl.TLSVersion.TLSv1_2
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        address = listener.getsockname()
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while (
                not server.started and thread.is_alive() and time.monotonic() < deadline
            ):
                time.sleep(0.01)
            assert server.started
            with socket.create_connection(address, timeout=5) as connection:
                with pytest.raises((ssl.SSLError, ConnectionResetError)):
                    context.wrap_socket(connection, server_hostname=address[0])
            context.load_cert_chain(
                certificates / "client.pem", certificates / "client.key"
            )
            with httpx.Client(
                verify=context,
                base_url=f"https://127.0.0.1:{address[1]}",
                trust_env=False,
            ) as client:
                assert client.get("/").status_code == 200
                assert client.get("/version").status_code == (401 if bearer else 200)
                assert (
                    client.get(
                        "/version", headers={"Authorization": "Bearer test-key"}
                    ).status_code
                    == 200
                )
        finally:
            server.should_exit = True
            thread.join(timeout=10)
            assert not thread.is_alive()


def test_uvicorn_tls_options(frontend: TestClient, certificates: Path) -> None:
    """CLI options reach Uvicorn and defaults leave TLS disabled."""
    with patch.object(uvicorn, "Config", wraps=uvicorn.Config) as config:
        _server(HTTPFrontendConfig())
        assert not any(key.startswith("ssl_") for key in config.call_args.kwargs)
    tls = _server(_mtls(certificates)).config
    assert tls.ssl_certfile == str(certificates / "server.pem")
    assert tls.ssl_keyfile == str(certificates / "server.key")
    assert tls.ssl_ca_certs == str(certificates / "ca.pem")
    assert tls.ssl_cert_reqs == ssl.CERT_REQUIRED
    https = _server(
        HTTPFrontendConfig(
            ssl_certfile=str(certificates / "server.pem"),
            ssl_keyfile=str(certificates / "server.key"),
        )
    ).config
    assert https.is_ssl and https.ssl_cert_reqs == ssl.CERT_NONE


def test_tls_configuration_errors(tmp_path: Path) -> None:
    """Incomplete TLS settings and unreadable paths fail before startup."""
    path = str(tmp_path / "cert")
    Path(path).touch()
    with pytest.raises(ValueError, match="ssl_keyfile"):
        HTTPFrontendConfig(ssl_certfile=path)
    with pytest.raises(ValueError, match="ssl_certfile"):
        HTTPFrontendConfig(ssl_keyfile=path)
    with pytest.raises(ValueError, match="ssl_ca_certs"):
        HTTPFrontendConfig(
            ssl_certfile=path, ssl_keyfile=path, require_client_cert=True
        )
    with pytest.raises(ValueError, match="ssl_certfile"):
        HTTPFrontendConfig(ssl_ca_certs=path, require_client_cert=True)
    with pytest.raises(ValueError, match="ssl_keyfile"):
        HTTPFrontendConfig(ssl_certfile=path, ssl_keyfile=path + ".missing")
    with pytest.raises(ValueError, match="ssl_ca_certs"):
        HTTPFrontendConfig(
            ssl_certfile=path, ssl_keyfile=path, ssl_ca_certs=str(tmp_path)
        )


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("POST", "/cache/clear", {"unexpected": True}),
        ("POST", "/cache/clear", {"force": "false"}),
        ("POST", "/cache/checksums", {"chunk_size": 1, "block_ids": [-1]}),
        (
            "POST",
            "/cache/prefetches",
            {"model_name": "m", "world_size": 256, "token_ids": [1]},
        ),
        (
            "POST",
            "/cache/prefetches",
            {"model_name": "m", "world_size": 1, "token_ids": [True]},
        ),
        (
            "POST",
            "/cache/prefetches",
            {"model_name": "m" * 1025, "world_size": 1, "token_ids": [1]},
        ),
        (
            "DELETE",
            "/cache/objects",
            {
                "keys": [
                    {
                        "model_name": "m",
                        "kv_rank": 0,
                        "chunk_hash_hex": "aa",
                        "ignored": 1,
                    }
                ]
            },
        ),
        (
            "DELETE",
            "/cache/objects",
            {"keys": [{"model_name": "m", "kv_rank": "0", "chunk_hash_hex": "aa"}]},
        ),
        ("PUT", "/quota/a", {"limit_gb": "1"}),
        ("PUT", "/quota/a", {"limit_gb": True}),
        ("PUT", "/quota/a", {"limit_gb": 1, "unknown": 2}),
        ("POST", "/reconfigure/dax/l1/add", {"device_path": "a" * 4097, "size": 1}),
        (
            "POST",
            "/reconfigure/dax/l2/remove",
            {"device_path": "/dev/dax0.0", "force": "false"},
        ),
        (
            "POST",
            "/reconfigure/dax/l2/add",
            {"device_path": "/dev/dax0.0", "size": 1, "adapter_index": -1},
        ),
        ("POST", "/reconfigure/custom/l2/update", {"unknown": {"x": 1}}),
        ("POST", "/reconfigure/custom/l2/update", {"unknown": True}),
        (
            "POST",
            "/reconfigure/dax/l2/add",
            {"device_path": "/dev/dax0.0", "force": True},
        ),
    ],
)
def test_request_schema(
    frontend: TestClient, method: str, path: str, body: dict[str, object]
) -> None:
    """Reject invalid fields before calling any engine or storage method."""
    if path == "/reconfigure/dax/l1/add":
        http_server.app.state.engine = None
    response = frontend.request(method, path, json=body)
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"]
    if http_server.app.state.engine is not None:
        assert not http_server.app.state.engine.mock_calls
    assert not http_server.app.state.context.mock_calls


def test_typed_json(frontend: TestClient) -> None:
    """Only JSON bodies reach the quota manager, including streamed requests."""
    path = "/quota/alice"
    body = b'{"limit_gb":1.5}'
    for headers in ({}, {"content-type": "text/plain"}):
        assert frontend.put(path, content=body, headers=headers).status_code == 415
    headers = {"content-type": "application/json; charset=utf-8"}
    assert frontend.put(path, content=b"{", headers=headers).status_code == 422
    oversized = (chunk for chunk in [b" " * (16 * 1024 * 1024), body])
    assert frontend.put(path, content=oversized, headers=headers).status_code == 413
    manager = http_server.app.state.engine.storage_manager.quota_manager
    manager.set_quota.assert_not_called()
    assert frontend.put(path, content=body, headers=headers).json() == {
        "cache_salt": "alice",
        "limit_gb": 1.5,
        "status": "ok",
    }
    manager.set_quota.assert_called_once_with("alice", 3 * 2**29)


def test_reconfigure_openapi(frontend: TestClient) -> None:
    """Each advertised L2 request variant declares its allowed fields."""
    schema = frontend.get("/openapi.json").json()
    operation = schema["paths"]["/reconfigure/{backend}/l2/{operation}"]["post"]
    body = operation["requestBody"]["content"]["application/json"]["schema"]
    assert len(body["anyOf"]) == 4
    for variant in body["anyOf"]:
        name = variant["$ref"].split("/")[-1]
        assert schema["components"]["schemas"][name]["additionalProperties"] is False


def test_quota_response_schema(frontend: TestClient) -> None:
    """The typed response preserves the quota wire format."""
    schema = frontend.get("/openapi.json").json()
    operation = schema["paths"]["/quota/{cache_salt}"]["put"]
    reply = operation["responses"]["200"]["content"]["application/json"]["schema"]
    name = reply["$ref"].split("/")[-1]
    assert set(schema["components"]["schemas"][name]["required"]) == {
        "cache_salt",
        "limit_gb",
        "status",
    }


def test_bearer_precedes_json_validation(frontend: TestClient) -> None:
    """Only authenticated requests reach the MP JSON parser."""
    http_server.app.state.http_authentication = HTTPAuthenticationConfig(["test-key"])
    path = "/reconfigure/dax/l2/add"
    assert frontend.post(path, content=b"{}").status_code == 401
    response = frontend.post(
        path, content=b"{}", headers={"Authorization": "Bearer test-key"}
    )
    assert response.status_code == 415
    assert response.headers["X-LMCache-Instance"]
