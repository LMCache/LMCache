# SPDX-License-Identifier: Apache-2.0
"""Tests for the gRPC client endpoint and credential handling."""

# Standard
from unittest.mock import MagicMock

# Third Party
import grpc
import pytest

# First Party
from lmcache.v1.transport.grpc import client as client_module
from lmcache.v1.transport.grpc.client import GrpcMultiprocessClient

KEY_ENV_VARS = (
    "LMCACHE_API_KEY",
    "LMCACHE_API_KEY_FILE",
    "LMCACHE_HTTP_API_KEY",
    "LMCACHE_HTTP_API_KEY_FILE",
)


@pytest.fixture(autouse=True)
def clear_key_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Do not inherit credentials from the test runner's environment."""
    for variable in KEY_ENV_VARS:
        monkeypatch.delenv(variable, raising=False)


@pytest.fixture
def insecure_channel(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    channel = MagicMock(name="insecure_channel")
    monkeypatch.setattr(grpc, "insecure_channel", channel)
    return channel


@pytest.mark.parametrize(
    ("server_url", "target"),
    [
        ("localhost:5555", "localhost:5555"),
        ("grpc://localhost:5555", "localhost:5555"),
        ("tcp://localhost:5555", "localhost:5555"),
        ("TCP://localhost:5555", "localhost:5555"),
        ("GRPC+UNIX:///tmp/lmcache.sock", "unix:///tmp/lmcache.sock"),
    ],
)
def test_client_normalizes_grpc_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    insecure_channel: MagicMock,
    server_url: str,
    target: str,
) -> None:
    load_key = MagicMock(return_value=None)
    monkeypatch.setattr(client_module, "load_request_client_api_key", load_key)

    GrpcMultiprocessClient(server_url)

    assert insecure_channel.call_args.args == (target,)
    load_key.assert_called_once_with(None)


def test_client_uses_explicit_grpc_api_key(
    monkeypatch: pytest.MonkeyPatch, insecure_channel: MagicMock
) -> None:
    """Programmatic gRPC clients can provide a request credential."""
    load_key = MagicMock(return_value="secret")
    intercept = MagicMock()
    monkeypatch.setattr(client_module, "load_request_client_api_key", load_key)
    monkeypatch.setattr(grpc, "intercept_channel", intercept)

    GrpcMultiprocessClient("grpc://localhost:5555", api_key="secret")

    load_key.assert_called_once_with("secret")
    assert intercept.call_args.args[0] is insecure_channel.return_value


@pytest.mark.parametrize(
    "server_url",
    [
        "",
        "grpc://",
        "tcp://",
        "http://localhost:5555",
        "ipc:///tmp/lmcache.sock",
        "inproc://lmcache",
    ],
)
def test_client_rejects_invalid_or_unsupported_urls(server_url: str) -> None:
    with pytest.raises(ValueError):
        GrpcMultiprocessClient(server_url)
