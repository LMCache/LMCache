# SPDX-License-Identifier: Apache-2.0
"""Integration tests for MP HTTP API registration."""

# Third Party
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

# First Party
from lmcache.v1.multiprocess.http_api_registry import HTTPAPIRegistry


class TestHTTPAPIRegistry:
    """Integration tests using the real http_apis/ modules."""

    @pytest.fixture
    def app_with_registry(self):
        """Create a fresh FastAPI app and register all HTTP APIs."""
        test_app = FastAPI()
        registry = HTTPAPIRegistry(test_app)
        registry.register_all_apis()
        return test_app

    def test_root_endpoint_registered(self, app_with_registry):
        """The ``/`` endpoint from info_api is reachable."""
        client = TestClient(app_with_registry)
        resp = client.get("/")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"

    def test_all_expected_routes_present(self, app_with_registry):
        """All four expected routes are registered."""
        routes = set(app_with_registry.openapi()["paths"])
        expected = {"/", "/healthcheck", "/cache/clear", "/status"}
        assert expected.issubset(routes)
