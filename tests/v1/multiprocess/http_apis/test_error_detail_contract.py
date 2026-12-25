# SPDX-License-Identifier: Apache-2.0
"""Contract tests ensuring MP HTTP API non-2xx JSON responses include ``detail``."""

# Standard
from types import SimpleNamespace
import json

# Third Party
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

# First Party
from lmcache.v1.distributed.quota_manager import QuotaManager
from lmcache.v1.multiprocess.http_apis.common.periodic_thread_api import (
    router as periodic_thread_router,
)
from lmcache.v1.multiprocess.http_apis.config_api import router as config_router
from lmcache.v1.multiprocess.http_apis.error_handlers import (
    error_response,
    register_error_handlers,
)
from lmcache.v1.multiprocess.http_apis.info_api import router as info_router
from lmcache.v1.multiprocess.http_apis.l1_reconfigure_api import (
    router as l1_reconfigure_router,
)
from lmcache.v1.multiprocess.http_apis.quota_api import router as quota_router
from lmcache.v1.multiprocess.http_apis.reconfigure_api import (
    router as reconfigure_router,
)
from lmcache.v1.multiprocess.http_apis.worker_set_api import router as worker_set_router
from lmcache.v1.multiprocess.http_auth import (
    HTTPAuthenticationConfig,
    HTTPAuthenticationMiddleware,
)
from lmcache.v1.multiprocess.http_reconfigure import ReconfigureInstanceMiddleware


def _build_uninitialized_app() -> FastAPI:
    """Assemble the MP JSON route groups without wiring engine, context, or configs."""
    app = FastAPI()
    register_error_handlers(app)
    for router in (
        info_router,
        config_router,
        quota_router,
        reconfigure_router,
        l1_reconfigure_router,
        worker_set_router,
        periodic_thread_router,
    ):
        app.include_router(router)
    return app


def test_error_response_helper_preserves_legacy_key_and_extra_fields() -> None:
    default_resp = error_response(503, "engine not initialized")
    assert default_resp.status_code == 503
    assert json.loads(default_resp.body) == {
        "error": "engine not initialized",
        "detail": "engine not initialized",
    }

    health_resp = error_response(
        503,
        "engine not initialized",
        legacy_key="reason",
        extra={"status": "unhealthy"},
        headers={"X-Test": "1"},
    )
    assert health_resp.status_code == 503
    assert health_resp.headers["X-Test"] == "1"
    assert json.loads(health_resp.body) == {
        "status": "unhealthy",
        "reason": "engine not initialized",
        "detail": "engine not initialized",
    }


@pytest.mark.parametrize(
    ("method", "path", "payload", "legacy_key"),
    [
        ("GET", "/healthcheck", None, "reason"),
        ("GET", "/status", None, "error"),
        ("GET", "/config", None, "error"),
        ("GET", "/config/adapters", None, None),
        ("GET", "/worker-sets", None, None),
        ("DELETE", "/worker-sets/set-a", None, None),
        ("GET", "/quota", None, "error"),
        ("GET", "/quota/alice", None, "error"),
        ("PUT", "/quota/alice", {"limit_gb": 1.0}, "error"),
        ("DELETE", "/quota/alice", None, "error"),
        ("GET", "/reconfigure/dax/l2/status", None, "error"),
        (
            "POST",
            "/reconfigure/dax/l2/add",
            {"device_path": "/dev/dax0.0", "size": 1024},
            "error",
        ),
        ("GET", "/reconfigure/dax/l1/status", None, "error"),
        (
            "POST",
            "/reconfigure/dax/l1/add",
            {"device_path": "/dev/dax0.0", "size": 1024},
            "error",
        ),
        (
            "POST",
            "/reconfigure/dax/l1/remove",
            {"device_path": "/dev/dax0.0"},
            "error",
        ),
    ],
)
def test_every_route_before_engine_ready_includes_detail(
    method: str,
    path: str,
    payload: dict[str, object] | None,
    legacy_key: str | None,
) -> None:
    client = TestClient(_build_uninitialized_app())
    response = client.request(method, path, json=payload)

    assert response.status_code == 503, (
        f"{method} {path} returned {response.status_code}"
    )
    body = response.json()
    assert isinstance(body.get("detail"), str) and body["detail"]
    if legacy_key is not None:
        assert body[legacy_key] == body["detail"]


def test_validation_and_middleware_errors_include_detail() -> None:
    app = _build_uninitialized_app()
    app.state.engine = SimpleNamespace(
        storage_manager=SimpleNamespace(
            quota_manager=QuotaManager(),
            get_usage_bytes_by_cache_salt=lambda: {},
        )
    )
    app.state.http_authentication = HTTPAuthenticationConfig(["secret"])
    app.add_middleware(ReconfigureInstanceMiddleware)
    app.add_middleware(HTTPAuthenticationMiddleware)

    @app.post("/reconfigure/boom")
    def boom() -> None:
        raise RuntimeError("unexpected failure")

    with TestClient(app, raise_server_exceptions=False) as client:
        # 401 from authentication middleware
        unauth = client.get("/status")
        assert unauth.status_code == 401
        assert isinstance(unauth.json().get("detail"), str)

        headers = {"Authorization": "Bearer secret"}

        # 400s from quota validation
        for bad_payload in ({}, {"limit_gb": "bad"}, {"limit_gb": -1.0}):
            resp = client.put("/quota/alice", json=bad_payload, headers=headers)
            assert resp.status_code == 400
            body = resp.json()
            assert body["detail"] == body["error"]

        # 400 and 404 from periodic-threads routes
        bad_level = client.get("/periodic-threads?level=bogus", headers=headers)
        assert bad_level.status_code == 400
        assert bad_level.json()["detail"] == bad_level.json()["error"]

        missing_thread = client.get("/periodic-threads/does-not-exist", headers=headers)
        assert missing_thread.status_code == 404
        assert missing_thread.json()["detail"] == missing_thread.json()["error"]

        # 409 and 500 from ReconfigureInstanceMiddleware
        stale = client.post(
            "/reconfigure/dax/l1/add",
            json={"device_path": "/dev/dax0.0", "size": 1024},
            headers={**headers, "X-LMCache-Expected-Instance": "stale-id"},
        )
        assert stale.status_code == 409
        assert stale.json()["detail"] == stale.json()["error"]

        crash = client.post("/reconfigure/boom", headers=headers)
        assert crash.status_code == 500
        assert crash.json() == {
            "error": "Internal Server Error",
            "detail": "Internal Server Error",
        }
