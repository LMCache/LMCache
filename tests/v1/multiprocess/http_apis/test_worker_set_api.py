# SPDX-License-Identifier: Apache-2.0
"""HTTP worker-set contract with both transfer modes enabled."""

# Standard
from unittest.mock import MagicMock

# Third Party
from fastapi import FastAPI
from fastapi.testclient import TestClient

# First Party
from lmcache.v1.multiprocess.http_apis.dependencies import build_context
from lmcache.v1.multiprocess.http_apis.worker_set_api import router
from lmcache.v1.multiprocess.http_auth import (
    HTTPAuthenticationConfig,
    HTTPAuthenticationMiddleware,
)
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.server import MPCacheServer


def test_worker_sets_across_transfer_modes() -> None:
    """Only an authenticated request with an explicit ID can clean both owners."""
    gpu = MagicMock(spec=LMCacheDrivenTransferModule)
    engine = MagicMock(spec=EngineDrivenTransferModule)
    gpu.list_worker_sets.return_value = ["p2", "tenant/p1"]
    engine.list_worker_sets.return_value = ["p3", "tenant/p1"]
    app = FastAPI()
    app.include_router(router)
    app.add_middleware(HTTPAuthenticationMiddleware)
    app.state.http_authentication = HTTPAuthenticationConfig(["secret"])
    app.state.context = build_context(MPCacheServer(MagicMock(), [gpu, engine]))

    with TestClient(app) as client:
        assert client.get("/worker-sets").status_code == 401
        assert client.delete("/worker-sets/p2").status_code == 401
        client.headers["Authorization"] = "Bearer secret"
        assert client.get("/worker-sets").json() == {
            "worker_set_ids": ["p2", "p3", "tenant/p1"]
        }
        assert client.delete("/worker-sets/").status_code == 422
        response = client.delete("/worker-sets/tenant%2Fp1")
        assert response.status_code == 204
        assert response.content == b""

    for owner in (gpu, engine):
        owner.unregister_kv_cache.assert_called_once_with(worker_set_id="tenant/p1")
