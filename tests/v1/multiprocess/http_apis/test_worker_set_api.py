# SPDX-License-Identifier: Apache-2.0
"""Worker-set HTTP routes without a request server."""

# Standard
from unittest.mock import MagicMock, call

# Third Party
from fastapi import FastAPI
from fastapi.testclient import TestClient

# First Party
from lmcache.v1.multiprocess.http_apis.dependencies import build_context
from lmcache.v1.multiprocess.http_apis.worker_set_api import router
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.server import MPCacheServer
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    engine_driven_service_pb2 as engine_driven_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    lmcache_driven_service_pb2 as lmcache_driven_pb,
)


def test_worker_set_cleanup_in_auto_mode() -> None:
    ctx = MagicMock()
    gpu = MagicMock(spec=LMCacheDrivenTransferModule)
    engine = MagicMock(spec=EngineDrivenTransferModule)
    gpu.list_worker_sets.return_value = ["t/p1"]
    engine.list_worker_sets.return_value = ["t/p1", "p2"]
    management = ManagementModule(
        ctx,
        registration_targets={
            "register_kv_cache": gpu,
            "register_kv_cache_engine_driven_context": engine,
        },
    )
    app = FastAPI()
    app.include_router(router)
    app.state.context = build_context(MPCacheServer(ctx, [gpu, engine, management]))
    with TestClient(app) as http:
        assert http.get("/worker-sets").json() == {"worker_set_ids": ["p2", "t/p1"]}
        assert http.delete("/worker-sets/").status_code == 422
        for _ in range(2):
            assert http.delete("/worker-sets/t%2Fp1").status_code == 204

    assert (
        gpu.unregister_kv_cache.call_args_list
        == [call(lmcache_driven_pb.UnregisterKvCacheRequest(worker_set_id="t/p1"))] * 2
    )
    assert (
        engine.unregister_kv_cache_engine_driven_context.call_args_list
        == [
            call(
                engine_driven_pb.UnregisterKvCacheEngineDrivenContextRequest(
                    worker_set_id="t/p1"
                )
            )
        ]
        * 2
    )
