# SPDX-License-Identifier: Apache-2.0
"""HTTP worker-set requests against a local gRPC server."""

# Standard
from typing import cast

# Third Party
from fastapi import FastAPI
from fastapi.testclient import TestClient

# First Party
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.engine_module import EngineModule
from lmcache.v1.multiprocess.http_api_registry import HTTPAPIRegistry
from lmcache.v1.multiprocess.request_handler import request_handler
from lmcache.v1.multiprocess.transport.server_factory import create_request_server


def test_http_worker_set_cleanup_in_auto_mode() -> None:
    """Both unregister RPCs must receive the decoded ID, including on retry."""
    calls = []

    class Module:
        @request_handler()
        def list_worker_sets(self) -> list[str]:
            return ["t/p1"]

        @request_handler()
        def unregister_kv_cache(
            self, instance_id: int | None, worker_set_id: str | None
        ) -> None:
            calls.append(("lmcache", instance_id, worker_set_id))

        @request_handler()
        def unregister_kv_cache_engine_driven_context(
            self, instance_id: int | None, worker_set_id: str | None
        ) -> None:
            calls.append(("engine", instance_id, worker_set_id))

    config = MPServerConfig(host="127.0.0.1", port=0, supported_transfer_mode="auto")
    server = create_request_server([cast(EngineModule, Module())], config)
    app = FastAPI()
    HTTPAPIRegistry(app).register_all_apis()
    app.state.configs = {"mp": config}
    app.state.request_server = server
    server.start()
    try:
        with TestClient(app) as http:
            assert http.get("/worker-sets").json() == {"worker_set_ids": ["t/p1"]}
            assert http.delete("/worker-sets/").status_code == 422
            for _ in range(2):
                assert http.delete("/worker-sets/t%2Fp1").status_code == 204
        assert calls == [("lmcache", None, "t/p1"), ("engine", None, "t/p1")] * 2
    finally:
        server.close()
