# SPDX-License-Identifier: Apache-2.0
"""Route worker-set cleanup through the same gRPC queue as registration."""

# Standard
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from http import HTTPStatus
from typing import Annotated, cast

# Third Party
from fastapi import APIRouter, FastAPI, HTTPException, Path, Request, Response
import grpc

# First Party
from lmcache.v1.common.security.api_key import load_service_api_keys
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    engine_driven_service_pb2,
    engine_driven_service_pb2_grpc,
    lmcache_driven_service_pb2,
    lmcache_driven_service_pb2_grpc,
    management_service_pb2,
    management_service_pb2_grpc,
)
from lmcache.v1.transport.grpc.auth import GrpcClientAuthenticationInterceptor
from lmcache.v1.transport.grpc.utils import GRPC_CHANNEL_OPTIONS

_RPC_TIMEOUT = 10.0


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Share one channel until the local request server shuts down."""
    config: MPServerConfig = app.state.configs["mp"]
    host = {"0.0.0.0": "127.0.0.1", "[::]": "[::1]"}.get(config.host, config.host)
    target = f"{host}:{app.state.request_server.bound_port}"
    keys = load_service_api_keys(config.api_key_files)
    with grpc.insecure_channel(target, options=GRPC_CHANNEL_OPTIONS) as channel:
        if keys:
            channel = grpc.intercept_channel(
                channel, GrpcClientAuthenticationInterceptor(keys[0])
            )
        app.state.worker_set_channel = channel
        yield


router = APIRouter(lifespan=_lifespan)


@contextmanager
def _rpc(request: Request) -> Iterator[grpc.Channel]:
    """Translate local RPC failures without exposing gRPC diagnostics."""
    channel = getattr(request.app.state, "worker_set_channel", None)
    if channel is None:
        raise HTTPException(HTTPStatus.SERVICE_UNAVAILABLE, "server not initialized")
    try:
        yield channel
    except grpc.RpcError as exc:
        code = cast(grpc.Call, exc).code()
        status = {
            grpc.StatusCode.DEADLINE_EXCEEDED: HTTPStatus.GATEWAY_TIMEOUT,
            grpc.StatusCode.UNAVAILABLE: HTTPStatus.SERVICE_UNAVAILABLE,
        }.get(code, HTTPStatus.BAD_GATEWAY)
        raise HTTPException(status, "Worker-set RPC failed") from exc


@router.get("/worker-sets")
def _list_worker_sets(request: Request) -> dict[str, list[str]]:
    """List registered sets without refreshing heartbeats."""
    with _rpc(request) as channel:
        management = management_service_pb2_grpc.ManagementServiceStub(channel)
        result = management.ListWorkerSets(
            management_service_pb2.ListWorkerSetsRequest(), timeout=_RPC_TIMEOUT
        )
        return {"worker_set_ids": list(result.worker_set_ids)}


@router.delete("/worker-sets/{worker_set_id:path}", status_code=HTTPStatus.NO_CONTENT)
def _unregister_worker_set(
    request: Request, worker_set_id: Annotated[str, Path(min_length=1)]
) -> Response:
    """Unregister a set after all its workers have stopped. Retries are safe."""
    with _rpc(request) as channel:
        mode = request.app.state.configs["mp"].supported_transfer_mode
        if mode in ("lmcache_driven", "auto"):
            lmcache = lmcache_driven_service_pb2_grpc.LMCacheDrivenServiceStub(channel)
            lmcache.UnregisterKvCache(
                lmcache_driven_service_pb2.UnregisterKvCacheRequest(
                    worker_set_id=worker_set_id
                ),
                timeout=_RPC_TIMEOUT,
            )
        if mode in ("engine_driven", "auto"):
            engine = engine_driven_service_pb2_grpc.EngineDrivenServiceStub(channel)
            engine.UnregisterKvCacheEngineDrivenContext(
                engine_driven_service_pb2.UnregisterKvCacheEngineDrivenContextRequest(
                    worker_set_id=worker_set_id
                ),
                timeout=_RPC_TIMEOUT,
            )
    return Response(status_code=HTTPStatus.NO_CONTENT)
