# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for the generated-service gRPC transport."""

# Standard
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast
import importlib
import queue
import subprocess
import sys
import threading
import time

# Third Party
import grpc
import msgspec
import pytest

# First Party
from lmcache.v1.client.kv_event_subscriber import (
    KVEventStreamClosed,
    MPKVEventSubscriber,
)
from lmcache.v1.common.custom_types import (
    BlockAllocationRecord,
    IPCCacheServerKey,
    KVEventBatch,
)
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.ext_server_module import ExtServerModuleRouter
from lmcache.v1.multiprocess.modules.blend import BlendModule
from lmcache.v1.multiprocess.modules.engine_driven_transfer import (
    EngineDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.kv_events import KVEventModule
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.modules.management import ManagementModule
from lmcache.v1.multiprocess.plugin_modules.qstore import QStoreModule
from lmcache.v1.multiprocess.request_handler import (
    HandlerType,
    iter_request_handlers,
    request_handler,
)
from lmcache.v1.multiprocess.transport.grpc_impl import (
    server_builder as grpc_server_builder,
)
from lmcache.v1.multiprocess.transport.grpc_impl.server import (
    GrpcMultiprocessServer,
)
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.transport.errors import (
    MPRequestError,
    MPServerUnavailableError,
)
from lmcache.v1.transport.futures import MessagingStream
from lmcache.v1.transport.grpc._proto_gen import common_pb2 as common_pb
from lmcache.v1.transport.grpc._proto_gen.cache_server import client as client_services
from lmcache.v1.transport.grpc._proto_gen.cache_server import p2p as p2p_services
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    blend_service_pb2 as blend_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    engine_driven_service_pb2 as engine_driven_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    kv_event_service_pb2 as kv_event_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    lmcache_driven_service_pb2 as lmcache_driven_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    lookup_service_pb2 as lookup_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2 as management_pb,
)
from lmcache.v1.transport.grpc.client import GrpcMultiprocessClient
from lmcache.v1.transport.grpc.descriptors import (
    client_method_name,
    get_service_bindings,
    iter_methods,
)
from lmcache.v1.transport.grpc.messages import (
    block_ids_to_proto,
    cache_key_from_proto,
    cache_key_to_proto,
)
from lmcache.v1.transport.grpc.utils import (
    CONNECT_TIMEOUT_MS,
    INITIAL_RECONNECT_BACKOFF_MS,
    MAX_RECONNECT_BACKOFF_MS,
)
from lmcache.v1.transport.server_module import (
    ServerModuleCallRequest,
    ServerModuleCallResponse,
)
from tests.v1.multiprocess.transport_test_utils import requires_pygrpc_native

_GRPC_MODULE_TYPES = (
    LookupModule,
    ManagementModule,
    KVEventModule,
    LMCacheDrivenTransferModule,
    EngineDrivenTransferModule,
    QStoreModule,
    BlendModule,
    ExtServerModuleRouter,
)

_GRPC_SERVICE_NAME_OVERRIDES: dict[type[object], str] = {
    EngineDrivenTransferModule: "EngineDrivenService",
    LMCacheDrivenTransferModule: "LMCacheDrivenService",
    ExtServerModuleRouter: "ExtensionService",
}


def _expected_grpc_service_name(module_type: type[Any]) -> str:
    """Derive the gRPC service name owned by a server module.

    Args:
        module_type: Server module class whose service name is required.

    Returns:
        The conventional service name or its established abbreviated form.
    """
    return _GRPC_SERVICE_NAME_OVERRIDES.get(
        module_type,
        module_type.__name__.removesuffix("Module") + "Service",
    )


_NATIVE_MODE = pytest.param("native", marks=requires_pygrpc_native)
_GRPC_SERVER_MODES = ["sync", "aio", _NATIVE_MODE]


@dataclass
class _Calls:
    lookup: tuple[IPCCacheServerKey, int, str | None] | None = None
    allocation: tuple[int, str, list[BlockAllocationRecord]] | None = None
    clear_force: bool | None = None


@pytest.fixture(params=_GRPC_SERVER_MODES)
def grpc_client(
    request: pytest.FixtureRequest,
) -> Iterator[tuple[GrpcMultiprocessClient, _Calls]]:
    calls = _Calls()

    class FakeModules:
        @request_handler(HandlerType.BLOCKING)
        def lookup(self, request: lookup_pb.LookupRequest) -> lookup_pb.LookupResponse:
            calls.lookup = (
                cache_key_from_proto(request.key),
                request.tp_size,
                request.engine_id if request.HasField("engine_id") else None,
            )
            return lookup_pb.LookupResponse()

        @request_handler(HandlerType.BLOCKING)
        def query_prefetch_status(
            self, request: lookup_pb.QueryPrefetchStatusRequest
        ) -> lookup_pb.QueryPrefetchStatusResponse:
            response = lookup_pb.QueryPrefetchStatusResponse
            return {
                "pending": response(),
                "full-only": response(restorable_hit_tokens=0, full_hit_tokens=1024),
                "joint": response(restorable_hit_tokens=512, full_hit_tokens=1024),
                "legacy": response(restorable_hit_tokens=512),
            }[request.request_id]

        @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
        def store(
            self, request: lmcache_driven_pb.StoreRequest
        ) -> lmcache_driven_pb.StoreResponse:
            assert request.instance_id == 7
            assert [list(group.block_ids) for group in request.gpu_block_ids] == [
                [1, 2],
                [3],
            ]
            assert request.event_ipc_handle == b"input-event"
            return lmcache_driven_pb.StoreResponse(
                result=common_pb.EventIpcHandleResult(
                    event_ipc_handle=b"output-event",
                    success=request.key.model_name == "model",
                )
            )

        @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
        def prepare_store(
            self, request: engine_driven_pb.PrepareStoreRequest
        ) -> engine_driven_pb.PrepareStoreResponse:
            assert msgspec.msgpack.decode(request.key.encoded_request_configs) == {
                "blend": True,
            }
            assert request.instance_id == 7
            return engine_driven_pb.PrepareStoreResponse(
                encoded_context=msgspec.msgpack.encode(
                    {
                        "slots": [{"offset": 8}],
                        "chunk_indices": [2],
                        "skipped": [
                            list(group.indices) for group in request.skipped_chunks
                        ],
                    }
                )
            )

        @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
        def prepare_retrieve(
            self, request: engine_driven_pb.PrepareRetrieveRequest
        ) -> engine_driven_pb.PrepareRetrieveResponse:
            assert msgspec.msgpack.decode(request.key.encoded_request_configs) == {
                "blend": True,
            }
            assert request.instance_id == 7
            assert (request.chunk_start, request.chunk_count) == (2, 3)
            return engine_driven_pb.PrepareRetrieveResponse(
                success=True,
                data=b"retrieved",
                encoded_context=msgspec.msgpack.encode({"slot": 3}),
            )

        @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
        def commit_retrieve(
            self, request: engine_driven_pb.CommitRetrieveRequest
        ) -> engine_driven_pb.CommitRetrieveResponse:
            return engine_driven_pb.CommitRetrieveResponse(success=request.failed)

        @request_handler()
        def register_kv_cache_engine_driven_context(
            self, request: engine_driven_pb.RegisterKvCacheEngineDrivenContextRequest
        ) -> engine_driven_pb.RegisterKvCacheEngineDrivenContextResponse:
            assert request.num_physical_slots == 32
            assert request.chunk_size == 32
            return engine_driven_pb.RegisterKvCacheEngineDrivenContextResponse(
                shm_name="shared-memory",
                pool_size=4096,
            )

        @request_handler(HandlerType.BLOCKING)
        def ping(
            self, request: management_pb.PingRequest
        ) -> management_pb.PingResponse:
            return management_pb.PingResponse(ok=request.instance_id == 7)

        @request_handler(HandlerType.BLOCKING)
        def clear(
            self, request: management_pb.ClearRequest
        ) -> management_pb.ClearResponse:
            calls.clear_force = request.force
            return management_pb.ClearResponse()

        @request_handler(operation="noop")
        def debug(
            self, _request: management_pb.NoopRequest
        ) -> management_pb.NoopResponse:
            return management_pb.NoopResponse(message="ok")

        @request_handler(HandlerType.BLOCKING, operation="report_block_allocation")
        def report_block_allocations(
            self, request: management_pb.ReportBlockAllocationRequest
        ) -> management_pb.ReportBlockAllocationResponse:
            calls.allocation = (
                request.instance_id,
                request.model_name,
                [
                    BlockAllocationRecord(
                        item.req_id, list(item.new_block_ids), list(item.new_token_ids)
                    )
                    for item in request.records
                ],
            )
            return management_pb.ReportBlockAllocationResponse()

        @request_handler(HandlerType.BLOCKING)
        def cb_unified_lookup(
            self, request: blend_pb.CbUnifiedLookupRequest
        ) -> blend_pb.CbUnifiedLookupResponse:
            assert request.key.model_name == "model"
            assert request.tp_size == 2
            assert request.engine_id == "engine-a"
            return blend_pb.CbUnifiedLookupResponse(
                payload=blend_pb.CbUnifiedLookupPayload(
                    prefix_coverage_tokens=16,
                    non_prefix_segments=[
                        blend_pb.CbMatchResult(
                            old_ed=2, cur_st=4, cur_ed=6, hash=b"hash"
                        )
                    ],
                ),
            )

        @request_handler(HandlerType.BLOCKING)
        def server_module_call(
            self, request: ServerModuleCallRequest
        ) -> ServerModuleCallResponse:
            return ServerModuleCallResponse(
                success=request.method == "fake.echo",
                payload=b"grpc:" + request.payload,
                error="" if request.method == "fake.echo" else "missing",
            )

    modules: Any = FakeModules()
    config = MPServerConfig(
        transport="grpc",
        host="127.0.0.1",
        port=0,
        max_cpu_workers=2,
        max_gpu_workers=1,
        grpc_server_workers=4,
        grpc_server_mode=request.param,
    )
    server = build_grpc_request_server([modules], config)
    server.start()
    client = GrpcMultiprocessClient(f"grpc://127.0.0.1:{server.bound_port}")
    try:
        yield client, calls
    finally:
        client.close()
        server.close()


def test_query_prefetch_status_returns_restorable_and_full_coverage(
    grpc_client: tuple[GrpcMultiprocessClient, _Calls],
) -> None:
    client, _ = grpc_client

    def query(request_id: str) -> tuple[int | None, int | None]:
        reply = client.query_prefetch_status(
            lookup_pb.QueryPrefetchStatusRequest(request_id=request_id)
        ).result(5)
        return (
            reply.restorable_hit_tokens
            if reply.HasField("restorable_hit_tokens")
            else None,
            reply.full_hit_tokens if reply.HasField("full_hit_tokens") else None,
        )

    assert query("pending") == (None, None)
    assert query("full-only") == (0, 1024)
    assert query("joint") == (512, 1024)
    assert query("legacy") == (512, None)


def test_generated_services_cover_server_module_handlers() -> None:
    """Each generated operation is bound to a handler adapter."""
    assert set(get_service_bindings()) == {
        _expected_grpc_service_name(module_type) for module_type in _GRPC_MODULE_TYPES
    }
    peer_bindings = get_service_bindings(service_package=p2p_services)
    assert set(peer_bindings) == {"P2PService"}

    generated = {client_method_name(method.name) for _, method in iter_methods()}
    handlers = {
        registered.operation
        for module_type in _GRPC_MODULE_TYPES
        for registered in iter_request_handlers(module_type)
    }
    assert generated == handlers


def test_grpc_client_import_does_not_load_server_implementation() -> None:
    """Creating a gRPC request client loads no server code, lazily or not."""
    script = r"""
import importlib.abc
import sys

banned = (
    "lmcache.v1.multiprocess.affinity_pool",
    "lmcache.v1.multiprocess.engine_module",
    "lmcache.v1.multiprocess.ext_server_module",
    "lmcache.v1.multiprocess.modules",
    "lmcache.v1.multiprocess.request_handler",
    "lmcache.v1.multiprocess.server",
    "lmcache.v1.multiprocess.transport.grpc_impl.aio_server",
    "lmcache.v1.multiprocess.transport.grpc_impl.auth",
    "lmcache.v1.multiprocess.transport.grpc_impl.native_server",
    "lmcache.v1.multiprocess.transport.grpc_impl.server",
    "lmcache.v1.multiprocess.transport.grpc_impl.server_base",
    "lmcache.v1.multiprocess.transport.grpc_impl.server_builder",
    "lmcache.v1.multiprocess.transport.grpc_impl.server_handlers",
    "starlette",
)


class ServerImportBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in banned):
            raise ImportError(f"gRPC client imported server module: {fullname}")
        return None


sys.meta_path.insert(0, ServerImportBlocker())
from lmcache.v1.transport.grpc.client import GrpcMultiprocessClient

for url in ("grpc://127.0.0.1:1", "grpc+unix:///tmp/lmcache-boundary.sock"):
    GrpcMultiprocessClient(url, api_key="boundary-test").close()
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_generated_module_import_does_not_load_runtime_dependencies() -> None:
    """Generated binding checks work in a PEP 517 build environment."""
    script = r"""
import importlib.abc
import sys

banned = (
    "cachetools",
    "lmcache.v1.distributed.utils",
    "lmcache.v1.transport.futures",
    "lmcache.v1.transport.grpc.client",
)


class RuntimeDependencyBlocker(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in banned):
            raise ImportError(
                f"generated module imported runtime dependency: {fullname}"
            )
        return None


sys.meta_path.insert(0, RuntimeDependencyBlocker())
import lmcache.v1.transport.grpc._proto_gen.common_pb2
"""
    subprocess.run([sys.executable, "-c", script], check=True)


def test_generated_protobuf_type_stubs_are_available() -> None:
    """Generated protobuf modules include static type information."""
    module_names = (
        "common_pb2",
        "cache_server.p2p.p2p_service_pb2",
    )
    package = "lmcache.v1.transport.grpc._proto_gen"

    for module_name in module_names:
        module = importlib.import_module(f"{package}.{module_name}")
        assert module.__file__ is not None
        module_path = Path(module.__file__)
        assert module_path.with_suffix(".pyi").is_file()


def test_client_channel_bounds_connect_timeout_and_reconnect_backoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The client channel bounds connection timeouts and reconnect backoff."""
    captured: dict[str, Any] = {}
    insecure_channel = grpc.insecure_channel

    def record_channel(target: str, options: Any = None) -> grpc.Channel:
        captured.update(options)
        return insecure_channel(target, options=options)

    monkeypatch.setattr(grpc, "insecure_channel", record_channel)

    client = GrpcMultiprocessClient("grpc://127.0.0.1:15706")
    client.close()

    assert captured["grpc.min_reconnect_backoff_ms"] == CONNECT_TIMEOUT_MS
    assert captured["grpc.initial_reconnect_backoff_ms"] == (
        INITIAL_RECONNECT_BACKOFF_MS
    )
    assert captured["grpc.max_reconnect_backoff_ms"] == MAX_RECONNECT_BACKOFF_MS


def test_client_connects_directly_when_a_proxy_is_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A proxy set in the environment must not take the server connection."""
    monkeypatch.setenv("grpc_proxy", "http://127.0.0.1:1")
    monkeypatch.delenv("no_grpc_proxy", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    config = MPServerConfig(
        transport="grpc",
        host="127.0.0.1",
        port=0,
        max_cpu_workers=1,
        max_gpu_workers=1,
    )
    server = build_grpc_request_server([], config)
    server.start()
    client = GrpcMultiprocessClient(f"grpc://127.0.0.1:{server.bound_port}")
    try:
        # No module serves noop, so this answer can only come from the server.
        with pytest.raises(MPRequestError, match="UNIMPLEMENTED"):
            client.noop(management_pb.NoopRequest()).result(timeout=5)
    finally:
        client.close()
        server.close()


@pytest.mark.parametrize("server_mode", ["sync", "aio"])
@pytest.mark.parametrize("api_key", ["", "builder-secret"])
def test_build_grpc_request_server_uses_configured_server_workers(
    monkeypatch: pytest.MonkeyPatch,
    server_mode: Literal["sync", "aio"],
    api_key: str,
) -> None:
    """The gRPC server builder should not rely on constructor defaults."""
    monkeypatch.setenv("LMCACHE_API_KEY", api_key)
    modules: Any = [object()]

    class FakeGrpcServer:
        def __init__(
            self,
            bind_url: str,
            max_cpu_workers: int,
            max_gpu_workers: int,
            grpc_server_workers: int,
            authentication: Any,
            service_package: ModuleType = client_services,
        ) -> None:
            self.args = (
                bind_url,
                max_cpu_workers,
                max_gpu_workers,
                grpc_server_workers,
                authentication,
            )
            self.modules: Any = None

        def add_modules(self, modules: Any) -> None:
            self.modules = modules

    monkeypatch.setattr(
        grpc_server_builder,
        "GrpcAioMultiprocessServer"
        if server_mode == "aio"
        else "GrpcMultiprocessServer",
        FakeGrpcServer,
    )
    config = MPServerConfig(
        transport="grpc",
        host="127.0.0.1",
        port=6000,
        max_cpu_workers=2,
        max_gpu_workers=3,
        grpc_server_workers=7,
        grpc_server_mode=server_mode,
    )

    server = cast(
        Any,
        build_grpc_request_server(modules, config),
    )

    assert server.args[:4] == ("grpc://127.0.0.1:6000", 2, 3, 7)
    assert server.args[4].enabled is bool(api_key)
    if api_key:
        assert server.args[4].verify_token(api_key)
    assert server.modules is modules


def test_grpc_server_registers_out_of_tree_services() -> None:
    """Server modules may attach package-owned gRPC services before start."""
    registered_servers: list[Any] = []

    class ServiceModule:
        def register_grpc_services(self, server: Any) -> None:
            registered_servers.append(server)

    server = GrpcMultiprocessServer(
        "grpc://127.0.0.1:0",
        max_cpu_workers=1,
        max_gpu_workers=1,
        grpc_server_workers=1,
    )
    try:
        server.add_modules([cast(Any, ServiceModule())])
    finally:
        server.close()

    assert len(registered_servers) == 1


def test_tcp_alias_preserves_caller_context() -> None:
    """A ``tcp://`` endpoint reaches a gRPC server and leaves caller context open."""

    class Health:
        @request_handler()
        def ping(
            self, request: management_pb.PingRequest
        ) -> management_pb.PingResponse:
            instance_id = (
                request.instance_id if request.HasField("instance_id") else None
            )
            return management_pb.PingResponse(ok=instance_id is None)

    server = GrpcMultiprocessServer(
        "grpc://127.0.0.1:0",
        max_cpu_workers=1,
        max_gpu_workers=1,
        grpc_server_workers=1,
    )
    with closing(server):
        server.add_modules([Health()])
        server.start()
        url = f"tcp://127.0.0.1:{server.bound_port}"
        with closing(GrpcMultiprocessClient(url)) as client:
            assert client.ping(management_pb.PingRequest()).result(timeout=5).ok


def test_generated_grpc_services_communicate_end_to_end(
    grpc_client: tuple[GrpcMultiprocessClient, _Calls],
) -> None:
    client, calls = grpc_client
    key = IPCCacheServerKey(
        model_name="model",
        world_size=2,
        worker_id=None,
        token_bytes=pack_token_ids((1, 2, 3)),
        start=0,
        end=3,
        request_id="request",
        cache_salt="tenant",
        request_configs={"blend": True},
    )

    key_pb = cache_key_to_proto(key)

    assert (
        client.lookup(lookup_pb.LookupRequest(key=key_pb, tp_size=2)).result(timeout=5)
        == lookup_pb.LookupResponse()
    )
    assert calls.lookup == (key, 2, None)
    client.lookup(
        lookup_pb.LookupRequest(key=key_pb, tp_size=2, engine_id="replica")
    ).result(timeout=5)
    assert calls.lookup == (key, 2, "replica")
    store = client.store(
        lmcache_driven_pb.StoreRequest(
            key=key_pb,
            instance_id=7,
            gpu_block_ids=block_ids_to_proto([[1, 2], [3]]),
            event_ipc_handle=b"input-event",
        )
    ).result(5)
    assert (store.result.event_ipc_handle, store.result.success) == (
        b"output-event",
        True,
    )
    prepared = client.prepare_store(
        engine_driven_pb.PrepareStoreRequest(key=key_pb, instance_id=7)
    ).result(5)
    assert msgspec.msgpack.decode(prepared.encoded_context) == {
        "slots": [{"offset": 8}],
        "chunk_indices": [2],
        "skipped": [],
    }
    # Per-group skipped chunks survive the proto round trip, empty groups too.
    prepared = client.prepare_store(
        engine_driven_pb.PrepareStoreRequest(
            key=key_pb,
            instance_id=7,
            skipped_chunks=[
                engine_driven_pb.ChunkIndexList(indices=indices)
                for indices in ((0, 1), (), (3,))
            ],
        )
    ).result(5)
    assert msgspec.msgpack.decode(prepared.encoded_context) == {
        "slots": [{"offset": 8}],
        "chunk_indices": [2],
        "skipped": [[0, 1], [], [3]],
    }
    retrieved = client.prepare_retrieve(
        engine_driven_pb.PrepareRetrieveRequest(
            key=key_pb, instance_id=7, chunk_start=2, chunk_count=3
        )
    ).result(5)
    assert (retrieved.success, retrieved.data) == (True, b"retrieved")
    assert msgspec.msgpack.decode(retrieved.encoded_context) == {"slot": 3}
    assert (
        client.commit_retrieve(
            engine_driven_pb.CommitRetrieveRequest(
                key=key_pb, instance_id=7, failed=True
            )
        )
        .result(5)
        .success
        is True
    )
    assert (
        client.commit_retrieve(
            engine_driven_pb.CommitRetrieveRequest(key=key_pb, instance_id=7)
        )
        .result(5)
        .success
        is False
    )
    registration = client.register_kv_cache_engine_driven_context(
        engine_driven_pb.RegisterKvCacheEngineDrivenContextRequest(
            instance_id=7,
            model_name="model",
            world_size=2,
            block_size=16,
            num_layers=32,
            hidden_dim_size=128,
            dtype_str="float16",
            use_mla=False,
            chunk_size=32,
            num_physical_slots=32,
        )
    ).result(5)
    assert registration == (
        engine_driven_pb.RegisterKvCacheEngineDrivenContextResponse(
            shm_name="shared-memory", pool_size=4096
        )
    )
    assert client.ping(management_pb.PingRequest(instance_id=7)).result(5).ok is True
    assert client.clear(management_pb.ClearRequest()).result(5) == (
        management_pb.ClearResponse()
    )
    assert calls.clear_force is False
    assert client.clear(management_pb.ClearRequest(force=True)).result(5) == (
        management_pb.ClearResponse()
    )
    assert calls.clear_force is True
    assert client.noop(management_pb.NoopRequest()).result(5).message == "ok"

    records = [BlockAllocationRecord("request", [4], [5, 6])]
    assert (
        client.report_block_allocation(
            management_pb.ReportBlockAllocationRequest(
                instance_id=7,
                model_name="model",
                records=[
                    management_pb.BlockAllocationRecord(
                        req_id=record.req_id,
                        new_block_ids=record.new_block_ids,
                        new_token_ids=record.new_token_ids,
                    )
                    for record in records
                ],
            )
        ).result(5)
        == management_pb.ReportBlockAllocationResponse()
    )
    assert calls.allocation == (7, "model", records)

    blend_result = client.cb_unified_lookup(
        blend_pb.CbUnifiedLookupRequest(key=key_pb, tp_size=2, engine_id="engine-a")
    ).result(5)
    assert blend_result == blend_pb.CbUnifiedLookupResponse(
        payload=blend_pb.CbUnifiedLookupPayload(
            prefix_coverage_tokens=16,
            non_prefix_segments=[
                blend_pb.CbMatchResult(old_ed=2, cur_st=4, cur_ed=6, hash=b"hash")
            ],
        )
    )


def test_generated_grpc_server_module_call_round_trips(
    grpc_client: tuple[GrpcMultiprocessClient, _Calls],
) -> None:
    client, _calls = grpc_client

    response = client.server_module_call(
        ServerModuleCallRequest(method="fake.echo", payload=b"hello")
    ).result(timeout=1)

    assert response == ServerModuleCallResponse(
        success=True,
        payload=b"grpc:hello",
        error="",
    )


@pytest.mark.parametrize("grpc_server_mode", _GRPC_SERVER_MODES)
def test_call_fails_like_a_timeout_when_the_server_goes_away(
    grpc_server_mode: str,
) -> None:
    """A call the server never answers because it went away fails with a
    ``TimeoutError`` subclass so callers catching ``TimeoutError`` handle it."""
    entered = threading.Event()
    release = threading.Event()

    class Module:
        @request_handler(HandlerType.BLOCKING)
        def ping(
            self, _request: management_pb.PingRequest
        ) -> management_pb.PingResponse:
            entered.set()
            release.wait(10)
            return management_pb.PingResponse(ok=True)

    config = MPServerConfig(
        transport="grpc",
        host="127.0.0.1",
        port=0,
        grpc_server_mode=cast(Any, grpc_server_mode),
    )
    server = build_grpc_request_server([cast(Any, Module())], config)
    server.start()
    client = GrpcMultiprocessClient(f"grpc://127.0.0.1:{server.bound_port}")
    try:
        future = client.ping(management_pb.PingRequest(instance_id=1))
        assert entered.wait(5)
        server.close()
        with pytest.raises(TimeoutError) as info:
            future.result(5)
        assert isinstance(info.value, MPServerUnavailableError)
        assert isinstance(info.value, ConnectionError)
    finally:
        release.set()
        client.close()
        server.close()


@pytest.mark.parametrize("grpc_server_mode", _GRPC_SERVER_MODES)
def test_grpc_server_keeps_handler_concurrency(grpc_server_mode: str) -> None:
    """Normal handlers stay within max_cpu_workers, and a client's affinity
    handlers all run on one worker."""
    lock = threading.Lock()
    running = peak = 0
    affinity_threads: dict[int, set[int]] = {}

    class Module:
        @request_handler(HandlerType.BLOCKING)
        def ping(
            self, _request: management_pb.PingRequest
        ) -> management_pb.PingResponse:
            nonlocal running, peak
            with lock:
                running += 1
                peak = max(peak, running)
            time.sleep(0.02)
            with lock:
                running -= 1
            return management_pb.PingResponse(ok=True)

        @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
        def clear(
            self, request: management_pb.ClearRequest
        ) -> management_pb.ClearResponse:
            force = request.force
            affinity_threads.setdefault(int(force), set()).add(threading.get_ident())
            return management_pb.ClearResponse()

    config = MPServerConfig(
        transport="grpc",
        host="127.0.0.1",
        port=0,
        max_cpu_workers=2,
        max_gpu_workers=4,
        grpc_server_mode=cast(Any, grpc_server_mode),
    )
    server = build_grpc_request_server([cast(Any, Module())], config)
    server.start()
    url = f"grpc://127.0.0.1:{server.bound_port}"
    clients = [GrpcMultiprocessClient(url) for _ in range(2)]
    try:
        pings = [
            clients[0].ping(management_pb.PingRequest(instance_id=i)) for i in range(8)
        ]
        assert all(f.result(5).ok for f in pings)
        for client, force in zip(clients, (False, True), strict=True):
            for future in [
                client.clear(management_pb.ClearRequest(force=force)) for _ in range(8)
            ]:
                future.result(5)
    finally:
        for client in clients:
            client.close()
        server.close()

    assert peak == 2
    assert [len(threads) for threads in affinity_threads.values()] == [1, 1]


@pytest.mark.parametrize("grpc_server_mode", _GRPC_SERVER_MODES)
def test_stalled_stream_subscriber_stops_server_reads(grpc_server_mode: str) -> None:
    """A subscriber that stops reading leaves later batches unread in the
    handler's stream instead of buffered on the server."""
    reads = 0

    class Module:
        @request_handler()
        def subscribe_kv_events(
            self, request: kv_event_pb.SubscribeKvEventsRequest
        ) -> MessagingStream[kv_event_pb.KVEventBatch]:
            model_name = request.model_name

            def read(closed: threading.Event) -> kv_event_pb.KVEventBatch:
                nonlocal reads
                if closed.is_set():
                    raise StopIteration
                reads += 1
                record = kv_event_pb.KVEventRecord(
                    seq=reads,
                    kind="store",
                    medium="cpu",
                    model_name=model_name,
                    block_hashes=[b"h"],
                    token_ids=[1] * 4096,
                )
                return kv_event_pb.KVEventBatch(
                    enabled=True, incarnation=1, next_cursor=reads, events=[record]
                )

            return MessagingStream(read, lambda: None)

    config = MPServerConfig(
        transport="grpc",
        host="127.0.0.1",
        port=0,
        max_cpu_workers=2,
        max_gpu_workers=1,
        grpc_server_mode=cast(Any, grpc_server_mode),
    )
    server = build_grpc_request_server([cast(Any, Module())], config)
    server.start()
    client = GrpcMultiprocessClient(f"grpc://127.0.0.1:{server.bound_port}")
    try:
        stream = client.subscribe_kv_events(
            kv_event_pb.SubscribeKvEventsRequest(
                instance_id=1, model_name="model", cursor=0, max_events=16
            )
        )
        next(stream)
        # Reads stop once the flow-control window is full.
        deadline = time.monotonic() + 10
        last = -1
        while reads != last:
            assert time.monotonic() < deadline, f"server kept reading: {reads}"
            last = reads
            time.sleep(0.5)
        stream.close()
    finally:
        client.close()
        server.close()


@pytest.mark.parametrize(
    "installed", [False, pytest.param(True, marks=requires_pygrpc_native)]
)
def test_auto_server_mode_follows_pygrpc_native(
    monkeypatch: pytest.MonkeyPatch, installed: bool
) -> None:
    if not installed:
        find_spec = grpc_server_builder.importlib.util.find_spec
        monkeypatch.setattr(
            grpc_server_builder.importlib.util,
            "find_spec",
            lambda name, *args: None if name == "pygrpc_native" else find_spec(name),
        )
    expected = (
        grpc_server_builder.GrpcNativeMultiprocessServer
        if installed
        else grpc_server_builder.GrpcAioMultiprocessServer
    )
    config = MPServerConfig(transport="grpc", host="127.0.0.1", port=0)
    assert config.grpc_server_mode == "auto"
    worker = build_grpc_request_server([], config)
    try:
        p2p = build_grpc_request_server([], config, service_package=p2p_services)
        try:
            assert type(worker) is expected
            assert type(p2p) is expected
        finally:
            p2p.close(wait=True)
    finally:
        worker.close(wait=True)


@pytest.mark.parametrize("failure", ["read", "encode"])
@pytest.mark.parametrize("grpc_server_mode", _GRPC_SERVER_MODES)
def test_kv_event_subscriber_resubscribes_after_stream_handler_error(
    grpc_server_mode: str, failure: str
) -> None:
    subscriptions = 0

    class Module:
        @request_handler()
        def subscribe_kv_events(
            self, _request: kv_event_pb.SubscribeKvEventsRequest
        ) -> MessagingStream[kv_event_pb.KVEventBatch]:
            nonlocal subscriptions
            subscriptions += 1
            attempt = subscriptions
            sent = False

            def read(closed: threading.Event) -> kv_event_pb.KVEventBatch:
                nonlocal sent
                if not sent:
                    sent = True
                    return kv_event_pb.KVEventBatch(
                        enabled=True,
                        incarnation=attempt,
                        next_cursor=attempt,
                        lost=False,
                    )
                if attempt == 1:
                    if failure == "encode":
                        return kv_event_pb.KVEventBatch.FromString(b"\xff")
                    raise RuntimeError("event bus failed")
                closed.wait()
                raise StopIteration

            return MessagingStream(read, lambda: None)

    config = MPServerConfig(
        transport="grpc",
        host="127.0.0.1",
        port=0,
        grpc_server_mode=cast(Any, grpc_server_mode),
    )
    server = build_grpc_request_server([cast(Any, Module())], config)
    server.start()
    client = GrpcMultiprocessClient(f"grpc://127.0.0.1:{server.bound_port}")
    updates: list[KVEventBatch | KVEventStreamClosed] = []
    resubscribed = threading.Event()

    def on_update(subscriber: MPKVEventSubscriber) -> None:
        for update in subscriber.drain():
            updates.append(update)
            if isinstance(update, KVEventBatch) and update.incarnation == 2:
                resubscribed.set()

    subscriber = MPKVEventSubscriber(client, 1, "model", on_update)
    try:
        subscriber.start()
        assert resubscribed.wait(10)
        assert updates == [
            KVEventBatch(True, 1, 1, False, []),
            KVEventStreamClosed(),
            KVEventBatch(True, 2, 2, False, []),
        ]
    finally:
        subscriber.close()
        client.close()
        server.close()


def test_aio_server_releases_threads_when_bind_fails() -> None:
    """A failed bind leaves no event loop or worker threads behind."""
    before = set(threading.enumerate())
    config = MPServerConfig(
        transport="grpc",
        host="nonexistent.invalid",
        port=0,
        max_cpu_workers=2,
        max_gpu_workers=2,
        grpc_server_mode="aio",
    )

    with pytest.raises(RuntimeError):
        build_grpc_request_server([], config)

    leaked = [
        thread.name
        for thread in set(threading.enumerate()) - before
        if thread.name.startswith("grpc-")
    ]
    assert leaked == []


@pytest.mark.parametrize("max_cpu_workers", [1, 2])
def test_grpc_normal_worker_limit_and_error_release(max_cpu_workers: int) -> None:
    """Normal handlers honor capacity and release it even on exceptions."""
    entered: queue.Queue[None] = queue.Queue()
    release = threading.Event()

    class BlockingModule:
        @request_handler(HandlerType.BLOCKING)
        def ping(
            self, request: management_pb.PingRequest
        ) -> management_pb.PingResponse:
            instance_id = (
                request.instance_id if request.HasField("instance_id") else None
            )
            entered.put(None)
            assert release.wait(10)
            if instance_id == 0:
                raise RuntimeError("handler failed")
            return management_pb.PingResponse(ok=True)

    server = GrpcMultiprocessServer(
        "grpc://127.0.0.1:0",
        max_cpu_workers=max_cpu_workers,
        max_gpu_workers=1,
        grpc_server_workers=4,
    )
    server.add_modules([BlockingModule()])
    server.start()
    client = GrpcMultiprocessClient(f"grpc://127.0.0.1:{server.bound_port}")
    try:
        futures = [
            client.ping(management_pb.PingRequest(instance_id=i))
            for i in range(max_cpu_workers + 1)
        ]
        for _ in range(max_cpu_workers):
            entered.get(timeout=5)
        with pytest.raises(queue.Empty):
            entered.get(timeout=0.1)
        release.set()
        with pytest.raises(MPRequestError, match="handler failed"):
            futures[0].result(5)
        assert all(future.result(5).ok for future in futures[1:])
        assert client.ping(management_pb.PingRequest(instance_id=1)).result(5).ok
    finally:
        release.set()
        client.close()
        server.close()


@pytest.mark.parametrize("grpc_server_mode", ["sync", "aio"])
def test_second_server_cannot_bind_a_served_port(grpc_server_mode: str) -> None:
    """A second server fails instead of sharing the first one's port."""
    first = build_grpc_request_server(
        [],
        MPServerConfig(
            transport="grpc",
            host="127.0.0.1",
            port=0,
            grpc_server_mode=cast(Any, grpc_server_mode),
        ),
    )
    try:
        workers_before = _affinity_workers()
        with pytest.raises(RuntimeError):
            build_grpc_request_server(
                [],
                MPServerConfig(
                    transport="grpc",
                    host="127.0.0.1",
                    port=first.bound_port,
                    grpc_server_mode=cast(Any, grpc_server_mode),
                ),
            )
        assert _affinity_workers() == workers_before
    finally:
        first.close()


def _affinity_workers() -> int:
    return sum(t.name.startswith("grpc-affinity") for t in threading.enumerate())
