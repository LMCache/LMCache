# SPDX-License-Identifier: Apache-2.0
"""Independent peer control RPCs, serialization, authentication and lifecycle."""

# Standard
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent import futures
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast
from unittest.mock import MagicMock, patch
import argparse
import threading

# Third Party
import grpc
import pytest
import torch

# First Party
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed import p2p_messages
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters import p2p_l2_adapter as p2p_mod
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import (
    P2PL2Adapter,
    P2PL2AdapterConfig,
)
from lmcache.v1.mp_observability.config import ObservabilityConfig
from lmcache.v1.multiprocess import server as server_module
from lmcache.v1.multiprocess.config import (
    CoordinatorConfig,
    MPServerConfig,
    P2PConfig,
    add_p2p_args,
    parse_args_to_p2p_config,
)
from lmcache.v1.multiprocess.engine_module import modules_for_service
from lmcache.v1.multiprocess.modules.p2p_controller import P2PController
from lmcache.v1.multiprocess.request_handler import request_handler
from lmcache.v1.multiprocess.server import MPCacheServer
from lmcache.v1.multiprocess.transport.grpc_impl import server_builder
from lmcache.v1.multiprocess.transport.grpc_impl.server_builder import (
    build_grpc_request_server,
)
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.transport.errors import (
    MPRequestError,
    MPServerUnavailableError,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server import p2p as p2p_services
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    management_service_pb2 as management_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import p2p_service_pb2
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import (
    p2p_service_pb2 as p2p_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import (
    p2p_service_pb2_grpc,
)
from lmcache.v1.transport.grpc.client import GrpcMultiprocessClient
from tests.v1.multiprocess.transport_test_utils import (
    lookup_ack,
    lookup_addresses,
    peer_finish_write,
    peer_lookup,
    peer_query,
    peer_reserve,
    peer_unlock,
    requires_pygrpc_native,
)


def test_run_cache_server_closes_built_p2p_server_on_startup_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure after peer-server construction releases its resources."""
    event_bus = MagicMock()
    context = MagicMock()
    components = MagicMock(modules=[])
    p2p_server = MagicMock()

    monkeypatch.setattr(server_module, "set_isolated_ipc", MagicMock())
    monkeypatch.setattr(
        server_module, "init_observability", MagicMock(return_value=event_bus)
    )
    monkeypatch.setattr(server_module, "init_gc_monitor", MagicMock())
    monkeypatch.setattr(server_module, "maybe_initialize_trace_recorder", MagicMock())
    monkeypatch.setattr(
        server_module, "MPCacheServerContext", MagicMock(return_value=context)
    )
    monkeypatch.setattr(
        server_module,
        "_build_server_components",
        MagicMock(return_value=components),
    )
    monkeypatch.setattr(
        server_builder,
        "build_grpc_request_server",
        MagicMock(return_value=p2p_server),
    )
    monkeypatch.setattr(
        server_module,
        "InitializeMPUsageContext",
        MagicMock(side_effect=RuntimeError("usage init failed")),
    )

    mp_config = MPServerConfig(
        supported_transfer_mode="lmcache_driven",
        p2p_config=P2PConfig(advertise_url="peer:7600"),
    )
    storage_config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=1,
                use_lazy=False,
                shm_name="",
            )
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )
    with pytest.raises(RuntimeError, match="usage init failed"):
        server_module.run_cache_server(
            mp_config=mp_config,
            storage_manager_config=storage_config,
            obs_config=ObservabilityConfig(),
            return_engine=True,
            start_prometheus_http_server=False,
            coordinator_config=CoordinatorConfig(),
        )

    p2p_server.close.assert_called_once_with(wait=True)
    context.close.assert_called_once_with()


def test_run_cache_server_closes_engine_when_peer_listener_build_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure while binding the peer port still releases modules and context."""
    event_bus = MagicMock()
    context = MagicMock()
    module = MagicMock()
    components = MagicMock(modules=[module])

    monkeypatch.setattr(server_module, "set_isolated_ipc", MagicMock())
    monkeypatch.setattr(
        server_module, "init_observability", MagicMock(return_value=event_bus)
    )
    monkeypatch.setattr(server_module, "init_gc_monitor", MagicMock())
    monkeypatch.setattr(server_module, "maybe_initialize_trace_recorder", MagicMock())
    monkeypatch.setattr(
        server_module, "MPCacheServerContext", MagicMock(return_value=context)
    )
    monkeypatch.setattr(
        server_module,
        "_build_server_components",
        MagicMock(return_value=components),
    )
    monkeypatch.setattr(
        server_builder,
        "build_grpc_request_server",
        MagicMock(side_effect=RuntimeError("p2p rpc port in use")),
    )

    mp_config = MPServerConfig(
        supported_transfer_mode="lmcache_driven",
        p2p_config=P2PConfig(advertise_url="peer:7600"),
    )
    storage_config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=1,
                use_lazy=False,
                shm_name="",
            )
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )
    with pytest.raises(RuntimeError, match="p2p rpc port in use"):
        server_module.run_cache_server(
            mp_config=mp_config,
            storage_manager_config=storage_config,
            obs_config=ObservabilityConfig(),
            return_engine=True,
            start_prometheus_http_server=False,
            coordinator_config=CoordinatorConfig(),
        )

    module.close.assert_called_once_with()
    context.close.assert_called_once_with()


@pytest.mark.parametrize(
    ("worker_transport", "peer_mode", "explicit_peer_port"),
    [
        ("grpc", "sync", True),
        ("grpc", "aio", False),
        pytest.param("grpc", "native", False, marks=requires_pygrpc_native),
    ],
)
def test_independent_peer_channel(
    worker_transport: Literal["grpc"],
    peer_mode: Literal["sync", "aio", "native"],
    explicit_peer_port: bool,
    unused_tcp_port_factory: Callable[[], int],
    tmp_path: Path,
) -> None:
    """P2P has its own port and lifetime with either worker transport."""
    keys = [ObjectKey(b"chunk", "model", 0)]
    layouts = {0: MemoryLayoutDesc([torch.Size([2, 4])], [torch.float16])}
    addresses = [TransferChannelAddress(offset=8, size=16)]
    write_addresses = [
        TransferChannelAddress(offset=4096, size=16),
        TransferChannelAddress(offset=-1, size=0),
    ]
    unlocked: list[ObjectKey] = []

    class Peer(P2PController):
        @request_handler()
        def p2p_lookup_and_lock(
            self, request: p2p_pb.P2pLookupAndLockRequest
        ) -> p2p_pb.P2pLookupAndLockResponse:
            assert [
                p2p_messages.object_key_from_proto(key) for key in request.keys
            ] == [ObjectKey(b"chunk", "model", 0)]
            assert {
                key: p2p_messages.memory_layout_desc_from_proto(layout)
                for key, layout in request.group_layout_descs.items()
            } == layouts
            return p2p_pb.P2pLookupAndLockResponse(task_id=41)

        @request_handler()
        def p2p_query_lookup_results(
            self, request: p2p_pb.P2pQueryLookupResultsRequest
        ) -> p2p_pb.P2pQueryLookupResultsResponse:
            return p2p_pb.P2pQueryLookupResultsResponse(
                addresses=p2p_pb.TransferChannelAddressList(
                    addresses=[
                        p2p_messages.transfer_address_to_proto(item)
                        for item in addresses
                    ]
                )
                if request.task_id
                else None
            )

        @request_handler()
        def p2p_unlock_objects(
            self, request: p2p_pb.P2pUnlockObjectsRequest
        ) -> p2p_pb.P2pUnlockObjectsResponse:
            unlocked.extend(
                p2p_messages.object_key_from_proto(key) for key in request.keys
            )
            return p2p_pb.P2pUnlockObjectsResponse()

        @request_handler()
        def p2p_reserve_write(
            self, request: p2p_pb.P2pReserveWriteRequest
        ) -> p2p_pb.P2pReserveWriteResponse:
            assert [
                p2p_messages.object_key_from_proto(key).chunk_hash
                for key in request.keys
            ] == [b"a", b"b"]
            assert (
                p2p_messages.memory_layout_desc_from_proto(request.layout_desc)
                == layouts[0]
            )
            return p2p_pb.P2pReserveWriteResponse(
                addresses=[
                    p2p_messages.transfer_address_to_proto(item)
                    for item in write_addresses
                ]
            )

        @request_handler()
        def p2p_finish_write(
            self, request: p2p_pb.P2pFinishWriteRequest
        ) -> p2p_pb.P2pFinishWriteResponse:
            assert [
                p2p_messages.object_key_from_proto(key).chunk_hash
                for key in request.keys
            ] == [b"a", b"b"]
            return p2p_pb.P2pFinishWriteResponse(
                committed=[not flag for flag in request.succeeded]
            )

    class Worker:
        def close(self) -> None:
            pass

        @request_handler()
        def noop(
            self, _request: management_pb.NoopRequest
        ) -> management_pb.NoopResponse:
            return management_pb.NoopResponse(message="worker")

    key_file = tmp_path / "key"
    key_file.write_text("secret\n")
    parser = add_p2p_args(argparse.ArgumentParser())
    peer_port = unused_tcp_port_factory() if explicit_peer_port else 0
    args = ["--p2p-rpc-port", str(peer_port)] if peer_port else []
    p2p_config = parse_args_to_p2p_config(parser.parse_args(args))
    assert p2p_config.rpc_port == peer_port
    config = MPServerConfig(
        transport=worker_transport,
        grpc_server_mode=peer_mode,
        host="127.0.0.1",
        port=unused_tcp_port_factory(),
        api_key_files=[str(key_file)],
        p2p_config=replace(p2p_config, advertise_url="localhost:7600"),
    )
    peer = Peer(MagicMock(), P2PConfig(), CoordinatorConfig(), instance_id="peer")
    modules = [cast(Any, Worker()), peer]
    assert modules_for_service(modules, "p2p") == [peer]
    peer_server = build_grpc_request_server(
        modules_for_service(modules, "p2p"),
        replace(config, port=config.p2p_config.rpc_port),
        service_package=p2p_services,
    )
    engine = MPCacheServer(peer.context, modules, peer_server)
    peer_server.start()
    if peer_port:
        assert engine.mq_port == peer_port
    peer_port = engine.mq_port
    assert peer_port > 0 and peer_port != config.port
    peer_url = f"grpc://127.0.0.1:{peer_port}"
    worker = create_request_server(modules_for_service(modules, "client"), config)
    worker.start()
    worker_client = GrpcMultiprocessClient(
        f"{worker_transport}://127.0.0.1:{config.port}", api_key="secret"
    )
    client = GrpcMultiprocessClient(
        peer_url, api_key="secret", service_package=p2p_services
    )
    unauthorized = GrpcMultiprocessClient(
        peer_url, api_key="wrong", service_package=p2p_services
    )
    try:
        assert (
            worker_client.noop(management_pb.NoopRequest()).result(5).message
            == "worker"
        )
        assert peer_lookup(client, keys, layouts) == 41
        assert peer_query(client, 0) is None
        assert peer_query(client, 41) == addresses
        peer_unlock(client, keys)
        assert unlocked == keys
        write_keys = [ObjectKey(b"a", "model", 0), ObjectKey(b"b", "model", 0)]
        assert peer_reserve(client, write_keys, layouts[0]) == write_addresses
        assert peer_finish_write(client, write_keys, [True, False]) == [False, True]
        with pytest.raises(MPRequestError, match="UNAUTHENTICATED"):
            peer_query(unauthorized, 41)
        peer_server.close(wait=True)
        # Closing P2P leaves client RPCs alive and releases the peer listener.
        assert (
            worker_client.noop(management_pb.NoopRequest()).result(5).message
            == "worker"
        )
        replacement = build_grpc_request_server(
            [peer],
            replace(config, port=peer_port),
            service_package=p2p_services,
        )
        replacement.close(wait=True)
    finally:
        unauthorized.close()
        client.close()
        worker_client.close()
        worker.close()
        engine.close()


_KEYS = [ObjectKey(b"chunk", "model", 0)]
_LAYOUTS = {0: MemoryLayoutDesc([torch.Size([2, 4])], [torch.float16])}


class _FakePeer(p2p_service_pb2_grpc.P2PServiceServicer):
    """Acks every lookup with task 7 and answers every query with no keys,
    each only while its event (``lookups``, ``queries``) is set."""

    def __init__(self) -> None:
        self.lookups = threading.Event()
        self.queries = threading.Event()
        self.lookups.set()
        self.queries.set()

    def P2PLookupAndLock(self, request: Any, context: Any) -> Any:
        self.lookups.wait()
        return p2p_service_pb2.P2pLookupAndLockResponse(task_id=7)

    def P2PQueryLookupResults(self, request: Any, context: Any) -> Any:
        self.queries.wait()
        return p2p_service_pb2.P2pQueryLookupResultsResponse(
            addresses=p2p_service_pb2.TransferChannelAddressList()
        )


@pytest.fixture
def short_deadline(monkeypatch: pytest.MonkeyPatch) -> float:
    monkeypatch.setattr(p2p_mod, "LOOKUP_RPC_TIMEOUT_S", 0.2)
    return 0.2


@pytest.fixture
def peer_port(unused_tcp_port_factory: Callable[[], int]) -> int:
    return unused_tcp_port_factory()


class _RecordingClient:
    """Wraps the adapter's peer client and keeps each call's future."""

    def __init__(self, client: GrpcMultiprocessClient) -> None:
        self._client = client
        self.futures: dict[str, list[Any]] = defaultdict(list)

    def close(self) -> None:
        self._client.close()

    def __getattr__(self, name: str) -> Callable[..., Any]:
        method = getattr(self._client, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            future = method(*args, **kwargs)
            self.futures[name].append(future)
            return future

        return call


@pytest.fixture
def adapter(peer_port: int) -> Iterator[tuple[P2PL2Adapter, _RecordingClient]]:
    """A P2P adapter whose peer calls go over real gRPC to ``peer_port``."""
    clients: list[_RecordingClient] = []

    def build(*args: Any, **kwargs: Any) -> _RecordingClient:
        clients.append(_RecordingClient(GrpcMultiprocessClient(*args, **kwargs)))
        return clients[-1]

    with (
        patch.object(p2p_mod, "GrpcMultiprocessClient", side_effect=build),
        patch.object(p2p_mod, "get_transfer_channel_context"),
        patch.object(p2p_mod, "PeriodicEventNotifier"),
    ):
        adapter = P2PL2Adapter(
            P2PL2AdapterConfig(f"grpc://127.0.0.1:{peer_port}", "peer:7600")
        )
    yield adapter, clients[0]
    adapter.close()


@pytest.fixture
def peer(peer_port: int) -> Iterator[tuple[_FakePeer, Callable[[], None]]]:
    """Yield a fake peer and a callback that binds its port and starts it."""
    fake = _FakePeer()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    p2p_service_pb2_grpc.add_P2PServiceServicer_to_server(fake, server)

    def start() -> None:
        server.add_insecure_port(f"127.0.0.1:{peer_port}")
        server.start()

    yield fake, start
    fake.lookups.set()
    fake.queries.set()
    server.stop(None)


def _send_lookup(adapter: tuple[P2PL2Adapter, _RecordingClient]) -> Any:
    """Submit a lookup through the adapter and return its RPC future."""
    p2p_adapter, client = adapter
    p2p_adapter.submit_lookup_and_lock_task(_KEYS, _LAYOUTS)
    return client.futures["p2p_lookup_and_lock"][-1]


def test_lookup_does_not_wait_for_a_down_peer(
    adapter: tuple[P2PL2Adapter, _RecordingClient],
) -> None:
    with pytest.raises(MPServerUnavailableError):
        _send_lookup(adapter).result(5)


def test_lookup_fails_at_the_deadline(
    short_deadline: float,
    adapter: tuple[P2PL2Adapter, _RecordingClient],
    peer: tuple[_FakePeer, Callable[[], None]],
) -> None:
    fake, start_peer = peer
    fake.lookups.clear()
    start_peer()
    with pytest.raises(MPRequestError, match="DEADLINE_EXCEEDED"):
        _send_lookup(adapter).result(5)


def test_query_waits_for_the_peer(
    short_deadline: float,
    adapter: tuple[P2PL2Adapter, _RecordingClient],
    peer: tuple[_FakePeer, Callable[[], None]],
) -> None:
    """Keep a query pending on a failed connection until the peer comes up."""
    # Establish that the channel sees a connection failure before queuing the query.
    with pytest.raises(MPServerUnavailableError, match="UNAVAILABLE"):
        _send_lookup(adapter).result(5)

    p2p_adapter, client = adapter
    _, start_peer = peer
    with p2p_adapter._lookup_lock:
        p2p_adapter._submit_query(0, 7)
    query = client.futures["p2p_query_lookup_results"][-1]
    assert not query.wait(2 * short_deadline)
    start_peer()
    assert lookup_addresses(query.result(5)) == []


def test_probe_completes_once_the_peer_acks_a_lookup(
    adapter: tuple[P2PL2Adapter, _RecordingClient],
    peer: tuple[_FakePeer, Callable[[], None]],
) -> None:
    fake, start_peer = peer
    fake.queries.clear()
    start_peer()
    assert adapter[0]._send_probe().result(5) == lookup_ack(7)


def test_probe_fails_at_the_deadline_against_a_down_peer(
    short_deadline: float, adapter: tuple[P2PL2Adapter, _RecordingClient]
) -> None:
    with pytest.raises(MPRequestError, match="DEADLINE_EXCEEDED"):
        adapter[0]._send_probe().result(5)
