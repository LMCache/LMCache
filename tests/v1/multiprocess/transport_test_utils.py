# SPDX-License-Identifier: Apache-2.0
"""Shared helpers for request-transport integration tests."""

# Standard
from concurrent.futures import Future
from typing import Any, Literal
from unittest.mock import MagicMock, Mock, patch
from urllib.parse import urlsplit
import importlib.util

# Third Party
from google.protobuf.message import Message
import pytest

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.p2p_messages import (
    memory_layout_desc_to_proto,
    object_key_from_proto,
    object_key_to_proto,
    transfer_address_from_proto,
    transfer_address_to_proto,
)
from lmcache.v1.multiprocess.config import MPServerConfig
from lmcache.v1.multiprocess.transport.base import RequestServer
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from lmcache.v1.transport.grpc._proto_gen.cache_server import p2p
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import (
    lookup_service_pb2 as lookup_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import (
    p2p_service_pb2 as p2p_pb,
)
from lmcache.v1.transport.grpc.client import GrpcMultiprocessClient
from lmcache.v1.transport.grpc.descriptors import client_method_name, iter_methods
from lmcache.v1.transport.grpc.messages import cache_key_to_proto

RequestTransport = Literal["grpc"]
REQUEST_TRANSPORTS: tuple[RequestTransport, ...] = ("grpc",)

# The native gRPC server needs pygrpc-native, which is installed separately.
requires_pygrpc_native = pytest.mark.skipif(
    importlib.util.find_spec("pygrpc_native") is None,
    reason="pygrpc-native is not installed",
)


def request_server_url(transport: RequestTransport, port: int) -> str:
    """Build a loopback request URL for a test transport.

    Args:
        transport: Request transport to exercise.
        port: Loopback TCP port used by the test server.

    Returns:
        A transport-specific request URL.
    """
    return f"{transport}://127.0.0.1:{port}"


def request_server_config(
    transport: RequestTransport,
    server_url: str,
    *,
    max_cpu_workers: int = 4,
    max_gpu_workers: int = 1,
) -> MPServerConfig:
    """Build a request-server config from a loopback test URL.

    Args:
        transport: Request transport to exercise.
        server_url: TCP or gRPC loopback URL returned by request_server_url.
        max_cpu_workers: Worker count for blocking CPU-bound handlers.
        max_gpu_workers: Worker count for blocking affinity handlers.

    Returns:
        Multiprocess server config for create_request_server.

    Raises:
        ValueError: If the URL does not include a host and TCP port.
    """
    parsed = urlsplit(server_url)
    if parsed.hostname is None or parsed.port is None:
        raise ValueError(f"Test request URL must include host and port: {server_url}")
    return MPServerConfig(
        transport=transport,
        host=parsed.hostname,
        port=parsed.port,
        max_cpu_workers=max_cpu_workers,
        max_gpu_workers=max_gpu_workers,
    )


def start_lookup_request_server(
    transport: RequestTransport,
    server_url: str,
    lookup: Any,
) -> RequestServer:
    """Start a minimal lookup service over the selected request transport.

    Args:
        transport: Request transport to exercise.
        server_url: Endpoint on which the server should listen.
        lookup: Object implementing the lookup methods used by the test.

    Returns:
        The started request server. The caller must close it.
    """
    mp_config = request_server_config(transport, server_url)
    server = create_request_server([lookup], mp_config)
    server.start()
    return server


def create_cache_key(index: int, model: str = "testmodel") -> IPCCacheServerKey:
    """Create a cache key for request-transport tests."""
    chunk_size = 256
    token_ids = [index] * chunk_size
    return IPCCacheServerKey.from_token_ids(
        model,
        1,
        0,
        token_ids,
        start=0,
        end=chunk_size,
        request_id=f"test_request_{index}",
    )


def lookup_request(key: IPCCacheServerKey, tp_size: int = 1) -> lookup_pb.LookupRequest:
    """Build a lookup request for a cache key."""
    return lookup_pb.LookupRequest(key=cache_key_to_proto(key), tp_size=tp_size)


def free_locks_request(
    key: IPCCacheServerKey,
    tp_size: int = 1,
    extra_ranges: tuple[tuple[int, int], ...] = (),
) -> lookup_pb.FreeLookupLocksRequest:
    """Build a lock-release request for a cache key."""
    return lookup_pb.FreeLookupLocksRequest(
        key=cache_key_to_proto(key),
        tp_size=tp_size,
        extra_ranges=[
            lookup_pb.TokenRange(start=start, end=end) for start, end in extra_ranges
        ],
    )


def in_process_client(module: object) -> GrpcMultiprocessClient:
    """Run client request building and reply decoding against a local handler."""
    with patch("grpc.insecure_channel", return_value=_handler_channel(module)):
        return GrpcMultiprocessClient("grpc://127.0.0.1:1")


def in_process_peer(module: object) -> GrpcMultiprocessClient:
    """Run the peer client against a local handler."""
    with (
        patch("grpc.insecure_channel", return_value=_handler_channel(module)),
        patch(
            "lmcache.v1.transport.grpc.client.load_request_client_api_key",
            return_value=None,
        ),
    ):
        return GrpcMultiprocessClient("grpc://127.0.0.1:1", service_package=p2p)


def peer_client_mock() -> MagicMock:
    """A mock of the peer client with one attribute per peer RPC."""
    names = [
        client_method_name(method.name)
        for _binding, method in iter_methods(service_package=p2p)
    ]
    return MagicMock(spec=["close", *names])


def peer_lookup(
    client: GrpcMultiprocessClient,
    keys: list[ObjectKey],
    layouts: dict[int, MemoryLayoutDesc],
) -> int:
    """Send a lookup to a peer and return its task id."""
    request = p2p_pb.P2pLookupAndLockRequest(
        keys=[object_key_to_proto(key) for key in keys],
        group_layout_descs={
            group: memory_layout_desc_to_proto(layout)
            for group, layout in layouts.items()
        },
    )
    return int(client.p2p_lookup_and_lock(request).result(5).task_id)


def peer_query(
    client: GrpcMultiprocessClient, task_id: int
) -> list[TransferChannelAddress] | None:
    """Query a peer lookup; None while it is pending."""
    reply = client.p2p_query_lookup_results(
        p2p_pb.P2pQueryLookupResultsRequest(task_id=task_id)
    ).result(5)
    return lookup_addresses(reply)


def peer_unlock(client: GrpcMultiprocessClient, keys: list[ObjectKey]) -> None:
    """Release a peer's read locks on ``keys``."""
    client.p2p_unlock_objects(
        p2p_pb.P2pUnlockObjectsRequest(keys=[object_key_to_proto(key) for key in keys])
    ).result(5)


def peer_reserve(
    client: GrpcMultiprocessClient, keys: list[ObjectKey], layout: MemoryLayoutDesc
) -> list[TransferChannelAddress]:
    """Reserve one peer write buffer per key."""
    reply = client.p2p_reserve_write(
        p2p_pb.P2pReserveWriteRequest(
            keys=[object_key_to_proto(key) for key in keys],
            layout_desc=memory_layout_desc_to_proto(layout),
        )
    ).result(5)
    return [transfer_address_from_proto(item) for item in reply.addresses]


def peer_finish_write(
    client: GrpcMultiprocessClient, keys: list[ObjectKey], succeeded: list[bool]
) -> list[bool]:
    """Commit or discard peer writes and return what the peer committed."""
    reply = client.p2p_finish_write(
        p2p_pb.P2pFinishWriteRequest(
            keys=[object_key_to_proto(key) for key in keys], succeeded=succeeded
        )
    ).result(5)
    return list(reply.committed)


def lookup_addresses(
    reply: p2p_pb.P2pQueryLookupResultsResponse,
) -> list[TransferChannelAddress] | None:
    """Decode a lookup result reply; None while the lookup is pending."""
    if not reply.HasField("addresses"):
        return None
    return [transfer_address_from_proto(item) for item in reply.addresses.addresses]


def lookup_ack(task_id: int) -> p2p_pb.P2pLookupAndLockResponse:
    """A peer's acknowledgement of a lookup."""
    return p2p_pb.P2pLookupAndLockResponse(task_id=task_id)


def lookup_result(
    addresses: list[TransferChannelAddress] | None,
) -> p2p_pb.P2pQueryLookupResultsResponse:
    """A peer's lookup result reply; None means still pending."""
    if addresses is None:
        return p2p_pb.P2pQueryLookupResultsResponse()
    return p2p_pb.P2pQueryLookupResultsResponse(
        addresses=p2p_pb.TransferChannelAddressList(
            addresses=[transfer_address_to_proto(item) for item in addresses]
        )
    )


def reserve_reply(
    addresses: list[TransferChannelAddress],
) -> p2p_pb.P2pReserveWriteResponse:
    """A peer's reply to a write reservation."""
    return p2p_pb.P2pReserveWriteResponse(
        addresses=[transfer_address_to_proto(item) for item in addresses]
    )


def commit_reply(committed: list[bool]) -> p2p_pb.P2pFinishWriteResponse:
    """A peer's reply to a write commit."""
    return p2p_pb.P2pFinishWriteResponse(committed=committed)


def request_keys(request: Any) -> list[ObjectKey]:
    """The object keys a peer request carries."""
    return [object_key_from_proto(key) for key in request.keys]


def _handler_channel(module: object) -> Mock:
    def unary_unary(path: str, **_kwargs: Any) -> Mock:
        operation = client_method_name(path.rsplit("/", 1)[1])

        def invoke(request: Message, **_kwargs: Any) -> Future[Message]:
            result: Future[Message] = Future()
            try:
                result.set_result(getattr(module, operation)(request))
            except Exception as exc:
                result.set_exception(exc)
            return result

        return Mock(future=invoke)

    return Mock(unary_unary=unary_unary)
