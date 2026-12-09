# SPDX-License-Identifier: Apache-2.0
"""gRPC-only control RPCs between cache servers, separate from worker RPCs."""

# Future
from __future__ import annotations

# Standard
from typing import Any, Callable, TypeVar

# Third Party
import grpc

# First Party
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.p2p_messages import (
    memory_layout_desc_to_proto,
    object_key_to_proto,
    transfer_address_from_proto,
)
from lmcache.v1.transport.auth import (
    load_request_client_api_key,
)
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import p2p_service_pb2 as pb
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p.p2p_service_pb2_grpc import (
    P2PServiceStub,
)
from lmcache.v1.transport.grpc.auth import (
    GrpcClientAuthenticationInterceptor,
)
from lmcache.v1.transport.grpc.endpoint import parse_grpc_target
from lmcache.v1.transport.grpc.utils import GRPC_CHANNEL_OPTIONS, request_error

T = TypeVar("T")
LOOKUP_RPC_TIMEOUT_S = 3.0


def _future(call: grpc.Future[Any], decode: Callable[[Any], T]) -> MessagingFuture[T]:
    """Bridge a peer call to the adapter's existing timeout/error contract."""
    future: MessagingFuture[T] = MessagingFuture()

    def completed(call: grpc.Future[Any]) -> None:
        try:
            result = decode(call.result())
        except grpc.RpcError as exc:
            future.set_exception(request_error(exc))
        except Exception as exc:
            future.set_exception(exc)
        else:
            future.set_result(result)

    call.add_done_callback(completed)
    return future


class P2PClient:
    """Call only the peer service; no worker request methods.

    Args:
        server_url: Peer endpoint using grpc:// or grpc+unix://.
        api_key: Optional credential; shared environment sources apply if omitted.

    Raises:
        ValueError: The endpoint is not gRPC or the credential is invalid.
    """

    def __init__(self, server_url: str, api_key: str | None = None) -> None:
        key = load_request_client_api_key(api_key)
        channel: grpc.Channel = grpc.insecure_channel(
            parse_grpc_target(server_url),
            options=GRPC_CHANNEL_OPTIONS,
        )
        if key is not None:
            channel = grpc.intercept_channel(
                channel, GrpcClientAuthenticationInterceptor(key)
            )
        self._channel = channel
        self._stub = P2PServiceStub(channel)

    def p2p_lookup_and_lock(
        self, keys: list[ObjectKey], group_layout_descs: dict[int, MemoryLayoutDesc]
    ) -> MessagingFuture[int]:
        """Submit peer keys and group layouts; return the lookup task ID."""
        return _future(
            self._stub.P2PLookupAndLock.future(
                pb.P2pLookupAndLockRequest(
                    keys=[object_key_to_proto(key) for key in keys],
                    group_layout_descs={
                        group: memory_layout_desc_to_proto(layout)
                        for group, layout in group_layout_descs.items()
                    },
                ),
                timeout=LOOKUP_RPC_TIMEOUT_S,
            ),
            lambda reply: int(reply.task_id),
        )

    def p2p_query_lookup_results(
        self, task_id: int
    ) -> MessagingFuture[list[TransferChannelAddress] | None]:
        """Poll the task; None means pending, a list contains peer addresses."""
        return _future(
            self._stub.P2PQueryLookupResults.future(
                pb.P2pQueryLookupResultsRequest(task_id=task_id), wait_for_ready=True
            ),
            lambda reply: (
                [
                    transfer_address_from_proto(item)
                    for item in reply.addresses.addresses
                ]
                if reply.HasField("addresses")
                else None
            ),
        )

    def p2p_unlock_objects(self, keys: list[ObjectKey]) -> MessagingFuture[None]:
        """Release the peer read locks for the supplied keys."""
        return _future(
            self._stub.P2PUnlockObjects.future(
                pb.P2pUnlockObjectsRequest(
                    keys=[object_key_to_proto(key) for key in keys]
                ),
                wait_for_ready=True,
            ),
            lambda _reply: None,
        )

    def p2p_reserve_write(
        self, keys: list[ObjectKey], layout_desc: MemoryLayoutDesc
    ) -> MessagingFuture[list[TransferChannelAddress]]:
        """Reserve one peer write buffer per key and return its address."""
        return _future(
            self._stub.P2PReserveWrite.future(
                pb.P2pReserveWriteRequest(
                    keys=[object_key_to_proto(key) for key in keys],
                    layout_desc=memory_layout_desc_to_proto(layout_desc),
                ),
                wait_for_ready=True,
            ),
            lambda reply: [
                transfer_address_from_proto(item) for item in reply.addresses
            ],
        )

    def p2p_finish_write(
        self, keys: list[ObjectKey], succeeded: list[bool]
    ) -> MessagingFuture[list[bool]]:
        """Commit successful peer writes, discard failures, and report residency."""
        return _future(
            self._stub.P2PFinishWrite.future(
                pb.P2pFinishWriteRequest(
                    keys=[object_key_to_proto(key) for key in keys], succeeded=succeeded
                ),
                wait_for_ready=True,
            ),
            lambda reply: list(reply.committed),
        )

    def probe(self) -> MessagingFuture[None]:
        """Check that the peer answers a lookup, using one of no keys.

        Returns:
            A future that completes when the peer acknowledges the lookup, or
            fails with the call's error.
        """
        return _future(
            self._stub.P2PLookupAndLock.future(
                pb.P2pLookupAndLockRequest(),
                wait_for_ready=True,
                timeout=LOOKUP_RPC_TIMEOUT_S,
            ),
            lambda _reply: None,
        )

    def close(self) -> None:
        """Close the peer channel and cancel outstanding calls."""
        self._channel.close()
