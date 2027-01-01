# SPDX-License-Identifier: Apache-2.0
"""gRPC-only control RPCs between cache servers, separate from worker RPCs."""

# Future
from __future__ import annotations

# Standard
from typing import Any

# Third Party
import grpc

# First Party
from lmcache.v1.transport.auth import (
    load_request_client_api_key,
)
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import (
    p2p_service_pb2 as p2p_pb,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p.p2p_service_pb2_grpc import (
    P2PServiceStub,
)
from lmcache.v1.transport.grpc.auth import (
    GrpcClientAuthenticationInterceptor,
)
from lmcache.v1.transport.grpc.endpoint import parse_grpc_target
from lmcache.v1.transport.grpc.utils import GRPC_CHANNEL_OPTIONS, request_error
from lmcache.v1.transport.rpc import rpc_method

LOOKUP_RPC_TIMEOUT_S = 3.0


def _future(call: grpc.Future[Any]) -> MessagingFuture[Any]:
    """Bridge a peer call to the adapter's existing timeout/error contract."""
    future: MessagingFuture[Any] = MessagingFuture()

    def completed(call: grpc.Future[Any]) -> None:
        try:
            result = call.result()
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

    @rpc_method
    def p2p_lookup_and_lock(
        self, request: p2p_pb.P2pLookupAndLockRequest
    ) -> MessagingFuture[p2p_pb.P2pLookupAndLockResponse]:
        """Submit peer keys and group layouts; the reply holds the task ID."""
        return _future(
            self._stub.P2PLookupAndLock.future(request, timeout=LOOKUP_RPC_TIMEOUT_S)
        )

    @rpc_method
    def p2p_query_lookup_results(
        self, request: p2p_pb.P2pQueryLookupResultsRequest
    ) -> MessagingFuture[p2p_pb.P2pQueryLookupResultsResponse]:
        """Poll the task; the addresses are unset while it is pending."""
        return _future(
            self._stub.P2PQueryLookupResults.future(request, wait_for_ready=True)
        )

    @rpc_method
    def p2p_unlock_objects(
        self, request: p2p_pb.P2pUnlockObjectsRequest
    ) -> MessagingFuture[p2p_pb.P2pUnlockObjectsResponse]:
        """Release the peer read locks for the supplied keys."""
        return _future(self._stub.P2PUnlockObjects.future(request, wait_for_ready=True))

    @rpc_method
    def p2p_reserve_write(
        self, request: p2p_pb.P2pReserveWriteRequest
    ) -> MessagingFuture[p2p_pb.P2pReserveWriteResponse]:
        """Reserve one peer write buffer per key; the reply holds their addresses."""
        return _future(self._stub.P2PReserveWrite.future(request, wait_for_ready=True))

    @rpc_method
    def p2p_finish_write(
        self, request: p2p_pb.P2pFinishWriteRequest
    ) -> MessagingFuture[p2p_pb.P2pFinishWriteResponse]:
        """Commit successful peer writes, discard failures, and report residency."""
        return _future(self._stub.P2PFinishWrite.future(request, wait_for_ready=True))

    def probe(self) -> MessagingFuture[p2p_pb.P2pLookupAndLockResponse]:
        """Check that the peer answers a lookup, using one of no keys.

        Returns:
            A future that completes when the peer acknowledges the lookup, or
            fails with the call's error.
        """
        return _future(
            self._stub.P2PLookupAndLock.future(
                p2p_pb.P2pLookupAndLockRequest(),
                wait_for_ready=True,
                timeout=LOOKUP_RPC_TIMEOUT_S,
            )
        )

    def close(self) -> None:
        """Close the peer channel and cancel outstanding calls."""
        self._channel.close()
