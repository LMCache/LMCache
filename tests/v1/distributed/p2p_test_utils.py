# SPDX-License-Identifier: Apache-2.0
"""Helpers for tests that drive the P2P client and handlers."""

# Standard
from concurrent.futures import Future
from typing import Any
from unittest.mock import MagicMock, Mock, patch

# Third Party
from google.protobuf.message import Message

# First Party
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.p2p import P2PClient
from lmcache.v1.distributed.p2p_messages import (
    memory_layout_desc_to_proto,
    object_key_from_proto,
    object_key_to_proto,
    transfer_address_from_proto,
    transfer_address_to_proto,
)
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import (
    p2p_service_pb2 as p2p_pb,
)
from lmcache.v1.transport.grpc.descriptors import client_method_name


def in_process_peer(module: object) -> P2PClient:
    """Run the peer client against a local handler."""
    with (
        patch("grpc.insecure_channel", return_value=_handler_channel(module)),
        patch(
            "lmcache.v1.distributed.p2p.load_request_client_api_key",
            return_value=None,
        ),
    ):
        return P2PClient("grpc://127.0.0.1:1")


def peer_client_mock() -> MagicMock:
    """A mock of the peer client."""
    return MagicMock(spec=P2PClient)


def peer_lookup(
    client: P2PClient,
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


def peer_query(client: P2PClient, task_id: int) -> list[TransferChannelAddress] | None:
    """Query a peer lookup; None while it is pending."""
    reply = client.p2p_query_lookup_results(
        p2p_pb.P2pQueryLookupResultsRequest(task_id=task_id)
    ).result(5)
    return lookup_addresses(reply)


def peer_unlock(client: P2PClient, keys: list[ObjectKey]) -> None:
    """Release a peer's read locks on ``keys``."""
    client.p2p_unlock_objects(
        p2p_pb.P2pUnlockObjectsRequest(keys=[object_key_to_proto(key) for key in keys])
    ).result(5)


def peer_reserve(
    client: P2PClient, keys: list[ObjectKey], layout: MemoryLayoutDesc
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
    client: P2PClient, keys: list[ObjectKey], succeeded: list[bool]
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
