# SPDX-License-Identifier: Apache-2.0
"""Codecs for protobuf types shared by multiple gRPC services."""

# Standard
from typing import Any

# First Party
from lmcache.v1.common.custom_types import PrefetchHit
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
from lmcache.v1.transport.grpc._proto_gen import common_pb2
from lmcache.v1.transport.grpc._proto_gen.cache_server.client import lookup_service_pb2
from lmcache.v1.transport.grpc.codecs.base import (
    RegisteredMessageCodec,
)


def _write_device_ipc_wrapper(
    message: common_pb2.DeviceIpcWrapper, value: DeviceIPCWrapper
) -> None:
    message.descriptor_payload = DeviceIPCWrapper.Serialize(value)


def _read_device_ipc_wrapper(
    message: common_pb2.DeviceIpcWrapper,
) -> DeviceIPCWrapper:
    return DeviceIPCWrapper.Deserialize(message.descriptor_payload)


def _write_prefetch_hit(
    message: lookup_service_pb2.QueryPrefetchStatusResponse, value: PrefetchHit
) -> None:
    message.chunk_count = value
    # A handler may return a plain int.
    message.missing_state_boundary = getattr(value, "missing_state_boundary", 0)


def _read_prefetch_hit(
    message: lookup_service_pb2.QueryPrefetchStatusResponse,
) -> PrefetchHit | None:
    if not message.HasField("chunk_count"):
        return None
    return PrefetchHit(message.chunk_count, message.missing_state_boundary)


def get_message_codecs() -> tuple[RegisteredMessageCodec[Any, Any], ...]:
    """Return custom codecs for protobuf messages shared across services.

    Returns:
        Explicit registrations for shared non-structural message types.
    """
    return (
        RegisteredMessageCodec(
            protobuf_type="lmcache.mp.DeviceIpcWrapper",
            python_type=DeviceIPCWrapper,
            writer=_write_device_ipc_wrapper,
            reader=_read_device_ipc_wrapper,
            include_subclasses=True,
        ),
        RegisteredMessageCodec(
            protobuf_type="lmcache.mp.QueryPrefetchStatusResponse",
            python_type=PrefetchHit,
            writer=_write_prefetch_hit,
            reader=_read_prefetch_hit,
        ),
    )
