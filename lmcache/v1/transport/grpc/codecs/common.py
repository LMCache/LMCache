# SPDX-License-Identifier: Apache-2.0
"""Codecs for protobuf types shared by multiple gRPC services."""

# First Party
from lmcache.v1.common.identity import ObjectKeyIdentity, identity_wire_tags
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
from lmcache.v1.transport.grpc._proto_gen import common_pb2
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


def _write_object_key_identity(
    message: common_pb2.ObjectKeyIdentity, value: ObjectKeyIdentity
) -> None:
    message.chunk_hash = value.chunk_hash
    message.kv_rank = value.kv_rank
    message.model_name = value.model_name
    message.object_group_id = value.object_group_id
    message.cache_salt = value.cache_salt
    # The field is canonical, but a peer that predates it reads only the tag
    # map; without the reserved slot two dtypes collapse into one identity.
    message.tags.update(identity_wire_tags(value))
    message.engine_dtype = value.engine_dtype


def _read_object_key_identity(
    message: common_pb2.ObjectKeyIdentity,
) -> ObjectKeyIdentity:
    # Passing the tags through the constructor lifts the reserved slot back
    # into engine_dtype and rejects a field/tag conflict.
    return ObjectKeyIdentity(
        chunk_hash=message.chunk_hash,
        kv_rank=message.kv_rank,
        model_name=message.model_name,
        object_group_id=message.object_group_id,
        cache_salt=message.cache_salt,
        tags=dict(message.tags),
        engine_dtype=message.engine_dtype,
    )


def get_message_codecs() -> tuple[
    RegisteredMessageCodec[common_pb2.DeviceIpcWrapper, DeviceIPCWrapper],
    RegisteredMessageCodec[common_pb2.ObjectKeyIdentity, ObjectKeyIdentity],
]:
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
            protobuf_type="lmcache.mp.ObjectKeyIdentity",
            python_type=ObjectKeyIdentity,
            writer=_write_object_key_identity,
            reader=_read_object_key_identity,
        ),
    )
