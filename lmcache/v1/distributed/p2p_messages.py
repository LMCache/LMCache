# SPDX-License-Identifier: Apache-2.0
"""Convert peer cache keys, layouts and addresses to and from protobuf."""

# Third Party
import msgspec
import torch

# First Party
from lmcache.v1.common.api import MemoryLayoutDesc
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import ObjectKey, ObjectKeyIdentity
from lmcache.v1.transport.grpc._proto_gen import common_pb2 as common_pb
from lmcache.v1.transport.grpc._proto_gen.cache_server.p2p import (
    p2p_service_pb2 as p2p_pb,
)


def _dtype_from_name(name: str) -> torch.dtype:
    """Resolve the torch dtype name carried in a peer layout."""
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"unknown torch dtype name: {name!r}")
    return dtype


def memory_layout_desc_from_proto(value: p2p_pb.MemoryLayoutDesc) -> MemoryLayoutDesc:
    """Convert the memory layout desc from protobuf."""
    return MemoryLayoutDesc(
        shapes=[torch.Size(item.dims) for item in value.shapes],
        dtypes=[_dtype_from_name(name) for name in value.dtypes],
    )


def memory_layout_desc_to_proto(value: MemoryLayoutDesc) -> p2p_pb.MemoryLayoutDesc:
    """Convert the memory layout desc to protobuf."""
    return p2p_pb.MemoryLayoutDesc(
        shapes=[p2p_pb.TensorShape(dims=item) for item in value.shapes],
        dtypes=[str(dtype).removeprefix("torch.") for dtype in value.dtypes],
    )


def object_key_from_proto(value: p2p_pb.ObjectKey) -> ObjectKey:
    """Convert the object key from protobuf."""
    return ObjectKey(
        identity=object_key_identity_from_proto(value.identity),
        extra_attributes=(
            msgspec.msgpack.decode(value.encoded_extra_attributes, type=dict)
            if value.encoded_extra_attributes
            else {}
        ),
    )


def object_key_identity_from_proto(
    value: common_pb.ObjectKeyIdentity,
) -> ObjectKeyIdentity:
    """Convert the object key identity from protobuf."""
    return ObjectKeyIdentity(
        chunk_hash=value.chunk_hash,
        kv_rank=value.kv_rank,
        model_name=value.model_name,
        object_group_id=value.object_group_id,
        cache_salt=value.cache_salt,
        tags=dict(value.tags),
    )


def object_key_identity_to_proto(
    value: ObjectKeyIdentity,
) -> common_pb.ObjectKeyIdentity:
    """Convert the object key identity to protobuf."""
    return common_pb.ObjectKeyIdentity(
        chunk_hash=value.chunk_hash,
        kv_rank=value.kv_rank,
        model_name=value.model_name,
        object_group_id=value.object_group_id,
        cache_salt=value.cache_salt,
        tags=value.tags,
    )


def object_key_to_proto(value: ObjectKey) -> p2p_pb.ObjectKey:
    """Convert the object key to protobuf."""
    return p2p_pb.ObjectKey(
        identity=object_key_identity_to_proto(value.identity),
        encoded_extra_attributes=(
            msgspec.msgpack.encode(value.extra_attributes)
            if value.extra_attributes
            else b""
        ),
    )


def transfer_address_from_proto(
    value: p2p_pb.TransferChannelAddress,
) -> TransferChannelAddress:
    """Convert the transfer address from protobuf."""
    return TransferChannelAddress(
        offset=value.offset,
        size=value.size,
    )


def transfer_address_to_proto(
    value: TransferChannelAddress,
) -> p2p_pb.TransferChannelAddress:
    """Convert the transfer address to protobuf."""
    return p2p_pb.TransferChannelAddress(
        offset=value.offset,
        size=value.size,
    )
