# SPDX-License-Identifier: Apache-2.0
# Standard
from typing import Any
import dataclasses

# Third Party
import msgspec

# First Party
from lmcache.v1.common.custom_types import (
    CHUNK_HASH_BYTES,
    IPCCacheServerKey,
    KVEventProfile,
)
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.transport.grpc._proto_gen import common_pb2 as common_pb
from lmcache.v1.transport.grpc.messages import (
    cache_key_from_proto,
    cache_key_to_proto,
    engine_group_info_from_proto,
    engine_group_info_to_proto,
    event_profile_from_proto,
    event_profile_to_proto,
)


def _proto_fields(message: Any) -> set[str]:
    return {field.name for field in message.DESCRIPTOR.fields}


def test_shared_types_convert_every_field() -> None:
    """A field added on one side only fails here instead of being dropped."""
    assert {f.name for f in dataclasses.fields(IPCCacheServerKey)} == (
        _proto_fields(common_pb.IpcCacheServerKey) - {"encoded_request_configs"}
    ) | {"request_configs"}
    assert set(EngineGroupInfo.__struct_fields__) == _proto_fields(
        common_pb.EngineGroupInfo
    )
    assert {f.name for f in dataclasses.fields(KVEventProfile)} == _proto_fields(
        common_pb.KVEventProfile
    )

    key = IPCCacheServerKey(
        model_name="model",
        world_size=2,
        worker_id=1,
        token_bytes=b"\x00\x00\x00\x07",
        start=3,
        end=9,
        request_id="request",
        cache_salt="salt",
        request_configs={"tag": "x"},
    )
    hashed = dataclasses.replace(
        key, token_bytes=b"", chunk_hashes=b"\x01" * CHUNK_HASH_BYTES
    )
    for sent in (key, hashed):
        decoded = cache_key_from_proto(cache_key_to_proto(sent))
        assert dataclasses.asdict(decoded) == dataclasses.asdict(sent)

    group = EngineGroupInfo(
        engine_group_id=1,
        layer_indices=(0, 2),
        tokens_per_block=16,
        sw_size_tokens=128,
        extra_object_group_tag=1,
        recurrent_state=True,
        tp_replicas=2,
        dcp_shards=2,
    )
    assert msgspec.structs.asdict(
        engine_group_info_from_proto(engine_group_info_to_proto(group))
    ) == msgspec.structs.asdict(group)

    profile = KVEventProfile(profile_id="profile", block_size=16)
    assert event_profile_from_proto(event_profile_to_proto(profile)) == profile
