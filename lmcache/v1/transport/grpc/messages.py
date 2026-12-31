# SPDX-License-Identifier: Apache-2.0
"""Conversions for the shared messages in ``common.proto``.

Callers and handlers build the rest of each request and reply themselves.
"""

# Standard
from typing import Any

# Third Party
import msgspec

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey, KVEventProfile
from lmcache.v1.common.group_view import EngineGroupInfo
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
from lmcache.v1.transport.futures import MessagingFuture
from lmcache.v1.transport.grpc._proto_gen import common_pb2 as common_pb


def cache_key_to_proto(key: IPCCacheServerKey) -> common_pb.IpcCacheServerKey:
    """Convert a cache key to its message."""
    if key.request_configs is None:
        encoded_request_configs = None
    elif key.request_configs:
        encoded_request_configs = msgspec.msgpack.encode(dict(key.request_configs))
    else:
        encoded_request_configs = b""
    return common_pb.IpcCacheServerKey(
        model_name=key.model_name,
        world_size=key.world_size,
        worker_id=key.worker_id,
        token_bytes=key.token_bytes,
        start=key.start,
        end=key.end,
        request_id=key.request_id,
        cache_salt=key.cache_salt,
        encoded_request_configs=encoded_request_configs,
        chunk_hashes=key.chunk_hashes,
    )


def cache_key_from_proto(msg: common_pb.IpcCacheServerKey) -> IPCCacheServerKey:
    """Convert a cache key message."""
    request_configs: dict[str, Any] | None = None
    if msg.HasField("encoded_request_configs"):
        request_configs = (
            msgspec.msgpack.decode(msg.encoded_request_configs, type=dict)
            if msg.encoded_request_configs
            else {}
        )
    return IPCCacheServerKey(
        model_name=msg.model_name,
        world_size=msg.world_size,
        worker_id=msg.worker_id if msg.HasField("worker_id") else None,
        token_bytes=msg.token_bytes,
        start=msg.start,
        end=msg.end,
        request_id=msg.request_id,
        cache_salt=msg.cache_salt,
        request_configs=request_configs,
        chunk_hashes=msg.chunk_hashes,
    )


def device_ipc_to_proto(wrapper: DeviceIPCWrapper) -> common_pb.DeviceIpcWrapper:
    """Convert a device IPC wrapper to its message."""
    return common_pb.DeviceIpcWrapper(
        descriptor_payload=DeviceIPCWrapper.Serialize(wrapper)
    )


def device_ipc_from_proto(msg: common_pb.DeviceIpcWrapper) -> DeviceIPCWrapper:
    """Convert a device IPC wrapper message."""
    return DeviceIPCWrapper.Deserialize(msg.descriptor_payload)


def engine_group_info_to_proto(info: EngineGroupInfo) -> common_pb.EngineGroupInfo:
    """Convert an engine group to its message."""
    return common_pb.EngineGroupInfo(**msgspec.structs.asdict(info))


def engine_group_info_from_proto(msg: common_pb.EngineGroupInfo) -> EngineGroupInfo:
    """Convert an engine group message."""
    return EngineGroupInfo(
        engine_group_id=msg.engine_group_id,
        layer_indices=tuple(msg.layer_indices),
        tokens_per_block=msg.tokens_per_block,
        sw_size_tokens=msg.sw_size_tokens,
        extra_object_group_tag=msg.extra_object_group_tag,
        recurrent_state=msg.recurrent_state,
        tp_replicas=msg.tp_replicas,
        dcp_shards=msg.dcp_shards,
    )


def event_profile_to_proto(profile: KVEventProfile) -> common_pb.KVEventProfile:
    """Convert a KV event profile to its message."""
    return common_pb.KVEventProfile(
        profile_id=profile.profile_id, block_size=profile.block_size
    )


def event_profile_from_proto(msg: common_pb.KVEventProfile) -> KVEventProfile:
    """Convert a KV event profile message."""
    return KVEventProfile(profile_id=msg.profile_id, block_size=msg.block_size)


def block_ids_to_proto(block_ids: list[list[int]]) -> list[common_pb.BlockIdGroup]:
    """Convert per-group block IDs to their messages."""
    return [common_pb.BlockIdGroup(block_ids=group) for group in block_ids]


def block_ids_from_proto(groups: Any) -> list[list[int]]:
    """Convert repeated ``BlockIdGroup`` messages to per-group block IDs."""
    return [list(group.block_ids) for group in groups]


def event_result_future(
    reply_future: MessagingFuture[Any],
) -> MessagingFuture[tuple[bytes, bool]]:
    """Map a reply future whose ``result`` is an ``EventIpcHandleResult``.

    The returned future resolves to ``(event_ipc_handle, success)``, the shape
    ``to_device_future`` expects.
    """
    future: MessagingFuture[tuple[bytes, bool]] = MessagingFuture()

    def on_done(done: MessagingFuture[Any]) -> None:
        try:
            result = done.result().result
        except BaseException as exc:
            future.set_exception(exc)
        else:
            future.set_result((result.event_ipc_handle, result.success))

    reply_future.add_done_callback(on_done)
    return future
