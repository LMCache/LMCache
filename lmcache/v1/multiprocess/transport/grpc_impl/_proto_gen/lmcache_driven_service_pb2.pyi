# SPDX-License-Identifier: Apache-2.0
# ruff: noqa
# fmt: off
# isort: skip_file
from lmcache.v1.multiprocess.transport.grpc_impl._proto_gen import common_pb2 as _common_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class RegisterKvCacheRequest(_message.Message):
    __slots__ = ("instance_id", "kv_cache", "model_name", "world_size", "engine_type", "encoded_layout_hints", "engine_group_infos")
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    KV_CACHE_FIELD_NUMBER: _ClassVar[int]
    MODEL_NAME_FIELD_NUMBER: _ClassVar[int]
    WORLD_SIZE_FIELD_NUMBER: _ClassVar[int]
    ENGINE_TYPE_FIELD_NUMBER: _ClassVar[int]
    ENCODED_LAYOUT_HINTS_FIELD_NUMBER: _ClassVar[int]
    ENGINE_GROUP_INFOS_FIELD_NUMBER: _ClassVar[int]
    instance_id: int
    kv_cache: _containers.RepeatedCompositeFieldContainer[_common_pb2.DeviceIpcWrapper]
    model_name: str
    world_size: int
    engine_type: str
    encoded_layout_hints: bytes
    engine_group_infos: _containers.RepeatedCompositeFieldContainer[_common_pb2.EngineGroupInfo]
    def __init__(self, instance_id: _Optional[int] = ..., kv_cache: _Optional[_Iterable[_Union[_common_pb2.DeviceIpcWrapper, _Mapping]]] = ..., model_name: _Optional[str] = ..., world_size: _Optional[int] = ..., engine_type: _Optional[str] = ..., encoded_layout_hints: _Optional[bytes] = ..., engine_group_infos: _Optional[_Iterable[_Union[_common_pb2.EngineGroupInfo, _Mapping]]] = ...) -> None: ...

class RegisterKvCacheResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class UnregisterKvCacheRequest(_message.Message):
    __slots__ = ("instance_id",)
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    instance_id: int
    def __init__(self, instance_id: _Optional[int] = ...) -> None: ...

class UnregisterKvCacheResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class StoreRequest(_message.Message):
    __slots__ = ("key", "instance_id", "gpu_block_ids", "event_ipc_handle")
    KEY_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    GPU_BLOCK_IDS_FIELD_NUMBER: _ClassVar[int]
    EVENT_IPC_HANDLE_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    instance_id: int
    gpu_block_ids: _containers.RepeatedCompositeFieldContainer[_common_pb2.BlockIdGroup]
    event_ipc_handle: bytes
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., instance_id: _Optional[int] = ..., gpu_block_ids: _Optional[_Iterable[_Union[_common_pb2.BlockIdGroup, _Mapping]]] = ..., event_ipc_handle: _Optional[bytes] = ...) -> None: ...

class StoreResponse(_message.Message):
    __slots__ = ("result",)
    RESULT_FIELD_NUMBER: _ClassVar[int]
    result: _common_pb2.EventIpcHandleResult
    def __init__(self, result: _Optional[_Union[_common_pb2.EventIpcHandleResult, _Mapping]] = ...) -> None: ...

class RetrieveRequest(_message.Message):
    __slots__ = ("key", "instance_id", "gpu_block_ids", "event_ipc_handle", "skip_first_n_tokens")
    KEY_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    GPU_BLOCK_IDS_FIELD_NUMBER: _ClassVar[int]
    EVENT_IPC_HANDLE_FIELD_NUMBER: _ClassVar[int]
    SKIP_FIRST_N_TOKENS_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    instance_id: int
    gpu_block_ids: _containers.RepeatedCompositeFieldContainer[_common_pb2.BlockIdGroup]
    event_ipc_handle: bytes
    skip_first_n_tokens: int
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., instance_id: _Optional[int] = ..., gpu_block_ids: _Optional[_Iterable[_Union[_common_pb2.BlockIdGroup, _Mapping]]] = ..., event_ipc_handle: _Optional[bytes] = ..., skip_first_n_tokens: _Optional[int] = ...) -> None: ...

class RetrieveResponse(_message.Message):
    __slots__ = ("result",)
    RESULT_FIELD_NUMBER: _ClassVar[int]
    result: _common_pb2.EventIpcHandleResult
    def __init__(self, result: _Optional[_Union[_common_pb2.EventIpcHandleResult, _Mapping]] = ...) -> None: ...
