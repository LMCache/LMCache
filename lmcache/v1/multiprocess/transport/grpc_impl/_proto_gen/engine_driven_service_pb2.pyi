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

class GroupLayout(_message.Message):
    __slots__ = ("num_layers", "hidden_dim_size", "dtype_str", "tokens_per_block", "window_tokens", "kv_size", "window_chunks", "recurrent", "num_physical_slots")
    NUM_LAYERS_FIELD_NUMBER: _ClassVar[int]
    HIDDEN_DIM_SIZE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_STR_FIELD_NUMBER: _ClassVar[int]
    TOKENS_PER_BLOCK_FIELD_NUMBER: _ClassVar[int]
    WINDOW_TOKENS_FIELD_NUMBER: _ClassVar[int]
    KV_SIZE_FIELD_NUMBER: _ClassVar[int]
    WINDOW_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    RECURRENT_FIELD_NUMBER: _ClassVar[int]
    NUM_PHYSICAL_SLOTS_FIELD_NUMBER: _ClassVar[int]
    num_layers: int
    hidden_dim_size: int
    dtype_str: str
    tokens_per_block: int
    window_tokens: int
    kv_size: int
    window_chunks: int
    recurrent: bool
    num_physical_slots: int
    def __init__(self, num_layers: _Optional[int] = ..., hidden_dim_size: _Optional[int] = ..., dtype_str: _Optional[str] = ..., tokens_per_block: _Optional[int] = ..., window_tokens: _Optional[int] = ..., kv_size: _Optional[int] = ..., window_chunks: _Optional[int] = ..., recurrent: bool = ..., num_physical_slots: _Optional[int] = ...) -> None: ...

class RegisterKvCacheEngineDrivenContextRequest(_message.Message):
    __slots__ = ("instance_id", "model_name", "world_size", "block_size", "num_layers", "hidden_dim_size", "dtype_str", "use_mla", "num_physical_slots", "group_layouts")
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_NAME_FIELD_NUMBER: _ClassVar[int]
    WORLD_SIZE_FIELD_NUMBER: _ClassVar[int]
    BLOCK_SIZE_FIELD_NUMBER: _ClassVar[int]
    NUM_LAYERS_FIELD_NUMBER: _ClassVar[int]
    HIDDEN_DIM_SIZE_FIELD_NUMBER: _ClassVar[int]
    DTYPE_STR_FIELD_NUMBER: _ClassVar[int]
    USE_MLA_FIELD_NUMBER: _ClassVar[int]
    NUM_PHYSICAL_SLOTS_FIELD_NUMBER: _ClassVar[int]
    GROUP_LAYOUTS_FIELD_NUMBER: _ClassVar[int]
    instance_id: int
    model_name: str
    world_size: int
    block_size: int
    num_layers: int
    hidden_dim_size: int
    dtype_str: str
    use_mla: bool
    num_physical_slots: int
    group_layouts: _containers.RepeatedCompositeFieldContainer[GroupLayout]
    def __init__(self, instance_id: _Optional[int] = ..., model_name: _Optional[str] = ..., world_size: _Optional[int] = ..., block_size: _Optional[int] = ..., num_layers: _Optional[int] = ..., hidden_dim_size: _Optional[int] = ..., dtype_str: _Optional[str] = ..., use_mla: bool = ..., num_physical_slots: _Optional[int] = ..., group_layouts: _Optional[_Iterable[_Union[GroupLayout, _Mapping]]] = ...) -> None: ...

class RegisterKvCacheEngineDrivenContextResponse(_message.Message):
    __slots__ = ("shm_name", "pool_size", "null_block_id")
    SHM_NAME_FIELD_NUMBER: _ClassVar[int]
    POOL_SIZE_FIELD_NUMBER: _ClassVar[int]
    NULL_BLOCK_ID_FIELD_NUMBER: _ClassVar[int]
    shm_name: str
    pool_size: int
    null_block_id: int
    def __init__(self, shm_name: _Optional[str] = ..., pool_size: _Optional[int] = ..., null_block_id: _Optional[int] = ...) -> None: ...

class UnregisterKvCacheEngineDrivenContextRequest(_message.Message):
    __slots__ = ("instance_id",)
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    instance_id: int
    def __init__(self, instance_id: _Optional[int] = ...) -> None: ...

class UnregisterKvCacheEngineDrivenContextResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ChunkIndexList(_message.Message):
    __slots__ = ("indices",)
    INDICES_FIELD_NUMBER: _ClassVar[int]
    indices: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, indices: _Optional[_Iterable[int]] = ...) -> None: ...

class PrepareStoreRequest(_message.Message):
    __slots__ = ("key", "instance_id", "skipped_chunks")
    KEY_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    SKIPPED_CHUNKS_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    instance_id: int
    skipped_chunks: _containers.RepeatedCompositeFieldContainer[ChunkIndexList]
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., instance_id: _Optional[int] = ..., skipped_chunks: _Optional[_Iterable[_Union[ChunkIndexList, _Mapping]]] = ...) -> None: ...

class PrepareStoreResponse(_message.Message):
    __slots__ = ("encoded_context",)
    ENCODED_CONTEXT_FIELD_NUMBER: _ClassVar[int]
    encoded_context: bytes
    def __init__(self, encoded_context: _Optional[bytes] = ...) -> None: ...

class CommitStoreRequest(_message.Message):
    __slots__ = ("key", "instance_id", "data")
    KEY_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    instance_id: int
    data: bytes
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., instance_id: _Optional[int] = ..., data: _Optional[bytes] = ...) -> None: ...

class CommitStoreResponse(_message.Message):
    __slots__ = ("success",)
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    success: bool
    def __init__(self, success: bool = ...) -> None: ...

class PrepareRetrieveRequest(_message.Message):
    __slots__ = ("key", "instance_id")
    KEY_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    instance_id: int
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., instance_id: _Optional[int] = ...) -> None: ...

class PrepareRetrieveResponse(_message.Message):
    __slots__ = ("success", "data", "encoded_context")
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    ENCODED_CONTEXT_FIELD_NUMBER: _ClassVar[int]
    success: bool
    data: bytes
    encoded_context: bytes
    def __init__(self, success: bool = ..., data: _Optional[bytes] = ..., encoded_context: _Optional[bytes] = ...) -> None: ...

class CommitRetrieveRequest(_message.Message):
    __slots__ = ("key", "instance_id")
    KEY_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    instance_id: int
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., instance_id: _Optional[int] = ...) -> None: ...

class CommitRetrieveResponse(_message.Message):
    __slots__ = ("success",)
    SUCCESS_FIELD_NUMBER: _ClassVar[int]
    success: bool
    def __init__(self, success: bool = ...) -> None: ...
