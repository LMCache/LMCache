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

class CbMatchResult(_message.Message):
    __slots__ = ("old_st", "old_ed", "cur_st", "cur_ed", "hash")
    OLD_ST_FIELD_NUMBER: _ClassVar[int]
    OLD_ED_FIELD_NUMBER: _ClassVar[int]
    CUR_ST_FIELD_NUMBER: _ClassVar[int]
    CUR_ED_FIELD_NUMBER: _ClassVar[int]
    HASH_FIELD_NUMBER: _ClassVar[int]
    old_st: int
    old_ed: int
    cur_st: int
    cur_ed: int
    hash: bytes
    def __init__(self, old_st: _Optional[int] = ..., old_ed: _Optional[int] = ..., cur_st: _Optional[int] = ..., cur_ed: _Optional[int] = ..., hash: _Optional[bytes] = ...) -> None: ...

class CbProtocolHandshakeRequest(_message.Message):
    __slots__ = ("client_version",)
    CLIENT_VERSION_FIELD_NUMBER: _ClassVar[int]
    client_version: int
    def __init__(self, client_version: _Optional[int] = ...) -> None: ...

class CbProtocolHandshakeResponse(_message.Message):
    __slots__ = ("server_version", "client_compatible")
    SERVER_VERSION_FIELD_NUMBER: _ClassVar[int]
    CLIENT_COMPATIBLE_FIELD_NUMBER: _ClassVar[int]
    server_version: int
    client_compatible: bool
    def __init__(self, server_version: _Optional[int] = ..., client_compatible: bool = ...) -> None: ...

class CbUnregisterRopeRequest(_message.Message):
    __slots__ = ("instance_id",)
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    instance_id: int
    def __init__(self, instance_id: _Optional[int] = ...) -> None: ...

class CbUnregisterRopeResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class CbRetrievePreComputedRequest(_message.Message):
    __slots__ = ("key", "cb_match_result", "gpu_block_ids", "instance_id", "event_ipc_handle")
    KEY_FIELD_NUMBER: _ClassVar[int]
    CB_MATCH_RESULT_FIELD_NUMBER: _ClassVar[int]
    GPU_BLOCK_IDS_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    EVENT_IPC_HANDLE_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    cb_match_result: _containers.RepeatedCompositeFieldContainer[CbMatchResult]
    gpu_block_ids: _containers.RepeatedCompositeFieldContainer[_common_pb2.BlockIdGroup]
    instance_id: int
    event_ipc_handle: bytes
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., cb_match_result: _Optional[_Iterable[_Union[CbMatchResult, _Mapping]]] = ..., gpu_block_ids: _Optional[_Iterable[_Union[_common_pb2.BlockIdGroup, _Mapping]]] = ..., instance_id: _Optional[int] = ..., event_ipc_handle: _Optional[bytes] = ...) -> None: ...

class CbRetrievePreComputedResponse(_message.Message):
    __slots__ = ("result",)
    RESULT_FIELD_NUMBER: _ClassVar[int]
    result: _common_pb2.EventIpcHandleResult
    def __init__(self, result: _Optional[_Union[_common_pb2.EventIpcHandleResult, _Mapping]] = ...) -> None: ...

class CbUnifiedLookupRequest(_message.Message):
    __slots__ = ("key", "tp_size")
    KEY_FIELD_NUMBER: _ClassVar[int]
    TP_SIZE_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    tp_size: int
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., tp_size: _Optional[int] = ...) -> None: ...

class CbUnifiedLookupPayload(_message.Message):
    __slots__ = ("prefix_coverage_tokens", "non_prefix_segments", "segmented_prefix_segments")
    PREFIX_COVERAGE_TOKENS_FIELD_NUMBER: _ClassVar[int]
    NON_PREFIX_SEGMENTS_FIELD_NUMBER: _ClassVar[int]
    SEGMENTED_PREFIX_SEGMENTS_FIELD_NUMBER: _ClassVar[int]
    prefix_coverage_tokens: int
    non_prefix_segments: _containers.RepeatedCompositeFieldContainer[CbMatchResult]
    segmented_prefix_segments: _containers.RepeatedCompositeFieldContainer[CbMatchResult]
    def __init__(self, prefix_coverage_tokens: _Optional[int] = ..., non_prefix_segments: _Optional[_Iterable[_Union[CbMatchResult, _Mapping]]] = ..., segmented_prefix_segments: _Optional[_Iterable[_Union[CbMatchResult, _Mapping]]] = ...) -> None: ...

class CbUnifiedLookupResponse(_message.Message):
    __slots__ = ("payload",)
    PAYLOAD_FIELD_NUMBER: _ClassVar[int]
    payload: CbUnifiedLookupPayload
    def __init__(self, payload: _Optional[_Union[CbUnifiedLookupPayload, _Mapping]] = ...) -> None: ...

class CbReorderPlanRequest(_message.Message):
    __slots__ = ("key", "keep_prefix", "budget_ms")
    KEY_FIELD_NUMBER: _ClassVar[int]
    KEEP_PREFIX_FIELD_NUMBER: _ClassVar[int]
    BUDGET_MS_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    keep_prefix: int
    budget_ms: int
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., keep_prefix: _Optional[int] = ..., budget_ms: _Optional[int] = ...) -> None: ...

class CbReorderPlanResponse(_message.Message):
    __slots__ = ("token_ids",)
    TOKEN_IDS_FIELD_NUMBER: _ClassVar[int]
    token_ids: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, token_ids: _Optional[_Iterable[int]] = ...) -> None: ...

class RopeWindow(_message.Message):
    __slots__ = ("values",)
    VALUES_FIELD_NUMBER: _ClassVar[int]
    values: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, values: _Optional[_Iterable[int]] = ...) -> None: ...

class CbRegisterRopeRequest(_message.Message):
    __slots__ = ("instance_id", "cos_sin_caches_ipc", "head_size", "is_neox_style", "group_to_cache", "group_rot", "group_head_size", "kv_quant")
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    COS_SIN_CACHES_IPC_FIELD_NUMBER: _ClassVar[int]
    HEAD_SIZE_FIELD_NUMBER: _ClassVar[int]
    IS_NEOX_STYLE_FIELD_NUMBER: _ClassVar[int]
    GROUP_TO_CACHE_FIELD_NUMBER: _ClassVar[int]
    GROUP_ROT_FIELD_NUMBER: _ClassVar[int]
    GROUP_HEAD_SIZE_FIELD_NUMBER: _ClassVar[int]
    KV_QUANT_FIELD_NUMBER: _ClassVar[int]
    instance_id: int
    cos_sin_caches_ipc: _containers.RepeatedCompositeFieldContainer[_common_pb2.DeviceIpcWrapper]
    head_size: int
    is_neox_style: bool
    group_to_cache: _containers.RepeatedScalarFieldContainer[int]
    group_rot: _containers.RepeatedCompositeFieldContainer[RopeWindow]
    group_head_size: _containers.RepeatedScalarFieldContainer[int]
    kv_quant: str
    def __init__(self, instance_id: _Optional[int] = ..., cos_sin_caches_ipc: _Optional[_Iterable[_Union[_common_pb2.DeviceIpcWrapper, _Mapping]]] = ..., head_size: _Optional[int] = ..., is_neox_style: bool = ..., group_to_cache: _Optional[_Iterable[int]] = ..., group_rot: _Optional[_Iterable[_Union[RopeWindow, _Mapping]]] = ..., group_head_size: _Optional[_Iterable[int]] = ..., kv_quant: _Optional[str] = ...) -> None: ...

class CbRegisterRopeResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...
