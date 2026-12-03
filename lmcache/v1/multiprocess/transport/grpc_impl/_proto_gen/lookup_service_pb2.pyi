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

class LookupRequest(_message.Message):
    __slots__ = ("key", "tp_size")
    KEY_FIELD_NUMBER: _ClassVar[int]
    TP_SIZE_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    tp_size: int
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., tp_size: _Optional[int] = ...) -> None: ...

class LookupResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class QueryPrefetchStatusRequest(_message.Message):
    __slots__ = ("request_id",)
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    def __init__(self, request_id: _Optional[str] = ...) -> None: ...

class QueryPrefetchStatusResponse(_message.Message):
    __slots__ = ("chunk_count",)
    CHUNK_COUNT_FIELD_NUMBER: _ClassVar[int]
    chunk_count: int
    def __init__(self, chunk_count: _Optional[int] = ...) -> None: ...

class WaitPrefetchStatusRequest(_message.Message):
    __slots__ = ("request_id", "timeout")
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    TIMEOUT_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    timeout: float
    def __init__(self, request_id: _Optional[str] = ..., timeout: _Optional[float] = ...) -> None: ...

class WaitPrefetchStatusResponse(_message.Message):
    __slots__ = ("chunk_count",)
    CHUNK_COUNT_FIELD_NUMBER: _ClassVar[int]
    chunk_count: int
    def __init__(self, chunk_count: _Optional[int] = ...) -> None: ...

class TokenRange(_message.Message):
    __slots__ = ("start", "end")
    START_FIELD_NUMBER: _ClassVar[int]
    END_FIELD_NUMBER: _ClassVar[int]
    start: int
    end: int
    def __init__(self, start: _Optional[int] = ..., end: _Optional[int] = ...) -> None: ...

class FreeLookupLocksRequest(_message.Message):
    __slots__ = ("key", "tp_size", "extra_ranges")
    KEY_FIELD_NUMBER: _ClassVar[int]
    TP_SIZE_FIELD_NUMBER: _ClassVar[int]
    EXTRA_RANGES_FIELD_NUMBER: _ClassVar[int]
    key: _common_pb2.IpcCacheServerKey
    tp_size: int
    extra_ranges: _containers.RepeatedCompositeFieldContainer[TokenRange]
    def __init__(self, key: _Optional[_Union[_common_pb2.IpcCacheServerKey, _Mapping]] = ..., tp_size: _Optional[int] = ..., extra_ranges: _Optional[_Iterable[_Union[TokenRange, _Mapping]]] = ...) -> None: ...

class FreeLookupLocksResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class EndSessionRequest(_message.Message):
    __slots__ = ("request_id",)
    REQUEST_ID_FIELD_NUMBER: _ClassVar[int]
    request_id: str
    def __init__(self, request_id: _Optional[str] = ...) -> None: ...

class EndSessionResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...
