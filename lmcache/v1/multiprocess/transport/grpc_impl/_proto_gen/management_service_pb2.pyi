# SPDX-License-Identifier: Apache-2.0
# ruff: noqa
# fmt: off
# isort: skip_file
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ClearRequest(_message.Message):
    __slots__ = ("force",)
    FORCE_FIELD_NUMBER: _ClassVar[int]
    force: bool
    def __init__(self, force: bool = ...) -> None: ...

class ClearResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetChunkSizeRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetChunkSizeResponse(_message.Message):
    __slots__ = ("chunk_size",)
    CHUNK_SIZE_FIELD_NUMBER: _ClassVar[int]
    chunk_size: int
    def __init__(self, chunk_size: _Optional[int] = ...) -> None: ...

class NegotiateChunkSizeRequest(_message.Message):
    __slots__ = ("required_chunk_alignment",)
    REQUIRED_CHUNK_ALIGNMENT_FIELD_NUMBER: _ClassVar[int]
    required_chunk_alignment: int
    def __init__(self, required_chunk_alignment: _Optional[int] = ...) -> None: ...

class NegotiateChunkSizeResponse(_message.Message):
    __slots__ = ("chunk_size",)
    CHUNK_SIZE_FIELD_NUMBER: _ClassVar[int]
    chunk_size: int
    def __init__(self, chunk_size: _Optional[int] = ...) -> None: ...

class GetExperimentalRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class GetExperimentalResponse(_message.Message):
    __slots__ = ("names",)
    NAMES_FIELD_NUMBER: _ClassVar[int]
    names: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, names: _Optional[_Iterable[str]] = ...) -> None: ...

class NoopRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class NoopResponse(_message.Message):
    __slots__ = ("message",)
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    message: str
    def __init__(self, message: _Optional[str] = ...) -> None: ...

class PingRequest(_message.Message):
    __slots__ = ("instance_id",)
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    instance_id: int
    def __init__(self, instance_id: _Optional[int] = ...) -> None: ...

class PingResponse(_message.Message):
    __slots__ = ("ok",)
    OK_FIELD_NUMBER: _ClassVar[int]
    ok: bool
    def __init__(self, ok: bool = ...) -> None: ...

class BlockAllocationRecord(_message.Message):
    __slots__ = ("req_id", "new_block_ids", "new_token_ids")
    REQ_ID_FIELD_NUMBER: _ClassVar[int]
    NEW_BLOCK_IDS_FIELD_NUMBER: _ClassVar[int]
    NEW_TOKEN_IDS_FIELD_NUMBER: _ClassVar[int]
    req_id: str
    new_block_ids: _containers.RepeatedScalarFieldContainer[int]
    new_token_ids: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, req_id: _Optional[str] = ..., new_block_ids: _Optional[_Iterable[int]] = ..., new_token_ids: _Optional[_Iterable[int]] = ...) -> None: ...

class ReportBlockAllocationRequest(_message.Message):
    __slots__ = ("instance_id", "model_name", "records")
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    MODEL_NAME_FIELD_NUMBER: _ClassVar[int]
    RECORDS_FIELD_NUMBER: _ClassVar[int]
    instance_id: int
    model_name: str
    records: _containers.RepeatedCompositeFieldContainer[BlockAllocationRecord]
    def __init__(self, instance_id: _Optional[int] = ..., model_name: _Optional[str] = ..., records: _Optional[_Iterable[_Union[BlockAllocationRecord, _Mapping]]] = ...) -> None: ...

class ReportBlockAllocationResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...
