# SPDX-License-Identifier: Apache-2.0
# ruff: noqa
# fmt: off
# isort: skip_file
from lmcache.v1.transport.grpc._proto_gen import common_pb2 as _common_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class ObjectKey(_message.Message):
    __slots__ = ("identity", "encoded_extra_attributes")
    IDENTITY_FIELD_NUMBER: _ClassVar[int]
    ENCODED_EXTRA_ATTRIBUTES_FIELD_NUMBER: _ClassVar[int]
    identity: _common_pb2.ObjectKeyIdentity
    encoded_extra_attributes: bytes
    def __init__(self, identity: _Optional[_Union[_common_pb2.ObjectKeyIdentity, _Mapping]] = ..., encoded_extra_attributes: _Optional[bytes] = ...) -> None: ...

class TensorShape(_message.Message):
    __slots__ = ("dims",)
    DIMS_FIELD_NUMBER: _ClassVar[int]
    dims: _containers.RepeatedScalarFieldContainer[int]
    def __init__(self, dims: _Optional[_Iterable[int]] = ...) -> None: ...

class MemoryLayoutDesc(_message.Message):
    __slots__ = ("shapes", "dtypes")
    SHAPES_FIELD_NUMBER: _ClassVar[int]
    DTYPES_FIELD_NUMBER: _ClassVar[int]
    shapes: _containers.RepeatedCompositeFieldContainer[TensorShape]
    dtypes: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, shapes: _Optional[_Iterable[_Union[TensorShape, _Mapping]]] = ..., dtypes: _Optional[_Iterable[str]] = ...) -> None: ...

class TransferChannelAddress(_message.Message):
    __slots__ = ("offset", "size")
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    SIZE_FIELD_NUMBER: _ClassVar[int]
    offset: int
    size: int
    def __init__(self, offset: _Optional[int] = ..., size: _Optional[int] = ...) -> None: ...

class P2pLookupAndLockRequest(_message.Message):
    __slots__ = ("keys", "group_layout_descs")
    class GroupLayoutDescsEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: int
        value: MemoryLayoutDesc
        def __init__(self, key: _Optional[int] = ..., value: _Optional[_Union[MemoryLayoutDesc, _Mapping]] = ...) -> None: ...
    KEYS_FIELD_NUMBER: _ClassVar[int]
    GROUP_LAYOUT_DESCS_FIELD_NUMBER: _ClassVar[int]
    keys: _containers.RepeatedCompositeFieldContainer[ObjectKey]
    group_layout_descs: _containers.MessageMap[int, MemoryLayoutDesc]
    def __init__(self, keys: _Optional[_Iterable[_Union[ObjectKey, _Mapping]]] = ..., group_layout_descs: _Optional[_Mapping[int, MemoryLayoutDesc]] = ...) -> None: ...

class P2pLookupAndLockResponse(_message.Message):
    __slots__ = ("task_id",)
    TASK_ID_FIELD_NUMBER: _ClassVar[int]
    task_id: int
    def __init__(self, task_id: _Optional[int] = ...) -> None: ...

class P2pQueryLookupResultsRequest(_message.Message):
    __slots__ = ("task_id",)
    TASK_ID_FIELD_NUMBER: _ClassVar[int]
    task_id: int
    def __init__(self, task_id: _Optional[int] = ...) -> None: ...

class TransferChannelAddressList(_message.Message):
    __slots__ = ("addresses",)
    ADDRESSES_FIELD_NUMBER: _ClassVar[int]
    addresses: _containers.RepeatedCompositeFieldContainer[TransferChannelAddress]
    def __init__(self, addresses: _Optional[_Iterable[_Union[TransferChannelAddress, _Mapping]]] = ...) -> None: ...

class P2pQueryLookupResultsResponse(_message.Message):
    __slots__ = ("addresses",)
    ADDRESSES_FIELD_NUMBER: _ClassVar[int]
    addresses: TransferChannelAddressList
    def __init__(self, addresses: _Optional[_Union[TransferChannelAddressList, _Mapping]] = ...) -> None: ...

class P2pUnlockObjectsRequest(_message.Message):
    __slots__ = ("keys",)
    KEYS_FIELD_NUMBER: _ClassVar[int]
    keys: _containers.RepeatedCompositeFieldContainer[ObjectKey]
    def __init__(self, keys: _Optional[_Iterable[_Union[ObjectKey, _Mapping]]] = ...) -> None: ...

class P2pUnlockObjectsResponse(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class P2pReserveWriteRequest(_message.Message):
    __slots__ = ("keys", "layout_desc")
    KEYS_FIELD_NUMBER: _ClassVar[int]
    LAYOUT_DESC_FIELD_NUMBER: _ClassVar[int]
    keys: _containers.RepeatedCompositeFieldContainer[ObjectKey]
    layout_desc: MemoryLayoutDesc
    def __init__(self, keys: _Optional[_Iterable[_Union[ObjectKey, _Mapping]]] = ..., layout_desc: _Optional[_Union[MemoryLayoutDesc, _Mapping]] = ...) -> None: ...

class P2pReserveWriteResponse(_message.Message):
    __slots__ = ("addresses",)
    ADDRESSES_FIELD_NUMBER: _ClassVar[int]
    addresses: _containers.RepeatedCompositeFieldContainer[TransferChannelAddress]
    def __init__(self, addresses: _Optional[_Iterable[_Union[TransferChannelAddress, _Mapping]]] = ...) -> None: ...

class P2pFinishWriteRequest(_message.Message):
    __slots__ = ("keys", "succeeded")
    KEYS_FIELD_NUMBER: _ClassVar[int]
    SUCCEEDED_FIELD_NUMBER: _ClassVar[int]
    keys: _containers.RepeatedCompositeFieldContainer[ObjectKey]
    succeeded: _containers.RepeatedScalarFieldContainer[bool]
    def __init__(self, keys: _Optional[_Iterable[_Union[ObjectKey, _Mapping]]] = ..., succeeded: _Optional[_Iterable[bool]] = ...) -> None: ...

class P2pFinishWriteResponse(_message.Message):
    __slots__ = ("committed",)
    COMMITTED_FIELD_NUMBER: _ClassVar[int]
    committed: _containers.RepeatedScalarFieldContainer[bool]
    def __init__(self, committed: _Optional[_Iterable[bool]] = ...) -> None: ...

class P2pReadL1KeysRequest(_message.Message):
    __slots__ = ("epoch", "since")
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    SINCE_FIELD_NUMBER: _ClassVar[int]
    epoch: int
    since: int
    def __init__(self, epoch: _Optional[int] = ..., since: _Optional[int] = ...) -> None: ...

class P2pReadL1KeysResponse(_message.Message):
    __slots__ = ("served", "instance_id", "epoch", "seq", "snapshot", "added", "removed")
    SERVED_FIELD_NUMBER: _ClassVar[int]
    INSTANCE_ID_FIELD_NUMBER: _ClassVar[int]
    EPOCH_FIELD_NUMBER: _ClassVar[int]
    SEQ_FIELD_NUMBER: _ClassVar[int]
    SNAPSHOT_FIELD_NUMBER: _ClassVar[int]
    ADDED_FIELD_NUMBER: _ClassVar[int]
    REMOVED_FIELD_NUMBER: _ClassVar[int]
    served: bool
    instance_id: str
    epoch: int
    seq: int
    snapshot: bool
    added: bytes
    removed: bytes
    def __init__(self, served: bool = ..., instance_id: _Optional[str] = ..., epoch: _Optional[int] = ..., seq: _Optional[int] = ..., snapshot: bool = ..., added: _Optional[bytes] = ..., removed: _Optional[bytes] = ...) -> None: ...
