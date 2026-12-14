# SPDX-License-Identifier: Apache-2.0
"""XPU IPC wrappers must cross the MP wire as typed descriptors.

The descriptor tests need no accelerator. The end-to-end test uses a real
XPU tensor with stand-ins for torch's storage IPC methods, so it checks the
wrapper and wire plumbing rather than the driver import.
"""

# Standard
from types import SimpleNamespace
from unittest.mock import Mock

# Third Party
import msgspec
import pytest
import torch

# First Party
from lmcache.v1 import platform
from lmcache.v1.platform.base.device_ops import DeviceOps
from lmcache.v1.platform.base.ipc_wire import TensorMetadata
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
from lmcache.v1.platform.devices.xpu.ipc_wire import XpuIPCData
from lmcache.v1.platform.devices.xpu.ipc_wrapper import (
    ENV_XPU_HANDLE_TRANSFER,
    XpuIPCWrapper,
)
from lmcache.v1.transport.grpc._proto_gen import common_pb2
from lmcache.v1.transport.grpc.codecs.common import get_message_codecs

METADATA = TensorMetadata("float32", (2, 3), (3, 1), 0, "device-uuid")
HANDLE = (0, b"h" * 64, 24, 0, b"/refcounter", 0, b"e" * 64, False)


def _descriptor(**overrides: object) -> dict:
    # A plain msgpack round trip keeps bytes, unlike msgspec.to_builtins.
    descriptor = msgspec.msgpack.decode(
        msgspec.msgpack.encode(XpuIPCData(version=1, metadata=METADATA, handle=HANDLE))
    )
    descriptor.update(overrides)
    return descriptor


def test_descriptor_round_trips_through_grpc_codec() -> None:
    wrapper = DeviceIPCWrapper.Deserialize(msgspec.msgpack.encode(_descriptor()))
    assert type(wrapper) is XpuIPCWrapper
    message = common_pb2.DeviceIpcWrapper()
    codec = get_message_codecs()[0]
    codec.writer(message, wrapper)
    restored = codec.reader(message)
    assert type(restored) is XpuIPCWrapper
    assert restored.to_wire() == XpuIPCData(version=1, metadata=METADATA, handle=HANDLE)


@pytest.mark.parametrize(
    "handle",
    [
        # torch exports the ref-counter handle as bytes, never str.
        (0, b"h" * 64, 24, 0, "/refcounter", 0, b"e" * 64, False),
        # The view needs 24 bytes; the storage only has 8.
        (0, b"h" * 64, 8, 0, b"/refcounter", 0, b"e" * 64, False),
        (0, b"h" * 64, -1, 0, b"/refcounter", 0, b"e" * 64, False),
        HANDLE[:7],
    ],
)
def test_invalid_handle_rejected(handle: tuple) -> None:
    with pytest.raises(msgspec.DecodeError):
        DeviceIPCWrapper.Deserialize(
            msgspec.msgpack.encode(_descriptor(handle=list(handle)))
        )


def test_from_wire_rejects_other_descriptors() -> None:
    with pytest.raises(ValueError, match="XPU"):
        XpuIPCWrapper.from_wire(object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("has_preopen", "rebuild_fails"),
    [(True, False), (True, True), (False, False)],
)
def test_xpu_ipc_mapping_stays_alive_during_storage_rebuild(
    monkeypatch: pytest.MonkeyPatch, has_preopen: bool, rebuild_fails: bool
) -> None:
    """Keep the native mapping through the Torch call and release it on error."""
    handle = (1, b"mapping", 32, 0, b"counter", 0, b"event", True)
    wrapper = XpuIPCWrapper.from_wire(
        XpuIPCData(
            version=1,
            metadata=TensorMetadata("float32", (2,), (2,), 3, "device-uuid"),
            handle=handle,
        )
    )
    monkeypatch.setattr(
        "lmcache.v1.platform.devices.xpu.ipc_wrapper.is_xpu_memory_ipc_available",
        lambda: True,
    )
    monkeypatch.setattr(
        XpuIPCWrapper, "_get_device_index_from_uuid", Mock(return_value=0)
    )
    mapping = Mock()
    preopen = Mock(return_value=mapping)
    ops = DeviceOps()
    if has_preopen:
        ops.bind_native(SimpleNamespace(preopen_ipc_mapping=preopen))
    monkeypatch.setattr(platform, "resolve_device_ops", {"xpu": ops}.__getitem__)
    backing = torch.arange(8, dtype=torch.float32)
    empty_on_device = torch.empty((), dtype=backing.dtype)
    monkeypatch.setattr(torch, "empty", Mock(return_value=empty_on_device))

    def rebuild_storage(device_index: int, *args: object) -> torch.UntypedStorage:
        assert device_index == 0
        assert args == handle[1:]
        if has_preopen:
            preopen.assert_called_once_with(0, handle[1])
        mapping.close.assert_not_called()
        if rebuild_fails:
            raise RuntimeError("Torch storage rebuild failed")
        return backing.untyped_storage()

    monkeypatch.setattr(
        torch.UntypedStorage,
        "_new_shared_device",
        staticmethod(rebuild_storage),
        raising=False,
    )
    if rebuild_fails:
        with pytest.raises(RuntimeError, match="Torch storage rebuild failed"):
            wrapper.to_tensor()
    else:
        torch.testing.assert_close(wrapper.to_tensor(), backing[3:7:2])
    assert mapping.close.call_count == int(has_preopen)


@pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="requires an XPU device",
)
def test_serialized_wrapper_reopens_same_allocation(monkeypatch) -> None:
    """Serialize, decode and reopen a real XPU view through the wrapper."""
    shared: dict[bytes, torch.UntypedStorage] = {}

    def share_device(storage: torch.UntypedStorage) -> tuple:
        token = str(storage.data_ptr()).encode()
        shared[token] = storage
        return (0, token, storage.nbytes(), 0, b"/refcounter", 0, b"", False)

    def new_shared_device(device, handle, size, offset, *rest) -> torch.UntypedStorage:
        storage = shared[handle]
        assert (size, offset, rest) == (
            storage.nbytes(),
            0,
            (b"/refcounter", 0, b"", False),
        )
        return storage

    monkeypatch.setenv(ENV_XPU_HANDLE_TRANSFER, "1")
    # The fake handle cannot be opened natively; skip the preopen.
    monkeypatch.setattr(
        "lmcache.v1.platform.devices.xpu.ipc_wrapper.preopen_ipc_mapping",
        lambda *args: None,
    )
    monkeypatch.setattr(
        torch.UntypedStorage, "_share_device_", share_device, raising=False
    )
    monkeypatch.setattr(
        torch.UntypedStorage,
        "_new_shared_device",
        staticmethod(new_shared_device),
        raising=False,
    )

    base = torch.arange(32, dtype=torch.float16, device="xpu")
    view = base[4:].view(4, 7)
    wrapper = XpuIPCWrapper.wrap(view)

    restored = DeviceIPCWrapper.Deserialize(DeviceIPCWrapper.Serialize(wrapper))
    assert type(restored) is XpuIPCWrapper
    tensor = restored.to_tensor()
    assert tensor.data_ptr() == view.data_ptr()
    torch.testing.assert_close(tensor, view)
    tensor[0, 0] = -1
    assert base[4].item() == -1
