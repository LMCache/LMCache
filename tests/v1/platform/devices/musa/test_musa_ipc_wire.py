# SPDX-License-Identifier: Apache-2.0
"""MUSA IPC wire descriptor validation."""

# Third Party
import msgspec
import pytest

# First Party
from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
from lmcache.v1.platform.devices.musa.ipc_wire import MusaIPCData
from tests.v1.platform.base.test_ipc_wire import DESCRIPTORS, METADATA


def test_musa_opaque_handle_and_nested_extension_rejected() -> None:
    with pytest.raises(ValueError, match="primitive"):
        MusaIPCData(version=1, metadata=METADATA, handle=object())
    descriptor = msgspec.to_builtins(DESCRIPTORS[7])
    descriptor["handle"] = {"nested": [msgspec.msgpack.Ext(1, b"untrusted")]}
    with pytest.raises(msgspec.DecodeError, match="primitive"):
        DeviceIPCWrapper.Deserialize(msgspec.msgpack.encode(descriptor))
