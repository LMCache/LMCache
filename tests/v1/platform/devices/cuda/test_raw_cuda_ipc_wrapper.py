# SPDX-License-Identifier: Apache-2.0
"""``RawCudaIPCWrapper`` type relationships, without CUDA IPC syscalls."""

# Third Party
import pytest

# First Party
from lmcache import torch_dev, torch_device_type

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not (torch_dev.is_available() and torch_device_type == "cuda"),
        reason="Requires CUDA backend",
    ),
]


class TestRawCudaIPCWrapperType:
    """Subclass relationship, without invoking CUDA IPC syscalls."""

    def test_is_subclass(self) -> None:
        # First Party
        from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper
        from lmcache.v1.platform.devices.cuda.ipc_wrapper import RawCudaIPCWrapper

        assert issubclass(RawCudaIPCWrapper, DeviceIPCWrapper)

    def test_kvcache_typing_unchanged(self) -> None:
        """``KVCache = list[DeviceIPCWrapper]`` should accept concrete wrappers,
        which msgspec ext-code reuse over ZMQ relies on.
        """
        # First Party
        from lmcache.v1.platform.base.ipc_wrapper import DeviceIPCWrapper, KVCache
        from lmcache.v1.platform.devices.cuda.ipc_wrapper import RawCudaIPCWrapper

        assert KVCache == list[DeviceIPCWrapper]
        # Static check substitute: a concrete wrapper fits the list type.
        assert issubclass(RawCudaIPCWrapper, DeviceIPCWrapper)
