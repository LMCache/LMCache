# SPDX-License-Identifier: Apache-2.0
"""Tests for dispatch of the optional Torch IPC preopen operation."""

# Standard
from types import SimpleNamespace
from unittest.mock import Mock

# Third Party
import pytest

# First Party
from lmcache.v1 import platform
from lmcache.v1.platform.base.device_ops import DeviceOps
from lmcache.v1.platform.torch_ops import ipc


def test_preopen_uses_the_requested_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """Return the mapping from the requested backend or fall back to storage import."""
    mapping = Mock(spec=ipc.IPCMapping)
    preopen = Mock(return_value=mapping)
    cuda_ops = DeviceOps()
    cuda_ops.bind_native(SimpleNamespace(preopen_ipc_mapping=preopen))
    backends = {"cuda": cuda_ops, "cpu": DeviceOps()}
    monkeypatch.setattr(platform, "resolve_device_ops", backends.__getitem__)

    assert ipc.preopen_ipc_mapping("cpu", 0, b"handle") is None
    preopen.assert_not_called()
    assert ipc.preopen_ipc_mapping("cuda", 3, b"handle") is mapping
    preopen.assert_called_once_with(3, b"handle")
