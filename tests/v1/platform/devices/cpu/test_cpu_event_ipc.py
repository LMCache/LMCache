# SPDX-License-Identifier: Apache-2.0
"""CPU device spec event IPC backend."""

# Third Party
import pytest

# First Party
from lmcache import torch_device_type
from lmcache.v1.platform.base.event_ipc import DefaultEventIPCBackend
from lmcache.v1.platform.devices.cpu import CpuDeviceSpec

pytestmark = pytest.mark.skipif(
    torch_device_type == "xpu",
    reason="Event IPC tests are not supported on XPU",
)


def test_cpu_device_spec_exposes_cached_default_event_backend() -> None:
    spec = CpuDeviceSpec()
    assert isinstance(spec.event_ipc_backend, DefaultEventIPCBackend)
    assert spec.event_ipc_backend is spec.event_ipc_backend
