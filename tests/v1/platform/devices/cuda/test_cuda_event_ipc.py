# SPDX-License-Identifier: Apache-2.0
"""CUDA device spec event IPC backend selection."""

# Third Party
import pytest

# First Party
from lmcache import torch_device_type
from lmcache.v1.platform.base.event_ipc import DefaultEventIPCBackend
from lmcache.v1.platform.devices.cuda import CudaDeviceSpec
from lmcache.v1.platform.devices.cuda.timeline_semaphore_event_ipc import (
    TimelineSemaphoreEventIPCBackend,
)
from lmcache.v1.platform.ipc_policy import set_isolated_ipc

pytestmark = pytest.mark.skipif(
    torch_device_type == "xpu",
    reason="Event IPC tests are not supported on XPU",
)


def test_cuda_device_spec_exposes_timeline_backend_when_isolated(
    restore_isolated_ipc,
) -> None:
    set_isolated_ipc(True)
    spec = CudaDeviceSpec()
    assert isinstance(spec.event_ipc_backend, TimelineSemaphoreEventIPCBackend)
    assert spec.event_ipc_backend.device_type == "cuda"
    assert spec.event_ipc_backend is spec.event_ipc_backend


def test_cuda_device_spec_exposes_default_backend_by_default(
    restore_isolated_ipc,
) -> None:
    """Isolated IPC defaults to off, keeping CUDA interprocess event handles."""
    set_isolated_ipc(False)
    spec = CudaDeviceSpec()
    assert isinstance(spec.event_ipc_backend, DefaultEventIPCBackend)
    assert spec.event_ipc_backend.device_type == "cuda"
    assert spec.event_ipc_backend is spec.event_ipc_backend


def test_cuda_device_spec_backend_cache_ignores_later_switch_changes(
    restore_isolated_ipc,
) -> None:
    """The backend is cached on first read; later switch flips are ignored."""
    set_isolated_ipc(True)
    spec = CudaDeviceSpec()
    backend = spec.event_ipc_backend
    set_isolated_ipc(False)
    assert spec.event_ipc_backend is backend
