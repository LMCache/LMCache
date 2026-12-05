# SPDX-License-Identifier: Apache-2.0
"""DeviceSpec capability answers used by the vLLM connector handshake."""

# First Party
from lmcache.v1.platform.base.device_spec import DeviceSpec
from lmcache.v1.platform.devices.cpu import CpuDeviceSpec
from lmcache.v1.platform.devices.cuda import CudaDeviceSpec
from lmcache.v1.platform.devices.rocm import RocmDeviceSpec


def test_base_spec_has_no_vmm() -> None:
    assert DeviceSpec().supports_vmm_api() is False


def test_cpu_has_no_vmm() -> None:
    assert CpuDeviceSpec().supports_vmm_api() is False


def test_cuda_and_rocm_have_vmm() -> None:
    assert CudaDeviceSpec().supports_vmm_api() is True
    # #6626 added the ROCm VMM IPC wrapper, so the inherited answer is right.
    assert RocmDeviceSpec().supports_vmm_api() is True
