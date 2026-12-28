# SPDX-License-Identifier: Apache-2.0
"""CPU device ops overrides."""

# First Party
from lmcache.v1.platform.base.device_ops import DeviceOps
from lmcache.v1.platform.devices.cpu.device_ops import CpuDeviceOps
from tests.v1.platform.base.test_device_ops import _OP_NAMES


def test_cpu_overrides_pointer_construction_only() -> None:
    """CPU owns pointer construction and inherits the remaining baseline."""
    for name in _OP_NAMES:
        if name == "tensor_from_ptr":
            assert getattr(CpuDeviceOps, name) is not getattr(DeviceOps, name)
        else:
            assert getattr(CpuDeviceOps, name) is getattr(DeviceOps, name), name
