# SPDX-License-Identifier: Apache-2.0
# Standard
from types import SimpleNamespace
from unittest.mock import patch

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.platform.base.device_spec import DeviceSpec
from lmcache.v1.platform.devices.cuda import CudaDeviceSpec
from lmcache.v1.platform.devices.rocm import RocmDeviceSpec


@pytest.mark.parametrize(
    ("name", "integrated", "expected"),
    [
        ("NVIDIA GB10", 1, True),
        ("NVIDIA H100 PCIe", 0, False),
        ("NVIDIA GH200 480GB", 0, False),
        ("NVIDIA GB10", 0, False),
        ("other integrated GPU", 1, True),
        ("NVIDIA GB10", None, None),
        ("other integrated GPU", 2, None),
    ],
)
def test_registered_cuda_device_uses_integrated_flag_independently_of_name(
    name: str, integrated: int | None, expected: bool | None
) -> None:
    device = torch.device("cuda:2")
    props = SimpleNamespace(name=name, unified_addressing=True, managed_memory=True)
    if integrated is not None:
        props.is_integrated = integrated
    with patch("torch.cuda.get_device_properties", return_value=props) as query:
        assert CudaDeviceSpec().shares_host_dram(device) is expected
        query.assert_called_once_with(device.index)


def test_unknown_backend_or_unspecified_device() -> None:
    assert DeviceSpec().shares_host_dram(torch.device("cpu")) is None
    assert RocmDeviceSpec().shares_host_dram(torch.device("cuda:0")) is None
    assert CudaDeviceSpec().shares_host_dram(torch.device("cuda")) is None


def test_device_properties_unavailable() -> None:
    with patch("torch.cuda.get_device_properties", side_effect=RuntimeError):
        assert CudaDeviceSpec().shares_host_dram(torch.device("cuda:1")) is None
