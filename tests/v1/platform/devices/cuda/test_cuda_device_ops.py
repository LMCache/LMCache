# SPDX-License-Identifier: Apache-2.0
"""CUDA device ops binding."""

# Standard
from types import ModuleType
import sys

# Third Party
import pytest

# First Party
from lmcache.v1.platform.devices.cuda.device_ops import CudaDeviceOps


def test_cuda_device_ops_loads_cuda_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CudaDeviceOps binds the platform-specific ``cuda_ops`` module."""
    # First Party
    import lmcache

    def calculate_cdf(*_args: object) -> str:
        return "cuda-native"

    def block_kernel(*_args: object) -> None:
        raise AssertionError("block kernel must not run in this test")

    native = ModuleType("lmcache.cuda_ops")
    native.calculate_cdf = calculate_cdf  # type: ignore[attr-defined]
    # Required export of every supported build.
    native.multi_layer_block_kv_transfer = block_kernel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "lmcache.cuda_ops", native)
    monkeypatch.setattr(lmcache, "cuda_ops", native, raising=False)

    ops = CudaDeviceOps()
    ops.ensure_native()

    assert ops.calculate_cdf(None, 0) == "cuda-native"
