# SPDX-License-Identifier: Apache-2.0
"""CUDA device ops binding."""

# Standard
from types import ModuleType
from unittest.mock import Mock
import os
import subprocess
import sys
import textwrap

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.errors import NativeOpsUnavailableError
from lmcache.v1.platform.devices.cuda import device_ops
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


def test_missing_cuda_ops_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing extension is an error unless the fallback is explicitly allowed."""
    monkeypatch.setitem(sys.modules, "lmcache.cuda_ops", None)
    monkeypatch.delenv("LMCACHE_ALLOW_TORCH_FALLBACK", raising=False)

    with pytest.raises(
        NativeOpsUnavailableError, match="LMCACHE_ALLOW_TORCH_FALLBACK=1"
    ):
        CudaDeviceOps().ensure_native()


def test_torch_fallback_opt_in_keeps_the_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LMCACHE_ALLOW_TORCH_FALLBACK=1 keeps the torch baseline for development."""
    monkeypatch.setitem(sys.modules, "lmcache.cuda_ops", None)
    monkeypatch.setenv("LMCACHE_ALLOW_TORCH_FALLBACK", "1")
    warning = Mock()
    monkeypatch.setattr(device_ops.logger, "warning", warning)

    CudaDeviceOps().ensure_native()

    assert "LMCACHE_ALLOW_TORCH_FALLBACK" in str(warning.call_args)


_IMPORT_WITHOUT_CUDA_OPS = """
import sys

class BlockCudaOps:
    def find_spec(self, name, path=None, target=None):
        if name == "lmcache.cuda_ops":
            raise ImportError("cuda_ops blocked for test")
        return None

sys.meta_path.insert(0, BlockCudaOps())
import lmcache
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_import_fails_without_cuda_ops() -> None:
    """Importing lmcache surfaces the missing extension instead of swallowing it."""
    env = os.environ.copy()
    env.pop("LMCACHE_ALLOW_TORCH_FALLBACK", None)
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_IMPORT_WITHOUT_CUDA_OPS)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )

    assert result.returncode != 0
    assert "LMCACHE_ALLOW_TORCH_FALLBACK=1" in result.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_import_keeps_fallback_when_opted_in() -> None:
    """The opt-in env var restores the torch fallback for development."""
    env = os.environ.copy()
    env["LMCACHE_ALLOW_TORCH_FALLBACK"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_IMPORT_WITHOUT_CUDA_OPS)],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )

    assert result.returncode == 0, result.stderr
