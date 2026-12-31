# SPDX-License-Identifier: Apache-2.0
"""CUDA device ops binding and native-extension load behavior."""

# Standard
from types import ModuleType
import subprocess
import sys
import textwrap

# Third Party
import pytest
import torch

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


def test_missing_cuda_ops_keeps_baseline_working(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing extension leaves ensure_native on the working torch baseline."""
    monkeypatch.setitem(sys.modules, "lmcache.cuda_ops", None)

    ops = CudaDeviceOps()
    ops.ensure_native()

    assert ops.pinned_registration_span(4096) == 4096


@pytest.mark.parametrize(
    "error",
    [
        ImportError("undefined symbol: _broken_cuda_ops"),
        ModuleNotFoundError("No module named 'missing_dep'", name="missing_dep"),
    ],
)
def test_broken_cuda_ops_raises_import_error(
    monkeypatch: pytest.MonkeyPatch, error: ImportError
) -> None:
    """An installed extension that fails to load is not treated as missing."""

    class BrokenCudaOps:
        def find_spec(self, fullname: str, path: object = None, target: object = None):
            if fullname == "lmcache.cuda_ops":
                raise error
            return None

    monkeypatch.delitem(sys.modules, "lmcache.cuda_ops", raising=False)
    monkeypatch.setattr(sys, "meta_path", [BrokenCudaOps(), *sys.meta_path])

    with pytest.raises(ImportError, match="lmcache.cuda_ops failed to import") as info:
        CudaDeviceOps().ensure_native()

    message = str(info.value)
    assert str(error) in message
    assert f"torch {torch.__version__}" in message
    assert info.value.__cause__ is error


_IMPORT_WITHOUT_CUDA_OPS = """
import sys

sys.modules["lmcache.cuda_ops"] = None
import lmcache

from lmcache.v1.platform.devices.cuda.device_ops import CudaDeviceOps

assert isinstance(lmcache.device_ops, CudaDeviceOps), type(lmcache.device_ops)
assert lmcache.device_ops.pinned_registration_span(4096) == 4096
"""

_IMPORT_WITH_BROKEN_CUDA_OPS = """
import sys

class BrokenCudaOps:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "lmcache.cuda_ops":
            raise ImportError("undefined symbol: _broken_cuda_ops")
        return None

sys.meta_path.insert(0, BrokenCudaOps())
import lmcache
"""


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_import_without_cuda_ops_keeps_working() -> None:
    """The client wheel still exposes a CudaDeviceOps baseline on CUDA."""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_IMPORT_WITHOUT_CUDA_OPS)],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_import_with_broken_cuda_ops_fails() -> None:
    """Importing lmcache surfaces an installed extension's load error."""
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_IMPORT_WITH_BROKEN_CUDA_OPS)],
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert result.returncode != 0
    assert "lmcache.cuda_ops failed to import" in result.stderr
    assert "undefined symbol: _broken_cuda_ops" in result.stderr
