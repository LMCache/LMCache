# SPDX-License-Identifier: Apache-2.0
"""Server startup requires the active device's native ops."""

# Standard
from typing import Literal
from unittest.mock import MagicMock
import sys

# Third Party
import pytest

# First Party
from lmcache.v1.common.errors import NativeOpsUnavailableError
from lmcache.v1.multiprocess.config import CoordinatorConfig, MPServerConfig
from lmcache.v1.multiprocess.engine_module import ModuleBuildContext
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer
from lmcache.v1.platform.devices.cuda.device_ops import CudaDeviceOps


def _build_ctx(
    mode: Literal["lmcache_driven", "engine_driven", "auto"],
) -> ModuleBuildContext:
    return ModuleBuildContext(
        MagicMock(), MPServerConfig(supported_transfer_mode=mode), CoordinatorConfig()
    )


def test_create_fails_when_cuda_ops_are_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing CUDA ops fail server startup instead of falling back."""
    monkeypatch.setitem(sys.modules, "lmcache.cuda_ops", None)
    monkeypatch.delenv("LMCACHE_ALLOW_TORCH_FALLBACK", raising=False)
    monkeypatch.setattr(lmcache_driven_transfer, "device_ops", CudaDeviceOps())

    with pytest.raises(NativeOpsUnavailableError, match="LMCache-driven"):
        lmcache_driven_transfer.LMCacheDrivenTransferModule.create(
            _build_ctx("lmcache_driven")
        )


def test_engine_driven_mode_does_not_require_native_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine-driven server path does not build the driven module."""

    class _FailDeviceOps:
        def require_native(self) -> None:
            raise AssertionError("require_native must not be called")

    monkeypatch.setattr(lmcache_driven_transfer, "device_ops", _FailDeviceOps())

    assert (
        lmcache_driven_transfer.LMCacheDrivenTransferModule.create(
            _build_ctx("engine_driven")
        )
        is None
    )
