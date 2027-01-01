# SPDX-License-Identifier: Apache-2.0
"""A worker's ``auto`` transfer mode against what the server loaded."""

# Standard
from typing import Literal
from unittest.mock import MagicMock

# Third Party
import pytest

# First Party
from lmcache.v1.client import worker_transfer
from lmcache.v1.client.worker_transfer import (
    ENV_MP_TRANSFER_MODE,
    EngineDrivenTransferContext,
    LMCacheDrivenTransferContext,
    create_transfer_context,
)
from lmcache.v1.multiprocess import server
from lmcache.v1.multiprocess.config import CoordinatorConfig, MPServerConfig
from lmcache.v1.multiprocess.modules import management
from lmcache.v1.platform.devices.npu import NpuDeviceSpec


@pytest.mark.parametrize(
    ("server_device", "supported_transfer_mode", "expected"),
    [
        ("npu", "lmcache_driven", LMCacheDrivenTransferContext),
        ("npu", "auto", LMCacheDrivenTransferContext),
        ("npu", "engine_driven", EngineDrivenTransferContext),
        # A CPU-only server cannot open the worker's IPC handles (#4186).
        ("cpu", "auto", EngineDrivenTransferContext),
        ("cpu", "engine_driven", EngineDrivenTransferContext),
        # It loaded nothing else, so registration fails as it did before.
        ("cpu", "lmcache_driven", LMCacheDrivenTransferContext),
    ],
)
def test_auto_follows_what_the_server_loaded(
    stub_module_resources,
    monkeypatch: pytest.MonkeyPatch,
    server_device: str,
    supported_transfer_mode: Literal["lmcache_driven", "engine_driven", "auto"],
    expected: type,
) -> None:
    """An NPU worker on ``auto`` reads the answer of the real modules."""
    monkeypatch.delenv(ENV_MP_TRANSFER_MODE, raising=False)
    monkeypatch.setattr(management, "torch_device_type", server_device)
    config = MPServerConfig(
        worker_reap_timeout_seconds=0, supported_transfer_mode=supported_transfer_mode
    )
    modules = server._build_modules(MagicMock(), config, CoordinatorConfig())
    features = next(
        m for m in modules if isinstance(m, management.ManagementModule)
    ).get_experimental()

    device = MagicMock(type="npu")
    monkeypatch.setattr(worker_transfer, "get_device", lambda _t: device)
    monkeypatch.setattr(worker_transfer, "get_device_spec", lambda _t: NpuDeviceSpec())
    monkeypatch.setattr(worker_transfer, "_supports_async_primitives", lambda: False)
    # The NPU wrapper factory only loads on hosts with the NPU platform.
    monkeypatch.setattr(
        worker_transfer, "resolve_kv_wrapper_factory", lambda _t: lambda tensor: tensor
    )

    context = create_transfer_context(
        {"layer_0": MagicMock()},
        instance_id=1,
        req_client=MagicMock(),
        server_features=features,
    )

    assert isinstance(context, expected)
