# SPDX-License-Identifier: Apache-2.0
"""MUSA device ops overrides and native dispatch."""

# Standard
from typing import Any

# Third Party
import pytest

# First Party
from lmcache.lmcache_native import EngineKVFormat, TransferDirection
from lmcache.v1.common.ops_types import PageBufferShapeDesc
from lmcache.v1.platform.base.device_ops import DeviceOps
from tests.v1.platform.base.test_device_ops import _OP_NAMES


@pytest.mark.musa
def test_musa_overrides_transfer_and_stream_ordering_ops() -> None:
    """MusaDeviceOps owns transfer, codec and stream-ordering adaptation."""
    musa_mod = pytest.importorskip(
        "lmcache.v1.platform.devices.musa.device_ops",
        reason="musa platform package unavailable",
    )
    overridden = [
        name
        for name in _OP_NAMES
        if getattr(musa_mod.MusaDeviceOps, name) is not getattr(DeviceOps, name)
    ]
    assert overridden == [
        "calculate_cdf",
        "decode_fast_new",
        "decode_fast_prefsum",
        "encode_fast_new",
        "lmcache_memcpy_async",
        "multi_layer_block_kv_transfer",
        "record_completion_on_stream",
        "record_event_on_stream",
        "tensor_from_ptr",
    ]


@pytest.mark.musa
def test_musa_override_dispatches_native_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Calling multi_layer_block_kv_transfer on a MusaDeviceOps instance
    dispatches via the native MUSA path when inputs are tensor-backed."""
    # Third Party
    import torch

    musa_mod = pytest.importorskip(
        "lmcache.v1.platform.devices.musa.device_ops",
        reason="musa platform package unavailable",
    )
    native_mod = pytest.importorskip(
        "lmcache.v1.platform.devices.musa.native_kv_transfer",
        reason="musa native_kv_transfer unavailable",
    )

    captured: dict[str, Any] = {}

    def _fake_native(**kwargs: Any) -> bool:
        captured.update(kwargs)
        return True

    monkeypatch.setattr(
        native_mod,
        "try_native_multi_layer_block_kv_transfer",
        _fake_native,
    )

    paged = [torch.zeros(4, 4, 16) for _ in range(2)]
    objects = [torch.zeros(2, 8, 16)]

    shape_desc = PageBufferShapeDesc()
    shape_desc.nl = 2
    shape_desc.nb = 1
    shape_desc.bs = 4
    shape_desc.nh = 4
    shape_desc.hs = 16
    shape_desc.kv_size = 2
    shape_desc.element_size = torch.empty((), dtype=torch.float32).element_size()

    # Call through a fresh instance (regular OO polymorphism).
    musa_mod.MusaDeviceOps().multi_layer_block_kv_transfer(
        paged,
        objects,
        [0, 1],
        "musa",
        TransferDirection.D2H,
        shape_desc,
        8,
        EngineKVFormat.NL_X_NB_BS_HS,
        0,
    )

    assert captured, "native path was not invoked"
    assert captured["direction"] == TransferDirection.D2H
