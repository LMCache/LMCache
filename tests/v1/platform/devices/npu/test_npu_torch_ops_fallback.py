# SPDX-License-Identifier: Apache-2.0
"""NPU-gated tests for torch-fallback pointer views and memcpy.

``_tensor_from_ptr`` must reconstruct a non-owning view over an Ascend NPU
device pointer so the fallback ``multi_layer_block_kv_transfer`` path can
serve NPU paged buffers. Pointer-mode ``lmcache_memcpy_async`` copies via
those views, not libcudart. These tests need real Ascend hardware and skip
cleanly everywhere else.
"""

# Standard
import sys

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.utils import make_page_buffer_shape_desc
from lmcache.v1.platform import synchronize_device, torch_ops
from lmcache.v1.platform.devices.npu.device_ops import NpuDeviceOps
import lmcache.lmcache_native as lmcache_native

pytestmark = pytest.mark.npu

requires_npu = pytest.mark.skipif(
    not (hasattr(torch, "npu") and torch.npu.is_available()),
    reason="Ascend NPU hardware is required",
)


@requires_npu
def test_tensor_from_ptr_npu_pointer_view() -> None:
    """A raw NPU pointer round-trips into an aliasing tensor view."""
    # Third Party
    import torch_npu  # noqa: F401

    original = torch.arange(24, dtype=torch.float32, device="npu").reshape(4, 6)
    view = torch_ops._tensor_from_ptr(
        original.data_ptr(), original.shape, original.dtype, original.device
    )

    assert view.data_ptr() == original.data_ptr()
    assert view.shape == original.shape
    assert view.dtype == original.dtype
    assert view.device.type == "npu"

    # The view must alias the original buffer, not copy it: a mutation
    # through the view has to be observed by the caller's tensor.
    view.fill_(7.0)
    assert torch.equal(original, torch.full_like(original, 7.0))


@requires_npu
def test_pointer_mode_memcpy_roundtrip_on_device() -> None:
    """lmcache_memcpy_async pointer mode copies via tensor views, not CUDA."""
    ops = NpuDeviceOps()
    device = torch.device("npu:0")
    # int32: aclnnArange does not implement uint8 on this CANN build.
    src = torch.arange(64, dtype=torch.int32, device=device)
    host = torch.zeros(64, dtype=torch.int32, pin_memory=True)
    ops.lmcache_memcpy_async(
        host.data_ptr(),
        src.data_ptr(),
        256,
        lmcache_native.TransferDirection.D2H,
        0,
        1,
    )
    torch.npu.current_stream().synchronize()
    assert torch.equal(host, src.cpu())

    mutated = torch.full((64,), 7, dtype=torch.int32)
    ops.lmcache_memcpy_async(
        src.data_ptr(),
        mutated.data_ptr(),
        256,
        lmcache_native.TransferDirection.H2D,
        0,
        1,
    )
    torch.npu.current_stream().synchronize()
    assert torch.equal(src.cpu(), mutated)


def _bound_npu_ops(monkeypatch: pytest.MonkeyPatch) -> NpuDeviceOps:
    """Bind the in-tree ``lmcache.npu_ops`` without loading the external plugin."""
    pytest.importorskip("lmcache.npu_ops")
    monkeypatch.setitem(sys.modules, "lmcache_ascend", None)
    ops = NpuDeviceOps()
    ops.ensure_native()
    return ops


@requires_npu
def test_bound_ops_unsupported_format_tensor_roundtrip_on_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tensor-mode transfers for non-native formats round-trip on NPU."""
    ops = _bound_npu_ops(monkeypatch)
    device = torch.device("npu:0")
    fmt = lmcache_native.EngineKVFormat.NL_X_NB_BS_HS
    nl, nb, bs, hs = 2, 4, 4, 16
    source = [
        (torch.arange(nb * bs * hs, dtype=torch.float32) + i)
        .reshape(nb, bs, hs)
        .to(device)
        for i in range(nl)
    ]
    dest = [torch.zeros_like(layer) for layer in source]
    desc = make_page_buffer_shape_desc(
        source, fmt, layer_idx=0, num_layers_in_group=nl, num_blocks=nb, block_size=bs
    )
    chunk_tokens = bs * 2
    chunk = torch.empty(nl, chunk_tokens, hs)

    ops.multi_layer_block_kv_transfer(
        source,
        [chunk],
        [0, 1],
        device,
        lmcache_native.TransferDirection.D2H,
        desc,
        chunk_tokens,
        fmt,
        0,
    )
    ops.multi_layer_block_kv_transfer(
        dest,
        [chunk],
        [0, 1],
        device,
        lmcache_native.TransferDirection.H2D,
        desc,
        chunk_tokens,
        fmt,
        0,
    )
    synchronize_device(device)
    for src, got in zip(source, dest, strict=True):
        assert torch.equal(src[:2].cpu(), got[:2].cpu())
        assert torch.equal(got[2:].cpu(), torch.zeros_like(got[2:].cpu()))


@requires_npu
def test_bound_ops_unsupported_format_pointer_mode_hits_kernel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pointer-mode calls for non-native formats still fail in the native kernel."""
    ops = _bound_npu_ops(monkeypatch)
    device = torch.device("npu:0")
    fmt = lmcache_native.EngineKVFormat.NL_X_NB_BS_HS
    layer = torch.zeros(4, 4, 16, dtype=torch.float32, device=device)
    desc = make_page_buffer_shape_desc(
        [layer], fmt, layer_idx=0, num_layers_in_group=1, num_blocks=4, block_size=4
    )
    table = torch.tensor([layer.data_ptr()], dtype=torch.int64, device=device)
    staging = torch.empty(1, 8, 16, dtype=torch.float32, device=device)
    block_ids = torch.tensor([0, 1], dtype=torch.int64, device=device)

    with pytest.raises(RuntimeError, match="currently supports"):
        ops.multi_layer_block_kv_transfer(
            table,
            [int(staging.data_ptr())],
            block_ids,
            device,
            lmcache_native.TransferDirection.D2H,
            desc,
            8,
            fmt,
            0,
        )
