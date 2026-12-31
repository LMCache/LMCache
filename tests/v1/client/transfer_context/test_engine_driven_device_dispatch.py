# SPDX-License-Identifier: Apache-2.0
"""Transfer dispatch follows paged KV devices rather than the global backend."""

# Standard
from unittest.mock import MagicMock
import ctypes
import mmap

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.client import worker_transfer
from lmcache.v1.client.transfer_context.base import (
    gather_paged_kv_to_cpu,
    scatter_cpu_to_paged_kv,
)
from lmcache.v1.common.kv_format.types import KVLayoutName
from lmcache.v1.platform import current_device_spec
import lmcache


def _assert_roundtrip(
    device: str, dtype: torch.dtype, output_kind: str = "allocated"
) -> None:
    """Check packing, scatter placement, and caller-owned output preservation."""
    source = {
        f"layer.{i}": (
            torch.arange(2 * 6 * 4 * 2 * 8).reshape(2, 6, 4, 2, 8) + i * 1024
        ).to(device=device, dtype=dtype)
        for i in range(2)
    }
    expected = torch.stack(
        [tensor[:, [1, 3]].reshape(2, 8, 16).cpu() for tensor in source.values()],
        dim=1,
    )
    out = None
    if output_kind != "allocated":
        buffer = torch.empty_like(expected)
        if output_kind == "shared":
            buffer.share_memory_()
        out = [buffer]

    chunks = gather_paged_kv_to_cpu(
        source, [1, 3], 2, layout_hints={"kv_layout": "NHD"}, out=out
    )
    if device == "cuda":
        lmcache.torch_dev.synchronize()
    assert len(chunks) == 1
    assert torch.equal(chunks[0], expected)
    if out is not None:
        assert chunks[0] is out[0]

    destination = {name: torch.zeros_like(tensor) for name, tensor in source.items()}
    scatter_cpu_to_paged_kv(
        destination, [2, 4], chunks, 2, layout_hints={"kv_layout": "NHD"}
    )
    if device == "cuda":
        lmcache.torch_dev.synchronize()
    for name, tensor in destination.items():
        assert torch.equal(tensor[:, [2, 4]], source[name][:, [1, 3]])
        assert torch.count_nonzero(tensor[:, [0, 1, 3, 5]]).item() == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("output_kind", ["allocated", "provided", "shared"])
def test_cpu_kv_ignores_process_global_ops(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, output_kind: str
) -> None:
    """CPU KV must round-trip even when the global transfer op rejects it.

    Args:
        monkeypatch: Pytest fixture for replacing the unrelated global backend.
        dtype: KV element type to preserve through the CPU fallback.
        output_kind: Allocate chunks or write into caller-owned ordinary/SHM data.
    """
    global_ops = MagicMock()
    global_ops.multi_layer_block_kv_transfer.side_effect = AssertionError(
        "CPU KV must not dispatch through process-global ops"
    )
    monkeypatch.setattr(lmcache, "device_ops", global_ops)
    _assert_roundtrip("cpu", dtype, output_kind)
    global_ops.multi_layer_block_kv_transfer.assert_not_called()
    assert lmcache.device_ops is global_ops


@pytest.mark.skipif(
    lmcache.torch_device_type != "cuda" or not lmcache.torch_dev.is_available(),
    reason="requires a CUDA device",
)
@pytest.mark.parametrize("gpu_first", [False, True])
@pytest.mark.parametrize("output_kind", ["allocated", "shared"])
def test_cpu_and_cuda_kv_can_share_one_process(
    gpu_first: bool, output_kind: str
) -> None:
    """CPU/CUDA alternation must preserve both backends' argument conventions.

    Args:
        gpu_first: Exercise native-first as well as CPU-first capability caching.
        output_kind: Allocate chunks or use unpinned shared-memory output buffers.
    """
    pytest.importorskip("lmcache.cuda_ops")
    devices = ("cuda", "cpu", "cuda") if gpu_first else ("cpu", "cuda", "cpu")
    for device in devices:
        _assert_roundtrip(device, torch.float16, output_kind)


@pytest.mark.skipif(
    lmcache.torch_device_type != "cuda" or not lmcache.torch_dev.is_available(),
    reason="requires a CUDA device",
)
def test_cuda_kv_roundtrips_through_registered_host_memory() -> None:
    """Gather/scatter must work on slot views of a ``pin_memory``-registered
    pool, as used by ``EngineDrivenContextShm``."""
    pytest.importorskip("lmcache.cuda_ops")
    source = {
        f"layer.{i}": (
            torch.arange(2 * 6 * 4 * 2 * 8).reshape(2, 6, 4, 2, 8) + i * 1024
        ).to(device="cuda", dtype=torch.float16)
        for i in range(2)
    }
    expected = torch.stack(
        [tensor[:, [1, 3]].reshape(2, 8, 16).cpu() for tensor in source.values()],
        dim=1,
    )
    slot_offset = mmap.PAGESIZE + 256
    pool_size = slot_offset + expected.numel() * expected.element_size()
    pool = mmap.mmap(-1, pool_size)
    pool_ptr = ctypes.addressof(ctypes.c_char.from_buffer(pool))
    assert current_device_spec.pin_memory(pool_ptr, pool_size)
    try:
        slot = torch.frombuffer(
            pool, dtype=expected.dtype, count=expected.numel(), offset=slot_offset
        ).view(expected.shape)
        assert slot.is_pinned()

        chunks = gather_paged_kv_to_cpu(
            source, [1, 3], 2, layout_hints={"kv_layout": "NHD"}, out=[slot]
        )
        lmcache.torch_dev.synchronize()
        assert chunks[0] is slot
        assert torch.equal(slot, expected)

        destination = {name: torch.zeros_like(t) for name, t in source.items()}
        scatter_cpu_to_paged_kv(
            destination, [2, 4], [slot], 2, layout_hints={"kv_layout": "NHD"}
        )
        lmcache.torch_dev.synchronize()
        for name, tensor in destination.items():
            assert torch.equal(tensor[:, [2, 4]], source[name][:, [1, 3]])
            assert torch.count_nonzero(tensor[:, [0, 1, 3, 5]]).item() == 0
    finally:
        current_device_spec.unpin_memory(pool_ptr)


def test_cpu_context_never_synchronizes_accelerator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CPU STORE/RETRIEVE preserves KV without touching a global accelerator."""
    global_sync = MagicMock(side_effect=AssertionError("unexpected accelerator sync"))
    monkeypatch.setattr(worker_transfer.torch_dev, "synchronize", global_sync)
    transport = MagicMock()
    monkeypatch.setattr(
        worker_transfer, "create_engine_driven_context", lambda *a, **kw: transport
    )
    kv = {"layer_0": torch.arange(512).reshape(2, 4, 4, 2, 8).float()}
    expected = kv["layer_0"].clone()
    ctx = worker_transfer.EngineDrivenTransferContext(1, MagicMock())
    ctx.register(kv, "test", 1, 4, 1.0, layout_hints={"kv_layout": "NHD"})
    transport.prepare_store.return_value = None
    transport.commit_store.return_value = True
    try:
        assert ctx.submit_store("req", "key", kv, [[0, 1, 2, 3]], None, 4).result()
        chunks = transport.commit_store.call_args.args[2]
        transport.prepare_retrieve.return_value = chunks
        kv["layer_0"].zero_()
        assert ctx.submit_retrieve("req", "key", kv, [[0, 1, 2, 3]], None, 4).result()
        assert torch.equal(kv["layer_0"], expected)
        global_sync.assert_not_called()
    finally:
        ctx.close()


@pytest.mark.parametrize(
    "source_layout,target_layout", [("HND", "NHD"), ("NHD", "HND")]
)
@pytest.mark.parametrize("hnd_device", ["cpu", "cuda"])
def test_split_kv_reuse_across_layouts(
    source_layout: KVLayoutName, target_layout: KVLayoutName, hnd_device: str
) -> None:
    """Reuse split HND KV with stacked NHD through canonical MP chunks."""
    if hnd_device == "cuda":
        if lmcache.torch_device_type != "cuda" or not lmcache.torch_dev.is_available():
            pytest.skip("requires a CUDA device")
        pytest.importorskip("lmcache.cuda_ops")

    # Canonical logical view is [K/V, block, token, head, channel].
    layers = {
        f"layer.{layer}": (
            torch.arange(2 * 6 * 4 * 3 * 8, dtype=torch.float32).reshape(2, 6, 4, 3, 8)
            + layer * 2048
            + 1
        )
        for layer in range(2)
    }
    source = (
        {
            name: (
                kv[0].transpose(1, 2).contiguous().to(hnd_device),
                kv[1].transpose(1, 2).contiguous().to(hnd_device),
            )
            for name, kv in layers.items()
        }
        if source_layout == "HND"
        else layers
    )
    destination = (
        {
            name: (
                torch.zeros((6, 3, 4, 8), device=hnd_device),
                torch.zeros((6, 3, 4, 8), device=hnd_device),
            )
            for name in layers
        }
        if target_layout == "HND"
        else {name: torch.zeros_like(kv) for name, kv in layers.items()}
    )

    chunks = gather_paged_kv_to_cpu(
        source, [5, 1, 4, 2], 2, layout_hints={"kv_layout": source_layout}
    )
    if hnd_device == "cuda":
        lmcache.torch_dev.synchronize()
    assert [chunk.shape for chunk in chunks] == [(2, 2, 8, 24)] * 2
    scatter_cpu_to_paged_kv(
        destination,
        [1, 5, 0, 3],
        chunks,
        2,
        layout_hints={"kv_layout": target_layout},
        skip_first_n_tokens=4,
    )
    if hnd_device == "cuda":
        lmcache.torch_dev.synchronize()
    for name, output in destination.items():
        expected = torch.zeros_like(layers[name])
        expected[:, [5, 0, 3]] = layers[name][:, [1, 4, 2]]
        if isinstance(output, tuple):
            output = torch.stack([plane.transpose(1, 2).cpu() for plane in output])
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
