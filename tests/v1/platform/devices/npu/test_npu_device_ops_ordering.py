# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for NPU native binding, block-transfer dispatch, and ordering."""

# Standard
from collections.abc import Sequence
from types import ModuleType, SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, Mock
import importlib.abc
import sys

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.kv_format.types import DiscoverableKVCache
from lmcache.v1.common.utils import make_page_buffer_shape_desc
from lmcache.v1.platform.devices.npu import device_ops as npu_device_ops_module
from lmcache.v1.platform.devices.npu.device_ops import NpuDeviceOps
import lmcache.lmcache_native as lmcache_native


def _unexpected_block_kernel(*_args: object) -> None:
    raise AssertionError("block kernel must not run in this test")


def _install_fake_npu_ops(monkeypatch: pytest.MonkeyPatch, **symbols: object) -> None:
    """Bind ``NpuDeviceOps`` against a fake ``lmcache.npu_ops``.

    The ``lmcache_ascend`` plugin is marked absent: importing the real one
    applies its patches, which these binding tests are not about.
    """
    symbols.setdefault("multi_layer_block_kv_transfer", _unexpected_block_kernel)
    fake_npu_ops = ModuleType("lmcache.npu_ops")
    for name, value in symbols.items():
        setattr(fake_npu_ops, name, value)
    monkeypatch.setitem(sys.modules, "lmcache.npu_ops", fake_npu_ops)
    # ``import lmcache.npu_ops as x`` reads the parent attribute, which the
    # real extension sets when it is imported. Point it at the fake too.
    monkeypatch.setattr(sys.modules["lmcache"], "npu_ops", fake_npu_ops, raising=False)
    monkeypatch.setitem(sys.modules, "lmcache_ascend", None)


def test_record_completion_syncs_stream_before_enqueue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops = NpuDeviceOps()
    ops.drain_recorded_completions()  # isolate the shared fallback buffer
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(
        npu_device_ops_module,
        "_synchronize_npu_stream_pointer",
        lambda ptr: calls.append(("sync", ptr)),
    )

    ops.record_completion_on_stream(0xABCD, "finish_write", b"payload")

    assert calls == [("sync", 0xABCD)]
    assert ops.drain_recorded_completions() == [("finish_write", b"payload")]


def test_record_event_syncs_stream_before_enqueue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ops = NpuDeviceOps()
    ops.drain_recorded_events()
    calls: list[tuple[str, int]] = []
    monkeypatch.setattr(
        npu_device_ops_module,
        "_synchronize_npu_stream_pointer",
        lambda ptr: calls.append(("sync", ptr)),
    )

    ops.record_event_on_stream(
        0xBEEF, "mp.store.start", "session", {"device": "npu"}, {"engine_id": 1}
    )

    assert calls == [("sync", 0xBEEF)]
    events = ops.drain_recorded_events()
    assert len(events) == 1
    event_type, session_id, _timestamp, string_metadata, int_metadata = events[0]
    assert event_type == "mp.store.start"
    assert session_id == "session"
    assert string_metadata == {"device": "npu"}
    assert int_metadata == {"engine_id": 1}


def test_sync_helper_raises_on_acl_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FailingRt:
        @staticmethod
        def synchronize_stream(ptr: int) -> int:
            return 507899

    fake_acl = ModuleType("acl")
    fake_acl.rt = _FailingRt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "acl", fake_acl)
    with pytest.raises(RuntimeError, match="507899"):
        npu_device_ops_module._synchronize_npu_stream_pointer(7)


def test_ensure_native_binds_native_ops_and_types(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind native ops while preserving Python-owned Host allocation methods."""

    def _native_recorder(stream_ptr: int, kind: str, payload: bytes) -> None:
        pass

    class _NativeBatchStep:
        pass

    _install_fake_npu_ops(
        monkeypatch,
        record_completion_on_stream=_native_recorder,
        BatchStep=_NativeBatchStep,
        alloc_pinned_ptr=Mock(name="legacy_alloc_pinned_ptr"),
        free_pinned_ptr=Mock(name="legacy_free_pinned_ptr"),
    )

    ops = NpuDeviceOps()
    alloc_host = ops.alloc_pinned_ptr
    free_host = ops.free_pinned_ptr
    ops.ensure_native()
    assert ops.record_completion_on_stream is _native_recorder
    assert ops.BatchStep is _NativeBatchStep
    assert ops.alloc_pinned_ptr == alloc_host
    assert ops.free_pinned_ptr == free_host


def test_ensure_native_raises_without_npu_ops(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing lmcache.npu_ops must fail fast, not soft-fall back.

    The torch baseline reconstructs pointer-mode staging buffers as CPU
    tensors, which would silently transfer in the wrong address space on
    NPU.
    """
    monkeypatch.setitem(sys.modules, "lmcache_ascend", None)
    monkeypatch.setitem(sys.modules, "lmcache.npu_ops", None)
    ops = NpuDeviceOps()
    with pytest.raises(ImportError, match="lmcache.npu_ops"):
        ops.ensure_native()


def test_ensure_native_raises_when_plugin_fails_to_import(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An installed plugin that fails to import is an error, not a no-op.

    Its hardware-specific patches would otherwise be missing without any
    indication. The error names the plugin; the plugin's own missing
    dependency stays on the chain as the cause.
    """

    class _BrokenPluginFinder(importlib.abc.MetaPathFinder):
        def find_spec(
            self,
            fullname: str,
            path: Sequence[str] | None,
            target: ModuleType | None = None,
        ) -> None:
            if fullname == "lmcache_ascend":
                raise ModuleNotFoundError("No module named 'dep'", name="dep")
            return None

    monkeypatch.delitem(sys.modules, "lmcache_ascend", raising=False)
    monkeypatch.setattr(sys, "meta_path", [_BrokenPluginFinder(), *sys.meta_path])
    ops = NpuDeviceOps()
    with pytest.raises(ImportError, match="lmcache_ascend plugin") as excinfo:
        ops.ensure_native()
    assert isinstance(excinfo.value.__cause__, ModuleNotFoundError)
    assert excinfo.value.__cause__.name == "dep"


def _bound_ops(monkeypatch: pytest.MonkeyPatch, kernel: object) -> NpuDeviceOps:
    _install_fake_npu_ops(monkeypatch, multi_layer_block_kv_transfer=kernel)
    ops = NpuDeviceOps()
    ops.ensure_native()
    return ops


def _pinned_chunk(address: int) -> torch.Tensor:
    """Pinned host-chunk stand-in; real pinning needs an accelerator."""
    chunk = MagicMock(spec=torch.Tensor)
    chunk.is_pinned.return_value = True
    chunk.data_ptr.return_value = address
    return cast(torch.Tensor, chunk)


@pytest.mark.parametrize(
    ("fmt", "layer_shape", "chunk_shape", "block_axis"),
    [
        (lmcache_native.EngineKVFormat.NL_X_NB_BS_HS, (4, 4, 16), (2, 8, 16), 0),
        (
            lmcache_native.EngineKVFormat.NL_X_TWO_NB_NH_BS_HS,
            (2, 4, 2, 4, 8),
            (2, 2, 8, 16),
            1,
        ),
    ],
    ids=["mla", "hnd_two_major"],
)
def test_block_transfer_unsupported_format_tensor_mode_uses_torch_fallback(
    monkeypatch: pytest.MonkeyPatch,
    fmt: lmcache_native.EngineKVFormat,
    layer_shape: tuple[int, ...],
    chunk_shape: tuple[int, ...],
    block_axis: int,
) -> None:
    """Formats outside the Ascend kernel copy through the torch baseline."""
    ops = _bound_ops(monkeypatch, _unexpected_block_kernel)
    numel = 1
    for dim in layer_shape:
        numel *= dim
    source = [
        torch.arange(numel, dtype=torch.float32).reshape(layer_shape) + i
        for i in range(2)
    ]
    dest = [torch.zeros_like(layer) for layer in source]
    desc = make_page_buffer_shape_desc(
        cast("DiscoverableKVCache", source),
        fmt,
        layer_idx=0,
        num_layers_in_group=2,
        num_blocks=4,
        block_size=4,
    )
    chunk = torch.empty(chunk_shape)

    ops.multi_layer_block_kv_transfer(
        source,
        [chunk],
        [0, 1],
        "cpu",
        lmcache_native.TransferDirection.D2H,
        desc,
        8,
        fmt,
        0,
    )
    ops.multi_layer_block_kv_transfer(
        dest,
        [chunk],
        [0, 1],
        "cpu",
        lmcache_native.TransferDirection.H2D,
        desc,
        8,
        fmt,
        0,
    )

    for src, got in zip(source, dest, strict=True):
        assert torch.equal(
            src.narrow(block_axis, 0, 2),
            got.narrow(block_axis, 0, 2),
        )
        assert torch.equal(
            got.narrow(block_axis, 2, 2),
            torch.zeros_like(got.narrow(block_axis, 2, 2)),
        )


@pytest.mark.parametrize(
    ("fmt", "paged"),
    [
        (
            lmcache_native.EngineKVFormat.NL_X_NB_TWO_BS_NH_HS,
            [torch.zeros(4, 2, 4, 2, 8)],
        ),
        (lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS, [torch.zeros(4, 4, 2, 8)]),
        (
            lmcache_native.EngineKVFormat.NL_X_TWO_X_NB_BS_NH_HS,
            [(torch.zeros(4, 4, 2, 8), torch.zeros(4, 4, 2, 8))],
        ),
        (
            lmcache_native.EngineKVFormat.NL_X_NP_X_NB_BS_ONE_HS,
            [(torch.zeros(4, 4, 1, 16), torch.zeros(4, 4, 1, 8))],
        ),
    ],
    ids=["nb_two", "fused_nhd", "kv_tuple", "mla_tuple"],
)
def test_block_transfer_supported_format_uses_native_kernel(
    monkeypatch: pytest.MonkeyPatch,
    fmt: lmcache_native.EngineKVFormat,
    paged: list[object],
) -> None:
    """Every native Ascend format stays on the compiled kernel in tensor mode."""
    calls: list[tuple[object, ...]] = []

    def spy(*args: object) -> None:
        calls.append(args)

    ops = _bound_ops(monkeypatch, spy)
    desc = make_page_buffer_shape_desc(
        cast("DiscoverableKVCache", paged),
        fmt,
        layer_idx=0,
        num_layers_in_group=1,
        num_blocks=4,
        block_size=4,
    )
    ops.multi_layer_block_kv_transfer(
        paged,
        [_pinned_chunk(0x1000)],
        [0, 1],
        "cpu",
        lmcache_native.TransferDirection.D2H,
        desc,
        8,
        fmt,
        0,
    )
    assert len(calls) == 1


def test_block_transfer_pointer_mode_never_falls_back_on_unsupported_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pointer operands for an unsupported format still enter the native kernel."""
    calls: list[tuple[object, ...]] = []

    def spy(*args: object) -> None:
        calls.append(args)
        raise RuntimeError("native kernel")

    ops = _bound_ops(monkeypatch, spy)
    fmt = lmcache_native.EngineKVFormat.NL_X_NB_BS_HS
    layer = torch.zeros(4, 4, 16)
    desc = make_page_buffer_shape_desc(
        [layer],
        fmt,
        layer_idx=0,
        num_layers_in_group=1,
        num_blocks=4,
        block_size=4,
    )
    table = torch.tensor([layer.data_ptr()], dtype=torch.int64)
    with pytest.raises(RuntimeError, match="native kernel"):
        ops.multi_layer_block_kv_transfer(
            table,
            [0x1000],
            [0],
            "cpu",
            lmcache_native.TransferDirection.D2H,
            desc,
            4,
            fmt,
            0,
        )
    assert len(calls) == 1


def test_host_allocation_initializes_runtime_on_demand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Binding stays lazy; allocation initializes runtime before native use."""
    calls: list[tuple[object, ...]] = []

    def initialize() -> None:
        calls.append(("init",))

    def allocate(size: int) -> tuple[int, int]:
        calls.append(("allocate", size))
        return 0x1000, 0

    monkeypatch.setattr(torch, "npu", SimpleNamespace(init=initialize), raising=False)
    _install_fake_npu_ops(monkeypatch)
    rt = SimpleNamespace(malloc_host=allocate, free_host=Mock())
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=rt))
    ops = NpuDeviceOps()
    ops.ensure_native()
    assert calls == []
    assert ops.alloc_pinned_ptr(512 * 1024 * 1024, 7) == 0x1000
    assert calls == [("init",), ("allocate", 512 * 1024 * 1024)]


def test_runtime_initialization_failure_prevents_allocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Propagate initialization failure without attempting native allocation."""
    error = RuntimeError("NPU initialization failed")
    initialize = Mock(side_effect=error)
    allocate = Mock(return_value=0x1000)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(init=initialize), raising=False)
    _install_fake_npu_ops(monkeypatch)
    rt = SimpleNamespace(malloc_host=allocate, free_host=Mock())
    monkeypatch.setitem(sys.modules, "acl", SimpleNamespace(rt=rt))
    ops = NpuDeviceOps()
    ops.ensure_native()
    with pytest.raises(RuntimeError) as caught:
        ops.alloc_pinned_ptr(512 * 1024 * 1024, 0)
    assert caught.value is error
    allocate.assert_not_called()
