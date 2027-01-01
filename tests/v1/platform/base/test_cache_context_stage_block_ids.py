# SPDX-License-Identifier: Apache-2.0
"""Unit tests for dynamic growth in ``BaseCacheContext.stage_block_ids``."""

# Standard
from typing import Any

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.platform.base import cache_context as cache_context_mod
from lmcache.v1.platform.base.cache_context import BaseCacheContext


class _MinimalCacheContext(BaseCacheContext):
    """Minimal concrete cache context for testing ``stage_block_ids``."""

    device_type = "cpu"

    def __init__(self, initial_capacity: int, stream: Any = None) -> None:
        self._stream = stream
        super().__init__(
            kv_caches=[],
            device=torch.device("cpu"),
            num_layers=1,
            kv_layer_groups_manager=None,  # type: ignore[arg-type]
            block_ids_buffer=torch.empty(initial_capacity, dtype=torch.long),
            lmcache_tokens_per_chunk=256,
        )

    @property
    def stream(self) -> Any:
        return self._stream

    @property
    def cupy_stream(self) -> Any:
        return self._stream

    @property
    def max_batch_size(self) -> int:
        return 1

    def close(self) -> None:
        return None

    def get_kernel_group_kv_pointers(self, kernel_group_idx: int) -> torch.Tensor:
        return torch.empty(0, dtype=torch.long)

    def get_temp_kernel_group_buffer(
        self, batch_idx: int, kernel_group_idx: int
    ) -> torch.Tensor:
        return torch.empty(0, dtype=torch.uint8)

    def get_temp_object_group_buffer(
        self, batch_idx: int, object_group_idx: int
    ) -> torch.Tensor:
        return torch.empty(0, dtype=torch.uint8)

    def get_temp_staging_buffer(self, num_bytes: int) -> torch.Tensor | None:
        return None

    def get_kernel_group_shape_dtype(
        self, num_tokens: int, kernel_group_idx: int
    ) -> tuple[torch.Size, torch.dtype]:
        return (torch.Size([]), torch.float16)

    def cache_size_per_token(self) -> int:
        return 0


def test_stage_block_ids_reuses_buffer_within_capacity() -> None:
    """Calls fitting in the current buffer keep the same backing storage."""
    ctx = _MinimalCacheContext(initial_capacity=8)
    first = ctx.stage_block_ids([[1, 2], [], [3, 4, 5]])
    second = ctx.stage_block_ids([[10, 20, 30, 40], [50, 60, 70, 80]])

    assert [t.tolist() for t in first] == [[10, 20], [], [30, 40, 50]]
    assert [t.tolist() for t in second] == [[10, 20, 30, 40], [50, 60, 70, 80]]
    assert first[0].untyped_storage().data_ptr() == (
        second[0].untyped_storage().data_ptr()
    )
    assert second[0].dtype == torch.long
    assert second[0].device == torch.device("cpu")


def test_stage_block_ids_grows_buffer_on_overflow() -> None:
    """Overflowing the buffer doubles capacity and returns correct views."""
    ctx = _MinimalCacheContext(initial_capacity=4)
    initial = ctx.stage_block_ids([[0, 1, 2, 3]])
    initial_ptr = initial[0].untyped_storage().data_ptr()

    grown = ctx.stage_block_ids([[10, 11, 12], [20, 21, 22, 23]])
    assert [t.tolist() for t in grown] == [[10, 11, 12], [20, 21, 22, 23]]
    assert grown[0].untyped_storage().data_ptr() != initial_ptr
    assert grown[0].untyped_storage().nbytes() == 8 * grown[0].element_size()
    assert grown[0].dtype == torch.long
    assert grown[0].device == torch.device("cpu")
    assert grown[1].storage_offset() == 3

    reused = ctx.stage_block_ids([list(range(8))])
    assert reused[0].tolist() == list(range(8))
    assert reused[0].untyped_storage().data_ptr() == (
        grown[0].untyped_storage().data_ptr()
    )


def test_stage_block_ids_grows_from_zero_and_exact_large_request() -> None:
    """A jump larger than 2x allocates the requested size without overshooting."""
    ctx = _MinimalCacheContext(initial_capacity=0)
    first = ctx.stage_block_ids([list(range(10))])
    assert first[0].tolist() == list(range(10))
    assert first[0].untyped_storage().nbytes() == 10 * first[0].element_size()

    second = ctx.stage_block_ids([list(range(50))])
    assert second[0].tolist() == list(range(50))
    assert second[0].untyped_storage().nbytes() == 50 * second[0].element_size()


def test_stage_block_ids_handles_long_request_over_1m_entries() -> None:
    """A request matching issue #7889 (3713 * 290 = 1,076,770) stages cleanly."""
    ctx = _MinimalCacheContext(initial_capacity=1 << 20)
    group_a = list(range(538_385))
    group_b = list(range(538_385, 1_076_770))

    staged = ctx.stage_block_ids([group_a, group_b])
    assert len(staged) == 2
    assert staged[0].numel() == 538_385
    assert staged[1].numel() == 538_385
    assert staged[0][0].item() == 0
    assert staged[0][-1].item() == 538_384
    assert staged[1][0].item() == 538_385
    assert staged[1][-1].item() == 1_076_769
    assert staged[0].untyped_storage().nbytes() == (1 << 21) * staged[0].element_size()


def test_stage_block_ids_default_non_cpu_growth_synchronizes_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Base non-CPU growth syncs streams instead of requiring record_stream."""
    synced: list[str] = []

    class _FakeStream:
        def __init__(self, label: str) -> None:
            self.label = label

        def synchronize(self) -> None:
            synced.append(self.label)

    class _FakeNonCpuBuffer:
        shape = torch.Size([4])
        dtype = torch.long
        device = torch.device("xpu", 0)

        def record_stream(self, _stream: object) -> None:
            raise AssertionError("base fallback must not call record_stream")

    transfer_stream = _FakeStream("transfer")
    current_stream = _FakeStream("current")
    allocated: list[tuple[int, torch.dtype, torch.device]] = []

    # First Party
    import lmcache

    real_empty = torch.empty

    def _fake_empty(
        size: int, *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        allocated.append((size, dtype, device))
        return real_empty(size, dtype=dtype, device="cpu")

    ctx = _MinimalCacheContext(initial_capacity=1, stream=transfer_stream)
    fake_old = _FakeNonCpuBuffer()
    ctx.block_ids_buffer_ = fake_old  # type: ignore[assignment]

    monkeypatch.setattr(cache_context_mod.torch, "empty", _fake_empty)
    monkeypatch.setattr(
        lmcache.torch_dev, "current_stream", lambda _device: current_stream
    )

    staged = ctx.stage_block_ids([[1, 2, 3, 4, 5]])
    assert staged[0].tolist() == [1, 2, 3, 4, 5]
    assert allocated == [(8, torch.long, torch.device("xpu", 0))]
    assert synced == ["transfer", "current"]


def test_cuda_retire_block_ids_buffer_records_transfer_and_current_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CUDA cache context keeps replaced buffers alive with record_stream."""
    # Standard
    from types import SimpleNamespace

    # First Party
    import lmcache.v1.platform.devices.cuda.cache_context as cuda_ctx_mod

    recorded: list[object] = []

    class _FakeCudaBuffer:
        device = torch.device("cuda", 0)

        def record_stream(self, stream: object) -> None:
            recorded.append(stream)

    transfer_stream = object()
    current_stream = object()
    monkeypatch.setattr(
        cuda_ctx_mod.torch_dev, "current_stream", lambda _device: current_stream
    )

    fake_ctx = SimpleNamespace(stream=transfer_stream)
    cuda_ctx_mod.GPUCacheContext._retire_block_ids_buffer(
        fake_ctx,  # type: ignore[arg-type]
        _FakeCudaBuffer(),  # type: ignore[arg-type]
    )
    assert recorded == [transfer_stream, current_stream]


def test_stage_block_ids_preserves_buffer_when_growth_allocation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An allocation error during growth leaves the existing buffer intact."""
    ctx = _MinimalCacheContext(initial_capacity=4)
    old_buffer = ctx.block_ids_buffer_
    old_buffer.copy_(torch.tensor([7, 8, 9, 10], dtype=torch.long))

    def _fail_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("simulated OOM")

    monkeypatch.setattr(cache_context_mod.torch, "empty", _fail_empty)

    with pytest.raises(RuntimeError, match="simulated OOM"):
        ctx.stage_block_ids([[1, 2, 3, 4, 5]])

    assert ctx.block_ids_buffer_ is old_buffer
    assert ctx.block_ids_buffer_.tolist() == [7, 8, 9, 10]


def test_stage_block_ids_skips_retire_when_growth_allocation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An allocation failure on a non-CPU buffer must not retire the old buffer."""
    retired: list[object] = []

    class _FakeNonCpuBuffer:
        shape = torch.Size([4])
        dtype = torch.long
        device = torch.device("cuda", 0)

    ctx = _MinimalCacheContext(initial_capacity=1, stream=object())
    fake_old = _FakeNonCpuBuffer()
    ctx.block_ids_buffer_ = fake_old  # type: ignore[assignment]

    def _fail_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError("simulated OOM")

    monkeypatch.setattr(cache_context_mod.torch, "empty", _fail_empty)
    monkeypatch.setattr(ctx, "_retire_block_ids_buffer", retired.append)

    with pytest.raises(RuntimeError, match="simulated OOM"):
        ctx.stage_block_ids([[1, 2, 3, 4, 5]])

    assert ctx.block_ids_buffer_ is fake_old
    assert retired == []
