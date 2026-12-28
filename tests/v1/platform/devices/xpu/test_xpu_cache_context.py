# SPDX-License-Identifier: Apache-2.0
"""Tests for the XPU cache context's BaseCacheContext contract."""

# Standard
from typing import Any, cast

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.buffer_registration import BufferRegistration
from lmcache.v1.platform.cache_context import create_cache_context
from lmcache.v1.platform.devices.xpu.cache_context import XPUCacheContext

requires_xpu = pytest.mark.skipif(
    not (hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="requires an XPU device",
)


def test_implements_every_abstract_method() -> None:
    """A base-class method left unimplemented makes the context uninstantiable."""
    assert not XPUCacheContext.__abstractmethods__


class _FakeIPCWrapper:
    """Hands back a local XPU tensor; the context only calls ``to_tensor``."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    def to_tensor(self) -> torch.Tensor:
        return self._tensor

    def close(self) -> None:
        pass


@requires_xpu
def test_create_cache_context_forwards_object_group_transfer() -> None:
    """The server passes its copy callback at construction; the base
    ``transfer_object_group`` must reach it on XPU."""
    calls: list[tuple[Any, dict[str, Any]]] = []

    def transfer(ctx: Any, block_ids: Any, memory_objs: Any, **kw: Any) -> None:
        calls.append((ctx, kw))

    ctx = create_cache_context(
        cast(Any, _xpu_kv_caches()), 16, object_group_transfer=cast(Any, transfer)
    )
    try:
        assert isinstance(ctx, XPUCacheContext)
        ctx.transfer_object_group(
            [],
            [],
            object_group_id=0,
            batch_size=1,
            skip_first_n_tokens=0,
            direction=cast(Any, None),
            transfer_key="k",
        )
        assert len(calls) == 1
        assert calls[0][0] is ctx
        assert calls[0][1]["transfer_key"] == "k"
    finally:
        ctx.close()


class _RecordingRegistration(BufferRegistration):
    """Records the buffers the context registers and deregisters."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, torch.Tensor]] = []

    def register(self, buffer: torch.Tensor) -> None:
        self.calls.append(("register", buffer))

    def deregister(self, buffer: torch.Tensor) -> None:
        self.calls.append(("deregister", buffer))


def _xpu_kv_caches() -> list[_FakeIPCWrapper]:
    return [
        _FakeIPCWrapper(
            torch.zeros(2, 4, 16, 2, 64, dtype=torch.bfloat16, device="xpu")
        )
        for _ in range(2)
    ]


@requires_xpu
def test_create_cache_context_registers_full_staging_buffer() -> None:
    """The server's registration gets the whole staging buffer once, and
    ``close`` deregisters that same buffer."""
    registration = _RecordingRegistration()
    ctx = create_cache_context(
        cast(Any, _xpu_kv_caches()), 16, buffer_registration=registration
    )
    assert isinstance(ctx, XPUCacheContext)
    assert [name for name, _ in registration.calls] == ["register"]
    staging = registration.calls[0][1]
    # Whole buffer: every staging region fits in it, and nothing larger does.
    whole = ctx.get_temp_staging_buffer(staging.numel())
    assert whole is not None and whole.data_ptr() == staging.data_ptr()
    assert ctx.get_temp_staging_buffer(staging.numel() + 1) is None
    ctx.close()
    assert [name for name, _ in registration.calls] == ["register", "deregister"]
    assert registration.calls[1][1] is staging


@requires_xpu
def test_temp_staging_buffer_is_prefix_of_staging_buffer() -> None:
    """The region starts at the buffer's first byte; too large a request is None."""
    registration = _RecordingRegistration()
    ctx = create_cache_context(
        cast(Any, _xpu_kv_caches()), 16, buffer_registration=registration
    )
    try:
        staging = registration.calls[0][1]
        region = ctx.get_temp_staging_buffer(10)
        assert region is not None
        assert region.data_ptr() == staging.data_ptr()
        assert region.dtype == torch.uint8
        assert region.numel() == 10
        assert ctx.get_temp_staging_buffer(staging.numel() + 1) is None
    finally:
        ctx.close()
