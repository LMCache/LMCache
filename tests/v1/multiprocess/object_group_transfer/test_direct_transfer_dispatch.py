# SPDX-License-Identifier: Apache-2.0
"""Unit tests for direct copy-path eligibility and dispatch.

Covers ``direct_transfer_supported`` and the branch it guards in
``transfer_kv_per_object_group``. Everything native is mocked, so these run
without a CUDA build.
"""

# Standard
from collections.abc import Iterator
from types import SimpleNamespace
from unittest.mock import MagicMock
import logging

# Third Party
import pytest

# First Party
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.multiprocess.object_group_transfer import (
    DeferredBlockIds,
    direct_copy,
    direct_transfer_supported,
    dispatch,
    downsample_block_ids,
    gpu_dma,
)
from tests.v1.multiprocess.dma_test_utils import attach_dma_contexts

_FMT_ELIGIBLE = 3  # NL_X_NB_BS_HS
_FMT_HND = 6  # NL_X_TWO_NB_NH_BS_HS


def _unowned() -> MagicMock:
    """An object outside any L1: host memory."""
    obj = MagicMock()
    obj.get_l1_manager.return_value = None
    return obj


def _cache_context(
    formats: list[int],
    num_heads: list[int] | None = None,
    block_size: int = 16,
) -> MagicMock:
    """A cache context with one object group spanning all kernel groups. The
    default geometry moves 16 x 1 x 1024 x 2 B = 32 KB per layer and block."""
    heads = num_heads or [1] * len(formats)
    cc = MagicMock()
    cc.kv_layer_groups_manager = SimpleNamespace(
        object_groups=[ObjectGroupInfo(kernel_group_indices=list(range(len(formats))))]
    )
    cc.get_engine_kv_format.side_effect = lambda kg: formats[kg]
    cc.get_shape_desc.side_effect = lambda kg: SimpleNamespace(
        nh=heads[kg], bs=block_size, hs=1024, element_size=2
    )
    return cc


@pytest.fixture
def native(monkeypatch):
    """Pretend the native direct-copy support is present and usable."""
    ops = MagicMock()
    # Stands in for the native rule: HND qualifies only with a single head.
    ops.direct_copy_format_supported.side_effect = lambda f, sd: (
        f == _FMT_ELIGIBLE or (f == _FMT_HND and sd.nh == 1)
    )
    monkeypatch.setattr(direct_copy, "device_ops", ops)
    monkeypatch.setattr(gpu_dma, "batch_memcpy_available", lambda: True)
    monkeypatch.setattr(gpu_dma, "native_plan_available", lambda: True)
    monkeypatch.setattr(direct_copy, "_direct_copy_logged_rejections", set())
    return ops


# ------------------------------------------------------------------ #
#  Eligibility                                                         #
# ------------------------------------------------------------------ #


def _supported(cc, block_ids_host=((1, 2),), memory_objs=()):
    objs = list(memory_objs) if memory_objs else [MagicMock()]
    return direct_transfer_supported(cc, 0, objs, list(block_ids_host))


def test_eligible_layout_is_supported(native):
    assert _supported(_cache_context([_FMT_ELIGIBLE])) is True


class _RecordingHandler(logging.Handler):
    """Collects formatted messages emitted on the module logger."""

    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


@pytest.fixture
def recorded_logs() -> Iterator[list[str]]:
    """Messages the module logger emits during the test."""
    # lmcache's init_logger sets propagate=False and levels the handlers at
    # LMCACHE_LOG_LEVEL, so caplog sees nothing when that is above WARNING. Attach
    # our own handler and force the level for the duration of the test.
    handler = _RecordingHandler()
    original_level = direct_copy.logger.level
    direct_copy.logger.setLevel(logging.INFO)
    direct_copy.logger.addHandler(handler)
    try:
        yield handler.messages
    finally:
        direct_copy.logger.removeHandler(handler)
        direct_copy.logger.setLevel(original_level)


def test_every_kernel_group_must_be_eligible(
    native: MagicMock, recorded_logs: list[str]
) -> None:
    """One ineligible group disqualifies the whole object group, logged once."""
    cc = _cache_context([_FMT_ELIGIBLE, _FMT_HND], num_heads=[1, 8])
    assert _supported(cc) is False
    # Repeated decisions do not repeat the message.
    assert _supported(cc) is False
    assert sum("not eligible" in m for m in recorded_logs) == 1


def test_eligibility_uses_each_kernel_group_shape(
    native: MagicMock, recorded_logs: list[str]
) -> None:
    """The decision sees each kernel group's own geometry, and a rejection
    names the head count that disqualified it."""
    assert _supported(_cache_context([_FMT_HND], num_heads=[1])) is True
    assert _supported(_cache_context([_FMT_HND, _FMT_HND], num_heads=[1, 8])) is False
    rejections = [m for m in recorded_logs if "not eligible" in m]
    assert len(rejections) == 1
    assert "with 8 heads" in rejections[0] and "kernel group 1" in rejections[0]


def test_small_blocks_stay_on_kernel_path(native: MagicMock) -> None:
    """An eligible layout whose block is below the size floor is not direct;
    the floor itself still qualifies."""
    assert _supported(_cache_context([_FMT_ELIGIBLE], block_size=16)) is True
    assert _supported(_cache_context([_FMT_ELIGIBLE], block_size=8)) is False


def test_missing_host_block_ids_is_unsupported(native):
    assert _supported(_cache_context([_FMT_ELIGIBLE]), block_ids_host=()) is False


# ------------------------------------------------------------------ #
#  Dispatch                                                            #
# ------------------------------------------------------------------ #


def _dispatch(monkeypatch, block_ids_host):
    """Run ``transfer_kv_per_object_group`` with both planners stubbed out."""
    cc = attach_dma_contexts(_cache_context([_FMT_ELIGIBLE]))
    direct = MagicMock()
    staged = MagicMock()
    monkeypatch.setattr(gpu_dma, "run_direct_transfer", direct)
    monkeypatch.setattr(gpu_dma, "run_object_group_transfer_plan", staged)
    dispatch.transfer_kv_per_object_group(
        cc,
        block_ids_gpu=[MagicMock()],
        memory_objs=[_unowned()],
        object_group_id=0,
        batch_size=1,
        skip_first_n_tokens=0,
        direction=dispatch.lmcache_native.TransferDirection.D2H,
        transfer_key="test",
        block_ids_host=block_ids_host,
    )
    return direct, staged


def test_dispatch_prefers_direct_when_supported(monkeypatch, native):
    direct, staged = _dispatch(monkeypatch, [[1, 2]])
    direct.assert_called_once()
    staged.assert_not_called()


def test_dispatch_falls_back_to_kernel_without_host_block_ids(monkeypatch, native):
    direct, staged = _dispatch(monkeypatch, [])
    direct.assert_not_called()
    staged.assert_called_once()


def test_dispatch_skips_direct_without_native_support(monkeypatch, native):
    """Missing build or driver support short-circuits before any eligibility
    work."""
    monkeypatch.setattr(gpu_dma, "batch_memcpy_available", lambda: False)
    direct, staged = _dispatch(monkeypatch, [[1, 2]])
    direct.assert_not_called()
    staged.assert_called_once()
    native.direct_copy_format_supported.assert_not_called()


# ------------------------------------------------------------------ #
#  Deferred full-chunk block-ID staging                                #
# ------------------------------------------------------------------ #


def test_downsample_block_ids_skips_gpu_staging() -> None:
    """downsample_block_ids trims SWA blocks in place without touching the GPU."""
    cc = MagicMock()
    cc.lmcache_tokens_per_chunk = 128
    cc.kv_layer_groups_manager = SimpleNamespace(
        num_kernel_groups=2,
        get_subchunk_sw_size_tokens=lambda kg: 128 if kg == 0 else 64,
    )
    cc.calculate_num_blocks.side_effect = lambda tokens, _kg: tokens // 32
    block_ids = [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [11, 12, 13, 14, 15, 16, 17, 18],
    ]

    downsample_block_ids(cc, block_ids)

    assert block_ids == [
        [1, 2, 3, 4, 5, 6, 7, 8],
        [13, 14, 17, 18],
    ]
    cc.stage_block_ids.assert_not_called()


def test_dispatch_direct_path_never_stages_deferred_block_ids(
    monkeypatch: pytest.MonkeyPatch, native: MagicMock
) -> None:
    """Direct copy reads host block IDs only and never calls stage_block_ids."""
    cc = attach_dma_contexts(_cache_context([_FMT_ELIGIBLE]))
    direct = MagicMock()
    monkeypatch.setattr(gpu_dma, "run_direct_transfer", direct)
    deferred = DeferredBlockIds(cc, [[1, 2]])

    dispatch.transfer_kv_per_object_group(
        cc,
        block_ids_gpu=deferred,
        memory_objs=[_unowned()],
        object_group_id=0,
        batch_size=1,
        skip_first_n_tokens=0,
        direction=dispatch.lmcache_native.TransferDirection.D2H,
        transfer_key="test-direct",
        block_ids_host=deferred.host,
    )

    direct.assert_called_once()
    cc.stage_block_ids.assert_not_called()


def test_dispatch_native_plan_stages_deferred_block_ids_once(
    monkeypatch: pytest.MonkeyPatch, native: MagicMock
) -> None:
    """Native-plan fallback materializes DeferredBlockIds once across groups."""
    cc = attach_dma_contexts(_cache_context([_FMT_ELIGIBLE]))
    staged_tensors = [MagicMock(name="gpu-ids")]
    cc.stage_block_ids.return_value = staged_tensors
    monkeypatch.setattr(gpu_dma, "batch_memcpy_available", lambda: False)
    seen_gpu_ids: list[object] = []
    monkeypatch.setattr(
        gpu_dma,
        "run_object_group_transfer_plan",
        lambda _cc, gpu_ids, *a, **k: seen_gpu_ids.append(gpu_ids),
    )
    deferred = DeferredBlockIds(cc, [[1, 2]])

    for _ in range(2):
        dispatch.transfer_kv_per_object_group(
            cc,
            block_ids_gpu=deferred,
            memory_objs=[_unowned()],
            object_group_id=0,
            batch_size=1,
            skip_first_n_tokens=0,
            direction=dispatch.lmcache_native.TransferDirection.D2H,
            transfer_key="test-plan",
            block_ids_host=deferred.host,
        )

    assert cc.stage_block_ids.call_count == 1
    assert seen_gpu_ids == [staged_tensors, staged_tensors]


def test_dispatch_staged_loop_stages_deferred_block_ids_once(
    monkeypatch: pytest.MonkeyPatch, native: MagicMock
) -> None:
    """Per-batch staged-loop fallback materializes DeferredBlockIds on demand."""
    cc = attach_dma_contexts(_cache_context([_FMT_ELIGIBLE]))
    staged_tensors = [MagicMock(name="gpu-ids")]
    cc.stage_block_ids.return_value = staged_tensors
    monkeypatch.setattr(gpu_dma, "batch_memcpy_available", lambda: False)
    monkeypatch.setattr(gpu_dma, "native_plan_available", lambda: False)
    seen_gpu_ids: list[object] = []
    monkeypatch.setattr(
        dispatch,
        "run_staged_loop",
        lambda _cc, gpu_ids, *a, **k: seen_gpu_ids.append(gpu_ids),
    )
    deferred = DeferredBlockIds(cc, [[1, 2]])

    dispatch.transfer_kv_per_object_group(
        cc,
        block_ids_gpu=deferred,
        memory_objs=[_unowned()],
        object_group_id=0,
        batch_size=1,
        skip_first_n_tokens=0,
        direction=dispatch.lmcache_native.TransferDirection.H2D,
        transfer_key="test-loop",
        block_ids_host=deferred.host,
    )

    assert cc.stage_block_ids.call_count == 1
    assert seen_gpu_ids == [staged_tensors]


def test_store_and_retrieve_defer_staging_and_preserve_custom_override(
    monkeypatch: pytest.MonkeyPatch, native: MagicMock
) -> None:
    """Default BaseCacheContext.transfer_object_group keeps block IDs deferred
    on direct copy; subclasses overriding transfer_object_group still receive
    materialized list[torch.Tensor]."""
    # Standard
    from contextlib import nullcontext
    from typing import Any

    # Third Party
    import torch

    # First Party
    from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as mod
    from lmcache.v1.platform.devices.cpu.cache_context import CPUCacheContext

    direct = MagicMock()
    monkeypatch.setattr(gpu_dma, "run_direct_transfer", direct)
    monkeypatch.setattr(mod, "DeviceHostFuncDispatcher", MagicMock())
    monkeypatch.setattr(mod, "submit_callback_to_stream", lambda *a, **k: None)
    monkeypatch.setattr(mod, "get_layout_desc", lambda *a, **k: object())
    monkeypatch.setattr(mod, "l1_owners_of", lambda d: {k: 0 for k in d})
    monkeypatch.setattr(mod.torch_dev, "device", lambda _d: nullcontext())
    monkeypatch.setattr(mod.torch_dev, "stream", lambda _s: nullcontext())
    monkeypatch.setattr(gpu_dma, "direct_transfer_supported", lambda *a, **k: True)

    class _FakeIPCWrapper:
        def __init__(self, tensor: torch.Tensor) -> None:
            self._tensor = tensor

        def to_tensor(self) -> torch.Tensor:
            return self._tensor

        def close(self) -> None:
            return None

    def _make_kv_caches() -> list[Any]:
        return [
            _FakeIPCWrapper(torch.zeros((2, 8, 4, 16, 128), dtype=torch.bfloat16))
            for _ in range(2)
        ]

    class _DefaultContext(CPUCacheContext):
        def __init__(self) -> None:
            super().__init__(
                _make_kv_caches(),
                lmcache_tokens_per_chunk=32,
                object_group_transfer=dispatch.transfer_kv_per_object_group,
            )
            self.stage_calls = 0
            attach_dma_contexts(self)

        def stage_block_ids(self, block_ids: list[list[int]]) -> list[torch.Tensor]:
            self.stage_calls += 1
            return super().stage_block_ids(block_ids)

    class _CustomOverrideContext(_DefaultContext):
        def __init__(self) -> None:
            super().__init__()
            self.received_block_ids: list[object] = []

        def transfer_object_group(
            self,
            block_ids_gpu: Any,
            memory_objs: Any,
            *,
            object_group_id: int,
            batch_size: int,
            skip_first_n_tokens: int,
            direction: Any,
            transfer_key: str,
            block_ids_host: Any = (),
        ) -> None:
            self.received_block_ids.append(block_ids_gpu)

    mem_obj = _unowned()
    mem_obj.get_size.return_value = 64
    storage_manager = SimpleNamespace(
        reserve_write=lambda keys, _layout: {k: mem_obj for k in keys},
        prepare_read_completion=lambda keys, _owners: [(0, list(keys))],
        unsafe_read=lambda keys, l1_owners=None: (list(keys), [mem_obj for _ in keys]),
        finish_read_by_owner=lambda _c: None,
        finish_read_prefetched=lambda _k: None,
    )
    server_ctx = SimpleNamespace(
        default_chunk_size=32,
        null_block_id=-1,
        storage_manager=storage_manager,
        get_read_owners=lambda _rid: {},
        event_bus=SimpleNamespace(
            publish=lambda _e: None,
            publish_on_stream=lambda _s, _e: None,
            has_subscribers=lambda _t: False,
        ),
        resolve_obj_keys=lambda _key, _gids: [["k0"]],
    )
    module = mod.LMCacheDrivenTransferModule(server_ctx)  # type: ignore[arg-type]
    event_backend = MagicMock()
    event_backend.export_event.return_value = b"ev"

    key = SimpleNamespace(
        request_id="req-1",
        cache_salt="",
        worker_id=0,
        end=32,
        has_unfull_chunk=lambda _c: False,
    )

    # 1. Default context: both store and retrieve take direct copy with 0 staging.
    default_cc = _DefaultContext()
    entry = mod.ContextEntry(
        cache_context=default_cc,
        model_name="m",
        world_size=1,
        chunk_size=32,
        event_backend=event_backend,
    )
    monkeypatch.setattr(module, "get_and_touch_context_entry", lambda _id: entry)

    _, ok_store = module.store(key, 1, [[0, 1]], b"prod")  # type: ignore[arg-type]
    _, ok_ret = module.retrieve(key, 1, [[2, 3]], b"prod")  # type: ignore[arg-type]
    assert ok_store is True
    assert ok_ret is True
    assert direct.call_count == 2
    assert default_cc.stage_calls == 0

    # 2. Subclass overriding transfer_object_group still receives list[torch.Tensor].
    custom_cc = _CustomOverrideContext()
    custom_entry = mod.ContextEntry(
        cache_context=custom_cc,
        model_name="m",
        world_size=1,
        chunk_size=32,
        event_backend=event_backend,
    )
    monkeypatch.setattr(module, "get_and_touch_context_entry", lambda _id: custom_entry)

    _, ok_custom_store = module.store(key, 1, [[0, 1]], b"prod")  # type: ignore[arg-type]
    _, ok_custom_ret = module.retrieve(key, 1, [[2, 3]], b"prod")  # type: ignore[arg-type]
    assert ok_custom_store is True
    assert ok_custom_ret is True
    assert custom_cc.stage_calls == 2
    assert all(isinstance(arg, list) for arg in custom_cc.received_block_ids)
