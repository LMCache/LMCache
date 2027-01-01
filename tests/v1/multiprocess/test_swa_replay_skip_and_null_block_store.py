# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SWA bounded-replay H2D skip alignment and null-block D2H
store guarding.

Covers:
- ``LMCacheDrivenTransferModule.retrieve`` anchoring the sliding-window skip at
  ``max(end_chunk, session.prefetch_hit_chunks)`` when bounded replay trims a
  full-prompt hit (including ``W >= 2``, ``W == 1``, and non-zero
  ``key.start``).
- All three H2D copy paths (``run_object_group_transfer_plan``,
  ``run_staged_loop``, and ``run_direct_transfer``, plus end-to-end dispatch
  via ``transfer_kv_per_object_group``) advancing ``num_objects_to_skip`` past
  leading ``None`` padding on trimmed SWA hits while still rejecting interior
  or full-attention ``None`` objects.
- ``LMCacheDrivenTransferModule.store_with_chunk_mask`` skipping SWA/recurrent
  chunks whose retained tail slice contains ``null_block_id`` (e.g. blocks
  evicted by ``SlidingWindowManager.remove_skipped_blocks``), while preserving
  sub-chunk SWA chunks whose null blocks lie outside the kept tail slice.
"""

# Standard
from functools import partial
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as mod
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    ContextEntry,
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.object_group_transfer import (
    direct_copy,
    dispatch,
    downsample_and_stage_block_ids,
    gpu_dma,
    staged_copy,
)
from lmcache.v1.multiprocess.object_group_transfer.engines import (
    TransferEngine,
    run_step,
)
from lmcache.v1.multiprocess.object_group_transfer.nvme_dma import NvmeDmaEngine
from tests.v1.multiprocess.dma_test_utils import attach_dma_contexts
import lmcache.lmcache_native as lmcache_native

H2D = lmcache_native.TransferDirection.H2D
CHUNK_TOKENS = 256
BLOCK_TOKENS = 64
BLOCKS_PER_CHUNK = CHUNK_TOKENS // BLOCK_TOKENS


def _no_unfull(chunk_size: int) -> bool:
    return False


def _og(kernel_group_indices: list[int]) -> ObjectGroupInfo:
    return ObjectGroupInfo(kernel_group_indices=list(kernel_group_indices))


def _make_memory_obj(idx: int) -> MemoryObj:
    obj = MagicMock(spec=MemoryObj)
    obj.name = f"c{idx}"
    obj.data_ptr = 0x10000 + idx * 0x1000
    obj.meta = SimpleNamespace(address=idx * 4096)
    obj.raw_tensor = torch.empty(1, dtype=torch.uint8)
    obj.get_size.return_value = 4096
    obj.get_l1_manager.return_value = None
    return obj


# ------------------------------------------------------------------ #
#  1. SWA bounded-replay anchor alignment in retrieve()                #
# ------------------------------------------------------------------ #


def _make_retrieve_module(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_chunks: int,
    num_chunks_in_sw: list[int],
    prefetch_hit_chunks: int | None,
    start_chunk: int = 0,
    chunk_size: int = CHUNK_TOKENS,
) -> tuple[
    LMCacheDrivenTransferModule,
    list[list[str]],
    list[tuple[int, list[Any]]],
    MagicMock,
]:
    """Build a CPU-only ``LMCacheDrivenTransferModule`` for retrieve tests."""
    num_object_groups = len(num_chunks_in_sw)
    module = LMCacheDrivenTransferModule.__new__(LMCacheDrivenTransferModule)

    kvlgm = SimpleNamespace(
        num_object_groups=num_object_groups,
        num_kernel_groups=num_object_groups,
        get_attn_desc=lambda: AttnWindowDesc(num_chunks_in_sw=list(num_chunks_in_sw)),
        object_groups=[_og([g]) for g in range(num_object_groups)],
    )
    cache_context = MagicMock()
    cache_context.kv_layer_groups_manager = kvlgm
    cache_context.calculate_num_blocks.return_value = 1
    cache_context.max_batch_size = 4

    entry = ContextEntry(
        cache_context=cache_context,
        model_name="m",
        world_size=1,
        event_backend=MagicMock(),
        token_hasher=TokenHasher(chunk_size),
    )
    monkeypatch.setattr(
        module, "get_and_touch_context_entry", MagicMock(return_value=entry)
    )

    obj_keys = [
        [f"g{g}c{start_chunk + c}" for c in range(num_chunks)]
        for g in range(num_object_groups)
    ]

    ctx = MagicMock()
    ctx.get_read_owners.return_value = None
    ctx.null_block_id = 0
    ctx.resolve_obj_keys.return_value = obj_keys
    if prefetch_hit_chunks is None:
        ctx.session_manager.get.return_value = None
    else:
        ctx.session_manager.get.return_value = SimpleNamespace(
            prefetch_hit_chunks=prefetch_hit_chunks
        )

    read_calls: list[list[str]] = []

    def fake_read(keys: list[str], l1_owners: Any = None) -> tuple[list[str], list]:
        read_calls.append(list(keys))
        objs = []
        for k in keys:
            obj = MagicMock(get_size=MagicMock(return_value=10))
            obj.key = k
            objs.append(obj)
        return list(keys), objs

    ctx.storage_manager.unsafe_read = MagicMock(side_effect=fake_read)
    prepare_mock = MagicMock(return_value=[])
    ctx.storage_manager.prepare_read_completion = prepare_mock
    module._ctx = ctx

    transfer_calls: list[tuple[int, list[Any]]] = []

    def fake_transfer(
        block_ids: Any,
        memory_objs: list[Any],
        *,
        object_group_id: int,
        batch_size: int,
        skip_first_n_tokens: int,
        direction: Any,
        transfer_key: str,
        block_ids_host: Any = (),
    ) -> None:
        transfer_calls.append((object_group_id, list(memory_objs)))

    cache_context.transfer_object_group.side_effect = fake_transfer
    monkeypatch.setattr(mod, "downsample_and_stage_block_ids", lambda cc, b: b)
    monkeypatch.setattr(mod, "submit_callback_to_stream", lambda *a, **k: None)
    monkeypatch.setattr(mod, "torch_dev", MagicMock())
    monkeypatch.setattr(mod, "Event", MagicMock())

    return module, read_calls, transfer_calls, prepare_mock


def test_retrieve_anchors_swa_window_at_prefetch_hit_chunks_on_trimmed_full_hit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-prompt hit of N=10 chunks on SWA W=4 trimmed to N-1=9 reads and
    unlocks only [6, 9), None-padding 6 leading chunks (not 5)."""
    n_chunks = 10
    sw_chunks = 4
    trimmed_chunks = n_chunks - 1  # 9
    module, read_calls, transfer_calls, prepare_mock = _make_retrieve_module(
        monkeypatch,
        num_chunks=trimmed_chunks,
        num_chunks_in_sw=[-1, sw_chunks],
        prefetch_hit_chunks=n_chunks,
    )
    gpu_block_ids = [
        list(range(1, trimmed_chunks + 1)),
        list(range(101, 101 + trimmed_chunks)),
    ]
    key: Any = SimpleNamespace(
        request_id="req-swa-trim",
        cache_salt="salt",
        start=0,
        end=trimmed_chunks * CHUNK_TOKENS,
        has_unfull_chunk=_no_unfull,
    )

    _handle, ok = module.retrieve(key, 1, gpu_block_ids, b"ev").result()

    assert ok is True
    # Group 0 (full attention) reads all 9 chunks; group 1 (SWA W=4, anchor=10)
    # reads only chunks 6, 7, 8 — never touching unlocked chunk 5.
    assert read_calls == [
        [f"g0c{c}" for c in range(9)],
        ["g1c6", "g1c7", "g1c8"],
    ]
    prepare_mock.assert_called_once_with(
        [f"g0c{c}" for c in range(9)] + ["g1c6", "g1c7", "g1c8"],
        None,
    )
    assert [g for g, _ in transfer_calls] == [0, 1]
    swa_objs = transfer_calls[1][1]
    assert len(swa_objs) == 9
    assert [o is None for o in swa_objs] == [True] * 6 + [False] * 3
    assert [o.key for o in swa_objs[6:]] == ["g1c6", "g1c7", "g1c8"]


def test_retrieve_anchored_swa_window_with_nonzero_start_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When key.start > 0 (APC prefix covered) and bounded replay trims the
    tail, skip = min(num_chunks, max(0, anchor - W - start_chunk))."""
    module, read_calls, transfer_calls, prepare_mock = _make_retrieve_module(
        monkeypatch,
        num_chunks=7,  # absolute chunks [2, 9)
        num_chunks_in_sw=[-1, 4],
        prefetch_hit_chunks=10,
        start_chunk=2,
    )
    gpu_block_ids = [list(range(1, 8)), list(range(101, 108))]
    key: Any = SimpleNamespace(
        request_id="req-swa-offset",
        cache_salt="salt",
        start=2 * CHUNK_TOKENS,
        end=9 * CHUNK_TOKENS,
        has_unfull_chunk=_no_unfull,
    )

    _handle, ok = module.retrieve(key, 1, gpu_block_ids, b"ev").result()

    assert ok is True
    assert read_calls == [
        [f"g0c{c}" for c in range(2, 9)],
        ["g1c6", "g1c7", "g1c8"],
    ]
    prepare_mock.assert_called_once_with(
        [f"g0c{c}" for c in range(2, 9)] + ["g1c6", "g1c7", "g1c8"],
        None,
    )
    swa_objs = transfer_calls[1][1]
    assert [o is None for o in swa_objs] == [True] * 4 + [False] * 3
    assert [o.key for o in swa_objs[4:]] == ["g1c6", "g1c7", "g1c8"]


def test_retrieve_anchored_swa_window_w1_fully_trimmed_skips_empty_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When W=1 and bounded replay trims the final chunk, lookup's single
    locked SWA chunk was already released by free_lookup_locks; retrieve skips
    group 1 cleanly instead of calling unsafe_read([]) and failing."""
    module, read_calls, transfer_calls, prepare_mock = _make_retrieve_module(
        monkeypatch,
        num_chunks=9,
        num_chunks_in_sw=[-1, 1],
        prefetch_hit_chunks=10,
    )
    gpu_block_ids = [list(range(1, 10)), list(range(101, 110))]
    key: Any = SimpleNamespace(
        request_id="req-swa-w1",
        cache_salt="salt",
        start=0,
        end=9 * CHUNK_TOKENS,
        has_unfull_chunk=_no_unfull,
    )

    _handle, ok = module.retrieve(key, 1, gpu_block_ids, b"ev").result()

    assert ok is True
    assert read_calls == [[f"g0c{c}" for c in range(9)]]
    prepare_mock.assert_called_once_with([f"g0c{c}" for c in range(9)], None)
    assert [g for g, _ in transfer_calls] == [0]


def test_retrieve_without_session_uses_end_chunk_as_anchor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a session (or prefetch_hit_chunks == -1), retrieve falls back
    to anchoring at end_chunk = num_chunks."""
    module, read_calls, transfer_calls, _prepare = _make_retrieve_module(
        monkeypatch,
        num_chunks=9,
        num_chunks_in_sw=[-1, 4],
        prefetch_hit_chunks=None,
    )
    gpu_block_ids = [list(range(1, 10)), list(range(101, 110))]
    key: Any = SimpleNamespace(
        request_id="req-no-session",
        cache_salt="salt",
        start=0,
        end=9 * CHUNK_TOKENS,
        has_unfull_chunk=_no_unfull,
    )

    _handle, ok = module.retrieve(key, 1, gpu_block_ids, b"ev").result()

    assert ok is True
    assert read_calls[1] == ["g1c5", "g1c6", "g1c7", "g1c8"]
    assert [o is None for o in transfer_calls[1][1]] == [True] * 5 + [False] * 4


# ------------------------------------------------------------------ #
#  2. All 3 H2D copy paths on trimmed SWA full-prompt hits             #
# ------------------------------------------------------------------ #


def _make_copy_cache_context(
    *,
    sw_chunks: int,
    max_batch_size: int = 4,
    chunk_tokens: int = CHUNK_TOKENS,
    block_tokens: int = BLOCK_TOKENS,
) -> MagicMock:
    """Build a CPU-only cache context double for all three H2D copy paths."""
    cc = MagicMock()
    cc.lmcache_tokens_per_chunk = chunk_tokens
    cc.max_batch_size = max_batch_size
    cc.device = torch.device("cpu")
    cc.kv_layer_groups_manager = SimpleNamespace(
        object_groups=[_og([0])],
        get_attn_desc=lambda: AttnWindowDesc(num_chunks_in_sw=[sw_chunks]),
        get_subchunk_sw_size_tokens=lambda kg: chunk_tokens,
    )
    cc.calculate_num_blocks.side_effect = lambda tokens, kg: tokens // block_tokens
    cc.get_kernel_group_kv_pointers.return_value = torch.zeros(1, dtype=torch.int64)
    cc.get_kernel_group_kv_pointer_list.return_value = [0x1000]
    cc.get_temp_kernel_group_buffer.side_effect = lambda slot, kg: torch.empty(
        1, dtype=torch.uint8
    )
    cc.get_temp_object_group_buffer.side_effect = lambda slot, og: slot
    cc.get_shape_desc.return_value = SimpleNamespace(
        nh=1, bs=block_tokens, hs=1024, element_size=2
    )
    cc.get_slots_per_chunk_in_sw.return_value = chunk_tokens
    cc.get_engine_kv_format.return_value = 3
    cc.get_kernel_group_offset_in_object.return_value = 0
    return cc


def _trimmed_swa_memory_objs(n_chunks: int = 10, sw_chunks: int = 4) -> list[Any]:
    """Build ``memory_objs`` as ``retrieve()`` produces for a trimmed full hit:
    len == N - 1, leading ``N - W`` entries are None, trailing ``W - 1`` are
    valid ``MemoryObj``s."""
    skip = n_chunks - sw_chunks  # 6
    num_chunks = n_chunks - 1  # 9
    return [None] * skip + [_make_memory_obj(i) for i in range(skip, num_chunks)]


@pytest.mark.parametrize("batch_size", [4, 2])
def test_run_object_group_transfer_plan_skips_anchored_swa_leading_nones(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
) -> None:
    """Path 1 (``staged_copy.run_object_group_transfer_plan``): trimmed SWA
    full-prompt hit (W=4, N=10, num_chunks=9) must not raise ValueError and
    must plan only chunks [6, 7, 8] at their exact GPU block positions."""
    cc = _make_copy_cache_context(sw_chunks=4, max_batch_size=batch_size)
    memory_objs = _trimmed_swa_memory_objs(n_chunks=10, sw_chunks=4)
    block_ids_gpu = [torch.arange(9 * BLOCKS_PER_CHUNK, dtype=torch.int32)]

    recorded: list[Any] = []
    ops = MagicMock()
    ops.KernelGroupSpec.side_effect = lambda *args: ("kg_spec", args)
    ops.LaunchVar.side_effect = lambda *args: args
    ops.BatchStep.side_effect = lambda staging, launches: (staging, launches)
    ops.execute_object_group_transfer.side_effect = (
        lambda direction, device, pin_chunk, kg_specs, batch_steps, **kw: (
            recorded.extend(batch_steps)
        )
    )
    monkeypatch.setattr(staged_copy, "device_ops", ops)
    monkeypatch.setattr(staged_copy, "_HAS_TRANSFER_PHASE_TIMING", False)
    monkeypatch.setattr(
        staged_copy,
        "build_staging_copies",
        lambda objs, bufs, is_h2d: ([o.name for o in objs], list(bufs)),
    )

    staged_copy.run_object_group_transfer_plan(
        cc,
        block_ids_gpu,
        memory_objs,
        object_group_id=0,
        batch_size=batch_size,
        skip_first_n_tokens=0,
        direction=H2D,
        transfer_key="req-swa-plan",
        chunk_range=(0, 9),
    )

    ops.execute_object_group_transfer.assert_called_once()
    if batch_size == 4:
        assert recorded == [
            (
                (["c6", "c7", "c8"], [0, 1, 2]),
                [(0, 6 * BLOCKS_PER_CHUNK, 3 * BLOCKS_PER_CHUNK, 3, 0)],
            )
        ]
    else:
        assert recorded == [
            (
                (["c6", "c7"], [0, 1]),
                [(0, 6 * BLOCKS_PER_CHUNK, 2 * BLOCKS_PER_CHUNK, 2, 0)],
            ),
            (
                (["c8"], [0]),
                [(0, 8 * BLOCKS_PER_CHUNK, 1 * BLOCKS_PER_CHUNK, 1, 0)],
            ),
        ]


@pytest.mark.parametrize("batch_size", [4, 2])
def test_run_staged_loop_skips_anchored_swa_leading_nones(
    monkeypatch: pytest.MonkeyPatch,
    batch_size: int,
) -> None:
    """Path 2 (``staged_copy.run_staged_loop``): trimmed SWA full-prompt hit
    (W=4, N=10, num_chunks=9) stages only chunks [6, 7, 8] and writes exact
    GPU block IDs [24..36)."""
    cc = _make_copy_cache_context(sw_chunks=4, max_batch_size=batch_size)
    memory_objs = _trimmed_swa_memory_objs(n_chunks=10, sw_chunks=4)
    block_ids_gpu = [torch.arange(9 * BLOCKS_PER_CHUNK, dtype=torch.int32)]

    log: list[tuple[Any, ...]] = []
    ops = MagicMock()
    ops.multi_layer_block_kv_transfer.side_effect = (
        lambda ptrs, bufs, block_ids, dev, direction, *rest: log.append(
            ("kernel", block_ids.tolist(), rest[-1])
        )
    )
    monkeypatch.setattr(staged_copy, "device_ops", ops)
    monkeypatch.setattr(
        NvmeDmaEngine,
        "stage",
        lambda self, objs, bufs, direction: log.append(
            ("stage", [o.name for o in objs], list(bufs))
        ),
    )
    attach_dma_contexts(cc)

    staged_copy.run_staged_loop(
        cc,
        block_ids_gpu,
        memory_objs,
        object_group_id=0,
        batch_size=batch_size,
        skip_first_n_tokens=0,
        direction=H2D,
        run_step=partial(run_step, TransferEngine.NVME_DMA, cc),
        chunk_range=(0, 9),
    )

    if batch_size == 4:
        assert log == [
            ("stage", ["c6", "c7", "c8"], [0, 1, 2]),
            ("kernel", list(range(6 * BLOCKS_PER_CHUNK, 9 * BLOCKS_PER_CHUNK)), 0),
        ]
    else:
        assert log == [
            ("stage", ["c6", "c7"], [0, 1]),
            ("kernel", list(range(6 * BLOCKS_PER_CHUNK, 8 * BLOCKS_PER_CHUNK)), 0),
            ("stage", ["c8"], [0]),
            ("kernel", list(range(8 * BLOCKS_PER_CHUNK, 9 * BLOCKS_PER_CHUNK)), 0),
        ]


def test_run_direct_transfer_skips_anchored_swa_leading_nones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Path 3 (``direct_copy.run_direct_transfer``): trimmed SWA full-prompt
    hit (W=4, N=10, num_chunks=9) emits DirectCopyObject entries only for
    chunk indices [6, 7, 8] with matching object pointers."""
    cc = _make_copy_cache_context(sw_chunks=4)
    memory_objs = _trimmed_swa_memory_objs(n_chunks=10, sw_chunks=4)
    block_ids_host = [list(range(9 * BLOCKS_PER_CHUNK))]

    copied_objects: list[tuple[int, int, int, int, list[int]]] = []
    ops = MagicMock()
    ops.DirectCopyGroupSpec.side_effect = lambda *args: args
    ops.DirectCopyObject.side_effect = lambda *args: args
    ops.execute_direct_copy_transfer.side_effect = (
        lambda direction, device, pin_chunk, group_specs, objects: (
            copied_objects.extend(objects)
        )
    )
    monkeypatch.setattr(direct_copy, "device_ops", ops)

    direct_copy.run_direct_transfer(
        cc,
        block_ids_host,
        memory_objs,
        object_group_id=0,
        skip_first_n_tokens=0,
        direction=H2D,
        chunk_range=(0, 9),
    )

    ops.execute_direct_copy_transfer.assert_called_once()
    assert [(o[0], o[3], o[4]) for o in copied_objects] == [
        (memory_objs[6].data_ptr, 6, [0]),
        (memory_objs[7].data_ptr, 7, [0]),
        (memory_objs[8].data_ptr, 8, [0]),
    ]


@pytest.mark.parametrize("copy_path", ["direct", "plan", "staged_loop"])
def test_dispatch_transfer_kv_per_object_group_end_to_end_swa_trimmed_hit(
    monkeypatch: pytest.MonkeyPatch,
    copy_path: str,
) -> None:
    """End-to-end ``transfer_kv_per_object_group`` (including
    ``split_into_runs`` propagating the engine backward onto leading Nones)
    succeeds across all 3 copy paths on a trimmed SWA full-prompt hit."""
    cc = _make_copy_cache_context(sw_chunks=4, max_batch_size=4)
    memory_objs = _trimmed_swa_memory_objs(n_chunks=10, sw_chunks=4)
    block_ids_gpu = [torch.arange(9 * BLOCKS_PER_CHUNK, dtype=torch.int32)]
    block_ids_host = [list(range(9 * BLOCKS_PER_CHUNK))]

    direct_copied: list[int] = []
    plan_copied: list[list[str]] = []
    loop_staged: list[list[str]] = []

    ops = MagicMock()
    ops.direct_copy_format_supported.return_value = True
    ops.DirectCopyGroupSpec.side_effect = lambda *args: args
    ops.DirectCopyObject.side_effect = lambda *args: args
    ops.execute_direct_copy_transfer.side_effect = (
        lambda direction, device, pin_chunk, group_specs, objects: (
            direct_copied.extend(o[3] for o in objects)
        )
    )
    ops.KernelGroupSpec.side_effect = lambda *args: args
    ops.LaunchVar.side_effect = lambda *args: args
    ops.BatchStep.side_effect = lambda staging, launches: (staging, launches)
    ops.execute_object_group_transfer.side_effect = (
        lambda direction, device, pin_chunk, kg_specs, batch_steps, **kw: (
            plan_copied.extend(step[0] for step in batch_steps)
        )
    )
    ops.multi_layer_block_kv_transfer.return_value = None

    monkeypatch.setattr(direct_copy, "device_ops", ops)
    monkeypatch.setattr(staged_copy, "device_ops", ops)
    monkeypatch.setattr(staged_copy, "_HAS_TRANSFER_PHASE_TIMING", False)
    monkeypatch.setattr(
        staged_copy,
        "build_staging_copies",
        lambda objs, bufs, is_h2d: [o.name for o in objs],
    )
    monkeypatch.setattr(
        gpu_dma.GpuDmaEngine,
        "stage",
        lambda self, objs, bufs, direction: loop_staged.append([o.name for o in objs]),
    )
    monkeypatch.setattr(
        gpu_dma, "batch_memcpy_available", lambda: copy_path == "direct"
    )
    monkeypatch.setattr(gpu_dma, "native_plan_available", lambda: copy_path == "plan")
    attach_dma_contexts(cc)

    dispatch.transfer_kv_per_object_group(
        cc,
        block_ids_gpu=block_ids_gpu,
        memory_objs=memory_objs,
        object_group_id=0,
        batch_size=4,
        skip_first_n_tokens=0,
        direction=H2D,
        transfer_key=f"req-e2e-{copy_path}",
        block_ids_host=block_ids_host,
    )

    if copy_path == "direct":
        assert direct_copied == [6, 7, 8]
    elif copy_path == "plan":
        assert plan_copied == [["c6", "c7", "c8"]]
    else:
        assert loop_staged == [["c6", "c7", "c8"]]


@pytest.mark.parametrize(
    ("sw_chunks", "bad_objs"),
    [
        # Interior None inside an SWA retained window must still fail loudly.
        (4, [None] * 6 + [_make_memory_obj(6), None, _make_memory_obj(8)]),
        # Full-attention leading None must still fail loudly.
        (-1, [None, _make_memory_obj(1), _make_memory_obj(2)]),
    ],
)
def test_unexpected_none_still_raises_across_all_three_h2d_copy_paths(
    monkeypatch: pytest.MonkeyPatch,
    sw_chunks: int,
    bad_objs: list[Any],
) -> None:
    """Only leading SWA None padding is skipped; interior or full-attention
    None entries must still raise ValueError on every H2D copy path."""
    cc = _make_copy_cache_context(sw_chunks=sw_chunks, max_batch_size=4)
    n = len(bad_objs)
    block_ids_gpu = [torch.arange(n * BLOCKS_PER_CHUNK, dtype=torch.int32)]
    block_ids_host = [list(range(n * BLOCKS_PER_CHUNK))]

    ops = MagicMock()
    monkeypatch.setattr(staged_copy, "device_ops", ops)
    monkeypatch.setattr(direct_copy, "device_ops", ops)
    monkeypatch.setattr(staged_copy, "_HAS_TRANSFER_PHASE_TIMING", False)
    attach_dma_contexts(cc)

    with pytest.raises(ValueError, match="MemoryObj is None"):
        staged_copy.run_object_group_transfer_plan(
            cc,
            block_ids_gpu,
            bad_objs,
            object_group_id=0,
            batch_size=4,
            skip_first_n_tokens=0,
            direction=H2D,
            transfer_key="req-bad-plan",
            chunk_range=(0, n),
        )

    with pytest.raises(ValueError, match="MemoryObj is None"):
        staged_copy.run_staged_loop(
            cc,
            block_ids_gpu,
            bad_objs,
            object_group_id=0,
            batch_size=4,
            skip_first_n_tokens=0,
            direction=H2D,
            run_step=partial(run_step, TransferEngine.NVME_DMA, cc),
            chunk_range=(0, n),
        )

    with pytest.raises(ValueError, match="MemoryObj is None"):
        direct_copy.run_direct_transfer(
            cc,
            block_ids_host,
            bad_objs,
            object_group_id=0,
            skip_first_n_tokens=0,
            direction=H2D,
            chunk_range=(0, n),
        )


# ------------------------------------------------------------------ #
#  3. SWA / recurrent D2H STORE null-block guard                       #
# ------------------------------------------------------------------ #


def _make_store_module(
    monkeypatch: pytest.MonkeyPatch,
    *,
    num_chunks: int,
    chunk_size: int,
    block_size: int,
    object_groups: list[ObjectGroupInfo],
    num_chunks_in_sw: list[int],
    subchunk_sw_tokens: list[int],
    group_kinds: tuple[str, ...],
    null_block_id: int = 0,
) -> tuple[
    LMCacheDrivenTransferModule,
    list[list[str]],
    list[tuple[int, list[Any]]],
]:
    """Build a CPU-only store module exercising real downsampling and null
    chunk skipping."""
    num_object_groups = len(object_groups)
    num_kernel_groups = len(subchunk_sw_tokens)
    module = LMCacheDrivenTransferModule.__new__(LMCacheDrivenTransferModule)

    kvlgm = SimpleNamespace(
        num_object_groups=num_object_groups,
        num_kernel_groups=num_kernel_groups,
        object_groups=object_groups,
        get_attn_desc=lambda: AttnWindowDesc(
            num_chunks_in_sw=list(num_chunks_in_sw),
            group_kinds=cast(Any, group_kinds),
        ),
        get_subchunk_sw_size_tokens=lambda kg: subchunk_sw_tokens[kg],
    )
    cache_context = MagicMock()
    cache_context.lmcache_tokens_per_chunk = chunk_size
    cache_context.kv_layer_groups_manager = kvlgm
    cache_context.calculate_num_blocks.side_effect = (
        lambda tokens, kg: tokens // block_size
    )
    cache_context.stage_block_ids.side_effect = lambda ids: ids
    cache_context.max_batch_size = 4

    transfer_calls: list[tuple[int, list[Any]]] = []

    def fake_transfer(
        block_ids: Any,
        memory_objs: list[Any],
        *,
        object_group_id: int,
        batch_size: int,
        skip_first_n_tokens: int,
        direction: Any,
        transfer_key: str,
        block_ids_host: Any = (),
    ) -> None:
        transfer_calls.append((object_group_id, list(memory_objs)))

    cache_context.transfer_object_group.side_effect = fake_transfer

    entry = ContextEntry(
        cache_context=cache_context,
        model_name="m",
        world_size=1,
        event_backend=MagicMock(),
        token_hasher=TokenHasher(chunk_size),
    )
    monkeypatch.setattr(
        module, "get_and_touch_context_entry", MagicMock(return_value=entry)
    )

    obj_keys = [
        [f"g{g}c{c}" for c in range(num_chunks)] for g in range(num_object_groups)
    ]
    reserved_calls: list[list[str]] = []

    def fake_reserve_write(keys: list[str], layout: Any) -> dict[str, MagicMock]:
        reserved_calls.append(list(keys))
        return {k: MagicMock(get_size=MagicMock(return_value=10)) for k in keys}

    ctx = MagicMock()
    ctx.null_block_id = null_block_id
    ctx.resolve_obj_keys.return_value = obj_keys
    ctx.storage_manager.reserve_write.side_effect = fake_reserve_write
    ctx.event_bus.has_subscribers.return_value = False
    module._ctx = ctx

    monkeypatch.setattr(
        mod, "downsample_and_stage_block_ids", downsample_and_stage_block_ids
    )
    monkeypatch.setattr(mod, "get_layout_desc", lambda *a, **k: object())
    monkeypatch.setattr(mod, "submit_callback_to_stream", lambda *a, **k: None)
    monkeypatch.setattr(mod, "torch_dev", MagicMock())
    monkeypatch.setattr(mod, "Event", MagicMock())

    return module, reserved_calls, transfer_calls


def test_store_skips_swa_chunk_containing_partial_null_block_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SWA chunk with any freed/null block 0 in its kept slice (e.g. partial
    chunk after ``SlidingWindowManager.remove_skipped_blocks``) must be
    skipped on D2H STORE instead of copying block 0 garbage into shared L1."""
    module, reserved_calls, transfer_calls = _make_store_module(
        monkeypatch,
        num_chunks=3,
        chunk_size=256,
        block_size=64,  # 4 blocks per chunk
        object_groups=[_og([0]), _og([1])],
        num_chunks_in_sw=[-1, 4],
        subchunk_sw_tokens=[256, 256],
        group_kinds=("attention", "attention"),
        null_block_id=0,
    )
    # Group 0 (full attention): all real blocks across 3 chunks.
    # Group 1 (SWA):
    #   chunk 0 = [0, 0, 0, 0]   (all-null)
    #   chunk 1 = [0, 0, 11, 12] (partial-null: block 0 evicted!)
    #   chunk 2 = [13, 14, 15, 16] (valid)
    gpu_block_ids = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
        [0, 0, 0, 0, 0, 0, 11, 12, 13, 14, 15, 16],
    ]
    key: Any = SimpleNamespace(
        request_id="req-swa-null",
        worker_id=1,
        has_unfull_chunk=_no_unfull,
    )

    _handle, ok, mask = module.store_with_chunk_mask(key, 1, gpu_block_ids, b"ev")

    assert ok is True
    assert reserved_calls == [
        ["g0c0", "g0c1", "g0c2"],
        ["g1c2"],
    ]
    # Group 1 D2H receives None for both chunk 0 and chunk 1 so block 0 is
    # never copied into L1.
    assert [o is None for o in transfer_calls[1][1]] == [True, True, False]
    assert mask == [False, False, True]


def test_store_subchunk_swa_checks_only_kept_tail_slice_for_null_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """For sub-chunk SWA (e.g. chunk=256, block=32 -> 8 blocks/chunk,
    subchunk_sw=64 -> keep last 2 blocks), null blocks in the discarded
    leading 6 blocks must not prevent storing, whereas any null block inside
    the kept last 2 blocks must skip the chunk."""
    module, reserved_calls, transfer_calls = _make_store_module(
        monkeypatch,
        num_chunks=3,
        chunk_size=256,
        block_size=32,  # 8 blocks per chunk
        object_groups=[_og([0]), _og([1])],
        num_chunks_in_sw=[-1, 1],
        subchunk_sw_tokens=[256, 64],  # keep last 2 blocks of kg 1
        group_kinds=("attention", "attention"),
        null_block_id=0,
    )
    gpu_block_ids = [
        list(range(1, 25)),
        # chunk 0: leading 6 blocks null, kept tail [21, 22] valid -> STORE
        [0, 0, 0, 0, 0, 0, 21, 22]
        # chunk 1: kept tail [0, 38] has null block 0 -> SKIP
        + [31, 32, 33, 34, 35, 36, 0, 38]
        # chunk 2: all real -> STORE
        + [41, 42, 43, 44, 45, 46, 47, 48],
    ]
    key: Any = SimpleNamespace(
        request_id="req-subchunk-swa",
        worker_id=1,
        has_unfull_chunk=_no_unfull,
    )

    _handle, ok, mask = module.store_with_chunk_mask(key, 1, gpu_block_ids, b"ev")

    assert ok is True
    assert reserved_calls == [
        ["g0c0", "g0c1", "g0c2"],
        ["g1c0", "g1c2"],
    ]
    assert [o is None for o in transfer_calls[1][1]] == [False, True, False]
    assert mask == [True, False, True]


@pytest.mark.parametrize(
    ("subchunk_sw", "expected_g1_keys", "expected_mask"),
    [
        # keep_bpc=2: [-1, 5] puts null_block_id=-1 inside kept slice -> skipped.
        (128, ["g1c2"], [False, False, True]),
        # keep_bpc=1 (align-mode Mamba 1-block window): [-1, 5] keeps [5] ->
        # stored; [5, -1] keeps [-1] -> skipped.
        (64, ["g1c0", "g1c2"], [True, False, True]),
    ],
)
def test_store_recurrent_group_skips_null_in_kept_tail_with_custom_null_id(
    monkeypatch: pytest.MonkeyPatch,
    subchunk_sw: int,
    expected_g1_keys: list[str],
    expected_mask: list[bool],
) -> None:
    """Recurrent group respects custom ``null_block_id=-1`` and checks only
    the kept tail blocks of each chunk."""
    module, reserved_calls, _transfers = _make_store_module(
        monkeypatch,
        num_chunks=3,
        chunk_size=128,
        block_size=64,  # 2 blocks per chunk
        object_groups=[_og([0]), _og([1])],
        num_chunks_in_sw=[-1, 1],
        subchunk_sw_tokens=[128, subchunk_sw],
        group_kinds=("attention", "recurrent"),
        null_block_id=-1,
    )
    gpu_block_ids = [
        [0, 1, 2, 3, 4, 5],  # page 0 is real when null_block_id=-1
        # chunk 0: [-1, 5], chunk 1: [5, -1], chunk 2: [0, 7] (page 0 real!)
        [-1, 5, 5, -1, 0, 7],
    ]
    key: Any = SimpleNamespace(
        request_id="req-recurrent-null",
        worker_id=1,
        has_unfull_chunk=_no_unfull,
    )

    _handle, ok, mask = module.store_with_chunk_mask(key, 1, gpu_block_ids, b"ev")

    assert ok is True
    assert reserved_calls == [
        ["g0c0", "g0c1", "g0c2"],
        expected_g1_keys,
    ]
    assert mask == expected_mask


def test_store_full_attention_group_unaffected_and_multi_kg_swa_checked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full-attention groups (``window = -1``) are unaffected by the windowed
    null-block guard, while a windowed object group spanning multiple kernel
    groups skips a chunk if any of its kernel groups has ``null_block_id`` in
    its kept tail slice."""
    module, reserved_calls, transfer_calls = _make_store_module(
        monkeypatch,
        num_chunks=2,
        chunk_size=128,
        block_size=64,  # 2 blocks per chunk
        object_groups=[_og([0]), _og([1, 2])],
        num_chunks_in_sw=[-1, 2],
        subchunk_sw_tokens=[128, 128, 128],
        group_kinds=("attention", "attention"),
        null_block_id=0,
    )
    gpu_block_ids = [
        # Group 0 (full attention, kg 0): partial-zero chunk [0, 1] is NOT
        # skipped by the SWA/recurrent guard.
        [0, 1, 2, 3],
        # Group 1 (SWA, kg 1 & kg 2):
        #   chunk 0: kg 1 = [10, 11] (valid), kg 2 = [0, 21] (null!) -> SKIP
        #   chunk 1: kg 1 = [12, 13] (valid), kg 2 = [22, 23] (valid) -> STORE
        [10, 11, 12, 13],
        [0, 21, 22, 23],
    ]
    key: Any = SimpleNamespace(
        request_id="req-multi-kg-swa",
        worker_id=1,
        has_unfull_chunk=_no_unfull,
    )

    _handle, ok, mask = module.store_with_chunk_mask(key, 1, gpu_block_ids, b"ev")

    assert ok is True
    assert reserved_calls == [
        ["g0c0", "g0c1"],
        ["g1c1"],
    ]
    assert [o is None for o in transfer_calls[1][1]] == [True, False]
    assert mask == [False, True]
