# SPDX-License-Identifier: Apache-2.0
"""Tests for the mamba store-skip / retrieve-window logic in
``lmcache_driven_transfer``.

- ``all_null_chunk_masks`` (store side): mark chunks whose block ids are all the
  null block so ``store`` never commits them.
- ``retrieve`` (read side): read/transfer only each object group's in-window
  suffix, None-padding the skipped prefix so the transfer path is unchanged.
"""

# Standard
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, call

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as mod
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
    all_null_chunk_masks,
)
from lmcache.v1.multiprocess.object_group_transfer import (
    DeferredBlockIds,
    downsample_and_stage_block_ids,
)
from lmcache.v1.multiprocess.object_group_transfer.dma_context import (
    UnconfirmedDMAError,
)
from tests.v1.distributed.utils import ROUND_ROBIN_WRITE_POLICY

# ------------------------------------------------------------------ #
#  all_null_chunk_masks (store-side skip)                              #
# ------------------------------------------------------------------ #


def _og(kernel_group_indices):
    return ObjectGroupInfo(kernel_group_indices=list(kernel_group_indices))


def test_full_attention_group_never_null():
    # One real block per chunk -> nothing skipped.
    masks = all_null_chunk_masks(
        block_ids=[[1, 2, 3]],
        object_groups=[_og([0])],
        blocks_per_chunk=[1],
        num_chunks=3,
    )
    assert masks == [[False, False, False]]


def test_mamba_group_one_block_per_chunk_marks_null_prefix():
    # Align-mamba: only the last block is real; earlier chunks are the null
    # block (id 0) and must be marked skippable.
    masks = all_null_chunk_masks(
        block_ids=[[0, 0, 0, 7]],
        object_groups=[_og([0])],
        blocks_per_chunk=[1],
        num_chunks=4,
    )
    assert masks == [[True, True, True, False]]


def test_multi_block_per_chunk_null_only_when_all_blocks_zero():
    # chunk size = 2 blocks. Chunk 0 = [0, 0] (null), chunk 1 = [0, 9] (has a
    # real block in its second slot) -> not null.
    masks = all_null_chunk_masks(
        block_ids=[[0, 0, 0, 9]],
        object_groups=[_og([0])],
        blocks_per_chunk=[2],
        num_chunks=2,
    )
    assert masks == [[True, False]]


def test_two_object_groups_independent():
    # Group 0 = full attention (kernel group 0, all real); group 1 = mamba
    # (kernel group 1, null prefix). Masks are per object group.
    masks = all_null_chunk_masks(
        block_ids=[[1, 2, 3], [0, 0, 5]],
        object_groups=[_og([0]), _og([1])],
        blocks_per_chunk=[1, 1],
        num_chunks=3,
    )
    assert masks == [[False, False, False], [True, True, False]]


def test_object_group_null_only_when_all_its_kernel_groups_null():
    # An object group spanning two kernel groups: a chunk is null only if every
    # kernel group's blocks for that chunk are null.
    masks = all_null_chunk_masks(
        block_ids=[[0, 0], [0, 4]],
        object_groups=[_og([0, 1])],
        blocks_per_chunk=[1, 1],
        num_chunks=2,
    )
    # chunk 0: kg0=0 and kg1=0 -> null; chunk 1: kg0=0 but kg1=4 -> not null.
    assert masks == [[True, False]]


def test_zero_is_real_with_negative_null_block() -> None:
    masks = all_null_chunk_masks([[0, 0]], [_og([0])], [1], 2, -1)
    assert masks == [[False, False]]


def test_negative_null_marker_preserves_checkpoint_zero() -> None:
    masks = all_null_chunk_masks([[-1, 0, -1, 1]], [_og([0])], [1], 4, -1)
    assert masks == [[True, False, True, False]]


def _staging_context(
    num_kernel_groups: int,
    object_groups: list[ObjectGroupInfo],
    *,
    window_tokens: int = 2,
) -> MagicMock:
    """Build a CPU-only context that captures staged block IDs."""
    context = MagicMock()
    context.lmcache_tokens_per_chunk = 2
    context.calculate_num_blocks.side_effect = lambda tokens, group: tokens
    context.kv_layer_groups_manager = SimpleNamespace(
        num_kernel_groups=num_kernel_groups,
        object_groups=object_groups,
        get_subchunk_sw_size_tokens=lambda group: window_tokens,
    )
    context.stage_block_ids.side_effect = lambda ids: ids
    return context


# ------------------------------------------------------------------ #
#  retrieve (read-side window)                                         #
# ------------------------------------------------------------------ #


def _make_module(monkeypatch, num_chunks, num_chunks_in_sw, group_kinds=()):
    """Build an LMCacheDrivenTransferModule with its collaborators mocked, and
    return (module, read_calls, transfer_calls) capturing what retrieve reads
    and transfers per object group."""
    num_object_groups = len(num_chunks_in_sw)

    module = LMCacheDrivenTransferModule.__new__(LMCacheDrivenTransferModule)

    kvlgm = SimpleNamespace(
        num_object_groups=num_object_groups,
        num_kernel_groups=num_object_groups,
        get_attn_desc=lambda: SimpleNamespace(
            num_chunks_in_sw=num_chunks_in_sw, group_kinds=tuple(group_kinds)
        ),
        object_groups=[],
    )
    cache_context = MagicMock()
    cache_context.kv_layer_groups_manager = kvlgm
    cache_context.calculate_num_blocks.return_value = 1  # 1 block per chunk
    cache_context.max_batch_size = 8

    event_backend = MagicMock()
    entry = SimpleNamespace(
        cache_context=cache_context,
        model_name="m",
        event_backend=event_backend,
        chunk_size=256,
    )
    module.get_and_touch_context_entry = MagicMock(return_value=entry)

    # Object keys: one distinct key per (group, chunk).
    obj_keys = [
        [f"g{g}c{c}" for c in range(num_chunks)] for g in range(num_object_groups)
    ]
    ctx = MagicMock()
    ctx.get_read_owners.return_value = None
    ctx.default_chunk_size = 128
    ctx.null_block_id = 0
    ctx.resolve_obj_keys.return_value = obj_keys
    ctx.layout_desc_registry.get_chunk_size.return_value = 256

    read_calls: list[list[str]] = []

    def fake_read(keys, l1_owners=None):
        read_calls.append(list(keys))
        return list(keys), [
            MagicMock(get_size=MagicMock(return_value=10)) for _ in keys
        ]

    ctx.storage_manager.unsafe_read = MagicMock(side_effect=fake_read)
    module._ctx = ctx

    transfer_calls: list[tuple[int, list]] = []

    def fake_transfer(
        block_ids,
        memory_objs,
        *,
        object_group_id,
        batch_size,
        skip_first_n_tokens,
        direction,
        transfer_key,
        block_ids_host=(),
    ):
        transfer_calls.append((object_group_id, list(memory_objs)))

    cache_context.transfer_object_group.side_effect = fake_transfer
    monkeypatch.setattr(mod, "downsample_and_stage_block_ids", lambda cc, b: b)
    monkeypatch.setattr(mod, "submit_callback_to_stream", lambda *a, **k: None)
    monkeypatch.setattr(mod, "torch_dev", MagicMock())
    monkeypatch.setattr(mod, "Event", MagicMock())

    return module, read_calls, transfer_calls


def _make_checkpoint_module(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[LMCacheDrivenTransferModule, MagicMock, list, list]:
    module, reads, transfers = _make_module(monkeypatch, 2, [-1, 1])
    context = _staging_context(3, [_og([0]), _og([1, 2])])
    context.kv_layer_groups_manager.num_object_groups = 2
    context.kv_layer_groups_manager.get_attn_desc = lambda: SimpleNamespace(
        num_chunks_in_sw=[-1, 1], group_kinds=("attention", "recurrent")
    )
    entry = module.get_and_touch_context_entry(1)
    # Keep recording the copies made through the replacement context.
    context.transfer_object_group = entry.cache_context.transfer_object_group
    entry.cache_context = context
    entry.chunk_size = 2
    module.context.default_chunk_size = 1
    module.context.layout_desc_registry.get_chunk_size.return_value = 2
    module.context.null_block_id = -1
    module.context.session_manager.get.return_value = None
    module.context.storage_manager.reserve_write_with_status.side_effect = (
        lambda keys, layout, is_temporary=False: (
            {key: MagicMock(get_size=MagicMock(return_value=10)) for key in keys},
            {},
        )
    )
    monkeypatch.setattr(
        mod, "downsample_and_stage_block_ids", downsample_and_stage_block_ids
    )
    monkeypatch.setattr(mod, "get_layout_desc", lambda *a, **kw: object())
    return module, context, reads, transfers


def test_store_reserves_real_page_zero_and_only_present_state_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module, context, _reads, transfers = _make_checkpoint_module(monkeypatch)
    _handle, ok = module.store(
        SimpleNamespace(request_id="req", worker_id=1, has_unfull_chunk=_no_unfull),
        1,
        [[0, 1, 2, 3], [-1, -1, 0, 1], [-1, -1, 2, 3]],
        b"producer",
    )
    assert ok
    assert [
        call.args[0]
        for call in cast(
            MagicMock, module.context.storage_manager.reserve_write_with_status
        ).call_args_list
    ] == [["g0c0", "g0c1"], ["g1c1"]]
    assert [obj is None for obj in transfers[1][1]] == [True, False]
    assert context.stage_block_ids.call_args.args[0] == [
        [0, 1, 2, 3],
        [-1, -1, 0, 1],
        [-1, -1, 2, 3],
    ]
    assert context.calculate_num_blocks.call_args_list[:3] == [
        call(2, 0),
        call(2, 1),
        call(2, 2),
    ]


def test_store_skip_chunks_drops_caller_masked_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller-masked chunk (blend ``--enable-dedup-content-kv``) is never
    reserved in any object group and reports False in the stored mask."""
    module, _context, _reads, _transfers = _make_checkpoint_module(monkeypatch)
    key: Any = SimpleNamespace(
        request_id="req", worker_id=1, has_unfull_chunk=_no_unfull
    )
    _handle, ok, mask = module.store_with_chunk_mask(
        key,
        1,
        [[0, 1, 2, 3], [-1, -1, 0, 1], [-1, -1, 2, 3]],
        b"producer",
        skip_chunks=[False, True],
    )
    assert ok
    reserved = [
        call.args[0]
        for call in cast(
            MagicMock, module.context.storage_manager.reserve_write_with_status
        ).call_args_list
    ]
    assert all("g0c1" not in keys and "g1c1" not in keys for keys in reserved)
    assert ["g0c0"] in reserved
    assert mask[1] is False


@pytest.mark.parametrize(
    ("mask_object_groups", "expected"),
    [(None, [False, True]), ([0], [True, True]), ([1], [False, True])],
)
def test_store_mask_checks_only_the_requested_object_groups(
    monkeypatch: pytest.MonkeyPatch,
    mask_object_groups: list[int] | None,
    expected: list[bool],
) -> None:
    """Chunk 0's recurrent-state blocks are all null (align-mode Mamba keeps
    state for the checkpoint chunk only), so that group skips it. Checking
    every group reports chunk 0 unstored; checking only the attention group
    reports it stored."""
    module, _context, _reads, _transfers = _make_checkpoint_module(monkeypatch)
    key: Any = SimpleNamespace(
        request_id="req", worker_id=1, has_unfull_chunk=_no_unfull
    )
    _handle, ok, mask = module.store_with_chunk_mask(
        key,
        1,
        [[0, 1, 2, 3], [-1, -1, 0, 1], [-1, -1, 2, 3]],
        b"producer",
        mask_object_groups=mask_object_groups,
    )
    assert ok
    assert mask == expected


def test_retrieve_reads_and_transfers_only_in_window(monkeypatch):
    # Group 0 = full attention (-1): whole prefix; group 1 = mamba window 1:
    # only the last chunk.
    num_chunks = 5
    module, read_calls, transfer_calls = _make_module(
        monkeypatch, num_chunks, num_chunks_in_sw=[-1, 1]
    )
    # 1 block per chunk -> block-id lists of length num_chunks (avoid underflow).
    gpu_block_ids = [[1, 2, 3, 4, 5], [0, 0, 0, 0, 9]]

    _handle, ok = module.retrieve(
        key=SimpleNamespace(
            request_id="req", cache_salt="salt", has_unfull_chunk=_no_unfull
        ),
        instance_id=1,
        gpu_block_ids=gpu_block_ids,
        event_ipc_handle=b"x",
    )
    assert ok is True

    # Full-attention group reads all 5 keys; mamba group reads only the last.
    assert read_calls[0] == [f"g0c{c}" for c in range(5)]
    assert read_calls[1] == ["g1c4"]

    # memory_objs handed to the transfer stay full-length; the mamba group's
    # skipped prefix is None-padded (skip = num_chunks - window = 4).
    grp0, mem0 = transfer_calls[0]
    grp1, mem1 = transfer_calls[1]
    assert grp0 == 0 and len(mem0) == 5 and all(o is not None for o in mem0)
    assert grp1 == 1 and len(mem1) == 5
    assert [o is None for o in mem1] == [True, True, True, True, False]


def test_retrieve_full_attention_only_reads_everything(monkeypatch):
    # No sliding-window group: behavior is unchanged (read all, no None-pad).
    num_chunks = 3
    module, read_calls, transfer_calls = _make_module(
        monkeypatch, num_chunks, num_chunks_in_sw=[-1]
    )
    _handle, ok = module.retrieve(
        key=SimpleNamespace(
            request_id="req", cache_salt="salt", has_unfull_chunk=_no_unfull
        ),
        instance_id=1,
        gpu_block_ids=[[1, 2, 3]],
        event_ipc_handle=b"x",
    )
    assert ok is True
    assert read_calls == [["g0c0", "g0c1", "g0c2"]]
    _grp, mem = transfer_calls[0]
    assert len(mem) == 3 and all(o is not None for o in mem)
    entry = module.get_and_touch_context_entry(1)
    assert entry is not None
    cache_context = entry.cache_context
    assert cache_context.calculate_num_blocks.call_args_list[0] == call(256, 0)


def test_retrieve_never_reads_aux_groups(monkeypatch):
    """The std retrieve skips connector-private aux object groups.

    Their consumer is the CB retrieve, the op's block-id entry for them is a
    discard placeholder, and the lookup does not lock their keys -- reading
    them here would be an unlocked read of a plane nobody consumes.
    """
    num_chunks = 3
    module, read_calls, transfer_calls = _make_module(
        monkeypatch,
        num_chunks,
        num_chunks_in_sw=[1, -1, -1],
        group_kinds=("recurrent", "attention", "aux"),
    )
    gpu_block_ids = [[0, 0, 7], [1, 2, 3], [9, 9, 9]]

    _handle, ok = module.retrieve(
        key=SimpleNamespace(
            request_id="req", cache_salt="salt", has_unfull_chunk=_no_unfull
        ),
        instance_id=1,
        gpu_block_ids=gpu_block_ids,
        event_ipc_handle=b"x",
    )
    assert ok is True

    # Recurrent group reads its one-block window; attention reads everything;
    # the aux group is read by NOBODY and transferred by nobody.
    assert read_calls == [["g0c2"], [f"g1c{c}" for c in range(3)]]
    assert [g for g, _ in transfer_calls] == [0, 1]


def test_failed_copy_releases_all_retained_owners_on_stream(monkeypatch):
    module, reads, _ = _make_module(monkeypatch, 2, [-1, 1])
    cache_context = module.get_and_touch_context_entry(1).cache_context
    cache_context.hold_imported_event.return_value = 7
    owners = {"g0c0": 10, "g0c1": 10, "g1c1": 20}
    completion = [(10, ["g0c0", "g0c1"]), (20, ["g1c1"])]
    module.context.get_read_owners.return_value = owners
    module.context.storage_manager.prepare_read_completion.return_value = completion
    callback = MagicMock()
    monkeypatch.setattr(mod, "submit_callback_to_stream", callback)
    cache_context.transfer_object_group.side_effect = RuntimeError(
        "partly enqueued transfer"
    )
    _, ok = module.retrieve(
        SimpleNamespace(
            request_id="req", cache_salt="salt", has_unfull_chunk=_no_unfull
        ),
        1,
        [[1, 2], [0, 3]],
        b"producer",
    )
    assert not ok
    assert reads == [["g0c0", "g0c1"]]
    module.context.storage_manager.prepare_read_completion.assert_called_once_with(
        ["g0c0", "g0c1", "g1c1"], owners
    )
    assert callback.call_args_list == [
        call(cache_context.cupy_stream, "release_imported_event", (1, 7)),
        call(cache_context.cupy_stream, "finish_read_by_owner", completion),
    ]
    module.context.storage_manager.finish_read_prefetched.assert_not_called()


def test_a_copy_that_may_still_run_is_not_signalled_as_done(monkeypatch):
    """The engine gets an error, not a completion event, and the read locks
    stay: the objects and the blocks may still be in use."""
    module, _, _ = _make_module(monkeypatch, 2, [-1])
    cache_context = module.get_and_touch_context_entry(1).cache_context
    module.context.get_read_owners.return_value = {"g0c0": 10, "g0c1": 10}
    callback = MagicMock()
    monkeypatch.setattr(mod, "submit_callback_to_stream", callback)
    cache_context.transfer_object_group.side_effect = UnconfirmedDMAError(
        "slot stream did not drain"
    )
    with pytest.raises(UnconfirmedDMAError):
        module.retrieve(
            SimpleNamespace(
                request_id="req", cache_salt="salt", has_unfull_chunk=_no_unfull
            ),
            1,
            [[1, 2]],
            b"producer",
        )
    assert "finish_read_by_owner" not in [c.args[1] for c in callback.call_args_list]


def test_a_store_whose_copy_may_still_run_keeps_its_reservations(monkeypatch):
    """Aborting would free slab space a write may still land in."""
    module, context, _reads, _transfers = _make_checkpoint_module(monkeypatch)
    callback = MagicMock()
    monkeypatch.setattr(mod, "submit_callback_to_stream", callback)
    context.transfer_object_group.side_effect = UnconfirmedDMAError(
        "slot stream did not drain"
    )
    with pytest.raises(UnconfirmedDMAError):
        module.store(
            SimpleNamespace(request_id="req", worker_id=1, has_unfull_chunk=_no_unfull),
            1,
            [[0, 1, 2, 3], [-1, -1, 0, 1], [-1, -1, 2, 3]],
            b"producer",
        )
    queued = [c.args[1] for c in callback.call_args_list]
    assert "abort_write" not in queued and "finish_write" not in queued


# ------------------------------------------------------------------ #
#  downsample_and_stage_block_ids (DSv4 sub-chunk SWA)
# ------------------------------------------------------------------ #


def _dsv4_swa_cache_context(chunk_tokens: int, sw_tokens: int, tpb: int):
    """Fake context: slots_per_block == tpb so calculate_num_blocks = tokens/tpb."""

    def calculate_num_blocks(num_tokens: int, kernel_group_idx: int) -> int:
        del kernel_group_idx
        return num_tokens // tpb

    kgm = SimpleNamespace(
        num_kernel_groups=1,
        get_subchunk_sw_size_tokens=lambda kg: sw_tokens,
    )
    ctx = SimpleNamespace(
        kv_layer_groups_manager=kgm,
        lmcache_tokens_per_chunk=chunk_tokens,
        calculate_num_blocks=calculate_num_blocks,
        stage_block_ids=lambda ids: ids,
    )
    return ctx


def test_downsample_keeps_last_window_of_each_chunk_dsv4_swa():
    """DSv4 SWA: chunk 4096, window 128, tpb 32 → keep last 4 block ids / chunk."""
    chunk, sw, tpb, n_chunks = 4096, 128, 32, 19
    ctx = _dsv4_swa_cache_context(chunk, sw, tpb)
    bpc = chunk // tpb  # 128
    keep = sw // tpb  # 4
    original = list(range(n_chunks * bpc))
    out = mod.downsample_and_stage_block_ids(ctx, [list(original)])
    assert len(out[0]) == n_chunks * keep
    for c in range(n_chunks):
        src = original[c * bpc : (c + 1) * bpc]
        got = out[0][c * keep : (c + 1) * keep]
        assert got == src[-keep:]
    # Retrieve of the last object uses start_object_idx = n_chunks-1.
    start = (n_chunks - 1) * keep
    assert out[0][start:] == original[-keep:]


def test_downsample_full_attention_keeps_every_block():
    chunk, tpb, n_chunks = 4096, 128, 19
    ctx = _dsv4_swa_cache_context(chunk, sw_tokens=chunk, tpb=tpb)
    bpc = chunk // tpb
    raw = [list(range(n_chunks * bpc))]
    out = mod.downsample_and_stage_block_ids(ctx, [list(raw[0])])
    assert out[0] == raw[0]


# ------------------------------------------------------------------ #
#  unfull chunk (store / retrieve in the same transaction)             #
# ------------------------------------------------------------------ #


# What the ``transfer_unfull_chunk`` doubles below report as copied, per call.
_UNFULL_COPIED_BYTES = 7


def _end_marker_bytes(event_type: EventType) -> int:
    """``total_bytes`` of the last end marker of ``event_type``.

    ``_make_module`` replaces the module's ``Event`` with a mock, so the
    markers are read from its calls.
    """
    markers = [
        built.kwargs
        for built in cast(MagicMock, mod.Event).call_args_list
        if built.kwargs.get("event_type") == event_type
    ]
    assert markers, f"no {event_type} marker was built"
    return markers[-1]["metadata"]["total_bytes"]


def _unfull_key(**kwargs):
    return SimpleNamespace(
        request_id="req",
        model_name="m",
        world_size=1,
        worker_id=1,
        cache_salt="salt",
        end=3,
        has_unfull_chunk=lambda chunk_size: True,
        **kwargs,
    )


def _make_unfull_store_module(monkeypatch, obj_keys):
    """``obj_keys`` lists each object group's keys, its unfull chunk's last."""
    module, context, _reads, _transfers = _make_checkpoint_module(monkeypatch)
    module.context.resolve_obj_keys.return_value = [keys[:-1] for keys in obj_keys]
    module.context.resolve_unfull_chunk_obj_keys.return_value = [
        keys[-1] for keys in obj_keys
    ]
    reserved: list[tuple[list, bool]] = []

    def reserve_write_with_status(keys, layout, is_temporary=False):
        reserved.append((list(keys), is_temporary))
        return (
            {key: MagicMock(get_size=MagicMock(return_value=10)) for key in keys},
            {},
        )

    module.context.storage_manager.reserve_write_with_status.side_effect = (
        reserve_write_with_status
    )
    unfull_transfers: list[tuple[int, list, list]] = []

    def transfer_unfull_chunk(
        cc,
        block_ids,
        skips,
        leads,
        memory_obj,
        group,
        buffer,
        direction,
    ):
        # The handler hands over the fitted lists unstaged: only the staged
        # path copies them to the GPU.
        assert isinstance(block_ids, DeferredBlockIds)
        assert all(
            staged.args[0] is not block_ids.host
            for staged in cc.stage_block_ids.call_args_list
        )
        unfull_transfers.append((group, list(block_ids.host), list(skips)))
        return _UNFULL_COPIED_BYTES

    monkeypatch.setattr(mod, "transfer_unfull_chunk", transfer_unfull_chunk)
    monkeypatch.setattr(mod, "get_unfull_chunk_layout_desc", lambda *a: object())
    monkeypatch.setattr(mod, "get_unfull_chunk_staging_buffer", lambda *a: object())
    return module, reserved, unfull_transfers


@pytest.mark.parametrize("unfull", [False, True], ids=["full-group", "unfull-group"])
def test_store_aborts_staged_objects_on_l1_oom(
    monkeypatch: pytest.MonkeyPatch, unfull: bool
) -> None:
    """A later allocation failure aborts the rank's store, so retry can commit."""
    full_keys = [ObjectKey(bytes([i]), "m", 0) for i in range(2)]
    tail_keys = [ObjectKey(bytes([i]), "m", 0) for i in range(2, 4)]
    module, _, _ = _make_unfull_store_module(
        monkeypatch,
        [[full, tail] for full, tail in zip(full_keys, tail_keys, strict=True)],
    )
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=1024 * 1024, use_lazy=False, align_bytes=4096
            ),
            write_ttl_seconds=600,
            read_ttl_seconds=300,
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
    )
    small = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])
    too_large = MemoryLayoutDesc([torch.Size([2 * 1024 * 1024])], [torch.uint8])
    group_layouts = [small, too_large if not unfull else small]
    tail_layouts = [small, too_large]
    monkeypatch.setattr(
        mod,
        "get_layout_desc",
        lambda cc, size, object_group_id: group_layouts[object_group_id],
    )
    monkeypatch.setattr(
        mod, "get_unfull_chunk_layout_desc", lambda cc, group: tail_layouts[group]
    )
    callback = MagicMock()
    monkeypatch.setattr(mod, "submit_callback_to_stream", callback)
    key: Any
    if unfull:
        key = _unfull_key(request_configs={"lmcache.temporary_unfull_chunk": True})
        block_ids = [[0, 1, 5], [0, 1, 6], [0, 1, 7]]
    else:
        key = SimpleNamespace(
            request_id="req", worker_id=1, has_unfull_chunk=_no_unfull
        )
        block_ids = [[0, 1], [0, 1], [0, 1]]
    storage = StorageManager(config)
    try:
        monkeypatch.setattr(module.context, "storage_manager", storage)
        _, ok, mask = module.store_with_chunk_mask(key, 1, block_ids, b"producer")
        assert not ok
        assert mask == [False] * (2 if unfull else 1)
        assert _end_marker_bytes(EventType.MP_STORE_END) == 0
        writes = [
            (kind, owners)
            for _, kind, owners in (c.args for c in callback.call_args_list)
            if kind in {"abort_write", "finish_write"}
        ]
        assert len(writes) == 1 and writes[0][0] == "abort_write"
        _, owners = writes[0]
        assert set(owners) == set(
            full_keys + tail_keys[:1] if unfull else full_keys[:1]
        )
        # Run the queued storage callback, then retry while the write TTL is live.
        storage.abort_write(list(owners), owners)
        callback.reset_mock()
        group_layouts[1] = tail_layouts[1] = small
        _, ok, mask = module.store_with_chunk_mask(key, 1, block_ids, b"producer")
        assert ok
        assert mask == [True] * (2 if unfull else 1)
        _, kind, owners = callback.call_args.args
        assert kind == "finish_write"
        storage.finish_write(list(owners), owners)

        # Already resident groups still skip without failing the request.
        _, ok, mask = module.store_with_chunk_mask(key, 1, block_ids, b"producer")
        assert ok
        assert mask == [False] * (2 if unfull else 1)
    finally:
        storage.close()


def test_store_aborts_successful_reservation_in_split_l1_group(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An OOM on one L1 also aborts siblings staged by that reservation call."""
    module, _, _, _ = _make_checkpoint_module(monkeypatch)
    full_keys = [ObjectKey(bytes([i]), "m", 0) for i in range(4)]
    monkeypatch.setattr(
        module.context,
        "resolve_obj_keys",
        MagicMock(return_value=[full_keys[:2], full_keys[2:]]),
    )
    layout = MemoryLayoutDesc([torch.Size([4096])], [torch.uint8])
    monkeypatch.setattr(mod, "get_layout_desc", lambda *a, **kw: layout)
    callback = MagicMock()
    monkeypatch.setattr(mod, "submit_callback_to_stream", callback)
    primary = L1ManagerConfig(
        L1MemoryManagerConfig(size_in_bytes=16384, use_lazy=False, shm_name="")
    )
    secondary = L1ManagerConfig(
        L1MemoryManagerConfig(size_in_bytes=4096, use_lazy=False, shm_name=""),
        tag="secondary",
    )
    storage = StorageManager(
        StorageManagerConfig(
            l1_manager_config=primary,
            l1_manager_configs=[primary, secondary],
            eviction_config=EvictionConfig("noop"),
            write_policy=ROUND_ROBIN_WRITE_POLICY,
        )
    )
    try:
        monkeypatch.setattr(module.context, "storage_manager", storage)
        initial_keys = [ObjectKey(bytes([i]), "m", 0) for i in range(4, 6)]
        initial = storage.reserve_write(initial_keys, layout)
        assert list(initial) == initial_keys
        storage.finish_write(initial_keys, l1_owners_of(initial))

        key = IPCCacheServerKey(
            model_name="m",
            world_size=2,
            worker_id=1,
            token_bytes=pack_token_ids(range(4)),
            start=0,
            end=4,
            request_id="req",
        )
        blocks = [[0, 1, 2, 3]] * 3
        _, ok, mask = module.store_with_chunk_mask(key, 1, blocks, b"producer")
        assert not ok and mask == [False, False]
        _, kind, owners = callback.call_args.args
        assert kind == "abort_write"
        assert owners == {full_keys[0]: initial[initial_keys[0]].get_l1_manager()}
        storage.abort_write(list(owners), owners)
        assert all(l1.get_staging_memory_usage() == 0 for l1 in storage.l1_managers())
        assert storage.delete_l1_keys(initial_keys) == (2, 0)
    finally:
        storage.close()


def test_store_of_only_an_unfull_chunk_reserves_temporary_objects(monkeypatch):
    module, reserved, unfull_transfers = _make_unfull_store_module(
        monkeypatch, [["g0u"], ["g1u"]]
    )

    _handle, ok, mask = module.store_with_chunk_mask(
        _unfull_key(request_configs={"lmcache.temporary_unfull_chunk": True}),
        1,
        [[5], [6], [7]],
        b"producer",
    )

    assert ok and mask == [True]
    assert reserved[-2:] == [(["g0u"], True), (["g1u"], True)]
    # Each list is right-aligned to the 2-block window; the padding is skipped.
    fitted = ([[5, 5], [6, 6], [7, 7]], [1, 1, 1])
    assert unfull_transfers == [(0, *fitted), (1, *fitted)]


def test_store_skips_an_unfull_chunk_that_does_not_fit_the_staging_buffer(
    monkeypatch,
):
    module, reserved, unfull_transfers = _make_unfull_store_module(
        monkeypatch, [["g0c0", "g0u"], ["g1c0", "g1u"]]
    )
    monkeypatch.setattr(
        mod,
        "get_unfull_chunk_staging_buffer",
        lambda cc, group: None if group == 1 else object(),
    )

    _handle, ok, _mask = module.store_with_chunk_mask(
        _unfull_key(request_configs=None),
        1,
        [[0, 1, 5], [-1, 1, 6], [-1, 1, 7]],
        b"producer",
    )

    # The full chunk is still stored; no group of the tail is reserved.
    assert ok
    assert (["g0c0"], False) in reserved
    assert all(keys not in (["g0u"], ["g1u"]) for keys, _ in reserved)
    assert unfull_transfers == []


def test_store_appends_the_unfull_chunk_after_full_chunks(monkeypatch):
    module, reserved, unfull_transfers = _make_unfull_store_module(
        monkeypatch, [["g0c0", "g0u"], ["g1c0", "g1u"]]
    )

    _handle, ok, mask = module.store_with_chunk_mask(
        _unfull_key(request_configs=None),
        1,
        # Two blocks per full chunk, then the unfull chunk's block.
        [[0, 1, 5], [-1, 1, 6], [-1, 1, 7]],
        b"producer",
    )

    assert ok and mask == [True, True]
    assert (["g0c0"], False) in reserved and (["g0u"], False) in reserved
    assert [group for group, _, _ in unfull_transfers] == [0, 1]
    assert unfull_transfers[0][1:] == ([[5, 5], [6, 6], [7, 7]], [1, 1, 1])
    # The end marker counts the bytes that crossed: each full chunk's object
    # (10 bytes in this double) and what each unfull-chunk copy reports, not
    # the unfull chunk's object size.
    full_chunk_bytes = 10 * sum(
        1 for keys, _ in reserved if keys in (["g0c0"], ["g1c0"])
    )
    assert _end_marker_bytes(EventType.MP_STORE_END) == (
        full_chunk_bytes + 2 * _UNFULL_COPIED_BYTES
    )


def test_store_writes_no_unfull_chunk_when_the_server_does_not_store_them(
    monkeypatch,
):
    """Under the ``skip_l1`` store policy nothing would free a tail from L1, so
    the tail is not written; the full chunks of the same store still are."""
    module, reserved, unfull_transfers = _make_unfull_store_module(
        monkeypatch, [["g0c0", "g0u"], ["g1c0", "g1u"]]
    )
    module.context.stores_unfull_chunks = False

    _handle, ok, mask = module.store_with_chunk_mask(
        _unfull_key(request_configs=None),
        1,
        [[0, 1, 5], [-1, 1, 6], [-1, 1, 7]],
        b"producer",
    )

    assert ok and mask == [True, False]
    assert (["g0c0"], False) in reserved
    assert all(keys not in (["g0u"], ["g1u"]) for keys, _ in reserved)
    assert unfull_transfers == []


def test_retrieve_of_only_an_unfull_chunk_skips_aux_groups(monkeypatch):
    module, read_calls, transfer_calls = _make_module(
        monkeypatch,
        1,
        num_chunks_in_sw=[1, -1, -1],
        group_kinds=("recurrent", "attention", "aux"),
    )
    module.context.resolve_obj_keys.return_value = [[], [], []]
    module.context.resolve_unfull_chunk_obj_keys.return_value = ["g0u", "g1u", "g2u"]
    monkeypatch.setattr(
        mod,
        "trim_unfull_chunk_block_ids",
        lambda cc, b, num_tokens, skip_tokens: ([0] * len(b), [0] * len(b)),
    )
    monkeypatch.setattr(mod, "get_unfull_chunk_staging_buffer", lambda *a: object())
    unfull_transfers: list[int] = []

    def transfer_unfull_chunk(
        cc,
        block_ids,
        skips,
        leads,
        memory_obj,
        group,
        buffer,
        direction,
    ):
        assert isinstance(block_ids, DeferredBlockIds)
        assert block_ids.host == [[4], [5], [6]]
        unfull_transfers.append(group)
        return _UNFULL_COPIED_BYTES

    monkeypatch.setattr(mod, "transfer_unfull_chunk", transfer_unfull_chunk)

    _handle, ok = module.retrieve(_unfull_key(), 1, [[4], [5], [6]], b"x")

    assert ok is True
    assert read_calls == [["g0u", "g1u"]]
    assert transfer_calls == []
    assert unfull_transfers == [0, 1]
    # The bytes of the load are what the two copies report.
    assert _end_marker_bytes(EventType.MP_RETRIEVE_END) == (2 * _UNFULL_COPIED_BYTES)


def _no_unfull(chunk_size: int) -> bool:
    """``has_unfull_chunk`` of a key double that addresses full chunks only."""
    return False
