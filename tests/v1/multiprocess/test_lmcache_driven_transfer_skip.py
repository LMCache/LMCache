# SPDX-License-Identifier: Apache-2.0
"""Tests for the mamba store-skip / retrieve-window logic in
``lmcache_driven_transfer``.

- ``all_null_chunk_masks`` (store side): mark chunks whose block ids are all the
  null block so ``store`` never commits them.
- ``retrieve`` (read side): read/transfer only each object group's in-window
  suffix, None-padding the skipped prefix so the transfer path is unchanged,
  and reload keys that left L1 after the lookup from L2.
"""

# Standard
from contextlib import closing
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock, call
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.distributed.api import (
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchResult,
    PrefetchTaskSpec,
    ShardReplicationDesc,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import L2AdaptersConfig
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_manager import (
    L1WriteCompletion,
    StorageManager,
    l1_owners_of,
)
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
    module.context.storage_manager.reserve_write.side_effect = lambda keys, layout: {
        key: MagicMock(get_size=MagicMock(return_value=10)) for key in keys
    }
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
            MagicMock, module.context.storage_manager.reserve_write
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
            MagicMock, module.context.storage_manager.reserve_write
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
    module.context.storage_manager.prepare_read_completion.return_value = [
        (10, ["g0c0", "g0c1"])
    ]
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
#  retrieve (reload of keys that left L1 after the lookup)             #
# ------------------------------------------------------------------ #

_KEYS = ["g0c0", "g0c1", "g0c2"]
_RELOAD_OWNER = 9


def _make_reload_module(monkeypatch, evicted, in_l2, l2_answers=True):
    """A one-group, three-chunk retrieve whose ``evicted`` keys left L1.

    The L2 reload loads the keys in ``in_l2`` and read-locks them on
    ``_RELOAD_OWNER``; the lookup's own locks report owner 0. Returns
    (module, objects by key, transfer calls, submitted prefetch specs,
    stream callback mock).
    """
    module, _reads, transfers = _make_module(monkeypatch, 3, [-1])
    storage_manager = module.context.storage_manager
    resident = set(_KEYS) - set(evicted)
    objs = {k: MagicMock(get_size=MagicMock(return_value=10)) for k in _KEYS}

    def read(keys, l1_owners=None):
        found = [k for k in keys if k in resident]
        return found, [objs[k] for k in found]

    specs: list[PrefetchTaskSpec] = []

    def submit(spec, external_request_id=""):
        specs.append(spec)
        keys = spec.key_groups[0].keys
        hits = Bitmap(len(keys))
        for i, k in enumerate(keys):
            if k in in_l2:
                hits.set(i)
                resident.add(k)
        storage_manager.query_prefetch_status.return_value = PrefetchResult(
            hit_cells=[hits],
            l1_hit_cells=[Bitmap(len(keys))],
            l2_hit_cells=[hits],
            l1_owners={k: _RELOAD_OWNER for k in hits.gather(keys)},
        )
        return "handle"

    storage_manager.unsafe_read.side_effect = read
    storage_manager.submit_prefetch_task.side_effect = submit
    storage_manager.wait_prefetch_status.return_value = l2_answers
    storage_manager.prepare_read_completion.side_effect = lambda keys, owners: [
        (_RELOAD_OWNER if owners else 0, list(keys))
    ]
    callback = MagicMock()
    monkeypatch.setattr(mod, "submit_callback_to_stream", callback)
    monkeypatch.setattr(mod, "get_layout_desc", lambda *a, **kw: "layout")
    module.get_and_touch_context_entry(1).world_size = 2
    return module, objs, transfers, specs, callback


def _retrieve(module, tp_replicas=1):
    registry = module.context.layout_desc_registry
    registry.find_shard_replication_desc.return_value = ShardReplicationDesc(
        (tp_replicas,), (1,)
    )
    key = SimpleNamespace(
        request_id="req", cache_salt="salt", has_unfull_chunk=_no_unfull
    )
    return module.retrieve(key, 1, [[1, 2, 3]], b"x")


def _released(module, callback):
    stream = module.get_and_touch_context_entry(1).cache_context.cupy_stream
    return [
        c.args[2]
        for c in callback.call_args_list
        if c.args[:2] == (stream, "finish_read_by_owner")
    ]


def test_retrieve_reloads_keys_evicted_from_l1_from_l2(monkeypatch):
    module, objs, transfers, specs, callback = _make_reload_module(
        monkeypatch, evicted=["g0c1"], in_l2=["g0c1"]
    )

    _, ok = _retrieve(module)

    assert ok is True
    assert [s.key_groups[0].keys for s in specs] == [["g0c1"]]
    assert transfers == [(0, [objs[k] for k in _KEYS])]
    # The evicted key holds no lookup lock; its reload lock is released.
    assert _released(module, callback) == [
        [(0, ["g0c0", "g0c2"]), (_RELOAD_OWNER, ["g0c1"])]
    ]
    module.context.storage_manager.finish_read_prefetched.assert_not_called()


def test_reload_locks_once_per_kv_reader(monkeypatch):
    # MLA with TP=2: both ranks read the same keys, so the reload must hold
    # a lock for the rank that has not retrieved yet.
    module, _objs, _transfers, specs, _callback = _make_reload_module(
        monkeypatch, evicted=["g0c1"], in_l2=["g0c1"]
    )

    _, ok = _retrieve(module, tp_replicas=2)

    assert ok is True
    assert [row.num_kv_readers for s in specs for row in s.key_groups] == [2]
    module.context.layout_desc_registry.find_shard_replication_desc.assert_called_with(
        "m", 2
    )


def test_two_ranks_release_shared_key_after_l2_reload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reloaded key stays protected until both ranks finish their copies."""
    module, _, transfers = _make_module(monkeypatch, 1, [-1])
    module.get_and_touch_context_entry(1).world_size = 2
    module.context.layout_desc_registry.find_shard_replication_desc.return_value = (
        ShardReplicationDesc((2,), (1,))
    )
    key = ObjectKey(chunk_hash=ObjectKey.IntHash2Bytes(1), model_name="m", kv_rank=0)
    layout = MemoryLayoutDesc(shapes=[torch.Size([16])], dtypes=[torch.float32])
    config = StorageManagerConfig(
        l1_manager_config=L1ManagerConfig(
            memory_config=L1MemoryManagerConfig(
                size_in_bytes=1 << 20, use_lazy=False, shm_name=""
            ),
            write_ttl_seconds=60,
            read_ttl_seconds=60,
        ),
        eviction_config=EvictionConfig(eviction_policy="LRU"),
        l2_adapter_config=L2AdaptersConfig(
            adapters=[MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)]
        ),
    )
    with closing(StorageManager(config)) as storage:
        module.context.storage_manager = storage
        module.context.resolve_obj_keys.return_value = [[key]]
        monkeypatch.setattr(mod, "get_layout_desc", lambda *args: layout)

        def finish_copy(_stream: object, operation: str, payload: object) -> None:
            if operation == "finish_read_by_owner":
                storage.finish_read_by_owner(cast(L1WriteCompletion, payload))

        monkeypatch.setattr(mod, "submit_callback_to_stream", finish_copy)

        reserved = storage.reserve_write([key], layout)
        assert key in reserved
        storage.finish_write([key], l1_owners_of(reserved))
        _, l2 = storage.l2_adapters()[0]
        assert isinstance(l2, MockL2Adapter)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if l2.debug_has_key(key) and storage.delete_l1_keys([key]) == (1, 0):
                break
            time.sleep(0.01)
        else:
            pytest.fail("The key did not reach L2 and become evictable in L1")

        submit = MagicMock(wraps=storage.submit_prefetch_task)
        monkeypatch.setattr(storage, "submit_prefetch_task", submit)
        request = SimpleNamespace(
            request_id="shared", cache_salt="", has_unfull_chunk=_no_unfull
        )
        _, rank_0_ok = module.retrieve(request, 0, [[1]], b"x")
        assert rank_0_ok
        # Rank 0 released its lock; rank 1's lock still protects the key.
        assert storage.delete_l1_keys([key]) == (0, 1)

        _, rank_1_ok = module.retrieve(request, 1, [[1]], b"x")
        assert rank_1_ok
        assert submit.call_count == 1
        assert len(transfers) == 2
        assert transfers[0][1][0] is transfers[1][1][0]
        # Both locks are released: the key is evictable again.
        assert storage.delete_l1_keys([key]) == (1, 0)
        assert l2.debug_has_key(key)


def test_retrieve_fails_and_releases_partial_reload_when_l2_misses(monkeypatch):
    module, _objs, transfers, _specs, callback = _make_reload_module(
        monkeypatch, evicted=["g0c0", "g0c1"], in_l2=["g0c0"]
    )

    _, ok = _retrieve(module)

    assert ok is False
    assert transfers == []
    module.context.storage_manager.finish_read_prefetched.assert_called_once_with(
        ["g0c0"], l1_owners={"g0c0": _RELOAD_OWNER}
    )
    assert _released(module, callback) == [[(0, ["g0c2"])]]


def test_retrieve_fails_when_l2_reload_times_out(monkeypatch):
    module, _objs, transfers, _specs, callback = _make_reload_module(
        monkeypatch, evicted=["g0c2"], in_l2=_KEYS, l2_answers=False
    )

    _, ok = _retrieve(module)

    assert ok is False
    assert transfers == []
    module.context.storage_manager.query_prefetch_status.assert_not_called()
    assert _released(module, callback) == [[(0, ["g0c0", "g0c1"])]]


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

    def reserve_write(keys, layout, is_temporary=False):
        reserved.append((list(keys), is_temporary))
        return {key: MagicMock(get_size=MagicMock(return_value=10)) for key in keys}

    module.context.storage_manager.reserve_write.side_effect = reserve_write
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
