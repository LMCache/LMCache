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
import threading

# Third Party
import pytest

# First Party
from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
)
from lmcache.v1.distributed.internal_api import L1MemoryInfo
from lmcache.v1.mp_observability.event import EventType
from lmcache.v1.multiprocess.modules import lmcache_driven_transfer as mod
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    ContextEntry,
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
    entry = ContextEntry(
        cache_context=cache_context,
        model_name="m",
        world_size=1,
        event_backend=event_backend,
        token_hasher=TokenHasher(256),
    )
    module.get_and_touch_context_entry = MagicMock(return_value=entry)

    # Object keys: one distinct key per (group, chunk).
    obj_keys = [
        [f"g{g}c{c}" for c in range(num_chunks)] for g in range(num_object_groups)
    ]
    ctx = MagicMock()
    # One L1 holds every read lock, so the lookup reports no owners.
    ctx.get_read_owners.return_value = None
    ctx.storage_manager.describe_l1_memory.return_value = {
        L1ManagerId(0): L1MemoryInfo(
            memory_tags=MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL),
            memory_desc=None,
            read_ttl_seconds=300,
        )
    }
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
    entry.token_hasher = TokenHasher(2)
    module.context.default_chunk_size = 1
    module.context.layout_desc_registry.get_chunk_size.return_value = 2
    module.context.null_block_id = -1
    module.context.session_manager.get.return_value = None
    module.context.storage_manager.reserve_write.side_effect = lambda keys, layout: (
        {key: MagicMock(get_size=MagicMock(return_value=10)) for key in keys},
        dict.fromkeys(keys, 0),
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


@pytest.mark.parametrize("tp", [1, 2, 4])
@pytest.mark.parametrize("cancel", [False, True])
@pytest.mark.parametrize("real_connector", [False, True])
def test_primary_returns_before_history_is_published(
    monkeypatch, tp, cancel, real_connector
):
    """Drive retrieve and publication with delayed device events."""
    # Standard
    from dataclasses import replace

    # Third Party
    import msgspec

    # First Party
    from lmcache.integration.vllm.recurrent_scheduler import RecurrentHistoryScheduler
    from lmcache.v1.common.custom_types import IPCCacheServerKey
    from lmcache.v1.common.token_codec import pack_token_ids
    from lmcache.v1.distributed.error import L1Error
    from lmcache.v1.multiprocess import recurrent_copy, recurrent_receive
    from lmcache.v1.multiprocess.recurrent_reservations import RecurrentReservations
    from lmcache.v1.multiprocess.recurrent_server import handle_recurrent_history
    from lmcache.v1.transport.recurrent_history import HistoryResponse

    module, _, _ = _make_module(monkeypatch, 3, [-1, 1], ("attention", "recurrent"))
    module._recurrent_history = RecurrentReservations()
    context = module._ctx
    registration = context.layout_desc_registry.require_registration.return_value
    registration.chunk_size = 16
    registration.token_hasher = TokenHasher(16)
    registration.attn_desc = SimpleNamespace(
        group_kinds=["attention", "recurrent"], num_chunks_in_sw=[-1, 1]
    )
    context.resolve_obj_keys.side_effect = (
        lambda key, groups, token_hasher, engine_id=None: [
            [(key.worker_id, group, index) for index in range(3)] for group in groups
        ]
    )
    manager = MagicMock()
    manager.config.read_ttl_seconds = 60
    manager.reserve_read.side_effect = lambda keys: {
        key: (L1Error.SUCCESS, MagicMock()) for key in keys
    }
    context.storage_manager.l1_managers.return_value = [manager]
    entry = module.get_and_touch_context_entry(1)
    entry.world_size = tp
    entry.token_hasher = registration.token_hasher
    cache = entry.cache_context
    cache.lmcache_tokens_per_chunk = 16
    cache.kv_layer_groups_manager.object_groups = [
        SimpleNamespace(kernel_group_indices=[i]) for i in range(2)
    ]
    cache.kv_layer_groups_manager.kernel_groups = [
        SimpleNamespace(
            engine_group_idx=i, tokens_per_block=16, shape_desc=SimpleNamespace(nb=128)
        )
        for i in range(2)
    ]
    monkeypatch.setattr(
        recurrent_copy, "downsample_and_stage_block_ids", lambda _, ids: ids
    )
    device = MagicMock()
    monkeypatch.setattr(recurrent_receive, "torch_dev", device)
    fences = [MagicMock() for _ in range(tp)]
    for fence in fences:
        fence.query.return_value = False
    device.Event.side_effect = fences

    pool = MagicMock(hash_block_size=16)
    pool.get_cached_block.return_value = None
    pool.get_num_free_blocks.return_value = 16
    pool.get_new_blocks.return_value = [SimpleNamespace(block_id=i) for i in (80, 81)]
    request = SimpleNamespace(request_id="A", block_hashes=[b"a", b"b", b"c"])
    tracker = SimpleNamespace(
        num_lmcache_hit_tokens=48,
        request_configs=None,
        cache_salt="",
        packed_token_ids=lambda: pack_token_ids(range(48)),
        is_ready_for_retrieving=lambda: True,
    )

    prepare_visible = False
    actions = []

    def submit(operation):
        actions.append(operation.action)
        payload = handle_recurrent_history(
            msgspec.msgpack.encode(operation),
            context,
            module._recurrent_history,
            {1: entry},
        )
        return SimpleNamespace(
            query=lambda: prepare_visible or operation.action != "prepare",
            payload=payload,
        )

    adapter = SimpleNamespace(
        model_name="m",
        world_size=tp,
        _mq_timeout=3,
        submit_recurrent_history=submit,
        read_recurrent_history=lambda f: msgspec.msgpack.decode(
            f.payload, type=HistoryResponse
        ),
    )
    scheduler = RecurrentHistoryScheduler(pool, adapter, [1])
    if real_connector:
        pytest.importorskip("vllm")
        # First Party
        from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
        from lmcache.integration.vllm.lmcache_mp_metadata import (
            LMCacheMPConnectorMetadata,
            LMCacheMPRequestState,
        )
        from lmcache.integration.vllm.vllm_multi_process_adapter import (
            LMCacheMPWorkerAdapter,
        )

        workers = []
        connector = MagicMock()
        connector._request_snapshot_enabled = False
        connector.lazy_offload = False
        connector._recurrent_history = scheduler
        connector._get_request_tracker.return_value = tracker
        tracker.state = LMCacheMPRequestState.READY
        tracker.num_allocated_blocks = lambda: {}
        tracker.needs_retrieve = lambda: True
        step = MagicMock()

        def tick():
            return LMCacheMPConnector.build_connector_meta(
                connector, step
            ).history_tasks

        def update(primary=False, ranks=()):
            metadata = None
            for rank in ranks:
                worker = workers[rank]
                worker._get_connector_metadata.return_value = (
                    LMCacheMPConnectorMetadata()
                )
                LMCacheMPConnector.start_load_kv(worker, None)
                report = LMCacheMPConnector.build_connector_worker_meta(worker)
                if report is not None:
                    metadata = (
                        report if metadata is None else metadata.aggregate(report)
                    )
            LMCacheMPConnector.update_connector_output(
                connector,
                SimpleNamespace(
                    finished_recving={"A"} if primary else set(),
                    finished_sending=set(),
                    kv_connector_worker_meta=metadata,
                ),
            )

        LMCacheMPConnector.update_state_after_alloc(
            connector, request, MagicMock(get_block_ids=lambda: ()), 48
        )
    else:

        def tick():
            scheduler.poll()
            return scheduler.take_background_tasks()

        def update(primary=False, ranks=()):
            if primary:
                scheduler.settle("A")
            for rank in ranks:
                scheduler.worker_finished("A", lease, rank)

        scheduler.begin_background(request, tracker)

    tick()
    assert request.request_id in scheduler.planning and not scheduler.dispatch
    key = IPCCacheServerKey("m", tp, 0, tracker.packed_token_ids(), 0, 48, "A")
    for rank in range(tp):
        _, ok = module.retrieve(
            replace(key, worker_id=rank), 1, [[1, 2, 3], [0, 0, 9]], b"event"
        ).result()
        assert ok
        fences[rank].record.assert_not_called()
    update(primary=True)
    assert tick() == []
    assert tick() == []
    assert tracker.request_configs is None and not scheduler.pending
    if not cancel:
        scheduler.finish_request("A", normal_finish=True)
    prepare_visible = True
    tasks = tick()
    assert len(tasks) == 1, "primary receipt and a ready plan must dispatch one copy"
    [(owner, tokens, end, salt, copy)] = tasks
    assert (owner, tokens, end, salt) == ("A", key.token_bytes, 48, tracker.cache_salt)
    for rank in range(tp):
        if real_connector:
            worker = MagicMock()
            worker.lazy_offload = False
            worker_adapter = object.__new__(LMCacheMPWorkerAdapter)
            worker.worker_adapter = worker_adapter
            worker_adapter._health_event = threading.Event()
            worker_adapter._health_event.set()
            worker_adapter.history_receipts = set()
            worker_adapter._pinned_store_futures = {}
            worker_adapter._ended_pins = []
            worker_adapter.parallel_strategy = SimpleNamespace(kv_worker_id=rank)
            worker_adapter.blocks_in_chunk = 1
            worker_adapter.kv_caches = {}
            worker_adapter.create_recorded_event = MagicMock(return_value=b"event")
            worker_adapter._create_key = MagicMock(
                return_value=replace(key, worker_id=rank)
            )

            def submit_retrieve(rid, cache_key, caches, blocks, event, block_size):
                _, ok = module.retrieve(cache_key, 1, blocks, event).result()
                assert ok
                return fences[cache_key.worker_id]

            worker_adapter._require_transfer_ctx = MagicMock(
                return_value=SimpleNamespace(submit_retrieve=submit_retrieve)
            )
            metadata = LMCacheMPConnectorMetadata()
            metadata.history_tasks = tasks
            worker._get_connector_metadata.return_value = metadata
            LMCacheMPConnector.start_load_kv(worker, None)
            assert LMCacheMPConnector.build_connector_worker_meta(worker) is None
            workers.append(worker)
        else:
            _, ok = module.retrieve(
                replace(key, worker_id=rank, history_copy=copy), 1, [], b"event"
            ).result()
            assert ok
        fences[rank].record.assert_called_once()
        if cancel:
            scheduler.finish_request("A", normal_finish=False)
            break
    _, ok = module.retrieve(
        replace(key, request_id="B", worker_id=0), 1, [[1, 2, 3], [0, 0, 9]], b"event"
    ).result()
    assert ok
    for _ in range(32):
        tick()
    assert actions.count("status") == 0
    pool.cache_full_blocks.assert_not_called()
    manager.finish_read.assert_not_called()
    assert "A" in scheduler.pending
    live = fences[:1] if cancel else fences
    for fence in live[:-1]:
        fence.query.return_value = True
    lease = scheduler.pending["A"].plan.lease
    assert not module._recurrent_history.query(lease).settled
    live[-1].query.return_value = True
    if not cancel and tp > 1:
        update(ranks=[0, 0])
        scheduler.worker_finished("A", "stale-lease", 1)
        tick()
        assert actions.count("status") == 0
    update(ranks=range(len(live)))
    # Drive any pending cancellation retry after the last device fence.
    # First Party
    from lmcache.integration.vllm import recurrent_scheduler

    monkeypatch.setattr(
        recurrent_scheduler, "time", SimpleNamespace(monotonic=lambda: 1e12)
    )
    for _ in range(6):
        tick()
    if not cancel:
        assert actions.count("status") == 1
    assert pool.cache_full_blocks.call_count == (0 if cancel else 2)
    manager.finish_read.assert_called_once()
    assert not scheduler.pending and not module._recurrent_history.entries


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
            request_id="req",
            request_configs=None,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        instance_id=1,
        gpu_block_ids=gpu_block_ids,
        event_ipc_handle=b"x",
    ).result()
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
            request_id="req",
            request_configs=None,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        instance_id=1,
        gpu_block_ids=[[1, 2, 3]],
        event_ipc_handle=b"x",
    ).result()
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
            request_id="req",
            request_configs=None,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        instance_id=1,
        gpu_block_ids=gpu_block_ids,
        event_ipc_handle=b"x",
    ).result()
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
    module.context.get_read_owners.return_value = owners
    callback = MagicMock()
    monkeypatch.setattr(mod, "submit_callback_to_stream", callback)
    cache_context.transfer_object_group.side_effect = RuntimeError(
        "partly enqueued transfer"
    )
    _, ok = module.retrieve(
        SimpleNamespace(
            request_id="req",
            request_configs=None,
            cache_salt="salt",
            has_unfull_chunk=_no_unfull,
        ),
        1,
        [[1, 2], [0, 3]],
        b"producer",
    ).result()
    assert not ok
    assert reads == [["g0c0", "g0c1"]]
    # Every retained key is released with the prefetch owners, including the
    # group the failed transfer never reached.
    assert callback.call_args_list == [
        call(cache_context.cupy_stream, "release_imported_event", (1, 7)),
        call(cache_context.cupy_stream, "finish_read", owners),
    ]
    module.context.storage_manager.finish_read.assert_not_called()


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
        ).result()
    assert "finish_read" not in [c.args[1] for c in callback.call_args_list]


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
    kwargs.setdefault("request_configs", None)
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
        objects = {key: MagicMock(get_size=MagicMock(return_value=10)) for key in keys}
        return objects, dict.fromkeys(keys, 0)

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
    """Without an unfull-chunk L1 the server stores no tails, so the tail is
    not written; the full chunks of the same store still are."""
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

    _handle, ok = module.retrieve(_unfull_key(), 1, [[4], [5], [6]], b"x").result()

    assert ok is True
    assert read_calls == [["g0u", "g1u"]]
    assert transfer_calls == []
    assert unfull_transfers == [0, 1]
    # The bytes of the load are what the two copies report.
    assert _end_marker_bytes(EventType.MP_RETRIEVE_END) == (2 * _UNFULL_COPIED_BYTES)


def _no_unfull(chunk_size: int) -> bool:
    """``has_unfull_chunk`` of a key double that addresses full chunks only."""
    return False
