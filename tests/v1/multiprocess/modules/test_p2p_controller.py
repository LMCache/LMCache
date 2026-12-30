# SPDX-License-Identifier: Apache-2.0
"""
Tests for P2PController lookup jobs, locks, discovery and adapter lifecycle.
"""

# Standard
from collections import defaultdict
from collections.abc import Iterator
from typing import Literal
from unittest.mock import MagicMock, patch

# Third Party
import httpx
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.transfer_channel.api import TransferChannelAddress
from lmcache.v1.distributed.api import (
    UNFULL_CHUNK_ATTRIBUTE,
    GroupedObjectKeys,
    L1ManagerId,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchResult,
    PrefetchTaskSpec,
    ShardReplicationDesc,
    ipc_key_to_grouped_object_keys,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.internal_api import L1MemoryInfo
from lmcache.v1.distributed.l1_manager.dram import DramL1Manager
from lmcache.v1.distributed.l2_adapters.gdr_peer_l2_adapter import (
    GdrPeerL2AdapterConfig,
)
from lmcache.v1.distributed.l2_adapters.p2p_l2_adapter import P2PL2AdapterConfig
from lmcache.v1.distributed.storage_manager import StorageManager
from lmcache.v1.multiprocess.config import CoordinatorConfig, P2PConfig
from lmcache.v1.multiprocess.modules import p2p_controller
from lmcache.v1.multiprocess.modules.p2p_controller import (
    _MAX_MISSES,
    P2PController,
    _P2PState,
    _PeerInstance,
)
import lmcache.v1.memory_management as memory_management

_INVALID = TransferChannelAddress(offset=-1, size=0)
_DRAM_LOCAL = MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)
_CXL_LOCAL = MemoryTags(MemorySegment.CXL, MemoryResidency.LOCAL)
_READ_TTL = 300
# Runtime id of the local DRAM L1, the L1 peers are served from.
_L1_ID = L1ManagerId(4)


def _result(rows: list[Bitmap]) -> PrefetchResult:
    """A finished prefetch whose hits all came from the local DRAM L1."""
    return PrefetchResult(
        hit_cells=rows,
        l1_hit_cells=[row.copy() for row in rows],
        l2_hit_cells=[Bitmap(len(row)) for row in rows],
        l1_owners=defaultdict(lambda: _L1_ID),
    )


def _make_key(i: int, object_group_id: int = 0) -> ObjectKey:
    return ObjectKey(
        chunk_hash=f"hash{i}".encode(),
        model_name="test_model",
        kv_rank=1,
        object_group_id=object_group_id,
    )


def _make_layout_desc() -> MemoryLayoutDesc:
    return MemoryLayoutDesc(
        shapes=[torch.Size([2, 3]), torch.Size([4])],
        dtypes=[torch.float16, torch.bfloat16],
    )


# ============================================================================
# TransferChannelAddress tests
# ============================================================================


def test_transfer_channel_address_validity():
    """A non-negative offset is valid; a negative one is not."""
    assert TransferChannelAddress(offset=128, size=64).is_valid()
    assert not TransferChannelAddress(offset=-1, size=0).is_valid()


# ============================================================================
# Server handler tests
# ============================================================================


def _describe_p2p_l1(ctx: MagicMock, read_ttl_seconds: int = _READ_TTL) -> None:
    """Make the storage manager describe one local DRAM L1 with a buffer."""
    ctx.storage_manager.describe_l1_memory.return_value = {
        L1ManagerId(_L1_ID): L1MemoryInfo(
            memory_tags=MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL),
            memory_desc=MagicMock(),
            read_ttl_seconds=read_ttl_seconds,
        )
    }


def _make_controller() -> tuple[P2PController, MagicMock]:
    """Build a P2P-disabled controller (no thread / transfer channel)."""
    ctx = MagicMock()
    # The local DRAM L1's read-lock TTL bounds a borrowing peer adapter's leases.
    _describe_p2p_l1(ctx)
    controller = P2PController(
        ctx,
        P2PConfig(),
        CoordinatorConfig(),
        instance_id="self",
    )
    return controller, ctx


def test_lookup_and_lock_submits_l1_only_and_returns_task_id():
    """p2p_lookup_and_lock submits a "full" (gap-tolerant) prefetch that
    allows only the local DRAM L1 and no L2 adapter, with all keys in one
    (object group, kv rank) row, and returns a fresh id."""
    controller, ctx = _make_controller()
    handle = MagicMock(total_requested_keys=2)
    ctx.storage_manager.submit_prefetch_task.return_value = handle

    keys = [_make_key(0), _make_key(1)]
    layout = _make_layout_desc()
    group_layout_descs = {0: layout}
    task_id = controller.p2p_lookup_and_lock(keys, group_layout_descs)

    assert task_id == 0
    (spec,), _kwargs = ctx.storage_manager.submit_prefetch_task.call_args
    assert [row.keys for row in spec.key_groups] == [keys]
    assert [row.object_group_id for row in spec.key_groups] == [0]
    assert spec.key_groups[0].layout_desc is layout
    assert spec.allowed_l1_memory_tags == frozenset(
        {MemoryTags(MemorySegment.DRAM, MemoryResidency.LOCAL)}
    )
    assert spec.allowed_l2_memory_tags == frozenset()
    assert spec.fetching_policy == "full"
    # A second call gets a distinct id.
    assert controller.p2p_lookup_and_lock(keys, group_layout_descs) == 1


def test_lookup_and_lock_rows_in_first_seen_order() -> None:
    """Rows keep first-seen order and request order within a row, each with
    its object group's layout."""
    controller, ctx = _make_controller()
    ctx.storage_manager.submit_prefetch_task.return_value = MagicMock(
        total_requested_keys=1
    )

    layouts = {0: _make_layout_desc(), 1: _make_layout_desc()}
    keys = [
        _make_key(0, object_group_id=1),
        _make_key(1, object_group_id=0),
        _make_key(2, object_group_id=1),
        _make_key(3, object_group_id=0),
    ]
    controller.p2p_lookup_and_lock(keys, layouts)

    (spec,), _ = ctx.storage_manager.submit_prefetch_task.call_args
    assert [row.object_group_id for row in spec.key_groups] == [1, 0]
    assert spec.key_groups[0].keys == [keys[0], keys[2]]
    assert spec.key_groups[1].keys == [keys[1], keys[3]]
    assert spec.key_groups[0].layout_desc is layouts[1]
    assert spec.key_groups[1].layout_desc is layouts[0]
    assert spec.fetching_policy == "full"


def test_lookup_and_lock_serves_mixed_replication_requester_rows() -> None:
    """A TP 2 requester with group 0 stored per rank and group 1
    TP-replicated sends 2N keys for group 0 and N for group 1; the peer
    rebuilds the requester's three N-key rows."""
    controller, ctx = _make_controller()
    ctx.storage_manager.submit_prefetch_task.return_value = MagicMock(
        total_requested_keys=6
    )
    layouts = {0: _make_layout_desc(), 1: _make_layout_desc()}
    requester_rows = ipc_key_to_grouped_object_keys(
        IPCCacheServerKey.from_token_ids(
            model_name="test_model",
            world_size=2,
            worker_id=None,
            token_ids=(0,),
            start=0,
            end=0,
            request_id="r",
        ),
        [b"c0", b"c1"],
        [0, 1],
        layouts,
        AttnWindowDesc(num_chunks_in_sw=[-1, -1], world_size=2),
        ShardReplicationDesc(group_tp_replicas=(1, 2), group_dcp_shards=(1, 1)),
    )
    keys = [key for row in requester_rows for key in row.keys]

    controller.p2p_lookup_and_lock(keys, layouts)

    ctx.storage_manager.submit_prefetch_task.assert_called_once()
    (spec,), _ = ctx.storage_manager.submit_prefetch_task.call_args
    assert [row.keys for row in spec.key_groups] == [row.keys for row in requester_rows]
    assert [row.layout_desc for row in spec.key_groups] == [
        layouts[0],
        layouts[0],
        layouts[1],
    ]


def test_lookup_and_lock_uneven_rows_report_misses() -> None:
    """Rows with different key counts cannot form a request: the
    storage manager is never asked and every key resolves to a miss."""
    controller, ctx = _make_controller()
    ctx.storage_manager.query_prefetch_status.return_value = _result([Bitmap(0)])
    layouts = {0: _make_layout_desc(), 1: _make_layout_desc()}
    keys = [
        _make_key(0, object_group_id=1),
        _make_key(1, object_group_id=0),
        _make_key(2, object_group_id=1),
    ]
    task_id = controller.p2p_lookup_and_lock(keys, layouts)
    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    assert controller.p2p_query_lookup_results(task_id) == [_INVALID] * 3


def test_lookup_and_lock_uneven_kv_rank_rows_report_misses() -> None:
    """Two kv ranks of one object group with different key counts cannot form
    a request either: every key resolves to a miss."""
    controller, ctx = _make_controller()
    ctx.storage_manager.query_prefetch_status.return_value = _result([Bitmap(0)])
    keys = [
        ObjectKey(chunk_hash=b"c0", model_name="m", kv_rank=0, object_group_id=0),
        ObjectKey(chunk_hash=b"c1", model_name="m", kv_rank=0, object_group_id=0),
        ObjectKey(chunk_hash=b"c0", model_name="m", kv_rank=1, object_group_id=0),
    ]
    task_id = controller.p2p_lookup_and_lock(keys, {0: _make_layout_desc()})
    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    assert controller.p2p_query_lookup_results(task_id) == [_INVALID] * 3


def test_lookup_and_lock_key_without_layout_reports_miss():
    """A key whose object group has no layout never reaches the storage
    manager and resolves to a miss."""
    controller, ctx = _make_controller()
    ctx.storage_manager.query_prefetch_status.return_value = _result([Bitmap(0)])
    task_id = controller.p2p_lookup_and_lock(
        [_make_key(0, object_group_id=3)], {0: _make_layout_desc()}
    )
    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    assert controller.p2p_query_lookup_results(task_id) == [_INVALID]


def test_lookup_and_lock_empty_keys_completes_immediately():
    """An empty key list never reaches the storage manager and resolves to an
    empty address list."""
    controller, ctx = _make_controller()
    ctx.storage_manager.query_prefetch_status.return_value = _result([Bitmap(0)])

    task_id = controller.p2p_lookup_and_lock([], {0: _make_layout_desc()})

    ctx.storage_manager.submit_prefetch_task.assert_not_called()
    assert controller.p2p_query_lookup_results(task_id) == []


def test_query_lookup_results_builds_addresses_for_prefix():
    """A completed lookup returns one address per key: real offsets for the
    found prefix, invalid offsets for the rest."""
    controller, ctx = _make_controller()
    handle = MagicMock(total_requested_keys=2)
    ctx.storage_manager.submit_prefetch_task.return_value = handle

    keys = [_make_key(0), _make_key(1), _make_key(2)]
    task_id = controller.p2p_lookup_and_lock(keys, {0: _make_layout_desc()})

    ctx.storage_manager.query_prefetch_status.return_value = _result([Bitmap(3, 2)])
    obj0 = MagicMock(shm_offset=100, shm_byte_length=10)
    obj1 = MagicMock(shm_offset=200, shm_byte_length=20)
    ctx.storage_manager.unsafe_read.return_value = ([keys[0], keys[1]], [obj0, obj1])

    addresses = controller.p2p_query_lookup_results(task_id)
    assert addresses == [
        TransferChannelAddress(offset=100, size=10),
        TransferChannelAddress(offset=200, size=20),
        TransferChannelAddress(offset=-1, size=0),
    ]


def test_query_lookup_results_builds_addresses_for_sparse_hits():
    """A lookup with a mid-sequence L1 gap returns real offsets at the found
    indices and an invalid offset at the gap."""
    controller, ctx = _make_controller()
    handle = MagicMock(total_requested_keys=2)
    ctx.storage_manager.submit_prefetch_task.return_value = handle

    keys = [_make_key(0), _make_key(1), _make_key(2)]
    task_id = controller.p2p_lookup_and_lock(keys, {0: _make_layout_desc()})

    found = Bitmap(3)
    found.batched_set([0, 2])
    ctx.storage_manager.query_prefetch_status.return_value = _result([found])
    obj0 = MagicMock(shm_offset=100, shm_byte_length=10)
    obj2 = MagicMock(shm_offset=300, shm_byte_length=30)
    ctx.storage_manager.unsafe_read.return_value = ([keys[0], keys[2]], [obj0, obj2])

    addresses = controller.p2p_query_lookup_results(task_id)
    ctx.storage_manager.unsafe_read.assert_called_once_with(
        [keys[0], keys[2]], l1_owners=dict.fromkeys([keys[0], keys[2]], _L1_ID)
    )
    assert addresses == [
        TransferChannelAddress(offset=100, size=10),
        TransferChannelAddress(offset=-1, size=0),
        TransferChannelAddress(offset=300, size=30),
    ]


def test_query_lookup_results_multi_group_addresses_in_request_order():
    """With several object-group rows, the per-row found bitmaps are mapped
    back to the request order of the flat key list."""
    controller, ctx = _make_controller()
    ctx.storage_manager.submit_prefetch_task.return_value = MagicMock(
        total_requested_keys=1
    )
    layouts = {0: _make_layout_desc(), 1: _make_layout_desc()}
    keys = [
        _make_key(0, object_group_id=1),  # row 0 (group 1), col 0
        _make_key(1, object_group_id=0),  # row 1 (group 0), col 0
        _make_key(2, object_group_id=1),  # row 0 (group 1), col 1
        _make_key(3, object_group_id=0),  # row 1 (group 0), col 1
    ]
    task_id = controller.p2p_lookup_and_lock(keys, layouts)

    row_g1 = Bitmap(2)
    row_g1.set(1)  # keys[2] found
    row_g0 = Bitmap(2, 1)  # keys[1] found
    ctx.storage_manager.query_prefetch_status.return_value = _result([row_g1, row_g0])
    obj1 = MagicMock(shm_offset=100, shm_byte_length=10)
    obj2 = MagicMock(shm_offset=200, shm_byte_length=20)
    ctx.storage_manager.unsafe_read.return_value = ([keys[2], keys[1]], [obj2, obj1])

    addresses = controller.p2p_query_lookup_results(task_id)
    ctx.storage_manager.unsafe_read.assert_called_once_with(
        [keys[2], keys[1]], l1_owners=dict.fromkeys([keys[2], keys[1]], _L1_ID)
    )
    assert addresses == [
        TransferChannelAddress(offset=-1, size=0),
        TransferChannelAddress(offset=100, size=10),
        TransferChannelAddress(offset=200, size=20),
        TransferChannelAddress(offset=-1, size=0),
    ]


def test_query_lookup_results_interleaved_kv_ranks_in_request_order() -> None:
    """Keys interleaved across kv ranks and object groups, with the same
    chunk hash on several ranks, get their row's hits back at their own
    request positions."""
    controller, ctx = _make_controller()
    ctx.storage_manager.submit_prefetch_task.return_value = MagicMock(
        total_requested_keys=1
    )
    layouts = {0: _make_layout_desc(), 1: _make_layout_desc()}

    def key(chunk: bytes, kv_rank: int, object_group_id: int) -> ObjectKey:
        return ObjectKey(
            chunk_hash=chunk,
            model_name="m",
            kv_rank=kv_rank,
            object_group_id=object_group_id,
        )

    keys = [
        key(b"c0", 0, 0),  # row (0, 0), col 0
        key(b"c0", 1, 0),  # row (0, 1), col 0
        key(b"c0", 0, 1),  # row (1, 0), col 0
        key(b"c1", 0, 0),  # row (0, 0), col 1
        key(b"c1", 1, 0),  # row (0, 1), col 1
        key(b"c1", 0, 1),  # row (1, 0), col 1
    ]
    task_id = controller.p2p_lookup_and_lock(keys, layouts)
    (spec,), _ = ctx.storage_manager.submit_prefetch_task.call_args
    assert [row.keys for row in spec.key_groups] == [
        [keys[0], keys[3]],
        [keys[1], keys[4]],
        [keys[2], keys[5]],
    ]

    row_00 = Bitmap(2)
    row_00.set(1)  # keys[3]
    row_01 = Bitmap(2)
    row_01.set(0)  # keys[1]
    row_10 = Bitmap(2, 2)  # keys[2], keys[5]
    ctx.storage_manager.query_prefetch_status.return_value = _result(
        [row_00, row_01, row_10]
    )
    found = [keys[3], keys[1], keys[2], keys[5]]
    objs = [MagicMock(shm_offset=100 * i, shm_byte_length=i) for i in (3, 1, 2, 5)]
    ctx.storage_manager.unsafe_read.return_value = (found, objs)

    addresses = controller.p2p_query_lookup_results(task_id)
    ctx.storage_manager.unsafe_read.assert_called_once_with(
        found, l1_owners=dict.fromkeys(found, _L1_ID)
    )
    assert addresses == [
        TransferChannelAddress(offset=-1, size=0),
        TransferChannelAddress(offset=100, size=1),
        TransferChannelAddress(offset=200, size=2),
        TransferChannelAddress(offset=300, size=3),
        TransferChannelAddress(offset=-1, size=0),
        TransferChannelAddress(offset=500, size=5),
    ]


def test_query_lookup_results_exactly_once():
    """Re-querying a completed task returns None (the job is consumed)."""
    controller, ctx = _make_controller()
    ctx.storage_manager.submit_prefetch_task.return_value = MagicMock(
        total_requested_keys=1
    )
    task_id = controller.p2p_lookup_and_lock([_make_key(0)], {0: _make_layout_desc()})

    ctx.storage_manager.query_prefetch_status.return_value = _result([Bitmap(1)])

    assert controller.p2p_query_lookup_results(task_id) == [
        TransferChannelAddress(offset=-1, size=0)
    ]
    assert controller.p2p_query_lookup_results(task_id) is None


def test_query_lookup_results_unknown_task():
    """Querying an unknown task id returns None."""
    controller, _ = _make_controller()
    assert controller.p2p_query_lookup_results(999) is None


def test_query_lookup_results_in_progress():
    """A lookup whose prefetch is not done yet returns None without consuming
    the job."""
    controller, ctx = _make_controller()
    ctx.storage_manager.submit_prefetch_task.return_value = MagicMock(
        total_requested_keys=1
    )
    task_id = controller.p2p_lookup_and_lock([_make_key(0)], {0: _make_layout_desc()})

    ctx.storage_manager.query_prefetch_status.return_value = None
    assert controller.p2p_query_lookup_results(task_id) is None
    # Job is still alive; status flips to done on the next poll.
    ctx.storage_manager.query_prefetch_status.return_value = _result([Bitmap(1)])
    assert controller.p2p_query_lookup_results(task_id) is not None


class _FakeClock:
    """Stand-in for the ``time`` module with a settable monotonic clock."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


def test_abandoned_lookup_is_dropped_after_lookup_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    """A lookup nobody queries is dropped once the lookup timeout passes,
    its prefetch result is drained, and its read locks are left to the TTL."""
    clock = _FakeClock()
    monkeypatch.setattr(p2p_controller, "time", clock)
    controller, ctx = _make_controller()
    ctx.storage_manager.submit_prefetch_task.return_value = MagicMock(
        total_requested_keys=1
    )
    layouts = {0: _make_layout_desc()}
    abandoned = controller.p2p_lookup_and_lock([_make_key(0)], layouts)

    # Still within the timeout: a new lookup keeps the old job.
    clock.now += P2PConfig().lookup_timeout - 1
    controller.p2p_lookup_and_lock([_make_key(1)], layouts)
    assert controller.report_status()["active_p2p_lookup_jobs"] == 2
    ctx.storage_manager.query_prefetch_status.assert_not_called()

    # Past the timeout: the next lookup drops the abandoned job only.
    clock.now += 2
    ctx.storage_manager.query_prefetch_status.return_value = _result([Bitmap(1)])
    controller.p2p_lookup_and_lock([_make_key(2)], layouts)
    assert controller.report_status()["active_p2p_lookup_jobs"] == 2
    ctx.storage_manager.query_prefetch_status.assert_called_once()
    ctx.storage_manager.finish_read.assert_not_called()
    assert controller.p2p_query_lookup_results(abandoned) is None


def test_abandoned_lookup_still_running_is_kept(monkeypatch: pytest.MonkeyPatch):
    """An expired lookup whose prefetch has not finished stays until a later
    scan finds it finished; scans run at most once per lookup timeout."""
    clock = _FakeClock()
    monkeypatch.setattr(p2p_controller, "time", clock)
    controller, ctx = _make_controller()
    ctx.storage_manager.submit_prefetch_task.return_value = MagicMock(
        total_requested_keys=1
    )
    timeout = P2PConfig().lookup_timeout
    layouts = {0: _make_layout_desc()}
    controller.p2p_lookup_and_lock([_make_key(0)], layouts)

    # First scan: the expired job is still running, so it is kept.
    clock.now += timeout + 1
    ctx.storage_manager.query_prefetch_status.return_value = None
    controller.p2p_lookup_and_lock([_make_key(1)], layouts)
    assert controller.report_status()["active_p2p_lookup_jobs"] == 2

    # Within one timeout of that scan, lookups do not scan again.
    ctx.storage_manager.query_prefetch_status.reset_mock()
    ctx.storage_manager.query_prefetch_status.return_value = _result([Bitmap(1)])
    controller.p2p_lookup_and_lock([_make_key(2)], layouts)
    assert controller.report_status()["active_p2p_lookup_jobs"] == 3
    ctx.storage_manager.query_prefetch_status.assert_not_called()

    # The next scan finds it finished and drops only that job.
    clock.now += timeout
    controller.p2p_lookup_and_lock([_make_key(3)], layouts)
    assert controller.report_status()["active_p2p_lookup_jobs"] == 3
    ctx.storage_manager.query_prefetch_status.assert_called_once()


def test_unlock_objects_releases_the_keys_a_lookup_handed_out():
    """p2p_unlock_objects releases each key a lookup handed out on the L1
    that holds it, once per occurrence (two borrowers' unlocks may share a
    batch), and ignores keys no lookup handed out."""
    controller, ctx = _make_controller()
    ctx.storage_manager.submit_prefetch_task.return_value = MagicMock()
    keys = [_make_key(0), _make_key(1)]
    task_id = controller.p2p_lookup_and_lock(keys, {0: _make_layout_desc()})
    ctx.storage_manager.query_prefetch_status.return_value = _result([Bitmap(2, 2)])
    objs = [MagicMock(shm_offset=100, shm_byte_length=10) for _ in keys]
    ctx.storage_manager.unsafe_read.return_value = (keys, objs)
    controller.p2p_query_lookup_results(task_id)

    controller.p2p_unlock_objects([*keys, _make_key(2), keys[0]])
    ctx.storage_manager.finish_read.assert_called_once_with(
        [*keys, keys[0]], l1_owners=dict.fromkeys(keys, _L1_ID)
    )


def test_unlock_objects_empty_is_noop():
    """Unlocking an empty key list does nothing."""
    controller, ctx = _make_controller()
    controller.p2p_unlock_objects([])
    ctx.storage_manager.finish_read.assert_not_called()


def test_reserve_write_returns_one_address_per_key_in_request_order():
    """Reserved keys get their buffer's address, every other key an invalid one."""
    controller, ctx = _make_controller()
    keys = [_make_key(0), _make_key(1), _make_key(2)]
    reserved = MagicMock(shm_offset=8192, shm_byte_length=4096)
    ctx.storage_manager.reserve_write.return_value = (
        {keys[1]: reserved},
        {keys[1]: _L1_ID},
    )

    addresses = controller.p2p_reserve_write(keys, _make_layout_desc())

    assert addresses == [
        _INVALID,
        TransferChannelAddress(offset=8192, size=4096),
        _INVALID,
    ]


def test_finish_write_rejects_mismatched_lengths():
    controller, _ctx = _make_controller()
    with pytest.raises(ValueError):
        controller.p2p_finish_write([_make_key(0), _make_key(1)], [True])


@pytest.fixture
def storage_with_p2p_l1_second(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[StorageManager]:
    """A real storage manager whose first L1 is not the local DRAM L1.

    The default write policy places every key in the first L1, so a write
    that lands in the local DRAM L1 was placed there by the P2P restriction.
    """
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    monkeypatch.setattr(
        DramL1Manager,
        "get_memory_tags",
        lambda self: _CXL_LOCAL if self.config.tag == "_default" else _DRAM_LOCAL,
    )
    configs = [
        L1ManagerConfig(
            L1MemoryManagerConfig(size_in_bytes=1 << 16, use_lazy=False, shm_name=""),
            tag=tag,
        )
        for tag in ("_default", "p2p-dram")
    ]
    store = StorageManager(
        StorageManagerConfig(
            l1_manager_config=configs[0],
            eviction_config=EvictionConfig("noop"),
            l1_manager_configs=configs,
        )
    )
    yield store
    store.close()


def _controller_on(storage_manager: StorageManager) -> P2PController:
    """Build a P2P-disabled controller serving ``storage_manager``."""
    ctx = MagicMock()
    ctx.storage_manager = storage_manager
    return P2PController(ctx, P2PConfig(), CoordinatorConfig(), instance_id="self")


def _resident_keys(
    storage_manager: StorageManager, keys: list[ObjectKey], tags: MemoryTags
) -> list[ObjectKey]:
    """Return the keys readable from the L1s with ``tags``, releasing the locks."""
    result = storage_manager.query_prefetch_status(
        storage_manager.submit_prefetch_task(
            PrefetchTaskSpec(
                key_groups=[
                    GroupedObjectKeys(
                        keys=keys, object_group_id=0, layout_desc=_make_layout_desc()
                    )
                ],
                fetching_policy="full",
                allowed_l1_memory_tags=frozenset({tags}),
                allowed_l2_memory_tags=frozenset(),
            )
        )
    )
    assert result is not None
    found = result.hit_cells[0].gather(keys)
    if found:
        storage_manager.finish_read(found, l1_owners=result.l1_owners)
    return found


def _reserve_local_store(
    storage_manager: StorageManager, keys: list[ObjectKey]
) -> dict[ObjectKey, L1ManagerId]:
    """Reserve ``keys`` in the local DRAM L1 as this server's own engine would."""
    objects, owners = storage_manager.reserve_write(
        keys, _make_layout_desc(), allowed_l1_memory_tags=frozenset({_DRAM_LOCAL})
    )
    assert list(objects) == keys
    return owners


def _write_locked_counts(storage_manager: StorageManager) -> list[int]:
    """Return the live write reservations of every L1."""
    return [
        status["write_locked_count"]
        for status in storage_manager.report_status()["l1_managers"].values()
    ]


def test_received_objects_land_in_the_p2p_l1(
    storage_with_p2p_l1_second: StorageManager,
):
    """Committed peer writes are readable from the local DRAM L1 only."""
    storage_manager = storage_with_p2p_l1_second
    controller = _controller_on(storage_manager)
    keys = [_make_key(0), _make_key(1)]

    addresses = controller.p2p_reserve_write(keys, _make_layout_desc())
    assert all(address.is_valid() for address in addresses)
    assert controller.p2p_finish_write(keys, [True, True]) == [True, True]

    assert _resident_keys(storage_manager, keys, _DRAM_LOCAL) == keys
    assert _resident_keys(storage_manager, keys, _CXL_LOCAL) == []
    assert _write_locked_counts(storage_manager) == [0, 0]


def test_failed_writes_leave_no_reservation_behind(
    storage_with_p2p_l1_second: StorageManager,
):
    """A discarded peer write frees its buffer and is never readable."""
    storage_manager = storage_with_p2p_l1_second
    controller = _controller_on(storage_manager)
    keys = [_make_key(0), _make_key(1)]
    addresses = controller.p2p_reserve_write(keys, _make_layout_desc())
    assert all(address.is_valid() for address in addresses)
    reserved_bytes = storage_manager.get_l1_usage()[0]

    assert controller.p2p_finish_write(keys, [True, False]) == [True, False]

    assert _resident_keys(storage_manager, keys, _DRAM_LOCAL) == [keys[0]]
    assert _write_locked_counts(storage_manager) == [0, 0]
    assert 2 * storage_manager.get_l1_usage()[0] == reserved_bytes
    # The discarded key can be written again.
    assert controller.p2p_reserve_write([keys[1]], _make_layout_desc())[0].is_valid()


def test_partial_reserve_writes_only_the_keys_not_resident(
    storage_with_p2p_l1_second: StorageManager,
):
    """A resident key gets no buffer and stays readable, the others are written."""
    storage_manager = storage_with_p2p_l1_second
    controller = _controller_on(storage_manager)
    keys = [_make_key(0), _make_key(1)]
    controller.p2p_reserve_write(keys[:1], _make_layout_desc())
    controller.p2p_finish_write(keys[:1], [True])

    resident, reserved = controller.p2p_reserve_write(keys, _make_layout_desc())

    assert not resident.is_valid()
    assert reserved.is_valid()
    assert controller.p2p_finish_write(keys[1:], [True]) == [True]
    assert _resident_keys(storage_manager, keys, _DRAM_LOCAL) == keys
    assert _write_locked_counts(storage_manager) == [0, 0]


@pytest.mark.parametrize("peer_reserves_first", [True, False])
@pytest.mark.parametrize("peer_commits_first", [True, False])
def test_peer_write_and_local_store_of_a_key_do_not_disturb_each_other(
    storage_with_p2p_l1_second: StorageManager,
    peer_reserves_first: bool,
    peer_commits_first: bool,
):
    """Both writers get a buffer, the first commit admits the key."""
    storage_manager = storage_with_p2p_l1_second
    controller = _controller_on(storage_manager)
    keys = [_make_key(0)]
    local_owners = {}

    def reserve(peer: bool) -> None:
        if peer:
            address = controller.p2p_reserve_write(keys, _make_layout_desc())[0]
            assert address.is_valid()
        else:
            local_owners.update(_reserve_local_store(storage_manager, keys))

    def commit(peer: bool) -> None:
        if peer:
            assert controller.p2p_finish_write(keys, [True]) == [True]
        else:
            storage_manager.finish_write(keys, local_owners)

    reserve(peer_reserves_first)
    reserve(not peer_reserves_first)
    commit(peer_commits_first)
    assert _resident_keys(storage_manager, keys, _DRAM_LOCAL) == keys
    one_copy_and_one_buffer = storage_manager.get_l1_usage()[0]
    commit(not peer_commits_first)

    assert _resident_keys(storage_manager, keys, _DRAM_LOCAL) == keys
    assert _write_locked_counts(storage_manager) == [0, 0]
    assert 2 * storage_manager.get_l1_usage()[0] == one_copy_and_one_buffer


@pytest.mark.parametrize("peer_write_ok", [True, False])
def test_late_peer_reply_leaves_a_local_store_of_the_key_alone(
    storage_with_p2p_l1_second: StorageManager, peer_write_ok: bool
):
    """A peer whose reservation is gone neither admits nor frees the buffer of a
    local store that reserved the key since."""
    storage_manager = storage_with_p2p_l1_second
    controller = _controller_on(storage_manager)
    keys = [_make_key(0)]
    assert controller.p2p_reserve_write(keys, _make_layout_desc())[0].is_valid()
    storage_manager.delete_keys(
        keys, l1_memory_tags=frozenset({_DRAM_LOCAL}), l2_memory_tags=None, force=True
    )
    local_owners = _reserve_local_store(storage_manager, keys)

    controller.p2p_finish_write(keys, [peer_write_ok])

    assert _resident_keys(storage_manager, keys, _DRAM_LOCAL) == []
    assert sum(_write_locked_counts(storage_manager)) == 1
    storage_manager.finish_write(keys, local_owners)
    assert _resident_keys(storage_manager, keys, _DRAM_LOCAL) == keys


def test_finish_write_does_not_detect_a_lost_reservation(
    storage_with_p2p_l1_second: StorageManager,
):
    """A written key whose reservation is gone is still reported committed."""
    storage_manager = storage_with_p2p_l1_second
    controller = _controller_on(storage_manager)
    keys = [_make_key(0)]
    assert controller.p2p_reserve_write(keys, _make_layout_desc())[0].is_valid()
    storage_manager.delete_keys(
        keys, l1_memory_tags=frozenset({_DRAM_LOCAL}), l2_memory_tags=None, force=True
    )

    assert controller.p2p_finish_write(keys, [True]) == [True]
    assert _resident_keys(storage_manager, keys, _DRAM_LOCAL) == []


def test_report_status_counts_active_jobs():
    """report_status reflects the number of in-flight lookup jobs."""
    controller, ctx = _make_controller()
    ctx.storage_manager.submit_prefetch_task.return_value = MagicMock(
        total_requested_keys=1
    )
    assert controller.report_status()["active_p2p_lookup_jobs"] == 0
    controller.p2p_lookup_and_lock([_make_key(0)], {0: _make_layout_desc()})
    status = controller.report_status()
    assert status["active_p2p_lookup_jobs"] == 1
    assert status["p2p_enabled"] is False
    assert status["p2p_state"] == _P2PState.UNREGISTERED.value


# ============================================================================
# Orchestration: adapter reconcile
# ============================================================================


def _peer(
    instance_id: str,
    url: str = "tc-host:9",
    ip: str = "10.0.0.2",
    mq_port: int = 5555,
) -> _PeerInstance:
    return _PeerInstance(
        instance_id=instance_id,
        ip=ip,
        p2p_advertised_url=url,
        mq_port=mq_port,
    )


@pytest.mark.parametrize(
    "load_mode, config_type",
    [("l1", P2PL2AdapterConfig), ("gdr", GdrPeerL2AdapterConfig)],
)
def test_reconcile_adds_new_peer(
    load_mode: Literal["l1", "gdr"], config_type: type
) -> None:
    """A newly discovered peer gets one adapter of the load mode's type, with
    the right urls, deadlines and read TTL."""
    controller, ctx = _make_controller()
    controller._p2p_config = P2PConfig(
        advertise_url="me:1", load_mode=load_mode, lookup_timeout=7.0, load_timeout=3.0
    )
    ctx.storage_manager.add_l2_adapter.return_value = 7

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})

    ctx.storage_manager.add_l2_adapter.assert_called_once()
    config: P2PL2AdapterConfig = ctx.storage_manager.add_l2_adapter.call_args.args[0]
    assert type(config) is config_type
    assert config.peer_mq_server_url == "grpc://10.0.0.2:5555"
    assert config.peer_transfer_channel_server_url == "tc-host:9"
    assert config.read_ttl_s == _READ_TTL
    assert (config.lookup_timeout_s, config.load_timeout_s) == (7.0, 3.0)
    assert controller.report_status()["p2p_peers"] == ["peerA"]


def test_new_peer_adapter_follows_the_p2p_write_settings():
    """The adapter created for a peer carries this server's write settings."""
    ctx = MagicMock()
    _describe_p2p_l1(ctx)
    controller = P2PController(
        ctx,
        P2PConfig(enable_write=True, store_timeout=12.0, write_l1_usage_threshold=0.5),
        CoordinatorConfig(),
        instance_id="self",
    )

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})

    config = ctx.storage_manager.add_l2_adapter.call_args.args[0]
    assert config.write_enabled is True
    assert config.store_timeout_s == 12.0
    assert config.write_l1_usage_threshold == 0.5


def test_peer_adapter_does_not_write_by_default():
    controller, ctx = _make_controller()

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})

    config = ctx.storage_manager.add_l2_adapter.call_args.args[0]
    assert config.write_enabled is False


@pytest.mark.parametrize(
    ("store_timeout", "threshold"),
    [
        pytest.param(0.0, 0.7, id="non-positive-timeout"),
        pytest.param(30.0, 0.0, id="zero-threshold"),
        pytest.param(30.0, 1.5, id="threshold-above-one"),
    ],
)
def test_p2p_config_rejects_invalid_write_settings(
    store_timeout: float, threshold: float
):
    with pytest.raises(ValueError):
        P2PConfig(store_timeout=store_timeout, write_l1_usage_threshold=threshold)


@pytest.mark.parametrize(
    "kwargs", [{"enable_write": True}, {"transfer_engine": "mooncake_te"}]
)
def test_gdr_load_mode_rejects_writes_and_other_engines(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="gdr"):
        P2PConfig(advertise_url="me:1", load_mode="gdr", **kwargs)


def test_reconcile_no_op_when_peer_unchanged():
    """A still-present, unchanged peer is not re-added on the next cycle."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.return_value = 7

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})
    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})

    ctx.storage_manager.add_l2_adapter.assert_called_once()
    ctx.storage_manager.delete_l2_adapter.assert_not_called()


def test_reconcile_keeps_peer_within_grace():
    """A peer absent for up to _MAX_MISSES cycles keeps its adapter."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.return_value = 7

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})
    for _ in range(_MAX_MISSES):
        controller._apply_state(_P2PState.REGISTERED, {})

    ctx.storage_manager.delete_l2_adapter.assert_not_called()
    assert controller.report_status()["p2p_peers"] == ["peerA"]


def test_reconcile_removes_peer_after_grace():
    """A peer absent beyond _MAX_MISSES cycles has its adapter removed."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.return_value = 7

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})
    for _ in range(_MAX_MISSES + 1):
        controller._apply_state(_P2PState.REGISTERED, {})

    ctx.storage_manager.delete_l2_adapter.assert_called_once_with(7)
    assert controller.report_status()["p2p_peers"] == []


def test_reconcile_retries_a_removal_the_storage_manager_refused():
    """A removal that times out draining, or whose adapter fails to close, is
    retried on later cycles. Until it succeeds the peer is not added again,
    even if it comes back: the old adapter still holds the peer's
    transfer-channel client."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.return_value = 7
    ctx.storage_manager.delete_l2_adapter.side_effect = [
        TimeoutError("draining"),
        RuntimeError("close failed"),
        None,
    ]

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA")})
    for _ in range(_MAX_MISSES + 1):
        controller._apply_state(_P2PState.REGISTERED, {})
    assert ctx.storage_manager.delete_l2_adapter.call_count == 1
    assert controller.report_status()["p2p_peers"] == []

    back = {"peerA": _peer("peerA")}
    controller._apply_state(_P2PState.REGISTERED, back)
    assert ctx.storage_manager.delete_l2_adapter.call_count == 2
    assert ctx.storage_manager.add_l2_adapter.call_count == 1
    assert controller.report_status()["p2p_peers"] == []

    controller._apply_state(_P2PState.REGISTERED, back)
    assert ctx.storage_manager.delete_l2_adapter.call_count == 3
    assert ctx.storage_manager.add_l2_adapter.call_count == 2
    assert controller.report_status()["p2p_peers"] == ["peerA"]


@pytest.mark.parametrize(
    "buffers, error",
    [
        ([], "a local DRAM L1"),
        ([None], "registerable L1 buffer"),
    ],
    ids=["no-dram-l1", "no-buffer"],
)
def test_startup_needs_a_local_dram_l1_with_a_buffer(
    buffers: list[MagicMock | None], error: str
):
    """Without a local DRAM L1 that has a buffer, the controller
    raises before it opens a transfer channel."""
    ctx = MagicMock()
    ctx.storage_manager.describe_l1_memory.return_value = {
        L1ManagerId(i): L1MemoryInfo(_DRAM_LOCAL, buffer, _READ_TTL)
        for i, buffer in enumerate(buffers)
    }
    with (
        patch.object(p2p_controller, "initialize_transfer_channel_context") as init,
        pytest.raises(ValueError, match=error),
    ):
        P2PController(
            ctx,
            P2PConfig(advertise_url="me:1"),
            CoordinatorConfig(),
            instance_id="self",
        )
    init.assert_not_called()


def test_a_borrowing_server_with_too_short_a_read_ttl_refuses_to_start():
    """A lease must leave time for one read: the controller closes the
    transfer channel it opened and raises."""
    ctx = MagicMock()
    _describe_p2p_l1(ctx, read_ttl_seconds=10)
    config = P2PConfig(advertise_url="me:1", load_mode="gdr", load_timeout=30.0)
    with (
        patch.object(p2p_controller, "initialize_transfer_channel_context") as init,
        patch.object(p2p_controller, "delete_transfer_channel_context") as delete,
        pytest.raises(ValueError, match="l1-read-ttl-seconds"),
    ):
        P2PController(ctx, config, CoordinatorConfig(), instance_id="self")
    init.assert_called_once()
    delete.assert_called_once()


def test_reconcile_readds_on_url_change():
    """A peer whose advertised url changes is removed and re-added."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.side_effect = [7, 8]

    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA", url="a:1")})
    controller._apply_state(_P2PState.REGISTERED, {"peerA": _peer("peerA", url="b:2")})

    ctx.storage_manager.delete_l2_adapter.assert_called_once_with(7)
    assert ctx.storage_manager.add_l2_adapter.call_count == 2
    latest = ctx.storage_manager.add_l2_adapter.call_args.args[0]
    assert latest.peer_transfer_channel_server_url == "b:2"


def test_close_removes_all_adapters():
    """close drains every tracked peer adapter."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.side_effect = [7, 8]
    controller._apply_state(
        _P2PState.REGISTERED,
        {"peerA": _peer("peerA"), "peerB": _peer("peerB", mq_port=5556)},
    )

    controller.close()

    removed = {c.args[0] for c in ctx.storage_manager.delete_l2_adapter.call_args_list}
    assert removed == {7, 8}


# ============================================================================
# Orchestration: poll-cycle state machine
# ============================================================================


def _enable_polling(
    controller: P2PController, advertise_url: str = "me:1"
) -> MagicMock:
    """Point a controller's poll loop at a mock coordinator client."""
    controller._p2p_config = P2PConfig(advertise_url=advertise_url)
    controller._instances_url = "http://coordinator/instances"
    client = MagicMock()
    controller._http_client = client
    return client


def _instances_response(instances: list[dict]) -> MagicMock:
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"instances": instances}
    return response


def _entry(
    instance_id: str,
    url: str,
    ip: str = "10.0.0.9",
    mq_port: int = 5555,
) -> dict:
    return {
        "instance_id": instance_id,
        "ip": ip,
        "p2p_advertised_url": url,
        "mq_port": mq_port,
    }


def test_poll_cycle_timeout_is_disconnected():
    """A request timeout maps to the Disconnected state."""
    controller, _ = _make_controller()
    client = _enable_polling(controller)
    client.get.side_effect = httpx.TimeoutException("boom")

    controller._poll_cycle()
    assert controller.report_status()["p2p_state"] == _P2PState.DISCONNECTED.value


def test_poll_cycle_http_error_is_unregistered():
    """A non-timeout HTTP error maps to the Unregistered state."""
    controller, _ = _make_controller()
    client = _enable_polling(controller)
    client.get.side_effect = httpx.HTTPError("boom")

    controller._poll_cycle()
    assert controller.report_status()["p2p_state"] == _P2PState.UNREGISTERED.value


def test_poll_cycle_self_absent_is_unregistered():
    """Not finding our own instance in the listing is Unregistered."""
    controller, _ = _make_controller()
    client = _enable_polling(controller)
    client.get.return_value = _instances_response([_entry("other", "tc:1")])

    controller._poll_cycle()
    assert controller.report_status()["p2p_state"] == _P2PState.UNREGISTERED.value


def test_poll_cycle_registered_excludes_self_and_adds_peer():
    """When registered, peers (but not self) get adapters."""
    controller, ctx = _make_controller()
    ctx.storage_manager.add_l2_adapter.return_value = 7
    client = _enable_polling(controller, advertise_url="me:1")
    client.get.return_value = _instances_response(
        [_entry("self", "me:1"), _entry("peerA", "tc:1")]
    )

    controller._poll_cycle()

    status = controller.report_status()
    assert status["p2p_state"] == _P2PState.REGISTERED.value
    assert status["p2p_peers"] == ["peerA"]


def test_poll_cycle_unexpected_error_does_not_crash():
    """An unexpected parsing error is caught and maps to Unregistered."""
    controller, _ = _make_controller()
    client = _enable_polling(controller)
    # A non-dict entry makes parsing raise AttributeError (raw.get on a str).
    client.get.return_value = _instances_response(["not-a-dict"])

    summary = controller._poll_cycle()  # must not raise
    assert summary.success is True
    assert controller.report_status()["p2p_state"] == _P2PState.UNREGISTERED.value


def test_poll_cycle_skips_peer_without_p2p_url():
    """A peer that advertises no p2p url is not adapted."""
    controller, ctx = _make_controller()
    client = _enable_polling(controller, advertise_url="me:1")
    client.get.return_value = _instances_response(
        [_entry("self", "me:1"), _entry("peerA", "")]
    )

    controller._poll_cycle()

    ctx.storage_manager.add_l2_adapter.assert_not_called()
    assert controller.report_status()["p2p_peers"] == []


# ============================================================================
# Serving with several local DRAM L1s (unfull-chunk L1)
# ============================================================================


@pytest.fixture
def unfull_storage_manager(monkeypatch: pytest.MonkeyPatch):
    """A real storage manager with a main DRAM L1 and an unfull-chunk L1."""
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    main_l1 = L1ManagerConfig(
        L1MemoryManagerConfig(size_in_bytes=1 << 20, use_lazy=False, shm_name=""),
        read_ttl_seconds=_READ_TTL,
    )
    storage_manager = StorageManager(
        StorageManagerConfig(
            l1_manager_config=main_l1,
            eviction_config=EvictionConfig("LRU"),
            unfull_chunk_l1_size_in_bytes=1 << 16,
        )
    )
    yield storage_manager
    storage_manager.close()


def _start_controller(
    storage_manager: StorageManager,
    channel: MagicMock,
    load_mode: Literal["l1", "gdr"] = "l1",
) -> tuple[P2PController, MagicMock]:
    """Start a P2P-enabled controller whose transfer channel is ``channel``.

    Returns:
        The controller and the patched transfer-channel initializer.
    """
    ctx = MagicMock()
    ctx.storage_manager = storage_manager
    config = P2PConfig(advertise_url="me:1", load_mode=load_mode)
    with (
        patch.object(
            p2p_controller, "initialize_transfer_channel_context", return_value=channel
        ) as init,
        patch.object(p2p_controller, "create_periodic_thread"),
    ):
        controller = P2PController(ctx, config, CoordinatorConfig(), instance_id="self")
    return controller, init


def _write_temporary(storage_manager: StorageManager, keys: list[ObjectKey]) -> None:
    """Write read-once objects: the last released read lock deletes them."""
    reserved, owners = storage_manager.reserve_write(
        keys, _make_layout_desc(), is_temporary=True
    )
    assert set(reserved) == set(keys)
    storage_manager.finish_write(keys, owners)


def _make_tail_key(i: int) -> ObjectKey:
    """An unfull-chunk key, which the default write policy places in the
    unfull-chunk L1."""
    key = _make_key(i)
    key.extra_attributes[UNFULL_CHUNK_ATTRIBUTE] = True
    return key


@pytest.mark.parametrize("load_mode", ["l1", "gdr"])
def test_p2p_serves_both_l1s_with_an_unfull_chunk_l1(
    load_mode: Literal["l1", "gdr"], unfull_storage_manager: StorageManager
) -> None:
    """P2P registers the main L1 and lets peers also read the unfull-chunk L1:
    a peer's write is served at its main-L1 address, a tail at an address in
    the unfull-chunk L1's region, and the unlock releases each key on its L1."""
    channel = MagicMock()
    channel.register_memory_region.return_value = 7
    channel.get_transfer_channel_address.side_effect = lambda addresses, region: [
        TransferChannelAddress(offset=(1 << 40) + offset, size=size)
        for offset, size in addresses
    ]
    controller, init = _start_controller(unfull_storage_manager, channel, load_mode)
    main_l1, tail_l1 = unfull_storage_manager.describe_l1_memory().values()
    assert init.call_args.args[1] == main_l1.memory_desc
    tail_desc = tail_l1.memory_desc
    assert tail_desc is not None
    channel.register_memory_region.assert_called_once_with(
        tail_desc.ptr, tail_desc.size, peer_readable=True
    )

    layout = _make_layout_desc()
    written_key, full, tail = _make_key(0), _make_key(1), _make_tail_key(2)
    (written,) = controller.p2p_reserve_write([written_key], layout)
    assert controller.p2p_finish_write([written_key], [True]) == [True]
    _write_temporary(unfull_storage_manager, [full, tail])
    task_id = controller.p2p_lookup_and_lock([written_key, full, tail], {0: layout})
    addresses = controller.p2p_query_lookup_results(task_id)
    assert addresses is not None
    assert addresses[0] == written
    assert 0 <= addresses[1].offset < 1 << 40 <= addresses[2].offset
    assert channel.get_transfer_channel_address.call_args.kwargs == {"region": 7}

    controller.p2p_unlock_objects([written_key, full, tail])
    # Read once: releasing each key's lock on its own L1 deleted both.
    task_id = controller.p2p_lookup_and_lock([full, tail], {0: layout})
    assert controller.p2p_query_lookup_results(task_id) == [_INVALID, _INVALID]
    controller.close()


def test_a_channel_without_extra_regions_serves_the_main_l1_only(
    unfull_storage_manager: StorageManager,
) -> None:
    """A transfer channel that advertises only L1 still serves full chunks;
    tails get an invalid address."""
    channel = MagicMock()
    channel.register_memory_region.side_effect = NotImplementedError
    controller, _init = _start_controller(unfull_storage_manager, channel)

    full, tail = _make_key(0), _make_tail_key(1)
    _write_temporary(unfull_storage_manager, [full, tail])
    task_id = controller.p2p_lookup_and_lock([full, tail], {0: _make_layout_desc()})
    addresses = controller.p2p_query_lookup_results(task_id)
    assert addresses is not None
    full_address, tail_address = addresses
    assert full_address.is_valid()
    assert tail_address == _INVALID
    controller.close()
