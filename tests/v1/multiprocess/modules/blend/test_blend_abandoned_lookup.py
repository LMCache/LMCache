# SPDX-License-Identifier: Apache-2.0
"""Tests for abandoning in-flight CacheBlend lookups when a session ends,
expires, fails, is superseded, or the module closes."""

# Standard
from types import SimpleNamespace
from unittest.mock import MagicMock
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.attn_window import AttnWindowDesc
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    MemoryLayoutDesc,
    ObjectKey,
    PrefetchHandle,
    PrefetchResult,
    ShardReplicationDesc,
    ipc_key_to_grouped_object_keys,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    L2AdaptersConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.memory_management import MemoryObjMetadata, TensorMemoryObj
from lmcache.v1.mp_coordinator.blend_client import PENDING, BlendCoordinatorClient
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.subscribers.tracing import (
    cb_server as cb_tracing_mod,
)
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.modules.blend.module import BlendModule
from lmcache.v1.multiprocess.session import SessionManager
from tests.v1.distributed.utils import should_use_lazy_alloc

CHUNK_SIZE = 16


class _CountingStorageManager:
    """StorageManager double that tracks exact per-key read lock counts,
    records over-releases in ``self.errors`` (so SessionManager's listener
    exception handler cannot hide them), and gates prefetch completions."""

    def __init__(self, l1_ttls: dict[int, float] | None = None) -> None:
        self._next_id = 1
        self._specs: dict[int, object] = {}
        self._results: dict[int, PrefetchResult | None] = {}
        self._completed: dict[int, dict[ObjectKey, int]] = {}
        self.abandoned_ids: list[int] = []
        self.locks: dict[ObjectKey, int] = {}
        self.errors: list[str] = []
        self._lock = threading.Lock()
        if l1_ttls is not None:
            self._l1_managers = [
                SimpleNamespace(
                    l1_manager_id=l1_id,
                    config=SimpleNamespace(read_ttl_seconds=ttl),
                )
                for l1_id, ttl in l1_ttls.items()
            ]
        else:
            self._l1_managers = None

    def l1_managers(self):
        return self._l1_managers

    def submit_prefetch_task(
        self, spec, external_request_id: str | None = None
    ) -> PrefetchHandle:
        with self._lock:
            pid = self._next_id
            self._next_id += 1
            self._specs[pid] = spec
            total = sum(len(row.keys) for row in spec.key_groups)
            return PrefetchHandle(
                prefetch_request_id=pid,
                external_request_id=external_request_id or "",
                total_requested_keys=total,
                submit_time=time.monotonic(),
            )

    def complete_task(
        self,
        handle: PrefetchHandle,
        *,
        hit_indices: set[int] | None = None,
        owner_by_chunk: dict[int, int] | None = None,
    ) -> list[ObjectKey]:
        """Mark a submitted task complete, lock its hit keys, and return them."""
        with self._lock:
            spec = self._specs[handle.prefetch_request_id]
            owners: dict[ObjectKey, int] = {}
            hit_rows: list[Bitmap] = []
            locked: list[ObjectKey] = []
            for row in spec.key_groups:
                n = len(row.keys)
                bm = Bitmap(n)
                for idx, k in enumerate(row.keys):
                    if hit_indices is None or idx in hit_indices:
                        bm.set(idx)
                        l1_id = owner_by_chunk.get(idx, 0) if owner_by_chunk else 0
                        self.locks[k] = self.locks.get(k, 0) + row.num_kv_readers
                        owners[k] = l1_id
                        locked.append(k)
                hit_rows.append(bm)
            self._completed[handle.prefetch_request_id] = dict(owners)
            self._results[handle.prefetch_request_id] = PrefetchResult(
                hit_cells=hit_rows,
                l1_hit_cells=hit_rows,
                l2_hit_cells=[Bitmap(len(r.keys)) for r in spec.key_groups],
                l1_owners=owners,
            )
            return locked

    def query_prefetch_status(self, handle: PrefetchHandle) -> PrefetchResult | None:
        with self._lock:
            result = self._results.get(handle.prefetch_request_id)
            if result is not None:
                self._results.pop(handle.prefetch_request_id, None)
                self._completed.pop(handle.prefetch_request_id, None)
            return result

    def abandon_prefetch_task(self, handle: PrefetchHandle) -> dict[ObjectKey, int]:
        with self._lock:
            self.abandoned_ids.append(handle.prefetch_request_id)
            self._results.pop(handle.prefetch_request_id, None)
            return self._completed.pop(handle.prefetch_request_id, {})

    def finish_read_prefetched(self, keys, read_locks: int = 1, l1_owners=None) -> None:
        with self._lock:
            for key in keys:
                held = self.locks.get(key, 0)
                if held < read_locks:
                    msg = f"over-release on {key}: held={held}, releasing={read_locks}"
                    self.errors.append(msg)
                    raise AssertionError(msg)
                if held == read_locks:
                    del self.locks[key]
                else:
                    self.locks[key] = held - read_locks

    def outstanding(self) -> int:
        with self._lock:
            return sum(self.locks.values())


def _make_blend(
    storage: _CountingStorageManager,
    *,
    ttl: float = 600.0,
    world_size: int = 1,
    group_tp_replicas: tuple[int, ...] | None = None,
    coordinator: BlendCoordinatorClient | None = None,
    segmented_prefix: bool = False,
) -> tuple[BlendModule, MagicMock]:
    hasher = TokenHasher(chunk_size=CHUNK_SIZE)
    ctx = MagicMock()
    ctx.default_chunk_size = CHUNK_SIZE
    ctx.default_token_hasher = hasher
    ctx.storage_manager = storage
    ctx.event_bus.has_subscribers.return_value = False
    ctx.layout_desc_registry = LayoutDescRegistry()
    replicas = group_tp_replicas if group_tp_replicas is not None else (world_size,)
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([2, 1, CHUNK_SIZE, 8])], dtypes=[torch.float16]
    )
    num_groups = len(replicas)
    ctx.layout_desc_registry.register(
        "m",
        world_size,
        layout,
        CHUNK_SIZE,
        "blake3",
        attn_desc=AttnWindowDesc(
            num_chunks_in_sw=[-1] * num_groups,
            world_size=world_size,
            group_kinds=("attention",) * num_groups,
        ),
        group_layout_descs={gid: layout for gid in range(num_groups)},
        shard_replication_desc=ShardReplicationDesc(group_tp_replicas=replicas),
    )
    ctx.session_manager = SessionManager(hasher=hasher, ttl=ttl, cleanup_interval=None)
    blend = BlendModule(
        ctx,
        lmcache_driven_transfer=MagicMock(),
        coordinator=coordinator,
        enable_segmented_prefix=segmented_prefix,
    )
    return blend, ctx


def _make_key(rid: str, tokens: list[int], world_size: int = 1) -> IPCCacheServerKey:
    return IPCCacheServerKey(
        model_name="m",
        world_size=world_size,
        worker_id=None,
        token_bytes=pack_token_ids(tokens),
        start=0,
        end=len(tokens),
        request_id=rid,
    )


def _published_types(ctx: MagicMock) -> list[EventType]:
    return [call.args[0].event_type for call in ctx.event_bus.publish.call_args_list]


@pytest.mark.parametrize("via_ttl", [False, True], ids=["end_session", "session_ttl"])
@pytest.mark.parametrize("completed_before_end", [False, True])
def test_abandon_while_prefix_leg_pending(
    via_ttl: bool, completed_before_end: bool
) -> None:
    """Ending or expiring a session while the prefix leg is unconsumed must
    abandon the handle, release any locks it handed back, drop _cb_jobs, and
    close the request span."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage, ttl=-1.0 if via_ttl else 600.0, world_size=4)
    try:
        key = _make_key("req-prefix", list(range(2 * CHUNK_SIZE)), world_size=4)
        assert blend.cb_unified_lookup(key, tp_size=4) is None
        assert blend.report_status()["active_cb_lookups"] == 1

        job = blend._cb_jobs["req-prefix"]
        assert job.prefix_handle is not None
        prefix_pid = job.prefix_handle.prefetch_request_id
        if completed_before_end:
            storage.complete_task(job.prefix_handle)
            assert storage.outstanding() == 2 * 4

        if via_ttl:
            assert ctx.session_manager.cleanup_expired() == 1
        else:
            assert ctx.session_manager.remove("req-prefix") is not None

        assert blend.report_status()["active_cb_lookups"] == 0
        assert storage.abandoned_ids == [prefix_pid]
        assert storage.outstanding() == 0
        assert storage.errors == []
        assert EventType.CB_REQUEST_END in _published_types(ctx)
    finally:
        blend.close()


@pytest.mark.parametrize("via_ttl", [False, True], ids=["end_session", "session_ttl"])
def test_abandon_while_sparse_leg_pending_releases_prefix_and_sparse_locks(
    via_ttl: bool,
) -> None:
    """Once the prefix leg completes, its locks live on the job while the
    sparse leg loads. Ending the session must release both prefix and sparse
    reservations."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage, ttl=-1.0 if via_ttl else 600.0, world_size=2)
    try:
        sparse_tokens = list(range(1000, 1000 + CHUNK_SIZE))
        assert (
            blend._token_range_matcher.on_new_token_hashes(
                sparse_tokens, [b"sparse-hash-0"], position_offset=0
            )
            == 1
        )
        prefix_tokens = list(range(CHUNK_SIZE))
        key = _make_key("req-sparse", prefix_tokens + sparse_tokens, world_size=2)

        assert blend.cb_unified_lookup(key, tp_size=2) is None
        job = blend._cb_jobs["req-sparse"]
        assert job.prefix_handle is not None
        storage.complete_task(job.prefix_handle, hit_indices={0})
        assert storage.outstanding() == 2

        assert blend.cb_unified_lookup(key, tp_size=2) is None
        assert job.prefix_chunks == 1
        assert job.handle is not None
        sparse_pid = job.handle.prefetch_request_id
        storage.complete_task(job.handle)
        assert storage.outstanding() == 4

        if via_ttl:
            assert ctx.session_manager.cleanup_expired() == 1
        else:
            assert ctx.session_manager.remove("req-sparse") is not None

        assert blend.report_status()["active_cb_lookups"] == 0
        assert storage.outstanding() == 0
        assert storage.errors == []
        assert storage.abandoned_ids == [sparse_pid]
        assert EventType.CB_REQUEST_END in _published_types(ctx)
    finally:
        blend.close()


def test_abandon_while_coordinator_pending_clears_coordinator_and_prefix_locks() -> (
    None
):
    """Ending a session while the fleet coordinator match is still PENDING
    must clear BlendCoordinatorClient._results and release prefix locks."""
    req_started = threading.Event()
    req_release = threading.Event()

    def _slow_request(_method: str, _path: str, _payload: dict) -> dict:
        req_started.set()
        req_release.wait(timeout=5.0)
        return {"matches": []}

    coord = BlendCoordinatorClient(
        "http://unused",
        request_timeout=5.0,
        match_budget_s=5.0,
        request_fn=_slow_request,
    )
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage, coordinator=coord)
    try:
        key = _make_key("req-coord", list(range(CHUNK_SIZE)))
        assert blend.cb_unified_lookup(key, tp_size=1) is None
        assert req_started.wait(timeout=5.0)

        job = blend._cb_jobs["req-coord"]
        assert job.prefix_handle is not None
        storage.complete_task(job.prefix_handle)
        assert blend.cb_unified_lookup(key, tp_size=1) is None
        assert storage.outstanding() == 1

        ctx.session_manager.remove("req-coord")

        assert blend.report_status()["active_cb_lookups"] == 0
        assert storage.outstanding() == 0
        assert storage.errors == []
        assert coord.poll_match("req-coord") is None

        req_release.set()
        coord._match_pool.shutdown(wait=True)
        assert coord.poll_match("req-coord") is None
    finally:
        req_release.set()
        blend.close()


def test_multi_l1_heterogeneous_ttl_releases_only_live_owners() -> None:
    """In a multi-L1 server with different read_ttl_seconds, abandoning a job
    must skip keys whose L1 TTL has elapsed while releasing still-live keys."""
    storage = _CountingStorageManager(l1_ttls={0: 10.0, 1: 100.0})
    blend, ctx = _make_blend(storage)
    try:
        sparse_tokens = list(range(2000, 2000 + CHUNK_SIZE))
        blend._token_range_matcher.on_new_token_hashes(
            sparse_tokens, [b"sp-ttl"], position_offset=0
        )
        key = _make_key("req-ttl", list(range(2 * CHUNK_SIZE)) + sparse_tokens)

        assert blend.cb_unified_lookup(key, tp_size=1) is None
        job = blend._cb_jobs["req-ttl"]
        assert job.prefix_handle is not None
        # Age handle by 20s: L1 0 (TTL 10s) expired, L1 1 (TTL 100s) still live.
        job.prefix_handle = PrefetchHandle(
            prefetch_request_id=job.prefix_handle.prefetch_request_id,
            external_request_id=job.prefix_handle.external_request_id,
            total_requested_keys=job.prefix_handle.total_requested_keys,
            submit_time=time.monotonic() - 20.0,
        )
        locked = storage.complete_task(
            job.prefix_handle,
            hit_indices={0, 1},
            owner_by_chunk={0: 0, 1: 1},
        )
        k_expired, k_live = locked
        assert blend.cb_unified_lookup(key, tp_size=1) is None

        ctx.session_manager.remove("req-ttl")
        assert blend.report_status()["active_cb_lookups"] == 0
        assert storage.errors == []
        # Expired L1-0 key stays untouched (might belong to a later reader);
        # live L1-1 key is freed.
        assert storage.locks == {k_expired: 1}
        assert k_live not in storage.locks
    finally:
        blend.close()


def test_multi_group_heterogeneous_replication_and_segmented_prefix_abandon() -> None:
    """Abandoning a SEGMENTED_PREFIX hybrid lookup (group 0 replicated x4,
    group 1 sharded x1) releases every retained post-gap chunk with each
    group's exact reader count."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(
        storage,
        world_size=4,
        group_tp_replicas=(4, 1),
        segmented_prefix=True,
    )
    try:
        sparse_tokens = list(range(2500, 2500 + CHUNK_SIZE))
        blend._token_range_matcher.on_new_token_hashes(
            sparse_tokens, [b"sp-seg"], position_offset=0
        )
        # 4 chunks: chunks 0 and 2 hit in prefix (chunk 1 gap -> chunk 2 retained
        # by SEGMENTED_PREFIX), chunk 3 triggers sparse leg.
        tokens = list(range(3 * CHUNK_SIZE)) + sparse_tokens
        key = _make_key("req-seg", tokens, world_size=4)

        assert blend.cb_unified_lookup(key, tp_size=4) is None
        job = blend._cb_jobs["req-seg"]
        assert job.prefix_handle is not None
        storage.complete_task(job.prefix_handle, hit_indices={0, 2})
        # Group 0: 1 row x 2 chunks x 4 readers = 8; Group 1: 4 rows x 2 chunks x 1 = 8.
        assert storage.outstanding() == 16

        assert blend.cb_unified_lookup(key, tp_size=4) is None
        assert job.prefix_chunks == 1
        assert job.retained_chunks == [0, 2]

        ctx.session_manager.remove("req-seg")
        assert blend.report_status()["active_cb_lookups"] == 0
        assert storage.outstanding() == 0
        assert storage.errors == []
    finally:
        blend.close()


def test_unregister_during_lookup_keeps_original_reader_count() -> None:
    """If the model unregisters while a blend lookup is in flight, abandonment
    still releases the original ShardReplicationDesc reader count."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage, world_size=4)
    try:
        key = _make_key("req-unreg", list(range(CHUNK_SIZE)), world_size=4)
        assert blend.cb_unified_lookup(key, tp_size=4) is None
        job = blend._cb_jobs["req-unreg"]
        assert job.prefix_handle is not None
        storage.complete_task(job.prefix_handle)
        assert storage.outstanding() == 4

        ctx.layout_desc_registry.unregister("m", 4)
        with pytest.raises(ValueError, match="No KV cache registered"):
            ctx.layout_desc_registry.find_shard_replication_desc("m", 4)

        ctx.session_manager.remove("req-unreg")
        assert storage.outstanding() == 0
        assert storage.errors == []
    finally:
        blend.close()


def test_completed_lookup_does_not_release_prefix_locks_on_session_end() -> None:
    """Once cb_unified_lookup returns a result, the caller owns prefix locks
    and session destruction releases only unretrieved sparse locks."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage)
    try:
        sparse_tokens = list(range(3000, 3000 + CHUNK_SIZE))
        blend._token_range_matcher.on_new_token_hashes(
            sparse_tokens, [b"sp-done"], position_offset=0
        )
        key = _make_key("req-done", list(range(CHUNK_SIZE)) + sparse_tokens)

        assert blend.cb_unified_lookup(key, tp_size=1) is None
        job = blend._cb_jobs["req-done"]
        assert job.prefix_handle is not None
        (k0,) = storage.complete_task(job.prefix_handle, hit_indices={0})
        assert blend.cb_unified_lookup(key, tp_size=1) is None
        assert job.handle is not None
        storage.complete_task(job.handle)

        res = blend.cb_unified_lookup(key, tp_size=1)
        assert res is not None
        assert res.prefix_coverage_tokens == CHUNK_SIZE
        assert len(res.non_prefix_segments) == 1
        assert blend.report_status()["active_cb_lookups"] == 0
        assert storage.outstanding() == 2

        ctx.session_manager.remove("req-done")
        assert storage.outstanding() == 1
        assert storage.locks == {k0: 1}
        assert storage.errors == []
        assert storage.abandoned_ids == []
    finally:
        blend.close()


def test_first_call_racing_session_end_leaves_no_leaked_job_or_zombie() -> None:
    """If END_SESSION runs while the first cb_unified_lookup call is mid-setup
    (after initial session creation, before _cb_jobs insert), the Dekker check
    must clean up the job without re-creating a zombie session."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage)
    try:
        key = _make_key("req-first-race", list(range(CHUNK_SIZE)))
        entered_match = threading.Event()
        release_match = threading.Event()
        orig_match = blend._match_fingerprints

        def _gated_match(k):
            entered_match.set()
            release_match.wait(timeout=5.0)
            return orig_match(k)

        blend._match_fingerprints = _gated_match  # type: ignore[method-assign]
        thread_errors: list[BaseException] = []
        results: list[object] = []

        def _lookup() -> None:
            try:
                results.append(blend.cb_unified_lookup(key, tp_size=1))
            except BaseException as exc:
                thread_errors.append(exc)

        t = threading.Thread(target=_lookup)
        t.start()
        try:
            assert entered_match.wait(timeout=5.0)
            # END_SESSION removes the session before _cb_jobs[rid] is inserted.
            assert ctx.session_manager.remove("req-first-race") is not None
        finally:
            release_match.set()
            t.join(timeout=5.0)

        assert not t.is_alive()
        assert thread_errors == []
        assert results == [None]
        assert blend.report_status()["active_cb_lookups"] == 0
        assert ctx.session_manager.get("req-first-race") is None
        assert len(storage.abandoned_ids) == 1
        assert storage.outstanding() == 0
        assert storage.errors == []
    finally:
        blend.close()


def test_poll_prefix_racing_session_end_creates_no_zombie_session() -> None:
    """If END_SESSION runs while _poll_prefix_leg is consuming the prefix
    result, _poll_prefix_leg must not re-create a zombie session and all
    prefix locks must be released cleanly."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage)
    try:
        key = _make_key("req-prefix-race", list(range(CHUNK_SIZE)))
        assert blend.cb_unified_lookup(key, tp_size=1) is None
        job = blend._cb_jobs["req-prefix-race"]
        assert job.prefix_handle is not None
        storage.complete_task(job.prefix_handle)

        entered_query = threading.Event()
        release_query = threading.Event()
        orig_query = storage.query_prefetch_status

        def _gated_query(handle):
            res = orig_query(handle)
            entered_query.set()
            release_query.wait(timeout=5.0)
            return res

        storage.query_prefetch_status = _gated_query  # type: ignore[method-assign]
        thread_errors: list[BaseException] = []
        results: list[object] = []

        def _poll() -> None:
            try:
                results.append(blend.cb_unified_lookup(key, tp_size=1))
            except BaseException as exc:
                thread_errors.append(exc)

        t_poll = threading.Thread(target=_poll)
        t_poll.start()
        t_end: threading.Thread | None = None
        try:
            assert entered_query.wait(timeout=5.0)
            t_end = threading.Thread(
                target=ctx.session_manager.remove, args=("req-prefix-race",)
            )
            t_end.start()
            deadline = time.monotonic() + 5.0
            while blend.report_status()["active_cb_lookups"] != 0:
                assert time.monotonic() < deadline
                time.sleep(0.005)
        finally:
            release_query.set()
            t_poll.join(timeout=5.0)
            if t_end is not None:
                t_end.join(timeout=5.0)

        assert not t_poll.is_alive()
        assert t_end is not None and not t_end.is_alive()
        assert thread_errors == []
        assert results == [None]
        assert storage.outstanding() == 0
        assert storage.errors == []
        assert ctx.session_manager.get("req-prefix-race") is None
    finally:
        blend.close()


def test_concurrent_poll_and_session_end_releases_cleanly_without_zombie() -> None:
    """Racing cb_unified_lookup in _sparse_classify against END_SESSION must
    not deadlock, double-release, leak locks, or re-create a zombie session."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage)
    try:
        sparse_tokens = list(range(4000, 4000 + CHUNK_SIZE))
        blend._token_range_matcher.on_new_token_hashes(
            sparse_tokens, [b"sp-race"], position_offset=0
        )
        key = _make_key("req-race", list(range(CHUNK_SIZE)) + sparse_tokens)

        assert blend.cb_unified_lookup(key, tp_size=1) is None
        job = blend._cb_jobs["req-race"]
        assert job.prefix_handle is not None
        storage.complete_task(job.prefix_handle, hit_indices={0})
        assert blend.cb_unified_lookup(key, tp_size=1) is None
        assert job.handle is not None
        storage.complete_task(job.handle)
        assert storage.outstanding() == 2

        entered_classify = threading.Event()
        release_classify = threading.Event()
        orig_classify = blend._sparse_classify

        def _gated_classify(*args, **kwargs):
            entered_classify.set()
            release_classify.wait(timeout=5.0)
            return orig_classify(*args, **kwargs)

        blend._sparse_classify = _gated_classify  # type: ignore[method-assign]
        thread_errors: list[BaseException] = []
        poll_result: list[object] = []

        def _poll() -> None:
            try:
                poll_result.append(blend.cb_unified_lookup(key, tp_size=1))
            except BaseException as exc:
                thread_errors.append(exc)

        def _end() -> None:
            try:
                ctx.session_manager.remove("req-race")
            except BaseException as exc:
                thread_errors.append(exc)

        t_poll = threading.Thread(target=_poll)
        t_poll.start()
        t_end: threading.Thread | None = None
        try:
            assert entered_classify.wait(timeout=5.0)
            t_end = threading.Thread(target=_end)
            t_end.start()
            deadline = time.monotonic() + 5.0
            while ctx.session_manager.get("req-race") is not None:
                assert time.monotonic() < deadline
                time.sleep(0.005)
        finally:
            release_classify.set()
            t_poll.join(timeout=5.0)
            if t_end is not None:
                t_end.join(timeout=5.0)

        assert not t_poll.is_alive()
        assert t_end is not None and not t_end.is_alive()
        assert thread_errors == []
        assert poll_result == [None]
        assert storage.outstanding() == 0
        assert storage.errors == []
        assert ctx.session_manager.get("req-race") is None
        assert blend.report_status()["active_cb_lookups"] == 0
    finally:
        blend.close()


def test_superseded_job_does_not_destroy_live_session_or_close_live_span() -> None:
    """When a job is superseded in _cb_jobs while its poll finishes, the old
    job must not remove the live session, abandon the new job, or emit
    CB_REQUEST_END for the live job."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage)
    try:
        key = _make_key("req-super", list(range(CHUNK_SIZE)))
        assert blend.cb_unified_lookup(key, tp_size=1) is None
        job1 = blend._cb_jobs["req-super"]
        assert job1.prefix_handle is not None
        storage.complete_task(job1.prefix_handle)

        # Simulate a superseding job2 replacing job1 under the same live session.
        # Pop job1 so a second first-call registers job2, then restore job1 on a
        # gated poll and verify job1 exiting leaves job2 and session intact.
        entered_poll = threading.Event()
        release_poll = threading.Event()
        orig_query = storage.query_prefetch_status

        def _gated_query(handle):
            res = orig_query(handle)
            if handle is job1.prefix_handle:
                entered_poll.set()
                release_poll.wait(timeout=5.0)
            return res

        storage.query_prefetch_status = _gated_query  # type: ignore[method-assign]
        thread_errors: list[BaseException] = []
        results: list[object] = []

        def _poll_old() -> None:
            try:
                results.append(blend.cb_unified_lookup(key, tp_size=1))
            except BaseException as exc:
                thread_errors.append(exc)

        t = threading.Thread(target=_poll_old)
        t.start()
        try:
            assert entered_poll.wait(timeout=5.0)
            # Install a live replacement job2 in _cb_jobs for the same session.
            live_session = ctx.session_manager.get("req-super")
            assert live_session is not None
            with blend._cb_jobs_lock:
                del blend._cb_jobs["req-super"]
            assert blend.cb_unified_lookup(key, tp_size=1) is None
            job2 = blend._cb_jobs["req-super"]
            assert job2 is not job1
            ctx.event_bus.publish.reset_mock()
        finally:
            release_poll.set()
            t.join(timeout=5.0)

        assert not t.is_alive()
        assert thread_errors == []
        assert results == [None]
        # Live session and live job2 must be completely untouched, and job1 must
        # not have closed job2's cb.request span.
        assert ctx.session_manager.get("req-super") is live_session
        assert blend._cb_jobs.get("req-super") is job2
        assert EventType.CB_REQUEST_END not in _published_types(ctx)
        assert storage.outstanding() == 0
        assert storage.errors == []

        ctx.session_manager.remove("req-super")
        assert blend.report_status()["active_cb_lookups"] == 0
    finally:
        blend.close()


def test_exception_during_lookup_abandons_job_and_releases_locks() -> None:
    """Exceptions during initial submission, after consuming prefix, or during
    sparse submit must not leak jobs, handles, or locks."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage)
    try:
        # Case 1: failure during first-call fingerprint match after prefix submit.
        key1 = _make_key("req-err1", list(range(CHUNK_SIZE)))
        orig_match = blend._match_fingerprints

        def _boom_match(_k):
            raise RuntimeError("matcher failed")

        blend._match_fingerprints = _boom_match  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="matcher failed"):
            blend.cb_unified_lookup(key1, tp_size=1)
        assert blend.report_status()["active_cb_lookups"] == 0
        assert len(storage.abandoned_ids) == 1
        assert EventType.CB_REQUEST_END in _published_types(ctx)

        # Case 2: failure inside _poll_prefix_leg AFTER query_prefetch_status
        # already consumed prefix_handle (prefix_chunks still None).
        blend._match_fingerprints = orig_match  # type: ignore[method-assign]
        key2 = _make_key("req-err2", list(range(CHUNK_SIZE)))
        assert blend.cb_unified_lookup(key2, tp_size=1) is None
        job2 = blend._cb_jobs["req-err2"]
        assert job2.prefix_handle is not None
        storage.complete_task(job2.prefix_handle)
        assert storage.outstanding() == 1
        orig_publish = ctx.event_bus.publish

        def _boom_on_prefix_end(ev):
            if ev.event_type is EventType.CB_PREFIX_LOOKUP_END:
                raise RuntimeError("bus boom")
            return orig_publish(ev)

        ctx.event_bus.publish = _boom_on_prefix_end
        try:
            with pytest.raises(RuntimeError, match="bus boom"):
                blend.cb_unified_lookup(key2, tp_size=1)
        finally:
            ctx.event_bus.publish = orig_publish
        assert blend.report_status()["active_cb_lookups"] == 0
        assert storage.outstanding() == 0
        assert storage.errors == []

        # Case 3: failure during sparse submit after prefix leg completed.
        sparse_tokens = list(range(5000, 5000 + CHUNK_SIZE))
        blend._token_range_matcher.on_new_token_hashes(
            sparse_tokens, [b"sp-err3"], position_offset=0
        )
        key3 = _make_key("req-err3", list(range(CHUNK_SIZE)) + sparse_tokens)
        assert blend.cb_unified_lookup(key3, tp_size=1) is None
        job3 = blend._cb_jobs["req-err3"]
        assert job3.prefix_handle is not None
        storage.complete_task(job3.prefix_handle, hit_indices={0})

        def _boom_sparse(*_a, **_kw):
            raise RuntimeError("sparse submit failed")

        blend._sparse_prefetch_submit = _boom_sparse  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="sparse submit failed"):
            blend.cb_unified_lookup(key3, tp_size=1)
        assert blend.report_status()["active_cb_lookups"] == 0
        assert storage.outstanding() == 0
        assert storage.errors == []
    finally:
        blend.close()


def test_blend_close_abandons_remaining_inflight_jobs() -> None:
    """BlendModule.close() clears and abandons any still-active _cb_jobs."""
    storage = _CountingStorageManager()
    blend, _ctx = _make_blend(storage)
    try:
        key = _make_key("req-close", list(range(CHUNK_SIZE)))
        assert blend.cb_unified_lookup(key, tp_size=1) is None
        job = blend._cb_jobs["req-close"]
        assert job.prefix_handle is not None
        prefix_pid = job.prefix_handle.prefetch_request_id
        storage.complete_task(job.prefix_handle)
        assert storage.outstanding() == 1
    finally:
        blend.close()

    assert blend.report_status()["active_cb_lookups"] == 0
    assert storage.outstanding() == 0
    assert storage.errors == []
    assert storage.abandoned_ids == [prefix_pid]


def test_abandon_with_no_gpu_context_and_pending_coordinator() -> None:
    """When no GPU context is registered yet (prefix_handle is None),
    cb_unified_lookup must still create a session so END_SESSION drops the
    job and clears the pending coordinator match."""
    req_started = threading.Event()
    req_release = threading.Event()

    def _slow_request(_method: str, _path: str, _payload: dict) -> dict:
        req_started.set()
        req_release.wait(timeout=5.0)
        return {"matches": []}

    coord = BlendCoordinatorClient(
        "http://unused",
        request_timeout=5.0,
        match_budget_s=5.0,
        request_fn=_slow_request,
    )
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage, coordinator=coord)
    try:
        ctx.layout_desc_registry.unregister("m", 1)
        key = _make_key("req-noctx", list(range(CHUNK_SIZE)))
        assert blend.cb_unified_lookup(key, tp_size=1) is None
        assert req_started.wait(timeout=5.0)
        assert blend.report_status()["active_cb_lookups"] == 1

        assert ctx.session_manager.remove("req-noctx") is not None
        assert blend.report_status()["active_cb_lookups"] == 0
        assert coord.poll_match("req-noctx") is None
        assert storage.errors == []
    finally:
        req_release.set()
        blend.close()


def test_tracing_subscriber_closes_open_child_spans_on_request_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an abandoned lookup emits CB_REQUEST_END while child spans
    (cb.lookup, cb.prefix_lookup, cb.sparse_prefetch) are still open,
    BlendTracingSubscriber must close and remove them instead of leaking."""
    ended_spans: list[str] = []

    class _FakeSpan:
        def __init__(self, name: str) -> None:
            self.name = name

        def set_attribute(self, _k: str, _v: object) -> None:
            return None

        def end(self, end_time: int | None = None) -> None:
            ended_spans.append(self.name)

    fake_tracer = MagicMock()
    fake_tracer.start_span.side_effect = lambda name, **_kw: _FakeSpan(name)
    fake_trace = MagicMock()
    fake_trace.set_span_in_context.side_effect = lambda span: span

    monkeypatch.setattr(cb_tracing_mod, "_HAS_OTEL", True)
    monkeypatch.setattr(cb_tracing_mod, "_tracer", fake_tracer)
    monkeypatch.setattr(cb_tracing_mod, "trace", fake_trace)

    sub = cb_tracing_mod.BlendTracingSubscriber()
    sid = "req-trace-abandon"
    sub._on_request_start(Event(EventType.CB_REQUEST_START, session_id=sid))
    sub._on_start(Event(EventType.CB_LOOKUP_START, session_id=sid))
    sub._on_start(Event(EventType.CB_PREFIX_LOOKUP_START, session_id=sid))

    assert len(sub._pending) == 2

    sub._on_session_end(Event(EventType.CB_REQUEST_END, session_id=sid))

    assert sub._pending == {}
    assert sub._registry.get(sid, "cb.request") is None
    assert sub._registry.get(sid, "cb.lookup") is None
    assert sub._registry.get(sid, "cb.prefix_lookup") is None
    assert set(ended_spans) == {"cb.request", "cb.lookup", "cb.prefix_lookup"}


@pytest.mark.skipif(
    not torch_dev.is_available(),
    reason=f"Requires available {torch_device_type} runtime",
)
def test_real_storage_manager_releases_prefix_and_sparse_locks_on_abandon() -> None:
    """Integration test with a real StorageManager, DramL1Manager, and
    PrefetchController: ending a session while the sparse L2 load is still in
    flight releases every L1 read lock (prefix and sparse)."""
    layout = MemoryLayoutDesc(
        shapes=[torch.Size([2, 1, CHUNK_SIZE, 8])], dtypes=[torch.bfloat16]
    )
    obj_bytes = 2 * 1 * CHUNK_SIZE * 8 * 2
    l1_cfg = L1ManagerConfig(
        memory_config=L1MemoryManagerConfig(
            size_in_bytes=obj_bytes * 16,
            use_lazy=should_use_lazy_alloc(),
            init_size_in_bytes=obj_bytes * 16,
            align_bytes=obj_bytes,
        ),
        write_ttl_seconds=60,
        read_ttl_seconds=60,
    )
    l2_cfg = MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)
    sm_cfg = StorageManagerConfig(
        l1_manager_config=l1_cfg,
        eviction_config=EvictionConfig(eviction_policy="noop"),
        l2_adapter_config=L2AdaptersConfig(adapters=[l2_cfg]),
    )
    sm: StorageManager | None = None
    blend: BlendModule | None = None
    adapter: MockL2Adapter | None = None
    load_gate = threading.Event()
    try:
        sm = StorageManager(sm_cfg)
        l1 = sm.l1_managers()[0]
        raw_adapter = sm._l2_adapters[0]
        assert isinstance(raw_adapter, MockL2Adapter)
        adapter = raw_adapter

        hasher = TokenHasher(chunk_size=CHUNK_SIZE)
        ctx = MagicMock()
        ctx.default_chunk_size = CHUNK_SIZE
        ctx.default_token_hasher = hasher
        ctx.storage_manager = sm
        ctx.event_bus.has_subscribers.return_value = False
        ctx.layout_desc_registry = LayoutDescRegistry()
        ctx.layout_desc_registry.register(
            "m",
            1,
            layout,
            CHUNK_SIZE,
            "blake3",
            attn_desc=AttnWindowDesc(
                num_chunks_in_sw=[-1], world_size=1, group_kinds=("attention",)
            ),
            group_layout_descs={0: layout},
            shard_replication_desc=DEFAULT_SHARD_REPLICATION_DESC,
        )
        ctx.session_manager = SessionManager(
            hasher=hasher, ttl=600.0, cleanup_interval=None
        )
        blend = BlendModule(ctx, lmcache_driven_transfer=MagicMock())

        prefix_tokens = list(range(CHUNK_SIZE))
        sparse_tokens = list(range(9000, 9000 + CHUNK_SIZE))
        prefix_hash = hasher.compute_chunk_hashes(prefix_tokens)[0]
        sparse_hash = hasher.compute_chunk_hashes(sparse_tokens)[0]

        key = _make_key("req-real-sm", prefix_tokens + sparse_tokens)
        attn_desc = AttnWindowDesc(
            num_chunks_in_sw=[-1], world_size=1, group_kinds=("attention",)
        )
        prefix_key = ipc_key_to_grouped_object_keys(
            key,
            [prefix_hash],
            [0],
            {0: layout},
            attn_desc,
            DEFAULT_SHARD_REPLICATION_DESC,
        )[0].keys[0]
        sparse_key = ipc_key_to_grouped_object_keys(
            key,
            [sparse_hash],
            [0],
            {0: layout},
            attn_desc,
            DEFAULT_SHARD_REPLICATION_DESC,
        )[0].keys[0]

        reserved = sm.reserve_write([prefix_key], layout)
        assert prefix_key in reserved
        sm.finish_write([prefix_key], l1_owners=l1_owners_of(reserved))

        t = torch.zeros(layout.shapes[0], dtype=layout.dtypes[0])
        meta = MemoryObjMetadata(
            shape=layout.shapes[0],
            dtype=layout.dtypes[0],
            address=0,
            phy_size=obj_bytes,
            ref_count=0,
        )
        adapter.submit_store_task(
            [sparse_key],
            [TensorMemoryObj(raw_data=t, metadata=meta, parent_allocator=None)],
        )
        deadline = time.monotonic() + 5.0
        while not adapter.debug_has_key(sparse_key):
            assert time.monotonic() < deadline
            time.sleep(0.01)

        assert (
            blend._token_range_matcher.on_new_token_hashes(
                sparse_tokens, [sparse_hash], position_offset=0
            )
            == 1
        )

        load_entered = threading.Event()
        orig_query_load = adapter.query_load_result

        def _gated_query_load(task_id):
            load_entered.set()
            if not load_gate.is_set():
                return None
            return orig_query_load(task_id)

        adapter.query_load_result = _gated_query_load  # type: ignore[method-assign]

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            res = blend.cb_unified_lookup(key, tp_size=1)
            assert res is None
            if load_entered.is_set():
                break
            time.sleep(0.01)
        assert load_entered.is_set()
        assert l1.get_prefetch_locked_bytes() == obj_bytes

        ctx.session_manager.remove("req-real-sm")
        assert blend.report_status()["active_cb_lookups"] == 0
        assert l1.get_prefetch_locked_bytes() == 0

        load_gate.set()
        adapter._signal_load_event()
        deadline = time.monotonic() + 5.0
        while sm._prefetch_controller.report_status()["in_flight_request_count"] > 0:
            assert time.monotonic() < deadline
            time.sleep(0.01)
        assert l1.get_prefetch_locked_bytes() == 0
        assert l1.get_staging_memory_usage() == 0
        assert sm._prefetch_controller._completed_results == {}
        # Confirm neither prefix nor sparse key remains read-locked in L1.
        sm.delete_l1_keys([prefix_key, sparse_key])
        assert l1.get_memory_usage()[0] == 0
    finally:
        load_gate.set()
        if adapter is not None:
            adapter._signal_load_event()
        if blend is not None:
            blend.close()
        if sm is not None:
            sm.close()


def test_free_lookup_locks_before_session_end_does_not_double_release_prefix() -> None:
    """Prefix locks stay owned by the in-flight job until CBUnifiedLookupResult
    is returned, so FREE_LOOKUP_LOCKS before END_SESSION (or after a post-prefix
    exception) cannot double-release them."""
    # First Party
    from lmcache.v1.multiprocess.modules.lookup import LookupModule

    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage, world_size=4)
    lookup_mod = LookupModule(ctx)
    try:
        # Case 1: prefix done, sparse pending -> FREE_LOOKUP_LOCKS then END_SESSION.
        sparse_tokens = list(range(8000, 8000 + CHUNK_SIZE))
        blend._token_range_matcher.on_new_token_hashes(
            sparse_tokens, [b"sp-fll"], position_offset=0
        )
        tokens = list(range(2 * CHUNK_SIZE)) + sparse_tokens
        key = _make_key("req-fll-1", tokens, world_size=4)

        assert blend.cb_unified_lookup(key, tp_size=4) is None
        job = blend._cb_jobs["req-fll-1"]
        assert job.prefix_handle is not None
        storage.complete_task(job.prefix_handle, hit_indices={0, 1})
        assert blend.cb_unified_lookup(key, tp_size=4) is None
        assert job.handle is not None
        assert storage.outstanding() == 8  # 2 chunks * 4 readers

        session = ctx.session_manager.get("req-fll-1")
        assert session is not None
        assert session.prefetch_hit_chunks == -1
        lookup_mod.free_lookup_locks(key, tp_size=4)
        assert storage.outstanding() == 8
        assert storage.errors == []

        ctx.session_manager.remove("req-fll-1")
        assert storage.outstanding() == 0
        assert storage.errors == []

        # Case 2: exception during sparse submit after prefix completes ->
        # subsequent FREE_LOOKUP_LOCKS must be a no-op with zero over-release.
        key2 = _make_key("req-fll-2", tokens, world_size=4)
        assert blend.cb_unified_lookup(key2, tp_size=4) is None
        job2 = blend._cb_jobs["req-fll-2"]
        assert job2.prefix_handle is not None
        storage.complete_task(job2.prefix_handle, hit_indices={0, 1})

        def _boom(*_args, **_kwargs):
            raise RuntimeError("sparse submit failed")

        blend._sparse_prefetch_submit = _boom  # type: ignore[method-assign]
        with pytest.raises(RuntimeError, match="sparse submit failed"):
            blend.cb_unified_lookup(key2, tp_size=4)
        assert storage.outstanding() == 0

        lookup_mod.free_lookup_locks(key2, tp_size=4)
        ctx.session_manager.remove("req-fll-2")
        assert storage.outstanding() == 0
        assert storage.errors == []
    finally:
        blend.close()


def test_dekker_early_abandon_still_releases_superseded_job() -> None:
    """If a superseding first-call discovers its session ended during the Dekker
    check, it must still abandon the superseded job it evicted from _cb_jobs."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage, world_size=4)
    try:
        tokens = list(range(2 * CHUNK_SIZE))
        key = _make_key("req-dekker-sup", tokens, world_size=4)

        # Install job0 and complete its prefix handle so it holds 8 read locks.
        assert blend.cb_unified_lookup(key, tp_size=4) is None
        job0 = blend._cb_jobs["req-dekker-sup"]
        assert job0.prefix_handle is not None
        storage.complete_task(job0.prefix_handle, hit_indices={0, 1})
        assert storage.outstanding() == 8

        # Force a superseding first-call while END_SESSION removes the session
        # right before the Dekker check publishes job1.
        orig_match = blend._match_fingerprints

        def _end_during_match(k):
            res = orig_match(k)
            # Simulate session removal after job0 was already captured on the
            # first-call path (bypassing _cb_jobs lookup by injecting job0 back).
            ctx.session_manager._sessions.pop(k.request_id, None)
            with blend._cb_jobs_lock:
                blend._cb_jobs[k.request_id] = job0
            return res

        # Clear the map entry so cb_unified_lookup enters the first-call branch,
        # then _end_during_match puts job0 back right before Dekker swaps it out.
        with blend._cb_jobs_lock:
            blend._cb_jobs.pop("req-dekker-sup")
        blend._match_fingerprints = _end_during_match  # type: ignore[method-assign]

        assert blend.cb_unified_lookup(key, tp_size=4) is None
        assert blend.report_status()["active_cb_lookups"] == 0
        assert storage.outstanding() == 0
        assert storage.errors == []
        assert job0.abandoned is True
    finally:
        blend.close()


def test_superseded_job_does_not_wipe_replacement_coordinator_match() -> None:
    """Abandoning a superseded job must not call coordinator.take_match(rid)
    and wipe the live replacement job's rid-scoped match entry."""
    storage = _CountingStorageManager()
    coordinator = MagicMock(spec=BlendCoordinatorClient)
    coordinator.match_budget_s = 30.0
    coordinator.poll_match.return_value = PENDING
    blend, ctx = _make_blend(storage, world_size=2, coordinator=coordinator)
    try:
        tokens = list(range(2 * CHUNK_SIZE))
        key = _make_key("req-coord-sup", tokens, world_size=2)

        assert blend.cb_unified_lookup(key, tp_size=2) is None
        job1 = blend._cb_jobs["req-coord-sup"]
        assert job1.coord_submitted is True

        # Re-enter first-call path to supersede job1 with job2 on the same rid.
        with blend._cb_jobs_lock:
            blend._cb_jobs.pop("req-coord-sup")

        orig_submit_coord = blend._submit_coordinator_match

        def _reinsert_job1_then_submit(k):
            ok = orig_submit_coord(k)
            with blend._cb_jobs_lock:
                blend._cb_jobs[k.request_id] = job1
            return ok

        blend._submit_coordinator_match = (  # type: ignore[method-assign]
            _reinsert_job1_then_submit
        )
        assert blend.cb_unified_lookup(key, tp_size=2) is None

        job2 = blend._cb_jobs["req-coord-sup"]
        assert job2 is not job1
        assert job1.abandoned is True
        # job1's supersession cleanup must NOT have popped job2's match entry.
        coordinator.take_match.assert_not_called()

        # Ending the session now cleans up job2 and drops the coordinator match.
        ctx.session_manager.remove("req-coord-sup")
        coordinator.take_match.assert_called_once_with("req-coord-sup")
        assert storage.outstanding() == 0
        assert storage.errors == []
    finally:
        blend.close()


def test_prefix_handoff_releases_locks_if_session_removed_during_record() -> None:
    """If SessionManager.remove() races with record_prefetch_result(), the
    post-write recheck must clear the dead session's owners and release
    prefix L1 read locks instead of leaking them until TTL."""
    storage = _CountingStorageManager()
    blend, ctx = _make_blend(storage, world_size=2)
    try:
        tokens = list(range(2 * CHUNK_SIZE))
        key = _make_key("req-prefix-race", tokens, world_size=2)

        assert blend.cb_unified_lookup(key, tp_size=2) is None
        job = blend._cb_jobs["req-prefix-race"]
        assert job.prefix_handle is not None
        locked = storage.complete_task(job.prefix_handle)
        assert len(locked) > 0
        assert storage.outstanding() > 0

        session = ctx.session_manager.get("req-prefix-race")
        assert session is not None
        orig_record = session.record_prefetch_result
        removed_once = False

        def _record_then_remove(*args, **kwargs) -> None:
            nonlocal removed_once
            orig_record(*args, **kwargs)
            if not removed_once:
                removed_once = True
                ctx.session_manager.remove("req-prefix-race")

        session.record_prefetch_result = _record_then_remove  # type: ignore[method-assign]

        assert blend.cb_unified_lookup(key, tp_size=2) is None
        assert removed_once is True
        assert session.get_prefetch_owners() == {}
        assert storage.outstanding() == 0
        assert storage.errors == []
    finally:
        blend.close()
