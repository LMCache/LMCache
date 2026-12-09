# SPDX-License-Identifier: Apache-2.0
"""Cross-TP (heterogeneous TP) lookup through LookupModule's public handlers.

Objects stored at one TP size (the source, ``A``) are looked up at another
(``B``). The engine context is real (L1-only CPU StorageManager, layout
registry, session manager, token hasher), so read locks and bytes are the
storage manager's own. Lock state is probed with ``delete_l1_keys``: a locked
key is refused (counted as skipped) and left in place, an unlocked one is
deleted.

A cross-TP hit writes no B object: the lookup leaves a read plan that maps
each B key to row spans of A objects (see ``ReadPlan``). The tests apply the
plan with :func:`_assemble`, written from the ``RowSpan`` contract, and check
the bytes against the heads each B rank holds.
"""

# Standard
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
import logging
import sys
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import Bitmap
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_hasher import TokenHasher
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    AttnWindowDesc,
    MemoryLayoutDesc,
    MemoryResidency,
    MemorySegment,
    MemoryTags,
    ObjectKey,
    PrefetchHandle,
    PrefetchLockMode,
    PrefetchResult,
    PrefetchTaskSpec,
    ReadPlan,
    RowSegment,
    ipc_key_to_grouped_object_keys,
    ipc_key_to_object_keys,
)
from lmcache.v1.distributed.config import (
    EvictionConfig,
    L1ManagerConfig,
    L1MemoryManagerConfig,
    StorageManagerConfig,
)
from lmcache.v1.distributed.l2_adapters.config import (
    L2AdapterConfigBase,
    L2AdaptersConfig,
)
from lmcache.v1.distributed.l2_adapters.mock_l2_adapter import (
    MockL2Adapter,
    MockL2AdapterConfig,
)
from lmcache.v1.distributed.storage_manager import StorageManager, l1_owners_of
from lmcache.v1.multiprocess.engine_context import MPCacheServerContext
from lmcache.v1.multiprocess.hetero_kv_view import HeteroKVView
from lmcache.v1.multiprocess.modules.lookup import LookupModule
from lmcache.v1.multiprocess.tp_reshard import HeteroTPPlan
import lmcache.v1.memory_management as memory_management
import lmcache.v1.multiprocess.modules.lookup as lookup_module

MODEL = "hetero-model"
CHUNK = 4
NUM_CHUNKS = 2
HEAD_ELEMS = 2
# Layers per kernel group; two kernel groups exercise the per-group spans.
KERNEL_GROUP_LAYERS = (1, 2)
TIMEOUT = 5.0
# Lookup handlers answer in hit tokens.
HIT_ALL = NUM_CHUNKS * CHUNK


def _head_range(num_heads: int, tp: int, rank: int) -> tuple[int, int]:
    """Contiguous KV head sharding, written independently of the planner."""
    n = num_heads // tp
    return rank * n, n


def _layout(num_heads: int, tp: int) -> MemoryLayoutDesc:
    """One rank's object layout: ``[kv, L, T, local_heads * head_elems]``.

    A TP size above the head count gives each rank one (replicated) head.
    """
    width = max(1, num_heads // tp) * HEAD_ELEMS
    return MemoryLayoutDesc(
        shapes=[torch.Size([2, n, CHUNK, width]) for n in KERNEL_GROUP_LAYERS],
        dtypes=[torch.float32] * len(KERNEL_GROUP_LAYERS),
    )


def _global_kv(num_heads: int, chunk: int, offset: float = 0.0) -> list[torch.Tensor]:
    """All heads of one chunk, distinct per chunk and kernel group."""
    return [
        torch.arange(2 * n * CHUNK * num_heads * HEAD_ELEMS, dtype=torch.float32)
        .reshape(2, n, CHUNK, num_heads * HEAD_ELEMS)
        .add(offset + 1000.0 * chunk + 100000.0 * group)
        for group, n in enumerate(KERNEL_GROUP_LAYERS)
    ]


def _rank_slice(
    full: list[torch.Tensor], num_heads: int, tp: int, rank: int
) -> list[torch.Tensor]:
    """The heads ``rank`` holds at ``tp``, per kernel group."""
    first, n = _head_range(num_heads, tp, rank)
    return [t[..., first * HEAD_ELEMS : (first + n) * HEAD_ELEMS] for t in full]


def _lookup_key(
    world_size: int, request_id: str = "req", worker_id: int | None = None
) -> IPCCacheServerKey:
    """A lookup key over ``NUM_CHUNKS`` full chunks; all workers by default."""
    return IPCCacheServerKey.from_token_ids(
        model_name=MODEL,
        world_size=world_size,
        worker_id=worker_id,
        token_ids=tuple(range(CHUNK * NUM_CHUNKS)),
        start=0,
        end=CHUNK * NUM_CHUNKS,
        request_id=request_id,
    )


def _keys(ctx: MPCacheServerContext, world_size: int) -> list[ObjectKey]:
    """Object keys of the test prompt at a world size, chunk-major."""
    key = _lookup_key(world_size)
    hasher = TokenHasher(chunk_size=CHUNK, hash_algorithm=ctx.hash_algorithm_name)
    hashes = hasher.compute_packed_chunk_hashes(key.token_bytes, end=key.end)
    assert len(hashes) == NUM_CHUNKS
    return ipc_key_to_object_keys(key, hashes, [0], DEFAULT_SHARD_REPLICATION_DESC)[0]


def _register(
    ctx: MPCacheServerContext,
    num_heads: int,
    world_size: int,
    reported_heads: int | None = None,
) -> None:
    """Register the model at a world size, reporting ``reported_heads`` as
    its KV head count (default ``num_heads``; ``0`` reports none)."""
    if reported_heads is None:
        reported_heads = num_heads
    ctx.layout_desc_registry.register(
        MODEL,
        world_size,
        _layout(num_heads, world_size),
        chunk_size=CHUNK,
        hash_algorithm=ctx.hash_algorithm_name,
        total_num_kv_heads=reported_heads or None,
    )


def _store(
    ctx: MPCacheServerContext,
    num_heads: int,
    tp: int,
    offset: float = 0.0,
    num_chunks: int = NUM_CHUNKS,
) -> list[ObjectKey]:
    """Store the test prompt's first ``num_chunks`` chunks as a TP-``tp`` engine."""
    sm = ctx.storage_manager
    keys = _keys(ctx, tp)[: num_chunks * tp]
    objs = sm.reserve_write(keys, _layout(num_heads, tp))
    assert len(objs) == len(keys)
    for chunk in range(num_chunks):
        full = _global_kv(num_heads, chunk, offset)
        for rank in range(tp):
            obj = objs[keys[chunk * tp + rank]]
            for group, src in enumerate(_rank_slice(full, num_heads, tp, rank)):
                tensor = obj.get_tensor(group)
                assert tensor is not None
                tensor.copy_(src)
    sm.finish_write(keys, l1_owners_of(objs))
    return keys


def _assemble(
    ctx: MPCacheServerContext,
    segments: Sequence[RowSegment],
    layout: MemoryLayoutDesc,
) -> list[torch.Tensor]:
    """Build one destination object from read-locked sources, per the
    ``RowSpan`` contract: span bytes of every source row go to the same
    bytes of the matching destination row."""
    keys = [segment.src_key for segment in segments]
    got, objs = ctx.storage_manager.unsafe_read(keys)
    assert got == keys
    dst = [
        torch.zeros(shape, dtype=dtype)
        for shape, dtype in zip(layout.shapes, layout.dtypes, strict=True)
    ]
    for segment, obj in zip(segments, objs, strict=True):
        assert len(segment.spans) == len(dst)
        for group, span in enumerate(segment.spans):
            src = obj.get_tensor(group)
            assert src is not None
            src_rows = src.reshape(-1, src.shape[-1]).view(torch.uint8)
            dst_rows = dst[group].reshape(-1, dst[group].shape[-1]).view(torch.uint8)
            dst_rows[:, span.dst_offset : span.dst_offset + span.width] = src_rows[
                :, span.src_offset : span.src_offset + span.width
            ]
    return dst


def _assert_plan_builds_heads(
    ctx: MPCacheServerContext,
    plan: dict[ObjectKey, tuple[RowSegment, ...]],
    dst_keys: list[ObjectKey],
    num_heads: int,
    dst_tp: int,
    chunks: range,
) -> None:
    """Assert the plan builds every B key of ``chunks`` with its exact heads."""
    want_keys = {dst_keys[c * dst_tp + r] for c in chunks for r in range(dst_tp)}
    assert set(plan) == want_keys
    for chunk in chunks:
        full = _global_kv(num_heads, chunk)
        for rank in range(dst_tp):
            got = _assemble(
                ctx, plan[dst_keys[chunk * dst_tp + rank]], _layout(num_heads, dst_tp)
            )
            for group, want in enumerate(_rank_slice(full, num_heads, dst_tp, rank)):
                torch.testing.assert_close(got[group], want, rtol=0, atol=0)


def _expected_readers(num_heads: int, src_tp: int, dst_tp: int) -> dict[int, int]:
    """How many B ranks hold heads of each A rank, from the head ranges."""
    readers: Counter[int] = Counter()
    for dst_rank in range(dst_tp):
        first, n = _head_range(num_heads, dst_tp, dst_rank)
        src_n = num_heads // src_tp
        readers.update({head // src_n for head in range(first, first + n)})
    return dict(readers)


def _num_locked(sm: StorageManager, keys: list[ObjectKey]) -> int:
    """Count locked keys; unlocked keys are deleted as a side effect."""
    _deleted, skipped = sm.delete_l1_keys(keys)
    return skipped


def _num_resident(sm: StorageManager, keys: list[ObjectKey]) -> int:
    """Count resident keys, deleting the unlocked ones."""
    deleted, skipped = sm.delete_l1_keys(keys)
    return deleted + skipped


def _poll(module: LookupModule, request_id: str) -> int:
    """Poll ``query_prefetch_status`` until the lookup resolves."""
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        result = module.query_prefetch_status(request_id)
        if result is not None:
            return result
        time.sleep(0.005)
    raise AssertionError(f"lookup {request_id} never resolved")


def _spy_submits(
    monkeypatch: pytest.MonkeyPatch, sm: StorageManager
) -> list[tuple[PrefetchTaskSpec, PrefetchHandle]]:
    """Record every prefetch the storage manager is asked to run."""
    calls: list[tuple[PrefetchTaskSpec, PrefetchHandle]] = []
    submit = sm.submit_prefetch_task

    def spy(spec: PrefetchTaskSpec, external_request_id: str = "") -> PrefetchHandle:
        handle = submit(spec, external_request_id=external_request_id)
        calls.append((spec, handle))
        return handle

    monkeypatch.setattr(sm, "submit_prefetch_task", spy)
    return calls


def _hold_prefetch(
    monkeypatch: pytest.MonkeyPatch, sm: StorageManager, nth: int
) -> tuple[threading.Event, threading.Event]:
    """Hold the result of the ``nth`` prefetch submitted to the storage
    manager until ``release`` is set: until then a query sees it in progress
    and a wait for it times out.

    Returns:
        ``(submitted, release)``: set when that prefetch is submitted, and
        set by the test to let its result through.
    """
    submitted, release = threading.Event(), threading.Event()
    held: list[int] = []
    submit, query = sm.submit_prefetch_task, sm.query_prefetch_status
    wait = sm.wait_prefetch_status

    def spy(spec: PrefetchTaskSpec, external_request_id: str = "") -> PrefetchHandle:
        handle = submit(spec, external_request_id=external_request_id)
        if len(held) < nth:
            held.append(handle.prefetch_request_id)
            if len(held) == nth:
                submitted.set()
        return handle

    def is_held(handle: PrefetchHandle) -> bool:
        return (
            len(held) == nth
            and handle.prefetch_request_id == held[-1]
            and not release.is_set()
        )

    def gated_query(handle: PrefetchHandle) -> PrefetchResult | None:
        return None if is_held(handle) else query(handle)

    def gated_wait(handle: PrefetchHandle, timeout: float) -> bool:
        if is_held(handle) and not release.wait(timeout):
            return False
        return wait(handle, timeout)

    monkeypatch.setattr(sm, "submit_prefetch_task", spy)
    monkeypatch.setattr(sm, "query_prefetch_status", gated_query)
    monkeypatch.setattr(sm, "wait_prefetch_status", gated_wait)
    return submitted, release


def _poll_until(module: LookupModule, event: threading.Event) -> None:
    """Poll the lookup, which stays in progress, until ``event`` is set."""
    deadline = time.monotonic() + TIMEOUT
    while not event.is_set():
        assert time.monotonic() < deadline, "the lookup never got there"
        assert module.query_prefetch_status("req") is None
        time.sleep(0.005)


def _wait_unlocked(sm: StorageManager, keys: list[ObjectKey]) -> None:
    """Poll until none of ``keys`` is locked."""
    deadline = time.monotonic() + TIMEOUT
    while _num_locked(sm, keys):
        assert time.monotonic() < deadline, "locks never released"
        time.sleep(0.005)


def _move_to_l2(sm: StorageManager, keys: list[ObjectKey]) -> None:
    """Wait until ``keys`` reach the mock L2, then drop them from L1."""
    adapter = sm.l2_adapters()[0][1]
    assert isinstance(adapter, MockL2Adapter)
    deadline = time.monotonic() + TIMEOUT
    while not all(adapter.debug_has_key(k) for k in keys):
        assert time.monotonic() < deadline, "objects never reached L2"
        time.sleep(0.005)
    assert sm.delete_l1_keys(keys) == (len(keys), 0)


@pytest.fixture
def mp_ctx(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> Iterator[MPCacheServerContext]:
    """A real engine context over a small CPU storage manager.

    One L1 by default. Indirect parametrization with ``"multi_l1"`` adds a
    second L1; with a prefetch policy name it adds a mock L2 and loads from
    it under that policy.
    """
    param = getattr(request, "param", None)
    multi_l1 = param == "multi_l1"
    policy = None if multi_l1 else param
    adapters: list[L2AdapterConfigBase] = (
        [MockL2AdapterConfig(max_size_gb=0.01, mock_bandwidth_gb=10.0)]
        if policy is not None
        else []
    )
    l1_configs = [
        L1ManagerConfig(
            L1MemoryManagerConfig(size_in_bytes=1 << 20, use_lazy=False, shm_name=""),
            tag="_default" if index == 0 else f"l1-{index}",
        )
        for index in range(2 if multi_l1 else 1)
    ]
    monkeypatch.setattr(
        memory_management,
        "_allocate_cpu_memory",
        lambda size, *args, **kwargs: torch.empty(size, dtype=torch.uint8),
    )
    monkeypatch.setattr(memory_management, "_free_cpu_memory", lambda *a, **k: None)
    ctx = MPCacheServerContext(
        StorageManagerConfig(
            l1_configs[0],
            EvictionConfig("noop"),
            L2AdaptersConfig(adapters),
            prefetch_policy=policy or "default",
            l1_manager_configs=l1_configs,
        ),
        chunk_size=CHUNK,
    )
    yield ctx
    ctx.close()


ModuleFactory = Callable[[int, int, int | None], LookupModule]


@pytest.fixture
def make_module(mp_ctx: MPCacheServerContext) -> Iterator[ModuleFactory]:
    """Register the model at the lookup's TP and build a LookupModule."""
    modules: list[LookupModule] = []

    def create(num_heads: int, world_size: int, source: int | None) -> LookupModule:
        _register(mp_ctx, num_heads, world_size)
        module = LookupModule(mp_ctx, hetero_tp_source_world_size=source)
        modules.append(module)
        return module

    yield create
    for module in modules:
        module.close()


# (total KV heads, source TP, lookup TP)
RESHARD_CASES = [(2, 2, 1), (2, 1, 2), (4, 2, 4), (4, 4, 1), (4, 1, 4), (4, 4, 2)]


@pytest.mark.parametrize("num_heads,src_tp,dst_tp", RESHARD_CASES)
def test_cross_tp_hit_reads_exact_heads_once_per_reading_rank(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    num_heads: int,
    src_tp: int,
    dst_tp: int,
) -> None:
    """A miss at B served from A objects yields every chunk; the read plan
    builds each B rank's heads from the A objects and no B object exists. An
    A object holds one read lock per B rank whose heads it holds, which is
    also how often the read plan names it."""
    module = make_module(num_heads, dst_tp, src_tp)
    src_keys = _store(mp_ctx, num_heads, src_tp)
    dst_keys = _keys(mp_ctx, dst_tp)
    sm = mp_ctx.storage_manager

    module.lookup(_lookup_key(dst_tp), dst_tp)

    assert _poll(module, "req") == HIT_ALL
    plan = mp_ctx.get_read_plan("req")
    _assert_plan_builds_heads(
        mp_ctx, plan, dst_keys, num_heads, dst_tp, range(NUM_CHUNKS)
    )
    assert _num_resident(sm, dst_keys) == 0
    named = Counter(s.src_key for segs in plan.values() for s in segs)
    readers = _expected_readers(num_heads, src_tp, dst_tp)
    for i, key in enumerate(src_keys):
        locks = readers[i % src_tp]
        assert named[key] == locks
        if locks > 1:
            sm.finish_read_prefetched([key], read_locks=locks - 1)
        assert _num_locked(sm, [key]) == 1
        sm.finish_read_prefetched([key], read_locks=1)
        assert _num_locked(sm, [key]) == 0


def test_free_of_one_rank_releases_only_its_reads(
    mp_ctx: MPCacheServerContext, make_module: ModuleFactory
) -> None:
    """At TP1 -> TP2 both B ranks read each A object; a free of rank 0 leaves
    rank 1's lock, and rank 1's free drops the last one."""
    module = make_module(2, 2, 1)
    src_keys = _store(mp_ctx, 2, 1)

    module.lookup(_lookup_key(2), 2)
    assert _poll(module, "req") == HIT_ALL

    module.free_lookup_locks(_lookup_key(2, worker_id=0), 2)
    assert _num_locked(mp_ctx.storage_manager, src_keys) == len(src_keys)
    module.free_lookup_locks(_lookup_key(2, worker_id=1), 2)
    assert _num_locked(mp_ctx.storage_manager, src_keys) == 0


def test_next_lookup_clears_the_read_plan(
    mp_ctx: MPCacheServerContext, make_module: ModuleFactory
) -> None:
    """A new lookup of the request drops the previous one's read plan."""
    module = make_module(2, 2, 1)
    _store(mp_ctx, 2, 1)
    module.lookup(_lookup_key(2), 2)
    assert _poll(module, "req") == HIT_ALL
    assert mp_ctx.get_read_plan("req")
    module.free_lookup_locks(_lookup_key(2), 2)
    mp_ctx.storage_manager.delete_l1_keys(_keys(mp_ctx, 1))

    module.lookup(_lookup_key(2), 2)

    assert _poll(module, "req") == 0
    assert mp_ctx.get_read_plan("req") == {}


@pytest.mark.parametrize("mp_ctx", [None, "multi_l1"], indirect=True)
def test_free_of_an_abandoned_lookup_releases_its_source_locks(
    mp_ctx: MPCacheServerContext, make_module: ModuleFactory
) -> None:
    """A re-lookup replaces the session's read plan; freeing the abandoned
    lookup's range then still releases the source locks it took, with the L1
    owners it recorded."""
    module = make_module(2, 2, 1)
    src_keys = _store(mp_ctx, 2, 1)
    key = _lookup_key(2)
    module.lookup(key, 2)
    assert _poll(module, "req") == HIT_ALL
    module.lookup(key, 2)
    assert _poll(module, "req") == HIT_ALL

    module.free_lookup_locks(key, 2, extra_ranges=((0, HIT_ALL),))

    assert _num_locked(mp_ctx.storage_manager, src_keys) == 0


def test_free_of_an_abandoned_cross_tp_range_keeps_other_locks_on_b_objects(
    mp_ctx: MPCacheServerContext, make_module: ModuleFactory
) -> None:
    """The abandoned lookup (from chunk 1, chunk 0 in vLLM's prefix cache)
    read A objects; B objects stored since are locked by the re-lookup from
    chunk 0 and by another request. Freeing both of this request's ranges
    releases the A locks and this request's B locks only."""
    module = make_module(2, 2, 1)
    src_keys = _store(mp_ctx, 2, 1)
    key = _lookup_key(2)
    module.lookup(replace(key, start=CHUNK), 2)
    assert _poll(module, "req") == HIT_ALL
    dst_keys = _store(mp_ctx, 2, 2)
    module.lookup(_lookup_key(2, request_id="other"), 2)
    assert _poll(module, "other") == HIT_ALL
    module.lookup(key, 2)
    assert _poll(module, "req") == HIT_ALL
    assert mp_ctx.get_read_plan("req") == {}

    module.free_lookup_locks(key, 2, extra_ranges=((CHUNK, HIT_ALL),))

    sm = mp_ctx.storage_manager
    assert _num_locked(sm, src_keys) == 0
    assert _num_locked(sm, dst_keys) == len(dst_keys)


def test_free_of_the_lookup_tail_releases_its_source_locks(
    mp_ctx: MPCacheServerContext, make_module: ModuleFactory
) -> None:
    """A hit the connector shortens comes back as a free up to the shorter
    end plus the rest as an extra range; both release source locks."""
    module = make_module(2, 2, 1)
    src_keys = _store(mp_ctx, 2, 1)
    key = _lookup_key(2)
    module.lookup(key, 2)
    assert _poll(module, "req") == HIT_ALL

    module.free_lookup_locks(
        replace(key, end=CHUNK), 2, extra_ranges=((CHUNK, HIT_ALL),)
    )

    assert _num_locked(mp_ctx.storage_manager, src_keys) == 0


def test_free_of_the_tail_after_a_released_lookup_uses_the_current_lookup(
    mp_ctx: MPCacheServerContext, make_module: ModuleFactory
) -> None:
    """A lookup already released (here by a free; a retrieve does the same)
    does not answer for a range of the re-lookup that replaced it: a re-lookup
    with the same hit frees its own tail with its own lock set, not the
    released lookup's read plan."""
    module = make_module(2, 2, 1)
    sm = mp_ctx.storage_manager
    src_keys = _store(mp_ctx, 2, 1)
    key = _lookup_key(2)
    module.lookup(key, 2)
    assert _poll(module, "req") == HIT_ALL
    module.free_lookup_locks(key, 2)
    dst_keys = _store(mp_ctx, 2, 2)
    module.lookup(key, 2)
    assert _poll(module, "req") == HIT_ALL
    assert mp_ctx.get_read_plan("req") == {}

    module.free_lookup_locks(
        replace(key, end=CHUNK), 2, extra_ranges=((CHUNK, HIT_ALL),)
    )

    assert _num_locked(sm, dst_keys) == 0
    assert _num_resident(sm, src_keys) == len(src_keys)


def test_free_of_a_replaced_lookup_after_a_free_that_released_none_of_it(
    mp_ctx: MPCacheServerContext, make_module: ModuleFactory
) -> None:
    """A lookup from chunk 1 (chunk 0 in vLLM's prefix cache) whose free
    released nothing of it is still replaced with its locks: the free of its
    range releases its source locks, not the re-lookup's."""
    module = make_module(2, 2, 1)
    sm = mp_ctx.storage_manager
    src_keys = _store(mp_ctx, 2, 1)
    key = _lookup_key(2)
    from_chunk_1 = replace(key, start=CHUNK)
    module.lookup(from_chunk_1, 2)
    assert _poll(module, "req") == HIT_ALL
    module.free_lookup_locks(replace(key, end=CHUNK), 2)
    dst_keys = _store(mp_ctx, 2, 2)
    module.lookup(key, 2)
    assert _poll(module, "req") == HIT_ALL

    module.free_lookup_locks(key, 2, extra_ranges=((CHUNK, HIT_ALL),))

    assert _num_locked(sm, src_keys) == 0
    assert _num_locked(sm, dst_keys) == 0


def test_a_poll_racing_the_abandon_moves_the_lookup_no_further(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A query that found the lookup just before the request ended runs
    after the abandon: it takes no result and submits no cross-TP stage, and
    the abandon hands back the own stage's locks."""
    module = make_module(2, 1, 2)
    sm = mp_ctx.storage_manager
    _store(mp_ctx, 2, 2)
    dst_keys = _store(mp_ctx, 2, 1, num_chunks=1)
    view = HeteroKVView(sm, mp_ctx.layout_desc_registry, 2)
    calls = _spy_submits(monkeypatch, sm)
    module.lookup(_lookup_key(1, request_id="probe"), 1)
    module.end_session("probe")
    spec = calls[0][0]
    handle = view.submit_prefetch_task(spec)
    assert sm.wait_prefetch_status(handle, TIMEOUT)
    found, go = threading.Event(), threading.Event()
    lookup_of = view._lookup  # noqa: SLF001

    def stalled_lookup(h: PrefetchHandle) -> object:
        lookup = lookup_of(h)
        found.set()
        assert go.wait(TIMEOUT)
        return lookup

    poll = threading.Thread(target=view.query_prefetch_status, args=(handle,))
    abandon = sm.abandon_prefetch_task

    def abandon_after_the_poll(h: PrefetchHandle) -> dict[ObjectKey, int]:
        # Let the poll run inside the abandon; it may finish first.
        go.set()
        poll.join(0.5)
        return abandon(h)

    monkeypatch.setattr(view, "_lookup", stalled_lookup)
    poll.start()
    assert found.wait(TIMEOUT)
    monkeypatch.setattr(sm, "abandon_prefetch_task", abandon_after_the_poll)
    submits = len(calls)

    released: list[dict[ObjectKey, int]] = []
    view.abandon_prefetch_task(handle, lambda owners, _plan: released.append(owners))
    poll.join(TIMEOUT)

    assert len(calls) == submits
    [owners] = released
    assert set(owners) == set(dst_keys)


def test_ended_request_abandons_its_cross_tp_stage(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request that ends during its cross-TP stage abandons that stage too:
    the storage manager keeps no result for it, and the source objects it
    locked are released."""
    module = make_module(2, 1, 2)
    sm = mp_ctx.storage_manager
    src_keys = _store(mp_ctx, 2, 2)
    _store(mp_ctx, 2, 1, num_chunks=1)
    submitted, release = _hold_prefetch(monkeypatch, sm, nth=2)

    module.lookup(_lookup_key(1), 1)
    _poll_until(module, submitted)
    module.end_session("req")
    release.set()

    _wait_unlocked(sm, src_keys)
    controller = sm._prefetch_controller
    deadline = time.monotonic() + TIMEOUT
    while controller.report_status()["in_flight_request_count"]:
        assert time.monotonic() < deadline, "the cross-TP prefetch never finished"
        time.sleep(0.005)
    assert controller.report_status()["completed_results_count"] == 0


@pytest.mark.parametrize("stage", ["own", "cross_tp"])
def test_ended_request_releases_every_lock_of_its_unconsumed_cross_tp_lookup(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    """A request that ends while its lookup is still in its own or its
    cross-TP stage, never consumed, leaves no lock behind: neither on the B
    objects its own prefetch hit nor on the A objects of the cross-TP hit."""
    module = make_module(2, 1, 2)
    sm = mp_ctx.storage_manager
    src_keys = _store(mp_ctx, 2, 2)
    dst_keys = _store(mp_ctx, 2, 1, num_chunks=1)
    submitted, release = _hold_prefetch(monkeypatch, sm, nth=1 if stage == "own" else 2)

    module.lookup(_lookup_key(1), 1)
    _poll_until(module, submitted)
    module.end_session("req")
    release.set()

    _wait_unlocked(sm, src_keys + dst_keys)


def test_ended_request_releases_the_locks_of_its_merged_unconsumed_result(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A request that ends after its cross-TP lookup merged a result nobody
    took releases, through the result's read plan, every lock it holds: the
    source objects read for several keys once per read."""
    module = make_module(2, 1, 2)
    sm = mp_ctx.storage_manager
    src_keys = _store(mp_ctx, 2, 2)
    dst_keys = _store(mp_ctx, 2, 1, num_chunks=1)
    # The wait merges the result; the query that would take it answers
    # nothing, as if the request ended first.
    query = module.query_prefetch_status
    monkeypatch.setattr(module, "query_prefetch_status", lambda _request_id: None)
    module.lookup(_lookup_key(1), 1)
    assert module.wait_prefetch_status("req", TIMEOUT) is None
    monkeypatch.setattr(module, "query_prefetch_status", query)

    module.end_session("req")

    _wait_unlocked(sm, src_keys + dst_keys)


def test_abandoned_finished_cross_tp_prefetch_hands_back_its_merged_locks(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A cross-TP prefetch that finished but whose result was never taken
    hands back, when abandoned, every lock it holds with the read plan of
    the keys they serve."""
    module = make_module(2, 1, 2)
    sm = mp_ctx.storage_manager
    src_keys = _store(mp_ctx, 2, 2)
    dst_keys = _store(mp_ctx, 2, 1, num_chunks=1)
    # The spec a lookup submits, taken from one that is then dropped.
    calls = _spy_submits(monkeypatch, sm)
    module.lookup(_lookup_key(1, request_id="probe"), 1)
    module.end_session("probe")
    spec = calls[0][0]
    view = HeteroKVView(sm, mp_ctx.layout_desc_registry, 2)
    handle = view.submit_prefetch_task(spec)
    assert view.wait_prefetch_status(handle, TIMEOUT)
    released: list[tuple[dict[ObjectKey, int], ReadPlan]] = []

    view.abandon_prefetch_task(
        handle, lambda owners, plan: released.append((owners, plan))
    )

    [(owners, plan)] = released
    assert set(plan) == set(_keys(mp_ctx, 1)[1:])
    assert set(owners) == set(dst_keys) | set(src_keys[2:])


def _same_tp_spec(windows: list[int], **kwargs: object) -> PrefetchTaskSpec:
    """A TP-4 lookup's prefetch over chunk hashes ``a`` and ``b``."""
    rows = ipc_key_to_grouped_object_keys(
        _lookup_key(4),
        [b"a", b"b"],
        list(range(len(windows))),
        {g: _layout(4, 4) for g in range(len(windows))},
        AttnWindowDesc(windows, world_size=4),
        DEFAULT_SHARD_REPLICATION_DESC,
    )
    return PrefetchTaskSpec(key_groups=rows, **kwargs)  # type: ignore[arg-type]


@pytest.fixture
def view(mp_ctx: MPCacheServerContext) -> HeteroKVView:
    """A view completing hits from source TP 2, model registered at TP 4."""
    _register(mp_ctx, 4, 4)
    return HeteroKVView(mp_ctx.storage_manager, mp_ctx.layout_desc_registry, 2)


@pytest.mark.parametrize(
    "kwargs,qualifies",
    [
        ({}, True),
        ({"fetching_policy": "full"}, False),
        ({"lock_mode": PrefetchLockMode.NO_LOCK}, False),
    ],
)
def test_view_plans_only_a_locked_prefix_prefetch(
    view: HeteroKVView, kwargs: dict, qualifies: bool
) -> None:
    """The merge appends cross-TP chunks to a prefix hit and leaves them
    read-locked like it, so a full-policy or an unlocked prefetch passes
    through; the TP planner decides the rest."""
    assert (view.plan(_same_tp_spec([-1], **kwargs)) is not None) == qualifies


@pytest.mark.parametrize(
    "num_heads,lookup_tp,source,stored_tp",
    [
        (4, 4, None, 2),  # no source TP configured
        (4, 4, 3, 2),  # a TP not dividing the heads
    ],
)
def test_no_usable_source_keeps_normal_miss(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    num_heads: int,
    lookup_tp: int,
    source: int | None,
    stored_tp: int,
) -> None:
    """Without a usable source TP the lookup is a plain miss, not an error."""
    module = make_module(num_heads, lookup_tp, source)
    src_keys = _store(mp_ctx, num_heads, stored_tp)
    calls = _spy_submits(monkeypatch, mp_ctx.storage_manager)

    with caplog.at_level(logging.ERROR):
        module.lookup(_lookup_key(lookup_tp), lookup_tp)
        assert _poll(module, "req") == 0

    assert len(calls) == 1
    assert _num_locked(mp_ctx.storage_manager, src_keys) == 0
    assert mp_ctx.get_read_plan("req") == {}
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.parametrize(
    "segment,residency,hit",
    [
        (MemorySegment.DRAM, MemoryResidency.LOCAL, HIT_ALL),
        (MemorySegment.CXL, MemoryResidency.LOCAL, HIT_ALL),
        # A borrow from shared CXL memory has no local bytes.
        (MemorySegment.CXL, MemoryResidency.SHADOW, 0),
        (MemorySegment.GDS, MemoryResidency.LOCAL, 0),
        (MemorySegment.DRAM, MemoryResidency.SHADOW, 0),
    ],
)
def test_source_objects_count_only_in_an_l1_the_retrieve_can_read(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
    segment: MemorySegment,
    residency: MemoryResidency,
    hit: int,
) -> None:
    """Source objects count toward the hit only in an L1 whose tags the
    retrieve reads as host memory; locks on any other are released at once
    instead of answering a hit the retrieve would refuse."""
    module = make_module(4, 2, 1)
    src_keys = _store(mp_ctx, 4, 1)
    monkeypatch.setattr(
        mp_ctx.storage_manager,
        "get_l1_memory_tags",
        lambda _id: MemoryTags(segment, residency),
    )

    module.lookup(_lookup_key(2), 2)

    assert _poll(module, "req") == hit
    if not hit:
        assert _num_locked(mp_ctx.storage_manager, src_keys) == 0
        assert mp_ctx.get_read_plan("req") == {}


@pytest.mark.parametrize(
    "mp_ctx,from_l2,stays",
    [("default", True, True), ("skip_l1", True, False), ("skip_l1", False, True)],
    indirect=["mp_ctx"],
)
def test_source_objects_follow_the_prefetch_policy(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
    from_l2: bool,
    stays: bool,
) -> None:
    """A objects loaded from L2 are read through the plan's locks; after the
    free they stay in L1 under the default policy and leave it under
    ``skip_l1``, as any L2 load does. A objects in L1 before the lookup (a
    TP=A engine on this server) stay under either policy."""
    # MockL2Adapter never completes loads of multi-tensor objects.
    monkeypatch.setattr(sys.modules[__name__], "KERNEL_GROUP_LAYERS", (2,))
    sm = mp_ctx.storage_manager
    module = make_module(4, 2, 4)
    src_keys = _store(mp_ctx, 4, 4)
    if from_l2:
        _move_to_l2(sm, src_keys)
    key = _lookup_key(2)

    module.lookup(key, 2)

    assert _poll(module, "req") == HIT_ALL
    _assert_plan_builds_heads(
        mp_ctx, mp_ctx.get_read_plan("req"), _keys(mp_ctx, 2), 4, 2, range(NUM_CHUNKS)
    )
    module.free_lookup_locks(key, 2)
    # Resident and unlocked keys are deleted here; none is locked.
    assert sm.delete_l1_keys(src_keys) == (len(src_keys) if stays else 0, 0)


def test_full_same_tp_hit_skips_cross_tp_stage(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B objects already present: served as-is with no read plan, A objects
    never read."""
    module = make_module(2, 1, 2)
    src_keys = _store(mp_ctx, 2, 2)
    dst_keys = _store(mp_ctx, 2, 1, offset=0.5)
    calls = _spy_submits(monkeypatch, mp_ctx.storage_manager)
    key = _lookup_key(1)

    module.lookup(key, 1)

    assert _poll(module, "req") == HIT_ALL
    assert len(calls) == 1
    assert mp_ctx.get_read_plan("req") == {}
    assert _num_locked(mp_ctx.storage_manager, src_keys) == 0
    module.free_lookup_locks(key, 1)
    assert _num_locked(mp_ctx.storage_manager, dst_keys) == 0


@pytest.mark.parametrize("source_stored", [True, False])
def test_partial_same_tp_hit_plans_only_the_rest(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
    source_stored: bool,
) -> None:
    """A same-TP hit of chunk 0 is read as itself; only chunk 1 is looked up
    at A and planned. With the source missing, the lookup answers with its
    same-TP hit and holds exactly its locks. A free drops every lock."""
    module = make_module(2, 1, 2)
    src_keys = _store(mp_ctx, 2, 2) if source_stored else []
    same_tp_keys = _store(mp_ctx, 2, 1, num_chunks=1)
    calls = _spy_submits(monkeypatch, mp_ctx.storage_manager)
    key = _lookup_key(1)
    sm = mp_ctx.storage_manager

    module.lookup(key, 1)

    if source_stored:
        assert _poll(module, "req") == HIT_ALL
        source_spec = calls[1][0]
        assert {k for row in source_spec.key_groups for k in row.keys} == set(
            src_keys[2:]
        )
        _assert_plan_builds_heads(
            mp_ctx, mp_ctx.get_read_plan("req"), _keys(mp_ctx, 1), 2, 1, range(1, 2)
        )
    else:
        assert _poll(module, "req") == CHUNK
        assert _num_locked(sm, same_tp_keys) == len(same_tp_keys)
    module.free_lookup_locks(key, 1)
    assert _num_locked(sm, src_keys + same_tp_keys) == 0


@pytest.mark.parametrize("mp_ctx", ["skip_l1"], indirect=True)
def test_same_tp_prefix_loaded_from_l2_stays_locked_with_the_hit(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A same-TP prefix loaded from L2 under ``skip_l1`` is temporary in L1;
    the same-TP stage's locks are part of the answer, so it is still there to
    be served, and leaves with the free."""
    # MockL2Adapter never completes loads of multi-tensor objects.
    monkeypatch.setattr(sys.modules[__name__], "KERNEL_GROUP_LAYERS", (2,))
    sm = mp_ctx.storage_manager
    module = make_module(4, 2, 4)
    same_tp_keys = _store(mp_ctx, 4, 2, num_chunks=1)
    _move_to_l2(sm, same_tp_keys)
    _store(mp_ctx, 4, 4)
    key = _lookup_key(2)

    module.lookup(key, 2)

    assert _poll(module, "req") == HIT_ALL
    assert _num_locked(sm, same_tp_keys) == len(same_tp_keys)
    module.free_lookup_locks(key, 2)
    assert _num_resident(sm, same_tp_keys) == 0


@pytest.mark.parametrize(
    "fails,use_wait", [("merge", False), ("merge", True), ("l1_tags", False)]
)
def test_a_failure_while_folding_answers_with_the_same_tp_hit(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
    fails: str,
    use_wait: bool,
) -> None:
    """The storage manager hands the cross-TP result out once: a failure
    while folding it (in the merge, or looking up a source's L1) answers with
    the same-TP hit (none here) and releases every source lock, instead of
    leaving the lookup unanswered until the TTL."""
    module = make_module(2, 1, 2)
    src_keys = _store(mp_ctx, 2, 2)

    def fail(*_args: object) -> PrefetchResult:
        raise RuntimeError("injected failure")

    if fails == "merge":
        monkeypatch.setattr(HeteroTPPlan, "merge", fail)
    else:
        monkeypatch.setattr(mp_ctx.storage_manager, "get_l1_memory_tags", fail)

    module.lookup(_lookup_key(1), 1)

    if use_wait:
        assert module.wait_prefetch_status("req", TIMEOUT) == 0
    else:
        assert _poll(module, "req") == 0
    assert module.query_prefetch_status("req") == 0
    assert _num_locked(mp_ctx.storage_manager, src_keys) == 0
    assert mp_ctx.get_read_plan("req") == {}


def test_wait_follows_stage_chain_in_one_call(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One wait covers the same-TP and the cross-TP stage; nothing else is
    prefetched."""
    module = make_module(2, 1, 2)
    _store(mp_ctx, 2, 2)
    calls = _spy_submits(monkeypatch, mp_ctx.storage_manager)

    module.lookup(_lookup_key(1), 1)

    assert module.wait_prefetch_status("req", TIMEOUT) == HIT_ALL
    assert len(calls) == 2
    source_spec = calls[1][0]
    assert {k for row in source_spec.key_groups for k in row.keys} == set(
        _keys(mp_ctx, 2)
    )
    assert module.query_prefetch_status("req") == 0


def test_cross_tp_stage_does_not_block_query_wait_or_free(
    mp_ctx: MPCacheServerContext,
    make_module: ModuleFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No thread waits for a lookup's stages, so lookups in flight do not
    queue behind each other. While the cross-TP stage runs, a poll returns
    None at once, a short wait times out, and a free returns at once, as for
    any running prefetch. The hit stays for a later wait, after which a free
    drops every lock."""
    module = make_module(2, 1, 2)
    src_keys = _store(mp_ctx, 2, 2)
    submitted, release = _hold_prefetch(monkeypatch, mp_ctx.storage_manager, nth=2)
    key = _lookup_key(1)
    before = set(threading.enumerate())

    module.lookup(key, 1)
    _poll_until(module, submitted)

    assert set(threading.enumerate()) - before == set()
    started = time.monotonic()
    assert module.query_prefetch_status("req") is None
    assert time.monotonic() - started < 1.0
    assert module.wait_prefetch_status("req", 0.05) is None
    module.free_lookup_locks(key, 1)
    assert not release.is_set()
    release.set()
    assert module.wait_prefetch_status("req", TIMEOUT) == HIT_ALL
    module.free_lookup_locks(key, 1)
    assert _num_locked(mp_ctx.storage_manager, src_keys) == 0


def test_a_wait_returns_when_a_concurrent_poll_takes_its_stage(
    make_module: ModuleFactory,
    mp_ctx: MPCacheServerContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A waiter parked on a stage whose result another caller's poll takes
    sees the answer that poll reached, instead of sleeping its whole timeout."""
    module = make_module(2, 1, 2)
    sm = mp_ctx.storage_manager
    _store(mp_ctx, 2, 2)
    _, release = _hold_prefetch(monkeypatch, sm, nth=1)
    parked, polled = threading.Event(), threading.Event()
    wait = sm.wait_prefetch_status

    def park_once(handle: PrefetchHandle, timeout: float) -> bool:
        if not parked.is_set():
            parked.set()
            assert polled.wait(TIMEOUT)
        return wait(handle, timeout)

    monkeypatch.setattr(sm, "wait_prefetch_status", park_once)
    module.lookup(_lookup_key(1), 1)
    answer: list[int | None] = []
    waiter = threading.Thread(
        target=lambda: answer.append(module.wait_prefetch_status("req", TIMEOUT))
    )
    waiter.start()
    assert parked.wait(TIMEOUT)
    release.set()
    # The poll moves the lookup to its answer; the parked stage's result is
    # gone by the time the waiter waits on it.
    deadline = time.monotonic() + TIMEOUT
    while module.query_prefetch_status("req") is None:
        assert time.monotonic() < deadline
        time.sleep(0.005)
    polled.set()
    start = time.monotonic()

    waiter.join(TIMEOUT)

    assert time.monotonic() - start < TIMEOUT / 2
    assert not waiter.is_alive()


def test_cross_tp_result_is_consumed_once(
    make_module: ModuleFactory,
    mp_ctx: MPCacheServerContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller that reaches a finished cross-TP lookup while another one is
    consuming it sees it still in progress, as for a plain prefetch, never a
    second copy."""
    module = make_module(2, 1, 2)
    _store(mp_ctx, 2, 2)
    consumers: list[int] = []
    # Holds the first consumer inside its fold so a second one can arrive.
    both = threading.Barrier(2, timeout=1.0)
    fold = lookup_module.fold_unfold_grouped

    def held_fold(
        cells: Sequence[Bitmap], windows: Sequence[int]
    ) -> tuple[int, list[Bitmap]]:
        consumers.append(threading.get_ident())
        try:
            both.wait()
        except threading.BrokenBarrierError:
            pass
        return fold(cells, windows)

    monkeypatch.setattr(lookup_module, "fold_unfold_grouped", held_fold)
    module.lookup(_lookup_key(1), 1)
    first: list[int | None] = []
    waiter = threading.Thread(
        target=lambda: first.append(module.wait_prefetch_status("req", TIMEOUT))
    )
    waiter.start()
    deadline = time.monotonic() + TIMEOUT
    while not consumers:
        assert time.monotonic() < deadline, "lookup never consumed"
        time.sleep(0.005)

    assert module.query_prefetch_status("req") is None
    waiter.join()
    assert first == [HIT_ALL]
    assert len(set(consumers)) == 1


def test_concurrent_lookups_of_one_prefix_both_hit(
    mp_ctx: MPCacheServerContext, make_module: ModuleFactory
) -> None:
    """Two requests for one prefix both hit; each holds its own source locks,
    and freeing both leaves none."""
    module = make_module(2, 2, 1)
    src_keys = _store(mp_ctx, 2, 1)
    keys = [_lookup_key(2, request_id=r) for r in ("r1", "r2")]

    for key in keys:
        module.lookup(key, 2)
    assert [_poll(module, k.request_id) for k in keys] == [HIT_ALL] * 2

    module.free_lookup_locks(keys[0], 2)
    assert _num_locked(mp_ctx.storage_manager, src_keys) == len(src_keys)
    module.free_lookup_locks(keys[1], 2)
    assert _num_locked(mp_ctx.storage_manager, src_keys) == 0
