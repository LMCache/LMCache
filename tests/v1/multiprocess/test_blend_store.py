# SPDX-License-Identifier: Apache-2.0
"""Store-side blend units: the async fingerprint path and fingerprint
eviction on storage key events, plus lookup (coordinator leg, prefix
overlap), rope registration, and read-set classification.
Load/retrieve-side tests live in test_blend_retrieve.py.

These tests exercise the wiring/state changes without touching CUDA or
the storage controller; the matcher inside the async fingerprint worker
is mocked.
"""

# Standard
from types import SimpleNamespace
from typing import Literal
from unittest.mock import MagicMock
import socket
import threading
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import device_ops  # noqa: F401
from lmcache.v1.client.transport.factory import RequestClientFactory
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed.api import (
    DEFAULT_SHARD_REPLICATION_DESC,
    ObjectKey,
    ShardReplicationDesc,
)
from lmcache.v1.mp_coordinator.blend_client import PENDING  # noqa: F401
from lmcache.v1.mp_coordinator.blend_client import BlendCoordinatorClient
from lmcache.v1.mp_observability.event import Event, EventType
from lmcache.v1.mp_observability.event_bus import EventBus, EventBusConfig
from lmcache.v1.multiprocess import server as server_mod
from lmcache.v1.multiprocess.config import CoordinatorConfig, MPServerConfig
from lmcache.v1.multiprocess.engine_module import (
    ModuleBuildContext,
    modules_for_service,
)
from lmcache.v1.multiprocess.modules.blend import retrieve as retrieve_mod  # noqa: F401
from lmcache.v1.multiprocess.modules.blend.fingerprint_eviction import (
    FingerprintEvictionTracker,
)
from lmcache.v1.multiprocess.modules.blend.module import BlendModule
from lmcache.v1.multiprocess.modules.blend.read_set import (
    _cb_chunk_major_object_keys,
    _classify_cb_read_groups,
    _per_rank_read_groups,
)
from lmcache.v1.multiprocess.modules.blend.rope import _CBRopeState
from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import (
    LMCacheDrivenTransferModule,
)
from lmcache.v1.multiprocess.request_handler import HandlerType, request_handler
from lmcache.v1.multiprocess.transport.server_factory import create_request_server
from tests.v1.multiprocess.transport_test_utils import (
    REQUEST_TRANSPORTS,
    RequestTransport,
    request_server_config,
    request_server_url,
)

# ---------------------------------------------------------------------------
# S1: async fingerprint registration
# ---------------------------------------------------------------------------


def _make_engine_with_mocked_matcher():
    """Construct a real BlendModule with the matcher mocked so we can
    observe `on_new_token_hashes` calls without setting up storage."""

    eng_mock = MagicMock(spec=BlendModule)
    eng_mock._fingerprint_stop = threading.Event()
    eng_mock._token_range_matcher = MagicMock()
    # The drainer reports the matcher's indexed-chunk count on the event.
    eng_mock._token_range_matcher.on_new_token_hashes.return_value = 1
    eng_mock._token_range_matcher.chunk_size = 256
    eng_mock._pending_fp_lock = threading.Lock()
    eng_mock._pending_fp_hashes = set()
    eng_mock._event_bus = MagicMock()
    # Bind the real drainer + its registration-event helper to our mock.
    eng_mock._emit_fingerprints_registered = (
        BlendModule._emit_fingerprints_registered.__get__(eng_mock)
    )
    eng_mock._drain_fingerprint_queue = BlendModule._drain_fingerprint_queue.__get__(
        eng_mock
    )
    return eng_mock


def test_fingerprint_queue_drains_in_order():
    """Jobs enqueued by store() flow through the worker in submission order."""
    # Standard
    from queue import Queue

    eng = _make_engine_with_mocked_matcher()
    eng._fingerprint_queue = Queue()

    worker = threading.Thread(target=eng._drain_fingerprint_queue, daemon=True)
    worker.start()
    try:
        jobs = [
            ([1, 2, 3], [b"h1"], 0, "req-a"),
            ([4, 5, 6], [b"h2"], 3, "req-b"),
            ([7, 8, 9], [b"h3"], 6, "req-c"),
        ]
        for j in jobs:
            eng._fingerprint_queue.put(j)
        # Wait for the queue to drain (worker calls task_done implicitly
        # only via get(); we just poll until matcher has all calls).
        deadline = time.monotonic() + 2.0
        while (
            eng._token_range_matcher.on_new_token_hashes.call_count < len(jobs)
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
    finally:
        eng._fingerprint_stop.set()
        worker.join(timeout=1.0)

    # All three were registered.
    assert eng._token_range_matcher.on_new_token_hashes.call_count == 3
    # In submission order.
    calls = eng._token_range_matcher.on_new_token_hashes.call_args_list
    assert calls[0].args[0] == [1, 2, 3]
    assert calls[1].args[0] == [4, 5, 6]
    assert calls[2].args[0] == [7, 8, 9]
    # The position offset is preserved.
    assert calls[1].kwargs == {"position_offset": 3}


def test_fingerprint_worker_survives_kernel_exception():
    """A failing matcher call doesn't kill the worker."""
    # Standard
    from queue import Queue

    eng = _make_engine_with_mocked_matcher()
    eng._fingerprint_queue = Queue()
    # First call raises, subsequent succeed.
    eng._token_range_matcher.on_new_token_hashes.side_effect = [
        RuntimeError("boom"),
        1,
    ]

    worker = threading.Thread(target=eng._drain_fingerprint_queue, daemon=True)
    worker.start()
    try:
        eng._fingerprint_queue.put(([1], [b"h1"], 0, "req-a"))
        eng._fingerprint_queue.put(([2], [b"h2"], 1, "req-b"))
        deadline = time.monotonic() + 2.0
        while (
            eng._token_range_matcher.on_new_token_hashes.call_count < 2
            and time.monotonic() < deadline
        ):
            time.sleep(0.01)
    finally:
        eng._fingerprint_stop.set()
        worker.join(timeout=1.0)

    assert eng._token_range_matcher.on_new_token_hashes.call_count == 2
    assert not worker.is_alive()


def test_fingerprint_worker_stops_on_signal():
    """``_fingerprint_stop`` event halts the drainer cleanly."""
    # Standard
    from queue import Queue

    eng = _make_engine_with_mocked_matcher()
    eng._fingerprint_queue = Queue()
    worker = threading.Thread(target=eng._drain_fingerprint_queue, daemon=True)
    worker.start()
    eng._fingerprint_stop.set()
    worker.join(timeout=1.0)
    assert not worker.is_alive()


# ---------------------------------------------------------------------------
# Coordinator (global) leg: conversion to retrievable CBMatchResult + deadline
# ---------------------------------------------------------------------------


def _coord_engine(chunk_size: int = 4):
    """A BlendModule mock with the coordinator-leg methods bound."""

    eng = MagicMock(spec=BlendModule)
    eng._ctx = SimpleNamespace(default_chunk_size=chunk_size)
    # _event_bus is an instance attr (set in __init__), so spec= omits it;
    # _poll_coordinator_match publishes CB_COORDINATOR_MATCH_END through it.
    eng._event_bus = MagicMock()
    eng._build_global_segments = BlendModule._build_global_segments.__get__(eng)
    eng._poll_coordinator_match = BlendModule._poll_coordinator_match.__get__(eng)
    eng._submit_coordinator_match = BlendModule._submit_coordinator_match.__get__(eng)
    return eng


def test_submit_coordinator_match_sends_this_server_s_namespace():
    """The query carries the same model, salt, tags, and world size the retrieve
    path keys with."""
    # First Party
    from lmcache.v1.common.custom_types import IPCCacheServerKey
    from lmcache.v1.mp_coordinator.api import BlendNamespace

    eng = _coord_engine(chunk_size=4)
    coordinator = MagicMock()
    eng._coordinator = coordinator
    key = IPCCacheServerKey(
        model_name="llama",
        world_size=4,
        worker_id=None,
        token_bytes=pack_token_ids(range(8)),
        start=0,
        end=8,
        request_id="rid",
        cache_salt="tenant-a",
        request_configs={"lmcache.tag.adapter": "a"},
    )

    assert eng._submit_coordinator_match(key) is True
    coordinator.submit_match.assert_called_once_with(
        "rid",
        list(range(8)),
        BlendNamespace(
            model_name="llama",
            cache_salt="tenant-a",
            world_size=4,
            tags={"adapter": "a"},
        ),
    )


def test_submit_coordinator_match_skips_a_query_shorter_than_a_chunk():
    # First Party
    from lmcache.v1.common.custom_types import IPCCacheServerKey

    eng = _coord_engine(chunk_size=4)
    coordinator = MagicMock()
    eng._coordinator = coordinator
    key = IPCCacheServerKey(
        model_name="llama",
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids([1, 2]),
        start=0,
        end=2,
        request_id="rid",
    )

    assert eng._submit_coordinator_match(key) is False
    coordinator.submit_match.assert_not_called()


def test_build_global_segments_are_retrievable_cbmatchresults():
    """Coordinator chunk_hash hex round-trips to the hash the retrieve path
    resolves via ipc_key_to_object_keys; positions span one chunk."""
    # First Party
    from lmcache.v1.common.custom_types import CBMatchResult
    from lmcache.v1.mp_coordinator.api import BlendMatch

    eng = _coord_engine(chunk_size=4)
    raw = bytes.fromhex("00") * 0 + b"\xab\xcd\xef\x01"
    matches = [BlendMatch(chunk_hash=raw, old_st=8, cur_st=20)]

    segs = eng._build_global_segments(matches)

    assert len(segs) == 1
    seg = segs[0]
    assert isinstance(seg, CBMatchResult)
    assert seg.hash == raw  # hex -> exact bytes the retrieve path expands
    assert (seg.old_st, seg.old_ed, seg.cur_st, seg.cur_ed) == (8, 12, 20, 24)


def test_poll_coordinator_match_deferred_then_resolved():
    """PENDING within deadline defers (None); a list resolves to segments."""
    # First Party
    from lmcache.v1.mp_coordinator.api import BlendMatch

    eng = _coord_engine(chunk_size=4)
    coordinator = MagicMock()
    eng._coordinator = coordinator
    job = SimpleNamespace(coord_submitted=True, coord_deadline=time.monotonic() + 60)

    coordinator.poll_match.return_value = PENDING
    assert eng._poll_coordinator_match(job, "rid") is None  # defer
    coordinator.take_match.assert_not_called()

    coordinator.poll_match.return_value = [BlendMatch(b"\xaa", old_st=0, cur_st=4)]
    out = eng._poll_coordinator_match(job, "rid")
    assert [s.cur_st for s in out] == [4]
    coordinator.take_match.assert_called_once_with("rid")


def test_poll_coordinator_match_gives_up_past_deadline():
    """PENDING past the deadline degrades to local-only ([]) and drops state."""
    # First Party

    eng = _coord_engine(chunk_size=4)
    coordinator = MagicMock()
    eng._coordinator = coordinator
    coordinator.poll_match.return_value = PENDING
    job = SimpleNamespace(coord_submitted=True, coord_deadline=time.monotonic() - 1)

    assert eng._poll_coordinator_match(job, "rid") == []
    coordinator.take_match.assert_called_once_with("rid")


def test_non_overlapping_after_prefix():
    """Prefix filter + leftmost-greedy overlap dedup, filter applied first."""
    # First Party
    from lmcache.v1.common.custom_types import CBMatchResult

    f = BlendModule._non_overlapping_after_prefix

    def m(cur_st: int, cur_ed: int) -> CBMatchResult:
        return CBMatchResult(
            old_st=0, old_ed=cur_ed - cur_st, cur_st=cur_st, cur_ed=cur_ed, hash=b""
        )

    assert f([], 0) == []

    # Overlap dedup + ascending cur_st: 10-20 overlaps the kept 5-15, dropped.
    out = f([m(10, 20), m(5, 15), m(15, 25)], 0)
    assert [(r.cur_st, r.cur_ed) for r in out] == [(5, 15), (15, 25)]

    # Prefix filter drops matches starting before the coverage.
    out = f([m(0, 10), m(10, 20)], 5)
    assert [r.cur_st for r in out] == [10]

    # Filter precedes dedup: a prefix-covered match (5-13) must NOT suppress the
    # usable 10-18 in the greedy pass (dedup-first would drop both -> []).
    out = f([m(5, 13), m(10, 18)], 8)
    assert [r.cur_st for r in out] == [10]


# ---------------------------------------------------------------------------
# Dual-RoPE: per-group cache selection + registration validation
# ---------------------------------------------------------------------------


def test_cache_for_group_uniform_and_mapped():
    """Empty map -> every group uses cache 0; a map indexes per group;
    a group past the map's end raises instead of guessing."""

    local, global_ = MagicMock(), MagicMock()

    uniform = _CBRopeState(
        head_size=32, is_neox_style=True, cos_sin_caches=[local], group_to_cache=[]
    )
    assert uniform.cache_for_group(0) is local
    assert uniform.cache_for_group(5) is local

    mapped = _CBRopeState(
        head_size=32,
        is_neox_style=True,
        cos_sin_caches=[local, global_],
        group_to_cache=[0, 1],
    )
    assert mapped.cache_for_group(0) is local
    assert mapped.cache_for_group(1) is global_
    with pytest.raises(RuntimeError, match="no rope cache mapping"):
        mapped.cache_for_group(2)


def _rope_registration_engine(engine_group_indices: list[int]):
    """A BlendModule mock with ``cb_register_rope`` bound and a registered
    instance whose kernel groups span the given engine group indices."""

    eng = MagicMock(spec=BlendModule)
    eng._cb_rope_state = {}
    eng._transfer_module = MagicMock()
    entry = SimpleNamespace(
        cache_context=SimpleNamespace(
            kv_layer_groups_manager=SimpleNamespace(
                kernel_groups=[
                    SimpleNamespace(engine_group_idx=idx)
                    for idx in engine_group_indices
                ]
            )
        )
    )
    eng._transfer_module.get_and_touch_context_entry.return_value = entry
    eng.cb_register_rope = BlendModule.cb_register_rope.__get__(eng)
    return eng


def _unit_rope_cache_ipc():
    """An IPC-wrapper mock whose tensor has unit magnitude (cos=1, sin=0),
    so registration skips mscale normalization."""
    # Third Party

    cache = torch.zeros(4, 8)
    cache[:, :4] = 1.0
    ipc = MagicMock()
    ipc.to_tensor.return_value = cache
    return ipc


def test_register_rope_dual_cache_round_trip():
    """Two caches + a full engine-group map register and land in rope state."""
    eng = _rope_registration_engine(engine_group_indices=[0, 1])

    eng.cb_register_rope(
        instance_id=7,
        cos_sin_caches_ipc=[_unit_rope_cache_ipc(), _unit_rope_cache_ipc()],
        head_size=8,
        is_neox_style=True,
        group_to_cache=[0, 1],
    )

    state = eng._cb_rope_state[7]
    assert len(state.cos_sin_caches) == 2
    assert state.group_to_cache == [0, 1]
    assert state.cache_for_group(1) is state.cos_sin_caches[1]


def test_register_rope_rejects_invalid_group_to_cache():
    """Out-of-range cache indices and a map that does not cover every engine
    group of the registered model are rejected. ``-1`` is the rope-less
    sentinel, so only indices below it are out of range."""
    eng = _rope_registration_engine(engine_group_indices=[0, 1])
    caches = [_unit_rope_cache_ipc(), _unit_rope_cache_ipc()]

    with pytest.raises(ValueError, match="outside"):
        eng.cb_register_rope(1, caches, 8, True, group_to_cache=[0, 2])
    with pytest.raises(ValueError, match="outside"):
        eng.cb_register_rope(1, caches, 8, True, group_to_cache=[-2, 0])
    # Model has engine groups {0, 1} but the map only covers group 0.
    with pytest.raises(ValueError, match="engine groups up to index 1"):
        eng.cb_register_rope(1, caches, 8, True, group_to_cache=[0])
    # A map referencing caches that were never sent is rejected even when the
    # cache list is empty (the NoPE form requires an empty map too).
    with pytest.raises(ValueError, match="outside"):
        eng.cb_register_rope(1, [], 8, True, group_to_cache=[0, 0])


def test_register_rope_accepts_ropeless_group_sentinel():
    """``-1`` marks an engine group carrying no rotary content (the
    recurrent-state and aux planes of a hybrid). Registration accepts it and
    the group skips re-RoPE, while its rope-bearing peers are unaffected."""
    eng = _rope_registration_engine(engine_group_indices=[0, 1])
    caches = [_unit_rope_cache_ipc()]

    eng.cb_register_rope(1, caches, 8, True, group_to_cache=[0, -1])

    state = eng._cb_rope_state[1]
    assert state.cache_for_group(1) is None
    assert state.rot_for_group(1) is None
    assert state.cache_for_group(0) is not None


def test_register_rope_normalizes_rope_windows():
    """Wire lists become tuples; ``[]`` and ``None`` skip the group."""
    eng = _rope_registration_engine(engine_group_indices=[0, 1, 2, 3])

    eng.cb_register_rope(
        1,
        [_unit_rope_cache_ipc()],
        8,
        False,
        group_to_cache=[],
        group_rot=[[512, 64], [264, 64, 15], [], None],
    )

    assert eng._cb_rope_state[1].group_rot == [(512, 64), (264, 64, 15), None, None]


@pytest.mark.parametrize(
    "entry",
    [
        [264],
        [264, 64, 15, 0],
        [-1, 64],
        [512, 0],
        [264, 0, 15],
        [0, 64, 15],  # a packed record's rope dims trail its content
        [264, 64, 24],  # not a float view: fp8 is declared through kv_quant
        [264, 64, 0],
    ],
)
def test_register_rope_rejects_malformed_rope_window(entry):
    eng = _rope_registration_engine(engine_group_indices=[0])
    with pytest.raises(ValueError, match=r"group_rot\[0\]"):
        eng.cb_register_rope(
            1,
            [_unit_rope_cache_ipc()],
            8,
            False,
            group_to_cache=[],
            group_rot=[entry],
        )
    assert 1 not in eng._cb_rope_state


def test_register_rope_accepts_nope_zero_caches():
    """NoPE models register zero cos/sin caches. The rope state is still
    stored — it carries the head layout the scatter needs — and every group
    reports its re-RoPE skipped."""
    eng = _rope_registration_engine(engine_group_indices=[0, 1])

    eng.cb_register_rope(1, [], 128, True, group_to_cache=[])

    state = eng._cb_rope_state[1]
    assert state.cos_sin_caches == []
    assert state.head_size == 128
    # No cache for any group => every re-RoPE consumer skips rotation.
    assert state.cache_for_group(0) is None
    assert state.cache_for_group(1) is None


def test_register_rope_requires_registered_instance():
    """CB_REGISTER_ROPE before REGISTER_KV_CACHE is rejected."""
    eng = _rope_registration_engine(engine_group_indices=[0])
    eng._transfer_module.get_and_touch_context_entry.return_value = None

    with pytest.raises(ValueError, match="no paged KV cache registered"):
        eng.cb_register_rope(1, [_unit_rope_cache_ipc()], 8, True, group_to_cache=[])


def test_union_of_local_and_fleet_matches_collapses_duplicates():
    """Local and fleet matching are additive, so the overlap dedup is what
    keeps a chunk both sources report from scattering twice."""
    # First Party
    from lmcache.v1.common.custom_types import CBMatchResult

    dedup = BlendModule._non_overlapping_after_prefix
    shared = CBMatchResult(old_st=0, old_ed=4, cur_st=8, cur_ed=12, hash=b"\x01")
    local_only = CBMatchResult(old_st=4, old_ed=8, cur_st=12, cur_ed=16, hash=b"\x02")
    fleet_only = CBMatchResult(old_st=8, old_ed=12, cur_st=16, cur_ed=20, hash=b"\x03")

    # Same chunk reported by both sources, plus one unique to each.
    union = [shared, local_only] + [shared, fleet_only]
    kept = dedup(union, 0)

    assert [r.hash for r in kept] == [b"\x01", b"\x02", b"\x03"]


def test_union_recall_is_at_least_either_source_alone():
    """The union can only add matches: whatever one source finds outside the
    prefix survives the merge."""
    # First Party
    from lmcache.v1.common.custom_types import CBMatchResult

    dedup = BlendModule._non_overlapping_after_prefix
    local = [CBMatchResult(old_st=0, old_ed=4, cur_st=4, cur_ed=8, hash=b"\x01")]
    fleet = [CBMatchResult(old_st=0, old_ed=4, cur_st=12, cur_ed=16, hash=b"\x02")]

    assert len(dedup(local, 0)) == 1
    assert len(dedup(fleet, 0)) == 1
    assert len(dedup(local + fleet, 0)) == 2


# ---------------------------------------------------------------------------
# Multi-object-group read set (separate-object-groups support)
# ---------------------------------------------------------------------------


def test_classify_read_groups_single_group_is_legacy():
    """A single-object-group layout maps to group 0 with no aux group,
    regardless of kind labels (legacy fused layout)."""

    read = _classify_cb_read_groups(1, ())
    assert read.blend_gids == (0,)
    assert read.prefix_gids == (0,)
    assert read.recurrent_gids == ()
    assert read.attn_gids == (0,)


def test_classify_read_groups_hybrid_layout():
    """Per-leg sets: blend = (attention, aux), never recurrent; prefix =
    (attention, recurrent), never aux — each leg keys/locks exactly the
    planes it consumes."""

    read = _classify_cb_read_groups(3, ("attention", "recurrent", "aux"))
    assert read.blend_gids == (0, 2)
    assert read.prefix_gids == (0, 1)
    assert read.recurrent_gids == (1,)
    assert read.attn_gids == (0,)


def test_classify_read_groups_multi_recurrent():
    """Every recurrent group joins the prefix set (a hybrid may bucket its
    state pages into more than one object group under separation)."""

    read = _classify_cb_read_groups(4, ("recurrent", "attention", "recurrent", "aux"))
    assert read.blend_gids == (1, 3)
    assert read.prefix_gids == (0, 1, 2)
    assert read.recurrent_gids == (0, 2)


def test_classify_read_groups_rejects_two_aux_groups():
    """Blend supports at most one connector-private aux group."""

    with pytest.raises(RuntimeError):
        _classify_cb_read_groups(3, ("attention", "aux", "aux"))


def test_classify_read_groups_rejects_unresolvable_layouts():
    """Multi-group layouts without kinds, without any attention group, or
    with several aux groups are refused loudly (silent mis-addressing
    would corrupt reads)."""

    with pytest.raises(RuntimeError):
        _classify_cb_read_groups(2, ())
    with pytest.raises(RuntimeError):
        _classify_cb_read_groups(2, ("recurrent", "aux"))
    with pytest.raises(RuntimeError):
        _classify_cb_read_groups(3, ("attention", "aux", "aux"))


def test_classify_read_groups_multi_attention_layout():
    """A model mixing full-attention and sliding-window layers registers one
    attention object group per window under separation. Both legs read every
    attention group."""

    read = _classify_cb_read_groups(2, ("attention", "attention"))
    assert read.attn_gids == (0, 1)
    assert read.blend_gids == (0, 1)
    assert read.prefix_gids == (0, 1)
    assert read.recurrent_gids == ()


def test_classify_read_groups_multi_attention_with_recurrent_and_aux():
    """Several attention groups combine with the other kinds: the blend leg
    adds aux and skips recurrent, the prefix leg adds recurrent and skips
    aux."""

    read = _classify_cb_read_groups(4, ("attention", "recurrent", "attention", "aux"))
    assert read.attn_gids == (0, 2)
    assert read.blend_gids == (0, 2, 3)
    assert read.prefix_gids == (0, 1, 2)
    assert read.recurrent_gids == (1,)


def test_chunk_major_object_keys_ordering():
    """Keys come out chunk-major: for each hash, every read group's key(s)
    are contiguous, groups ascending — the invariant behind every per-chunk
    stride (coverage math, found-classification, retrieve pairing)."""
    # First Party
    from lmcache.v1.common.custom_types import IPCCacheServerKey

    key = IPCCacheServerKey.from_token_ids(
        model_name="m", world_size=2, worker_id=None, token_ids=[1, 2, 3]
    )
    hashes = [b"\x01" * 8, b"\x02" * 8]
    keys = _cb_chunk_major_object_keys(
        key, hashes, (0, 2), DEFAULT_SHARD_REPLICATION_DESC
    )
    # 2 hashes x 2 groups x world_size 2.
    assert len(keys) == 8
    assert [k.object_group_id for k in keys] == [0, 0, 2, 2, 0, 0, 2, 2]
    assert [k.chunk_hash for k in keys][:4] == [hashes[0]] * 4
    assert [k.chunk_hash for k in keys][4:] == [hashes[1]] * 4

    # Worker-specific key: expansion of 1 per (hash, group).
    wkey = IPCCacheServerKey.from_token_ids(
        model_name="m", world_size=2, worker_id=1, token_ids=[1, 2, 3]
    )
    wkeys = _cb_chunk_major_object_keys(
        wkey, hashes, (0, 2), DEFAULT_SHARD_REPLICATION_DESC
    )
    assert len(wkeys) == 4
    assert [k.object_group_id for k in wkeys] == [0, 2, 0, 2]


def test_classify_read_groups_recurrent_first_layout():
    """Object groups are numbered by registration order, so a hybrid whose
    recurrent layers register first makes object group 0 RECURRENT. Blend
    must key its layout off attn_gids, never off group 0 (that would hand
    it the state-page layout)."""

    read = _classify_cb_read_groups(3, ("recurrent", "attention", "aux"))
    assert read.attn_gids == (1,)
    # Read set ascending, recurrent excluded.
    assert read.blend_gids == (1, 2)


@pytest.mark.parametrize(
    ("gids", "desc", "expected"),
    [
        ((1, 2), DEFAULT_SHARD_REPLICATION_DESC, (1, 2)),
        # Kimi-Linear at TP 8: group 1 (MLA latents) replicated on every rank.
        ((1, 2), ShardReplicationDesc((1, 8, 1), (1, 1, 1)), (2,)),
        # Under DCP 8 each rank holds its own token shard of group 1.
        ((1, 2), ShardReplicationDesc((1, 8, 1), (1, 8, 1)), (1, 2)),
        # Under DCP 2 four ranks share each token shard.
        ((1, 2), ShardReplicationDesc((1, 8, 1), (1, 2, 1)), (2,)),
        # An MLA-only model at TP 8: no group left.
        ((0,), ShardReplicationDesc((8,), (1,)), ()),
    ],
    ids=["per-rank", "replicated", "dcp-shard-per-rank", "dcp-shared", "mla-only"],
)
def test_per_rank_read_groups(gids, desc, expected):
    """Only groups with one kv reader per object: no other worker writes
    them, so this worker's store result covers them."""
    assert _per_rank_read_groups(gids, desc) == expected


# ---------------------------------------------------------------------------
# STORE hook: fingerprints registered only for chunks the transfer committed
# ---------------------------------------------------------------------------


def _store_hook_engine(stored_mask):
    """Engine with the real ``store`` bound; transfer and session mocked.
    No GPU context -> fingerprint jobs land on the plain queue."""
    # Standard
    from queue import Queue

    eng = MagicMock(spec=BlendModule)
    eng.store = BlendModule.store.__get__(eng)
    eng._transfer_module = MagicMock()
    eng._transfer_module.store_with_chunk_mask.return_value = (
        b"evt",
        True,
        stored_mask,
    )
    eng._transfer_module.get_and_touch_context_entry.return_value = None
    eng._ctx = MagicMock()
    eng._ctx.default_chunk_size = 4
    session = MagicMock()
    session.get_hashes.return_value = list(range(100, 100 + len(stored_mask)))
    eng._ctx.session_manager.get_or_create.return_value = session
    eng._pending_fp_lock = threading.Lock()
    eng._pending_fp_hashes = set()
    eng._fingerprint_queue = Queue()
    return eng


def _store_hook_key(num_chunks: int, chunk_size: int = 4):
    # First Party
    from lmcache.v1.common.custom_types import IPCCacheServerKey

    n = num_chunks * chunk_size
    return IPCCacheServerKey(
        model_name="m",
        world_size=1,
        worker_id=0,
        token_bytes=pack_token_ids(range(1000, 1000 + n)),
        start=0,
        end=n,
        request_id="req-store-mask",
    )


def test_store_registers_fingerprints_only_for_committed_chunks():
    """A chunk the storage manager skipped (hole in the stored mask) gets no
    fingerprint: one registration job per contiguous stored run, offsets
    preserved, chunk 0 included."""
    # First Party
    from lmcache.v1.common.token_hasher import TokenHasher

    eng = _store_hook_engine([True, True, False, True])
    key = _store_hook_key(4)

    result = eng.store(key, instance_id=1, gpu_block_ids=[[0]], event_ipc_handle=b"")

    assert result == (b"evt", True)
    jobs = []
    while not eng._fingerprint_queue.empty():
        jobs.append(eng._fingerprint_queue.get_nowait())
    # Runs: chunks [0,2) and chunk [3,4).
    assert [(j[2], len(j[1])) for j in jobs] == [(0, 2), (12, 1)]
    expected = {
        TokenHasher.hash_to_bytes(100),
        TokenHasher.hash_to_bytes(101),
        TokenHasher.hash_to_bytes(103),
    }
    assert eng._pending_fp_hashes == expected


def test_store_registers_nothing_when_no_chunk_committed():
    """A store whose every chunk was skipped (or that failed) must not
    advertise any fingerprint -- those entries could never be served."""
    eng = _store_hook_engine([False, False, False])
    key = _store_hook_key(3)

    result = eng.store(key, instance_id=1, gpu_block_ids=[[0]], event_ipc_handle=b"")

    assert result == (b"evt", True)
    assert eng._fingerprint_queue.empty()
    assert eng._pending_fp_hashes == set()


@pytest.mark.parametrize(
    ("engine_type", "mode"),
    [("default", "lmcache_driven"), ("blend", "engine_driven")],
)
def test_blend_factory_gating(
    engine_type: str,
    mode: Literal["lmcache_driven", "engine_driven"],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructor = MagicMock(return_value=None)
    monkeypatch.setattr(BlendModule, "__init__", constructor)
    build_ctx = ModuleBuildContext(
        MagicMock(),
        MPServerConfig(engine_type=engine_type, supported_transfer_mode=mode),
        CoordinatorConfig(),
    )
    if engine_type == "default":
        assert BlendModule.create(build_ctx) is None
    else:
        with pytest.raises(ValueError, match="blend engine requires"):
            BlendModule.create(build_ctx)
    constructor.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_blend_factory_forwards_configuration(
    enabled: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    constructor = MagicMock(return_value=None)
    monkeypatch.setattr(BlendModule, "__init__", constructor)
    coordinator = MagicMock()
    factory = MagicMock(return_value=coordinator)
    monkeypatch.setattr(BlendCoordinatorClient, "maybe_create", factory)
    context, transfer = MagicMock(), MagicMock(spec=LMCacheDrivenTransferModule)
    config = MPServerConfig(
        engine_type="blend",
        enable_segmented_prefix=enabled,
        enable_dedup_content_fingerprint=enabled,
        enable_blend_reorder=enabled,
        enable_dedup_content_kv=enabled,
    )
    coordinator_config = CoordinatorConfig(
        url="http://coordinator",
        event_reporting=enabled,
        blend_timeout=2.5,
        blend_match_concurrency=3,
    )
    build_ctx = ModuleBuildContext(context, config, coordinator_config)
    build_ctx.register(LMCacheDrivenTransferModule, transfer)

    assert isinstance(BlendModule.create(build_ctx), BlendModule)

    constructor.assert_called_once_with(
        context,
        transfer,
        coordinator=coordinator,
        enable_segmented_prefix=enabled,
        enable_dedup_content_fingerprint=enabled,
        enable_reorder=enabled,
        enable_dedup_content_kv=enabled,
    )
    factory.assert_called_once_with(
        coordinator_config.url if enabled else "", timeout=2.5, match_concurrency=3
    )


@pytest.mark.parametrize("transport", REQUEST_TRANSPORTS)
def test_blend_store_overrides_transfer_handler(
    transport: RequestTransport,
    monkeypatch: pytest.MonkeyPatch,
    stub_module_resources,
) -> None:
    @request_handler(HandlerType.BLOCKING, requires_client_affinity=True)
    def store(
        self: object,
        key: IPCCacheServerKey,
        instance_id: int,
        gpu_block_ids: list[list[int]],
        event_ipc_handle: bytes,
    ) -> tuple[bytes, bool]:
        return type(self).__name__.encode(), True

    monkeypatch.setattr(BlendModule, "store", store)
    monkeypatch.setattr(LMCacheDrivenTransferModule, "store", store)
    modules = server_mod._build_modules(
        MagicMock(),
        MPServerConfig(engine_type="blend", worker_reap_timeout_seconds=0),
        CoordinatorConfig(),
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = request_server_url(transport, port)
    server = create_request_server(
        modules_for_service(modules, "worker"), request_server_config(transport, url)
    )
    key = IPCCacheServerKey.from_token_ids("model", 1, 0, [1], end=1)
    try:
        server.start()
        client = RequestClientFactory.create(url)
        try:
            assert client.store(key, 1, [[0]], b"").result(timeout=5) == (
                b"BlendModule",
                True,
            )
        finally:
            client.close()
    finally:
        server.close()


def _skip_store_engine(chunks, enabled=True, num_chunks=4):
    """Store-hook engine with ``--enable-dedup-content-kv`` state and a session
    whose lookup stashed covered chunk indices ``chunks`` (None: nothing)."""
    eng = _store_hook_engine([True] * num_chunks)
    eng._dedup_content_kv = enabled
    eng.CACHED_CHUNKS_EXTRA = BlendModule.CACHED_CHUNKS_EXTRA
    session = MagicMock()
    session.extras = {} if chunks is None else {BlendModule.CACHED_CHUNKS_EXTRA: chunks}
    eng._ctx.session_manager.get.return_value = session
    return eng


def test_store_passes_cached_mask_to_transfer_when_enabled():
    eng = _skip_store_engine({1, 2})
    key = _store_hook_key(4)

    eng.store(key, instance_id=1, gpu_block_ids=[[0]], event_ipc_handle=b"")

    call = eng._transfer_module.store_with_chunk_mask.call_args
    assert call.kwargs["skip_chunks"] == [False, True, True, False]


@pytest.mark.parametrize(("enabled", "chunks"), [(False, {0, 1}), (True, None)])
def test_store_omits_skip_mask_when_disabled_or_nothing_cached(enabled, chunks):
    eng = _skip_store_engine(chunks, enabled=enabled)
    key = _store_hook_key(4)

    eng.store(key, instance_id=1, gpu_block_ids=[[0]], event_ipc_handle=b"")

    call = eng._transfer_module.store_with_chunk_mask.call_args
    assert "skip_chunks" not in call.kwargs


def _engine_with_layout(
    group_kinds, shard_replication_desc=DEFAULT_SHARD_REPLICATION_DESC, num_chunks=2
):
    eng = _store_hook_engine([True] * num_chunks)
    eng._ctx.layout_desc_registry.find_shard_replication_desc.return_value = (
        shard_replication_desc
    )
    entry = MagicMock()
    entry.cache_context.kv_layer_groups_manager.get_attn_desc.return_value = MagicMock(
        num_object_groups=len(group_kinds), group_kinds=group_kinds
    )
    # No stream: fingerprint jobs go to the plain queue. A mock stream would
    # submit them to the process-global CUDA completion recorder on a GPU
    # host, leaking completions into later tests that drain it.
    entry.cache_context.cupy_stream = None
    eng._transfer_module.get_and_touch_context_entry.return_value = entry
    return eng


def test_store_fingerprints_on_the_groups_a_blend_reads():
    """Align-mode Mamba stores recurrent state for the checkpoint chunk only;
    fingerprinting must not wait for that group, which a blend never reads."""
    eng = _engine_with_layout(("attention", "recurrent", "aux"))

    eng.store(
        _store_hook_key(2), instance_id=1, gpu_block_ids=[[0]], event_ipc_handle=b""
    )

    call = eng._transfer_module.store_with_chunk_mask.call_args
    assert call.kwargs["mask_object_groups"] == (0, 2)


def test_store_checks_every_group_without_a_blend_read_set():
    """Unregistered instance, or a layout with no attention group: the mask
    keeps checking every object group."""
    eng = _engine_with_layout(("recurrent", "aux"))
    eng.store(
        _store_hook_key(2), instance_id=1, gpu_block_ids=[[0]], event_ipc_handle=b""
    )
    assert "mask_object_groups" not in (
        eng._transfer_module.store_with_chunk_mask.call_args.kwargs
    )

    eng._transfer_module.get_and_touch_context_entry.return_value = None
    eng.store(
        _store_hook_key(2), instance_id=1, gpu_block_ids=[[0]], event_ipc_handle=b""
    )
    assert "mask_object_groups" not in (
        eng._transfer_module.store_with_chunk_mask.call_args.kwargs
    )


def test_store_mask_leaves_out_groups_shared_across_ranks():
    """Kimi-Linear at TP 8: recurrent state and aux stored per rank, MLA
    latents once for every rank by whichever worker reserves them first.
    Checking the MLA group fingerprinted only the chunks whose shared copy
    worker 0 happened to write, about one in eight."""
    eng = _engine_with_layout(
        ("recurrent", "attention", "aux"), ShardReplicationDesc((1, 8, 1), (1, 1, 1))
    )

    eng.store(
        _store_hook_key(2), instance_id=1, gpu_block_ids=[[0]], event_ipc_handle=b""
    )

    call = eng._transfer_module.store_with_chunk_mask.call_args
    assert call.kwargs["mask_object_groups"] == (2,)


def test_store_skipped_chunk_stays_unregistered_with_only_shared_groups():
    """An MLA-only model at TP 8 leaves no group to check, so the transfer
    marks every chunk stored; a chunk the store skipped (cached under another
    prefix) must still not be fingerprinted."""
    eng = _engine_with_layout(
        ("attention",), ShardReplicationDesc((8,), (1,)), num_chunks=3
    )
    eng._dedup_content_kv = True
    eng.CACHED_CHUNKS_EXTRA = BlendModule.CACHED_CHUNKS_EXTRA
    eng._ctx.session_manager.get.return_value = SimpleNamespace(
        extras={BlendModule.CACHED_CHUNKS_EXTRA: {1}}
    )

    eng.store(
        _store_hook_key(3), instance_id=1, gpu_block_ids=[[0]], event_ipc_handle=b""
    )

    call = eng._transfer_module.store_with_chunk_mask.call_args
    assert call.kwargs["mask_object_groups"] == ()
    jobs = []
    while not eng._fingerprint_queue.empty():
        jobs.append(eng._fingerprint_queue.get_nowait())
    # (start position, chunks) per fingerprint job: chunk 1 left out.
    assert [(job[2], len(job[1])) for job in jobs] == [(0, 1), (8, 1)]


# ---------------------------------------------------------------------------
# Fingerprint eviction on storage key events
# ---------------------------------------------------------------------------

_HASH_A = ObjectKey.IntHash2Bytes(101)
_K0 = ObjectKey(_HASH_A, "model", 0, 0)
_K1 = ObjectKey(_HASH_A, "model", 0, 1)


@pytest.mark.parametrize(
    ("num_l2_adapters", "events", "gone_after_each"),
    [
        # No L2: one key of a two-key chunk losing its L1 copy is enough.
        (0, [("commit", [_K0, _K1], "dram"), ("evict", [_K1], "dram")], [0, 1]),
        # No L2, two L1 managers: gone only with the last L1 copy.
        (
            0,
            [
                ("commit", [_K0], "dram"),
                ("commit", [_K0], "devdax"),
                ("evict", [_K0], "dram"),
                ("evict", [_K0], "devdax"),
            ],
            [0, 0, 0, 1],
        ),
        # One L2: an L1 eviction alone decides nothing, the L2 delete does.
        (
            1,
            [
                ("commit", [_K0], "dram"),
                ("evict", [_K0], "dram"),
                ("l2_delete", [_K0], ""),
            ],
            [0, 0, 1],
        ),
        # One L2: an L2 delete waits for the L1 copy to go.
        (
            1,
            [
                ("commit", [_K0], "dram"),
                ("l2_delete", [_K0], ""),
                ("evict", [_K0], "dram"),
            ],
            [0, 0, 1],
        ),
        # One L2: storing the key to L2 again cancels the earlier delete.
        (
            1,
            [
                ("commit", [_K0], "dram"),
                ("l2_delete", [_K0], ""),
                ("l2_store", [_K0], ""),
                ("evict", [_K0], "dram"),
            ],
            [0, 0, 0, 0],
        ),
        # Several L2 adapters: another one may still hold the key.
        (2, [("l2_delete", [_K0], "")], [0]),
    ],
    ids=[
        "l1_only",
        "two_l1_managers",
        "l1_evict_then_l2_delete",
        "l2_delete_then_l1_evict",
        "l2_store_cancels_delete",
        "several_l2_adapters",
    ],
)
def test_fingerprint_eviction_tracker_reports_a_chunk_once_a_key_has_no_copy(
    num_l2_adapters, events, gone_after_each
):
    """Each event reports the chunk only when one of its keys is left with
    no copy in L1 or L2."""
    tracker = FingerprintEvictionTracker()
    reported = []
    for kind, keys, l1_tag in events:
        gone: list[bytes] = []
        if kind == "commit":
            tracker.on_l1_committed(keys, l1_tag)
        elif kind == "evict":
            gone = tracker.on_l1_evicted(keys, l1_tag, num_l2_adapters)
        elif kind == "l2_store":
            tracker.on_l2_stored(keys)
        else:
            gone = tracker.on_l2_deleted(keys, num_l2_adapters)
        reported.append(len(gone))
        assert gone in ([], [_HASH_A])

    assert reported == gone_after_each


@pytest.mark.parametrize(
    ("num_l2_adapters", "pending", "still_matched"),
    [(0, False, False), (1, False, True), (0, True, True)],
    ids=["no_l2", "l2_still_holds_it", "store_in_flight"],
)
def test_l1_eviction_event_removes_the_fingerprint(
    num_l2_adapters, pending, still_matched
):
    """An L1 eviction published on the event bus removes the chunk's
    fingerprint from the matcher, unless L2 may still serve the key or the
    chunk's fingerprint registration is still queued."""
    ctx = MagicMock()
    ctx.default_chunk_size = 4
    ctx.event_bus = EventBus(EventBusConfig(enabled=True))
    ctx.session_manager.destroy_listeners = []
    ctx.storage_manager.l2_adapters.return_value = [MagicMock()] * num_l2_adapters
    module = BlendModule(ctx, MagicMock())
    tokens = [10, 11, 12, 13]
    module._token_range_matcher.on_new_token_hashes(tokens, [_HASH_A])
    if pending:
        module._pending_fp_hashes.add(_HASH_A)
    evicted_counts: list[int] = []
    ctx.event_bus.subscribe(
        EventType.CB_CHUNKS_EVICTED,
        lambda event: evicted_counts.append(event.metadata["num_chunks"]),
    )

    metadata = {"l1_tag": "dram", "keys": [_K0]}
    ctx.event_bus.publish(Event(EventType.L1_WRITE_FINISHED, metadata=metadata))
    ctx.event_bus.publish(Event(EventType.L1_KEYS_EVICTED, metadata=metadata))
    ctx.event_bus.stop()  # not started: drains the queue on this thread
    module.close()

    matched = module._token_range_matcher.match_sub_sequence(tokens)
    assert bool(matched) is still_matched
    assert evicted_counts == ([] if still_matched else [1])


def test_blend_store_guards_fingerprint_enqueue_against_closing_entry(
    monkeypatch,
) -> None:
    """BlendModule.store holds running_transfer across store_with_chunk_mask and
    stream callback submission:
    1) an already-closed entry skips unordered _fingerprint_queue fallback and
       leaves _pending_fp_hashes clean;
    2) a concurrent entry.close() starting while store_with_chunk_mask runs (even
       after unregister clears get_and_touch_context_entry) stays blocked until
       CB_FINGERPRINTS is submitted on cupy_stream in stream order."""
    from lmcache.v1.common.token_hasher import TokenHasher
    from lmcache.v1.multiprocess.modules.blend import store as blend_store_mod
    from lmcache.v1.multiprocess.modules.lmcache_driven_transfer import ContextEntry

    # Case 1: closed entry neither submits to stream nor falls back unordered.
    eng = _store_hook_engine([True])
    cache_ctx = MagicMock()
    cache_ctx.cupy_stream = object()
    entry = ContextEntry(cache_ctx, "m", 1, TokenHasher(256))
    entry.close()
    eng._transfer_module.get_and_touch_context_entry.return_value = entry
    submitted: list[object] = []
    monkeypatch.setattr(
        blend_store_mod,
        "submit_callback_to_stream",
        lambda s, kind, job: submitted.append((s, kind, job)),
    )
    eng.store(
        _store_hook_key(1), instance_id=1, gpu_block_ids=[[0]], event_ipc_handle=b""
    )
    assert submitted == []
    assert eng._fingerprint_queue.empty()
    assert eng._pending_fp_hashes == set()

    # Case 2: concurrent entry.close() initiated during store_with_chunk_mask
    # (simulating unregister + close before BlendModule.store enqueues
    # fingerprints) stays blocked until stream submission completes, preserving
    # stream ordering with no unordered _fingerprint_queue fallback.
    eng2 = _store_hook_engine([True])
    cache_ctx2 = MagicMock()
    cache_ctx2.cupy_stream = object()
    entry2 = ContextEntry(cache_ctx2, "m", 1, TokenHasher(256))
    eng2._transfer_module.get_and_touch_context_entry.return_value = entry2
    close_started = threading.Event()
    submit_entered, proceed_submit = threading.Event(), threading.Event()
    events: list[str] = []
    cache_ctx2.close.side_effect = lambda: events.append("close")
    closer_holder: list[threading.Thread] = []

    def fake_store_with_chunk_mask(*args, **kwargs):
        events.append("store_start")
        with entry2.running_transfer() as inner_admitted:
            assert inner_admitted
            # Simulate unregister + entry.close() racing right before
            # store_with_chunk_mask returns.
            eng2._transfer_module.get_and_touch_context_entry.return_value = None

            def run_close():
                close_started.set()
                entry2.close()

            closer = threading.Thread(target=run_close)
            closer_holder.append(closer)
            closer.start()
            assert close_started.wait(5)
            # Wait until close() has marked entry2._closed = True.
            deadline = time.monotonic() + 5.0
            while not entry2._closed and time.monotonic() < deadline:
                time.sleep(0.005)
            assert entry2._closed
        events.append("store_end")
        return b"evt", True, [True]

    eng2._transfer_module.store_with_chunk_mask.side_effect = fake_store_with_chunk_mask

    def slow_submit(s, kind, job):
        assert s is cache_ctx2.cupy_stream
        events.append("submit_start")
        submit_entered.set()
        assert proceed_submit.wait(5)
        events.append("submit_end")

    monkeypatch.setattr(blend_store_mod, "submit_callback_to_stream", slow_submit)
    worker = threading.Thread(
        target=lambda: eng2.store(
            _store_hook_key(1),
            instance_id=1,
            gpu_block_ids=[[0]],
            event_ipc_handle=b"",
        )
    )
    worker.start()
    assert submit_entered.wait(5)
    assert len(closer_holder) == 1
    closer_holder[0].join(0.2)
    assert closer_holder[0].is_alive()
    proceed_submit.set()
    worker.join(5)
    closer_holder[0].join(5)
    assert eng2._fingerprint_queue.empty()
    assert events == ["store_start", "store_end", "submit_start", "submit_end", "close"]
