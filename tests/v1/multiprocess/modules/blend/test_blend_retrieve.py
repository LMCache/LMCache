# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the blend retrieve planner (native flat-plan fast path):
invariant-spec caching and re-stamping, work-table encoding, double-buffered
wave slotting, and the fallback gates (non-lazy objects, compressed groups).

Moved from test_blend_load_store_opts.py in the blend package split."""

# Standard
from collections import Counter
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import time

# Third Party
import pytest
import torch

# First Party
from lmcache import device_ops  # noqa: F401
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.common.token_codec import pack_token_ids
from lmcache.v1.distributed import config as cfg
from lmcache.v1.distributed.api import (
    L1ManagerId,
    MemoryLayoutDesc,
    ShardReplicationDesc,
    ipc_key_to_object_keys,
)
from lmcache.v1.multiprocess import engine_context
from lmcache.v1.multiprocess.engine_context import LayoutDescRegistry
from lmcache.v1.multiprocess.modules.blend import retrieve as retrieve_mod
from lmcache.v1.multiprocess.modules.blend.module import BlendModule
from lmcache.v1.multiprocess.modules.blend.rope import _CBRopeState
import lmcache.lmcache_native as lmcache_native

# ---------------------------------------------------------------------------
# Retrieve: native plan builder (execute_cb_retrieve_plan fast path)
# ---------------------------------------------------------------------------


def _native_retrieve_plan_available() -> bool:
    """Return whether the C++ native retrieve-plan interfaces are available."""

    return retrieve_mod._HAS_NATIVE_RETRIEVE_PLAN and hasattr(device_ops, "CBGroupSpec")


native_retrieve_plan_required = pytest.mark.skipif(
    not _native_retrieve_plan_available(),
    reason="requires the native blend retrieve-plan C++ support",
)


def _build_plan_engine_and_context(
    num_groups: int = 2,
    max_batch: int = 2,
    spc: int = 4,
    num_layers: int = 2,
    head_size: int = 8,
    n_heads: int = 2,
):
    """Engine with the real ``_build_cb_retrieve_plan_flat`` bound, a fake GPU
    context with real CPU tensors, and a real ``_CBRopeState``. Kernel
    groups are plain (non-fused) K/V, so hidden_dim = n_heads * head_size."""
    # Standard
    import weakref

    # Third Party
    import torch

    eng = MagicMock(spec=BlendModule)
    for name in (
        "_build_cb_retrieve_plan_flat",
        "_resolve_cb_plan_invariants",
        "_cb_slot_buffers",
        "_cb_staged_groups",
    ):
        setattr(eng, name, getattr(BlendModule, name).__get__(eng))
    eng._cb_plan_invariants = weakref.WeakKeyDictionary()
    eng._cb_slot_staging = weakref.WeakKeyDictionary()
    eng._cb_plan_done_events = weakref.WeakKeyDictionary()

    # First Party
    from lmcache.v1.common.attn_window import AttnWindowDesc
    from lmcache.v1.common.kv_layer_groups import ObjectGroupInfo

    hidden_dim = n_heads * head_size
    gpu_context = MagicMock()
    gpu_context.device = torch.device("cpu")
    # Legacy fused layout: one object group holding every kernel group.
    gpu_context.kv_layer_groups_manager.get_attn_desc.return_value = AttnWindowDesc(
        num_chunks_in_sw=[-1]
    )
    gpu_context.kv_layer_groups_manager.object_groups = [
        ObjectGroupInfo(kernel_group_indices=list(range(num_groups)))
    ]
    gpu_context.kv_layer_groups_manager.num_kernel_groups = num_groups
    gpu_context.kv_layer_groups_manager.kernel_groups = [
        SimpleNamespace(
            tokens_per_block=4,
            slots_per_block=4,
            engine_group_idx=0,
            engine_kv_format=lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS,
            shape_desc=SimpleNamespace(nb=100),
        )
        for _ in range(num_groups)
    ]
    kv_buffers = {
        (slot, group): torch.zeros(2, num_layers, spc, hidden_dim)
        for slot in range(max_batch)
        for group in range(num_groups)
    }
    gpu_context.get_temp_kernel_group_buffer.side_effect = lambda s, g: kv_buffers[
        (s, g)
    ]
    ptr_tensors = [torch.zeros(num_layers, dtype=torch.long) for _ in range(num_groups)]
    gpu_context.get_kernel_group_kv_pointers.side_effect = lambda g: ptr_tensors[g]
    gpu_context.get_engine_kv_format.side_effect = lambda g: (
        lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS
    )
    # One object group; each chunk memory object fills one flat slot.
    obj_bytes = sum(kv_buffers[(0, g)].numel() * 4 for g in range(num_groups))
    obj_buffers = [torch.zeros(obj_bytes, dtype=torch.uint8) for _ in range(max_batch)]
    gpu_context.get_temp_object_group_buffer.side_effect = lambda s, og: obj_buffers[s]

    rope_state = _CBRopeState(
        head_size=head_size,
        is_neox_style=True,
        cos_sin_caches=[torch.zeros(64, head_size)],
        group_to_cache=[],
    )
    return eng, gpu_context, rope_state, obj_bytes


def _lazy_memory_obj(obj_bytes: int, address: int):
    """MemoryObj stand-in that passes the lazy-allocator gate and
    build_staging_copies' size/pointer checks."""
    # Third Party
    import torch

    # First Party
    from lmcache.v1.server_common.memory.allocators.lazy_memory_allocator import (
        LazyMemoryAllocator,
    )

    obj = MagicMock()
    obj.parent.return_value = MagicMock(spec=LazyMemoryAllocator)
    obj.raw_tensor = torch.zeros(obj_bytes, dtype=torch.uint8)
    obj.get_size.return_value = obj_bytes
    obj.data_ptr = obj.raw_tensor.data_ptr()
    obj.meta.address = address
    return obj


@native_retrieve_plan_required
def test_native_plan_specs_stamped_and_cached():
    """3 chunks, max_batch=2: per-group slot-mapping rows staged into the
    persistent device buffer and stamped into the cached invariant specs; a
    second build for the same context reuses the same spec objects (and the
    same staging buffer) and re-stamps them."""
    # Third Party
    import numpy as np

    eng, gpu_context, rope_state, obj_bytes = _build_plan_engine_and_context()

    def pair(cur_st, cur_ed, old_st):
        return (
            SimpleNamespace(cur_st=cur_st, cur_ed=cur_ed, old_st=old_st),
            (_lazy_memory_obj(obj_bytes, address=cur_st * 1000),),
        )

    # Chunks 0/1 shifted (old != cur), chunk 2 prefix (old == cur).
    runs = [[pair(0, 4, 100), pair(4, 8, 104), pair(8, 12, 8)]]
    cpu_block_tables = [
        (np.array([10, 11, 12], dtype=np.int64), 4, 4),
        (np.array([20, 21, 22], dtype=np.int64), 4, 4),
    ]

    plan = eng._build_cb_retrieve_plan_flat(
        gpu_context, rope_state, cpu_block_tables, runs, max_batch=2
    )
    assert plan is not None
    group_specs, (_staging, _ropes, _scatters, step_offsets), keepalive = plan

    assert len(group_specs) == 2
    # keepalive: the persistent (num_groups, cap) device staging buffer.
    assert len(keepalive) == 1
    dev = keepalive[0]
    assert dev[0, :12].tolist() == [40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51]
    assert dev[1, :12].tolist() == [80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91]
    # Each cached spec is stamped with its row of the staging buffer.
    assert group_specs[0].slot_mapping_base == dev[0].data_ptr()
    assert group_specs[0].slot_mapping_capacity == 12
    assert group_specs[1].slot_mapping_base == dev[1].data_ptr()
    # Wave split: max_batch=2 -> double-buffered waves of 1 chunk each -> 3 steps.
    assert step_offsets.shape[0] == 3

    # Second build for the same context reuses the cached invariant specs
    # (same objects) and the same staging buffer, re-stamped per request.
    def pair2(cur_st, cur_ed, old_st):
        return (
            SimpleNamespace(cur_st=cur_st, cur_ed=cur_ed, old_st=old_st),
            (_lazy_memory_obj(obj_bytes, address=cur_st * 1000),),
        )

    plan2 = eng._build_cb_retrieve_plan_flat(
        gpu_context,
        rope_state,
        cpu_block_tables,
        [[pair2(4, 8, 200)]],
        max_batch=2,
    )
    assert plan2 is not None
    group_specs2, _, keepalive2 = plan2
    assert group_specs2[0] is group_specs[0]  # cached, not rebuilt
    assert keepalive2[0] is dev  # staging buffer reused, not reallocated
    assert group_specs2[0].slot_mapping_base == keepalive2[0][0].data_ptr()
    assert group_specs2[0].slot_mapping_capacity == 4
    # pos 4..8 -> block 11 -> slots 44..47 for group 0.
    assert keepalive2[0][0, :4].tolist() == [44, 45, 46, 47]


def test_plan_spec_rotates_a_packed_record_through_its_bf16_view(monkeypatch):
    """``fp8_ds_mla``: the latent rotates in bf16 units and scatters in bytes;
    the index row is only copied."""
    # Third Party
    import torch

    eng, gpu_context, rope_state, _ = _build_plan_engine_and_context(head_size=64)
    buffers = [torch.zeros(1, 2, 4, w, dtype=torch.uint8) for w in (656, 132)]
    gpu_context.get_temp_kernel_group_buffer.side_effect = lambda s, g: buffers[g]
    rope_state.group_rot = [(264, 64, 15)]
    rope_state.group_head_size = [656]
    monkeypatch.setattr(
        retrieve_mod,
        "device_ops",
        SimpleNamespace(CBGroupSpec=lambda **kw: SimpleNamespace(**kw)),
    )

    resolved = eng._resolve_cb_plan_invariants(gpu_context, rope_state, 2)

    assert resolved is not None
    latent, index = resolved[0]
    assert (latent.hidden_elems, latent.element_size) == (656, 1)
    assert latent.key_scalar_type == 15
    assert (latent.rope_num_kv_heads, latent.rope_head_stride) == (1, 328)
    assert (latent.rope_base_offset, latent.rot_dim) == (528, 64)
    assert latent.cos_sin_cache != 0
    assert index.cos_sin_cache == 0


@native_retrieve_plan_required
def test_flat_plan_tables_encode_every_work_item():
    """The flat tables encode one staging row per chunk (dest = its wave
    slot's buffer), rope rows only for shifted chunks x groups, scatter rows
    for all chunks x groups with cumulative token offsets, and monotone
    per-step CSR offsets."""
    # Third Party
    import numpy as np

    eng, gpu_context, rope_state, obj_bytes = _build_plan_engine_and_context()

    def pair(cur_st, cur_ed, old_st):
        return (
            SimpleNamespace(cur_st=cur_st, cur_ed=cur_ed, old_st=old_st),
            (_lazy_memory_obj(obj_bytes, address=cur_st * 1000),),
        )

    # Chunks 0/1 shifted, chunk 2 prefix (old == cur).
    runs = [[pair(0, 4, 100), pair(4, 8, 104), pair(8, 12, 8)]]
    cpu_block_tables = [
        (np.array([10, 11, 12], dtype=np.int64), 4, 4),
        (np.array([20, 21, 22], dtype=np.int64), 4, 4),
    ]

    plan = eng._build_cb_retrieve_plan_flat(
        gpu_context, rope_state, cpu_block_tables, runs, max_batch=2
    )
    assert plan is not None
    _specs, (staging, ropes, scatters, step_offsets), _keep = plan

    # 3 chunks -> 3 staging rows; wave=1 alternates slots 0,1,0. The
    # destinations live in the retrieve-owned private pool (NOT the shared
    # temp buffers), so assert the alternation contract on the pointers:
    # rows 0 and 2 share slot 0's buffer, row 1 uses a distinct one.
    assert staging.shape == (3, 4)
    dests = staging[:, 0].tolist()
    assert dests[0] == dests[2]
    assert dests[1] != dests[0]
    shared_ptr = gpu_context.get_temp_object_group_buffer(0, 0).data_ptr()
    assert shared_ptr not in dests, "staging must not target the shared pool"
    # Rope rows: 2 shifted chunks x 2 groups.
    assert ropes.shape == (4, 4)
    assert sorted(set(ropes[:, 2].tolist())) == [100, 104]  # old_st values
    # Scatter rows: 3 chunks x 2 groups, token offsets 0,4,8 repeated per group.
    assert scatters.shape == (6, 4)
    assert scatters[:, 2].tolist() == [0, 0, 4, 4, 8, 8]
    assert scatters[:, 3].tolist() == [4] * 6
    # Step CSR: 3 steps of 1 chunk; scatter ends = chunks x groups.
    assert step_offsets.shape == (3, 3)
    assert step_offsets[:, 0].tolist() == [1, 2, 3]
    assert step_offsets[:, 2].tolist() == [2, 4, 6]
    assert bool(np.all(np.diff(step_offsets[:, 1]) >= 0))


@native_retrieve_plan_required
def test_flat_plan_emits_no_rope_rows_for_a_nope_model():
    """A NoPE model (zero cos/sin caches) needs no re-RoPE for shifted
    matches, so the plan must emit no rope rows: the table unpack runs under
    the GIL and the executor would walk entries that cannot change a value.
    """
    # Third Party
    import numpy as np

    eng, gpu_context, rope_state, obj_bytes = _build_plan_engine_and_context()

    def pair(cur_st, cur_ed, old_st):
        return (
            SimpleNamespace(cur_st=cur_st, cur_ed=cur_ed, old_st=old_st),
            (_lazy_memory_obj(obj_bytes, address=cur_st * 1000),),
        )

    # Every chunk shifted (old != cur) — the worst case for rope rows.
    runs = [[pair(0, 4, 100), pair(4, 8, 104), pair(8, 12, 108)]]
    cpu_block_tables = [
        (np.array([10, 11, 12], dtype=np.int64), 4, 4),
        (np.array([20, 21, 22], dtype=np.int64), 4, 4),
    ]

    with_rope = eng._build_cb_retrieve_plan_flat(
        gpu_context, rope_state, cpu_block_tables, runs, max_batch=2
    )
    assert with_rope is not None
    _, (_, ropes_r, scatters_r, offsets_r), _ = with_rope
    assert ropes_r.shape[0] == 6  # 3 shifted chunks x 2 groups

    rope_state.cos_sin_caches = []  # NoPE
    nope = eng._build_cb_retrieve_plan_flat(
        gpu_context, rope_state, cpu_block_tables, runs, max_batch=2
    )
    assert nope is not None
    _, (staging_n, ropes_n, scatters_n, offsets_n), _ = nope

    assert ropes_n.shape[0] == 0, "NoPE must emit no rope rows"
    assert (offsets_n[:, 1] == 0).all(), "rope CSR offsets must stay at zero"
    # The actual data movement is untouched: same staging and scatter tables.
    assert np.array_equal(scatters_n, scatters_r)
    assert offsets_n.shape == offsets_r.shape
    assert np.array_equal(offsets_n[:, 0], offsets_r[:, 0])
    assert np.array_equal(offsets_n[:, 2], offsets_r[:, 2])
    assert staging_n.shape[0] == 3


@native_retrieve_plan_required
def test_flat_tables_alternate_disjoint_slot_halves():
    """Same double-buffer contract, asserted on the flat-table encoding."""
    # Third Party
    import numpy as np

    eng, gpu_context, rope_state, obj_bytes = _build_plan_engine_and_context(
        max_batch=4
    )
    runs = [
        [
            (
                SimpleNamespace(cur_st=i * 4, cur_ed=i * 4 + 4, old_st=i * 4 + 100),
                (_lazy_memory_obj(obj_bytes, address=i * 4),),
            )
            for i in range(6)
        ]
    ]
    cpu_block_tables = [
        (np.arange(12, dtype=np.int64), 4, 4),
        (np.arange(12, dtype=np.int64) + 100, 4, 4),
    ]
    plan = eng._build_cb_retrieve_plan_flat(
        gpu_context, rope_state, cpu_block_tables, runs, max_batch=4
    )
    assert plan is not None
    _specs, (_staging, _ropes, scatters, step_offsets), _keep = plan

    prev_slots: set[int] | None = None
    c0 = 0
    for c1 in step_offsets[:, 2].tolist():
        slots = set(np.asarray(scatters[c0:c1, 1]).tolist())
        assert slots <= {0, 1} or slots <= {2, 3}, "step must stay in one half"
        if prev_slots is not None:
            assert not (slots & prev_slots)
        prev_slots = slots
        c0 = c1


@native_retrieve_plan_required
def test_flat_plan_stages_a_repeated_chunk_from_host_once():
    """Copies of a stored chunk are grouped into one step: the first stages
    from host, the others are D2D rows (host_offset -1) from its slot, and
    every copy still ropes and scatters at its own position."""
    # Third Party
    import numpy as np

    eng, gpu_context, rope_state, obj_bytes = _build_plan_engine_and_context(
        max_batch=8
    )
    a, b, c = (_lazy_memory_obj(obj_bytes, address=x) for x in (1000, 2000, 3000))

    def pair(cur_st, old_st, obj):
        r = SimpleNamespace(cur_st=cur_st, cur_ed=cur_st + 4, old_st=old_st)
        return (r, (obj,))

    # A document (a, b) at two positions, then c.
    runs = [
        [pair(0, 100, a), pair(4, 104, b)],
        [pair(12, 100, a), pair(16, 104, b), pair(20, 200, c)],
    ]
    cpu_block_tables = [
        (np.arange(8, dtype=np.int64), 4, 4),
        (np.arange(8, dtype=np.int64) + 100, 4, 4),
    ]
    plan = eng._build_cb_retrieve_plan_flat(
        gpu_context, rope_state, cpu_block_tables, runs, max_batch=8
    )
    assert plan is not None
    _specs, (staging, ropes, scatters, step_offsets), _keep = plan

    # Wave 4: a, a, b, b in step 0 (across both runs), c in step 1.
    assert step_offsets[:, 0].tolist() == [4, 5]
    assert staging[:, 3].tolist() == [1000, -1, 2000, -1, 3000]
    assert staging[1, 1] == staging[0, 0] and staging[3, 1] == staging[2, 0]
    assert staging[0, 1] == a.data_ptr and staging[4, 1] == c.data_ptr
    # Each copy keeps its own position and slot-mapping offset.
    g0 = scatters[:, 0] == 0
    assert scatters[g0][:, 2].tolist() == [0, 8, 4, 12, 16]
    assert ropes[ropes[:, 0] == 0][:, 3].tolist() == [0, 12, 4, 16, 20]
    assert len(set(staging[:, 0].tolist())) == 5


@native_retrieve_plan_required
def test_native_plan_falls_back_for_non_lazy_objects():
    """A non-lazy-allocator memory object disables the native plan."""
    # Third Party
    import numpy as np

    eng, gpu_context, rope_state, obj_bytes = _build_plan_engine_and_context()
    obj = _lazy_memory_obj(obj_bytes, address=0)
    obj.parent.return_value = object()  # not a LazyMemoryAllocator
    runs = [[(SimpleNamespace(cur_st=0, cur_ed=4, old_st=100), (obj,))]]
    cpu_block_tables = [
        (np.array([10], dtype=np.int64), 4, 4),
        (np.array([20], dtype=np.int64), 4, 4),
    ]
    assert (
        eng._build_cb_retrieve_plan_flat(
            gpu_context, rope_state, cpu_block_tables, runs, max_batch=2
        )
        is None
    )


@native_retrieve_plan_required
def test_native_plan_compressed_group_slot_math():
    """A ratio-2 group scatters half as many slots per chunk at s = token // 2 and
    declares pos_stride 2; the uncompressed group next to it is unchanged."""
    # Third Party
    import numpy as np

    eng, gpu_context, rope_state, obj_bytes = _build_plan_engine_and_context()
    gpu_context.kv_layer_groups_manager.kernel_groups[1].slots_per_block = 2

    def pair(cur_st, cur_ed, old_st):
        return (
            SimpleNamespace(cur_st=cur_st, cur_ed=cur_ed, old_st=old_st),
            (_lazy_memory_obj(obj_bytes, address=cur_st * 1000),),
        )

    runs = [[pair(0, 4, 100), pair(4, 8, 104)]]
    cpu_block_tables = [
        (np.array([10, 11, 12], dtype=np.int64), 4, 4),
        (np.array([20, 21, 22], dtype=np.int64), 4, 2),
    ]
    plan = eng._build_cb_retrieve_plan_flat(
        gpu_context, rope_state, cpu_block_tables, runs, max_batch=2
    )
    assert plan is not None
    group_specs, (_staging, _ropes, scatters, _steps), keepalive = plan
    dev = keepalive[0]
    # Group 0: token slots 40..47. Group 1: slot positions 0..3 -> blocks
    # 20, 20, 21, 21 of 2 slots -> 40, 41, 42, 43.
    assert dev[0, :8].tolist() == [40, 41, 42, 43, 44, 45, 46, 47]
    assert dev[1, :4].tolist() == [40, 41, 42, 43]
    assert group_specs[0].slot_mapping_capacity == 8
    assert group_specs[1].slot_mapping_capacity == 4
    # block_size (slots) is not exposed by the binding; pos_stride is.
    assert group_specs[0].pos_stride == 1 and group_specs[1].pos_stride == 2
    # Scatter rows are chunk-major, group-minor: (offset, count) in SLOTS.
    assert scatters[:, 2].tolist() == [0, 0, 4, 2]
    assert scatters[:, 3].tolist() == [4, 2, 4, 2]


@native_retrieve_plan_required
def test_native_plan_declines_off_grid_match_for_compressed_group():
    """Bounds off the token/slot ratio have no slot-wise placement: plan declined."""
    # Third Party
    import numpy as np

    eng, gpu_context, rope_state, obj_bytes = _build_plan_engine_and_context()
    gpu_context.kv_layer_groups_manager.kernel_groups[1].slots_per_block = 2
    runs = [
        [
            (
                SimpleNamespace(cur_st=1, cur_ed=5, old_st=100),
                (_lazy_memory_obj(obj_bytes, address=0),),
            )
        ]
    ]
    cpu_block_tables = [
        (np.array([10, 11], dtype=np.int64), 4, 4),
        (np.array([20, 21], dtype=np.int64), 4, 2),
    ]
    assert (
        eng._build_cb_retrieve_plan_flat(
            gpu_context, rope_state, cpu_block_tables, runs, max_batch=2
        )
        is None
    )


def test_shift_align_from_registered_kernel_groups():
    """Shift grid = largest tokens-per-slot ratio of the model's registered groups."""
    # No spec: ``_transfer_module`` is an instance attribute of the module.
    eng = MagicMock()
    eng._cb_shift_align = BlendModule._cb_shift_align.__get__(eng)
    groups = [
        SimpleNamespace(tokens_per_block=64, slots_per_block=32),
        SimpleNamespace(tokens_per_block=64, slots_per_block=64),
    ]
    eng._transfer_module.context_entries_snapshot.return_value = {
        0: SimpleNamespace(
            model_name="dsv41",
            world_size=4,
            cache_context=SimpleNamespace(
                kv_layer_groups_manager=SimpleNamespace(kernel_groups=groups)
            ),
        )
    }
    assert eng._cb_shift_align(SimpleNamespace(model_name="dsv41", world_size=4)) == 2
    assert eng._cb_shift_align(SimpleNamespace(model_name="dsv41", world_size=8)) == 1
    assert eng._cb_shift_align(SimpleNamespace(model_name="llama", world_size=4)) == 1


def test_reason_table():
    """The RetrieveReason -> (scatter_ran, publish) table is a contract:
    scatter_ran=False is the only client-degrade outcome, and
    CB_RETRIEVE_NOOP publishes only when reuse was actually lost."""
    # First Party
    from lmcache.v1.multiprocess.modules.blend.retrieve import RetrieveReason

    expected = {
        "ok": (True, False),
        "already_applied": (True, False),
        "matches_beyond_alloc": (True, False),
        "matches_straddle_alloc": (False, True),
        "no_object_keys": (True, True),
    }
    actual = {r.value: (r.scatter_ran, r.publish) for r in RetrieveReason}
    assert actual == expected


# ---------------------------------------------------------------------------
# L2: obj_keys cache lifecycle
# ---------------------------------------------------------------------------


def _fake_obj_key(chunk_hash: bytes, worker_id: int) -> SimpleNamespace:
    return SimpleNamespace(chunk_hash=chunk_hash, worker_id=worker_id)


def test_obj_keys_cache_round_trip_tp1():
    """At world_size=1, retrieve can rebuild from the session stash exactly."""
    # First Party
    from lmcache.v1.multiprocess.session import Session

    session = Session(request_id="req-1", hasher=MagicMock())

    # Simulate what the lookup's classify stores.
    chunk_hashes = [b"h1", b"h2", b"h3"]
    obj_keys_per_chunk = {h: [_fake_obj_key(h, 0)] for h in chunk_hashes}
    session.extras[BlendModule.UNRETRIEVED_KEYS_EXTRA] = {
        "per_hash": obj_keys_per_chunk,
    }

    # Simulate retrieve consuming the stash (take-once).
    matches_sorted = [
        SimpleNamespace(hash=h, cur_st=i) for i, h in enumerate(chunk_hashes)
    ]
    stash = session.extras.pop(BlendModule.UNRETRIEVED_KEYS_EXTRA, None)
    cached = stash["per_hash"] if stash else None

    assert cached is not None
    assert all(r.hash in cached for r in matches_sorted)
    rebuilt = [k for r in matches_sorted for k in cached[r.hash]]
    assert len(rebuilt) == 3
    assert [k.chunk_hash for k in rebuilt] == chunk_hashes
    # Stash is now empty: a second take (the session destroy listener after
    # a successful retrieve) releases nothing twice.
    assert session.extras.pop(BlendModule.UNRETRIEVED_KEYS_EXTRA, None) is None


def test_obj_keys_cache_round_trip_tp_expanded():
    """world_size>1: cached entry per hash is a list of length world_size,
    rebuilt list is flat chunk-major."""
    # First Party
    from lmcache.v1.multiprocess.session import Session

    session = Session(request_id="req-tp", hasher=MagicMock())

    ws = 4
    chunk_hashes = [b"h1", b"h2"]
    per_hash = {h: [_fake_obj_key(h, w) for w in range(ws)] for h in chunk_hashes}
    session.extras[BlendModule.UNRETRIEVED_KEYS_EXTRA] = {
        "per_hash": per_hash,
    }

    matches_sorted = [
        SimpleNamespace(hash=h, cur_st=i) for i, h in enumerate(chunk_hashes)
    ]
    stash = session.extras.pop(BlendModule.UNRETRIEVED_KEYS_EXTRA, None)
    cached = stash["per_hash"] if stash else None
    assert cached is not None
    rebuilt = [k for r in matches_sorted for k in cached[r.hash]]
    # Length = 2 chunks × 4 workers.
    assert len(rebuilt) == 8
    # Chunk-major: first 4 entries are h1's workers 0..3, then h2's.
    assert [k.chunk_hash for k in rebuilt[:4]] == [b"h1"] * 4
    assert [k.worker_id for k in rebuilt[:4]] == [0, 1, 2, 3]
    assert [k.chunk_hash for k in rebuilt[4:]] == [b"h2"] * 4


def test_obj_keys_cache_miss_falls_back():
    """If the cache doesn't contain every match's hash, retrieve must
    fall back to recompute (handled in the engine; this test just pins
    the detection logic)."""
    cached = {b"h1": ["k1"]}
    matches = [SimpleNamespace(hash=b"h1"), SimpleNamespace(hash=b"h_missing")]
    all_present = all(r.hash in cached for r in matches)
    assert all_present is False


# ---------------------------------------------------------------------------
# L2: sparse-prefetch read-lock release after retrieve
# ---------------------------------------------------------------------------


def _release_match(i: int):
    # First Party
    from lmcache.v1.common.custom_types import CBMatchResult

    chunk = 256
    return CBMatchResult(
        old_st=i * chunk,
        old_ed=(i + 1) * chunk,
        cur_st=(i + 3) * chunk,
        cur_ed=(i + 4) * chunk,
        hash=bytes([i]) * 32,
    )


def _single_l1_module() -> MagicMock:
    """A bare mock ``self`` whose storage manager has one L1, so a release
    without prefetch owners goes to it."""
    module = MagicMock()
    module._ctx.storage_manager.describe_l1_memory.return_value = {
        L1ManagerId(0): MagicMock()
    }
    return module


def _release_applied(matches, applied, n_read, stream):
    """Call the helper unbound on a bare mock ``self``; return (n, keys, cb)."""

    keys = [f"k{i}g{g}" for i in range(len(matches)) for g in range(n_read)]
    with patch.object(retrieve_mod, "submit_callback_to_stream") as cb:
        n = BlendModule._release_applied_read_locks(
            _single_l1_module(), matches, applied, keys, n_read, stream
        )
    return n, keys, cb


def test_release_applied_read_locks_all_keys_on_retrieve_stream():
    """Every applied match releases its n_read keys, chunk-major, via a
    ``finish_read`` callback ordered on the retrieve stream."""
    stream = MagicMock(name="retrieve_cupy_stream")
    matches = [_release_match(i) for i in range(3)]
    n, keys, cb = _release_applied(matches, matches, 2, stream)

    assert n == 6
    cb.assert_called_once()
    got_stream, kind, payload = cb.call_args.args
    assert got_stream is stream
    assert kind == "finish_read"
    assert list(payload) == keys


def test_release_applied_read_locks_keeps_dropped_matches_locked():
    """Beyond-slot matches are retried on vLLM's full-alloc call: not released."""
    matches = [_release_match(i) for i in range(4)]
    applied = [matches[0], matches[2]]
    n, keys, cb = _release_applied(matches, applied, 1, MagicMock())

    assert n == 2
    assert list(cb.call_args.args[2]) == [keys[0], keys[2]]


def test_release_applied_read_locks_nothing_applied():
    n, _keys, cb = _release_applied([_release_match(0)], [], 1, MagicMock())

    assert n == 0
    cb.assert_not_called()


def test_release_applied_read_locks_selects_by_identity():
    """Equal-valued but distinct match objects: only the scattered one is
    released (mirrors how ``pairs`` is built in the retrieve)."""
    a, b = _release_match(0), _release_match(0)
    n, keys, cb = _release_applied([a, b], [b], 1, MagicMock())

    assert n == 1
    assert list(cb.call_args.args[2]) == [keys[1]]


def test_release_applied_read_locks_releases_a_shared_key_once():
    """Matches of a repeated chunk share keys: each is released once, and only
    after every match reading it was applied."""
    a, b, c = _release_match(0), _release_match(1), _release_match(0)
    keys = ["k0", "k1", "k0"]
    release = BlendModule._release_applied_read_locks
    with patch.object(retrieve_mod, "submit_callback_to_stream") as cb:
        assert release(_single_l1_module(), [a, b, c], [a, b, c], keys, 1, None) == 2
        assert list(cb.call_args.args[2]) == ["k0", "k1"]
        assert release(_single_l1_module(), [a, b, c], [a, b], keys, 1, None) == 1
        assert list(cb.call_args.args[2]) == ["k1"]


def test_release_applied_read_locks_passes_the_prefetch_owners():
    """With prefetch owners, the release names them so each key is released in
    the L1 that holds its read lock."""
    a, b = _release_match(0), _release_match(1)
    owners = {"k0": 1, "k1": 2}
    with patch.object(retrieve_mod, "submit_callback_to_stream") as cb:
        released = BlendModule._release_applied_read_locks(
            MagicMock(), [a, b], [a], ["k0", "k1"], 1, None, owners
        )
    assert released == 1
    assert cb.call_args.args[2] == {"k0": 1}


@pytest.mark.parametrize("unregister", [False, True])
def test_prefix_lookup_keeps_selected_engine(unregister: bool) -> None:
    """Unregistering A after selection must not lose its cached prefix."""
    memory = cfg.L1MemoryManagerConfig(16 << 20, use_lazy=False, shm_name="")
    l1 = cfg.L1ManagerConfig(memory)
    config = cfg.StorageManagerConfig(l1, cfg.EvictionConfig("LRU"))
    with (
        closing(engine_context.MPCacheServerContext(config, chunk_size=4)) as ctx,
        closing(BlendModule(ctx, MagicMock())) as blend,
    ):
        registry = ctx.layout_desc_registry
        layout = MemoryLayoutDesc([torch.Size([2, 4, 8, 16])], [torch.bfloat16])
        other = MemoryLayoutDesc([torch.Size([2, 4, 4, 16])], [torch.bfloat16])
        registry.register("m", 1, layout, 4, "blake3", engine_id="a")
        registry.register("m", 1, other, 4, "blake3", engine_id="b")

        key = IPCCacheServerKey.from_token_ids("m", 1, None, range(8), 0, 8, "req")
        hashes = ctx.default_token_hasher.compute_packed_chunk_hashes(key.token_bytes)
        keys = ipc_key_to_object_keys(key, hashes, [0], ShardReplicationDesc())[0]
        reserved, owners = ctx.storage_manager.reserve_write(keys, layout)
        assert len(reserved) == 2
        ctx.storage_manager.finish_write(keys, owners)

        resolve = registry.get_registration

        def capture(
            model_name: str, world_size: int, engine_id: str | None = None
        ) -> engine_context.LayoutDescEntry | None:
            entry = resolve(model_name, world_size, engine_id)
            if unregister and engine_id == "a":
                registry.unregister("m", 1, "a")
            return entry

        with patch.object(registry, "get_registration", capture):
            deadline = time.monotonic() + 5
            while (result := blend.cb_unified_lookup(key, 1, engine_id="a")) is None:
                assert time.monotonic() < deadline
                time.sleep(0.001)
        assert result.prefix_coverage_tokens == 8
        assert (registry.get_by_engine_id("a") is None) == unregister


# ---------------------------------------------------------------------------
# L2: sparse-prefetch read-lock release when the request never retrieves
# ---------------------------------------------------------------------------
#
# The unified lookup read-locks every found chunk's object keys and stashes
# them on the session (``Session.extras``) for the retrieve. A client that
# drops all its matches -- e.g. every match falls inside vLLM's local prefix
# cache coverage -- never sends ``CB_RETRIEVE_PRE_COMPUTED``, and before this
# fix nothing released those locks: the retrieve's orphan sweep never ran, and
# ``free_lookup_locks`` covers only the prefix leg's lock model. The chunks
# stayed pinned in L1 for the server's lifetime, with counts stacking on every
# repeat lookup.
#
# The fix: ``BlendModule`` registers a ``SessionManager`` destroy listener that
# releases whatever the request never consumed -- covering END_SESSION removal
# at request end and the TTL reaper for clients that died without one.
#
# Unlike the mocked sections above, these drive the real ``BlendModule``,
# ``BlendTokenRangeMatcher``, ``SessionManager`` and key expansion; only the
# storage manager is a lock-counting fake, so the assertions are on actual
# lock accounting.

_UNRETRIEVED_CHUNK = 256
_UNRETRIEVED_N_CHUNKS = 4
# A TTL no test can reach, so only the explicit ttl=0.0 case reaps.
_UNRETRIEVED_TTL_NEVER = 3600.0


class _LockCountingStorageManager:
    """Counts read locks per key: the sparse prefetch locks every submitted
    key; ``finish_read`` is the only release. Over-release raises.
    """

    def __init__(self) -> None:
        self.locks: dict = {}

    def submit_prefetch_task(self, spec, external_request_id=None):
        if spec.fetching_policy == "whole_chunk":
            for row in spec.key_groups:
                for key in row.keys:
                    self.locks[key] = self.locks.get(key, 0) + row.num_kv_readers
        handle = MagicMock()
        handle.key_groups = list(spec.key_groups)
        handle.total_requested_keys = 0
        return handle

    def query_prefetch_status(self, handle):
        # Every submitted key is found and was loaded from L2: one all-set
        # bitmap per row.
        # First Party
        from lmcache.lmcache_native import Bitmap
        from lmcache.v1.distributed.api import PrefetchResult

        def rows():
            return [Bitmap(len(row.keys), len(row.keys)) for row in handle.key_groups]

        return PrefetchResult(
            hit_cells=rows(),
            l1_hit_cells=[Bitmap(len(row.keys)) for row in handle.key_groups],
            l2_hit_cells=rows(),
        )

    def finish_read(self, keys, read_locks: int = 1, l1_owners=None) -> None:
        for key in keys:
            held = self.locks.get(key, 0)
            if held < read_locks:
                raise AssertionError(f"over-release on {key}")
            if held == read_locks:
                del self.locks[key]
            else:
                self.locks[key] = held - read_locks

    def outstanding(self) -> int:
        return sum(self.locks.values())


def _unretrieved_ctx(
    storage_manager: _LockCountingStorageManager,
    ttl: float = _UNRETRIEVED_TTL_NEVER,
) -> MagicMock:
    """Mock server context with a REAL SessionManager (no cleanup thread)."""
    # First Party
    from lmcache.v1.multiprocess.session import SessionManager

    ctx = MagicMock()
    ctx.default_chunk_size = _UNRETRIEVED_CHUNK
    ctx.storage_manager = storage_manager
    ctx.event_bus.has_subscribers.return_value = False
    # Prefix leg: no full chunk hashes -> handle None -> 0 coverage.
    ctx.default_token_hasher.compute_packed_chunk_hashes.return_value = []
    ctx.layout_desc_registry = LayoutDescRegistry()
    ctx.session_manager = SessionManager(
        hasher=MagicMock(), ttl=ttl, cleanup_interval=None
    )
    return ctx


def _unretrieved_blend(ctx: MagicMock):
    """The real BlendModule under the mocked context."""

    return BlendModule(ctx, lmcache_driven_transfer=MagicMock())


def _run_unretrieved_lookup(
    blend, request_id: str, tp_replicas: int = 1, engine_id: str | None = None
):
    """Register ``_UNRETRIEVED_N_CHUNKS`` fingerprints and run a lookup that
    finds them all shifted (prefix coverage 0), i.e. the sparse leg locks
    every chunk once per rank sharing it (``tp_replicas``). Returns the
    lookup key."""
    key, _ = _run_unretrieved_lookup_with_result(
        blend, request_id, tp_replicas, engine_id
    )
    return key


def _run_unretrieved_lookup_with_result(
    blend, request_id: str, tp_replicas: int = 1, engine_id: str | None = None
):
    """``_run_unretrieved_lookup`` that also returns the lookup result."""
    # First Party
    from lmcache.v1.common.custom_types import IPCCacheServerKey

    blend._ctx.layout_desc_registry.register(
        "m",
        tp_replicas,
        MemoryLayoutDesc([], []),
        _UNRETRIEVED_CHUNK,
        "blake3",
        shard_replication_desc=ShardReplicationDesc(group_tp_replicas=(tp_replicas,)),
        engine_id=engine_id,
    )

    n_tokens = _UNRETRIEVED_N_CHUNKS * _UNRETRIEVED_CHUNK
    stored_tokens = list(range(1000, 1000 + n_tokens))
    token_hashes = [
        f"{request_id}-hash{i}".encode() for i in range(_UNRETRIEVED_N_CHUNKS)
    ]
    indexed = blend._token_range_matcher.on_new_token_hashes(
        stored_tokens, token_hashes, position_offset=0
    )
    assert indexed == _UNRETRIEVED_N_CHUNKS

    query = list(range(50_000, 50_128)) + stored_tokens
    key = IPCCacheServerKey(
        model_name="m",
        world_size=tp_replicas,
        worker_id=None,
        token_bytes=pack_token_ids(query),
        start=0,
        end=len(query),
        request_id=request_id,
    )
    result = blend.cb_unified_lookup(key, tp_size=tp_replicas, engine_id=engine_id)
    assert result is not None
    assert result.prefix_coverage_tokens == 0
    assert len(result.non_prefix_segments) == _UNRETRIEVED_N_CHUNKS
    return key, result


def test_session_end_releases_unretrieved_sparse_locks():
    """The leak scenario: lookup locks N chunks, the client never retrieves
    (all matches shadowed by its local prefix cache), the request ends.
    END_SESSION's session removal must release every sparse read lock."""
    storage = _LockCountingStorageManager()
    ctx = _unretrieved_ctx(storage)
    blend = _unretrieved_blend(ctx)

    _run_unretrieved_lookup(blend, "req-shadowed")
    assert storage.outstanding() == _UNRETRIEVED_N_CHUNKS

    # No retrieve. Request ends: END_SESSION removes the session.
    ctx.session_manager.remove("req-shadowed")
    assert storage.outstanding() == 0


def test_session_end_releases_whole_reservation_mla():
    """An MLA-style lookup (8 ranks share each object) reserves 8 locks per
    key; the destroy listener must release the whole reservation, not 1 per
    key."""
    storage = _LockCountingStorageManager()
    ctx = _unretrieved_ctx(storage)
    blend = _unretrieved_blend(ctx)

    registry = ctx.layout_desc_registry
    registry.register("m", 8, MemoryLayoutDesc([], []), 256, "blake3", engine_id="b")
    key = _run_unretrieved_lookup(blend, "req-mla", tp_replicas=8, engine_id="a")
    assert storage.outstanding() == _UNRETRIEVED_N_CHUNKS * 8

    # A disappeared. Retrieve must not consume its locks using B's layout.
    registry.unregister("m", 8, "a")
    _, gpu_context, rope, _ = _build_plan_engine_and_context(num_groups=1)
    entry = blend._transfer_module.get_and_touch_context_entry.return_value
    entry.cache_context, entry.engine_id = gpu_context, "a"
    blend._cb_rope_state[1] = rope
    with pytest.raises(ValueError, match="No KV cache registered for model 'm'"):
        blend.cb_retrieve_pre_computed(replace(key, worker_id=0), [], [[]], 1, b"")

    ctx.session_manager.remove("req-mla")
    assert storage.outstanding() == 0


def test_repeat_lookup_releases_superseded_stash():
    """A second lookup for the same request (e.g. re-issued after a
    preemption) replaces the stash; the superseded reservation must be
    released at overwrite, and the live one at session end."""
    storage = _LockCountingStorageManager()
    ctx = _unretrieved_ctx(storage)
    blend = _unretrieved_blend(ctx)

    key = _run_unretrieved_lookup(blend, "req-repeat", tp_replicas=2)
    assert storage.outstanding() == _UNRETRIEVED_N_CHUNKS * 2

    # Repeat lookup: a fresh reservation is taken and the previous stash's
    # reservation is released at overwrite — never both held.
    result = blend.cb_unified_lookup(key, tp_size=1)
    assert result is not None
    assert storage.outstanding() == _UNRETRIEVED_N_CHUNKS * 2

    ctx.session_manager.remove("req-repeat")
    assert storage.outstanding() == 0


def test_retrieve_take_prevents_double_release_at_session_end():
    """A consumed stash releases nothing at session end: the retrieve's
    take empties it, so the destroy listener is a no-op (the counting fake
    raises on any over-release)."""

    storage = _LockCountingStorageManager()
    ctx = _unretrieved_ctx(storage)
    blend = _unretrieved_blend(ctx)

    _run_unretrieved_lookup(blend, "req-retrieved")

    # Emulate the retrieve's consumption + release of the taken keys.
    session = ctx.session_manager.get("req-retrieved")
    assert session is not None
    stash = session.extras.pop(BlendModule.UNRETRIEVED_KEYS_EXTRA, None)
    assert stash is not None and len(stash["per_hash"]) == _UNRETRIEVED_N_CHUNKS
    storage.finish_read(
        [key for keys in stash["per_hash"].values() for key in keys], read_locks=1
    )
    assert storage.outstanding() == 0

    # Session end must not release again.
    ctx.session_manager.remove("req-retrieved")
    assert storage.outstanding() == 0


def test_ttl_cleanup_releases_unretrieved_sparse_locks():
    """A session reaped by TTL cleanup (client died without END_SESSION)
    releases its unretrieved locks through the same destroy listener."""
    storage = _LockCountingStorageManager()
    ctx = _unretrieved_ctx(storage, ttl=0.0)
    blend = _unretrieved_blend(ctx)

    _run_unretrieved_lookup(blend, "req-abandoned")
    assert storage.outstanding() == _UNRETRIEVED_N_CHUNKS

    assert ctx.session_manager.cleanup_expired() == 1
    assert storage.outstanding() == 0


def test_close_unregisters_the_destroy_listener():
    """After BlendModule.close(), destroying sessions calls nothing on the
    (now torn down) module."""
    storage = _LockCountingStorageManager()
    ctx = _unretrieved_ctx(storage)
    blend = _unretrieved_blend(ctx)

    _run_unretrieved_lookup(blend, "req-late")
    blend.close()
    # The stash is still on the session; with the listener gone, removal
    # releases nothing (server shutdown path -- locks die with the process).
    ctx.session_manager.remove("req-late")
    assert storage.outstanding() == _UNRETRIEVED_N_CHUNKS


def test_destroy_listener_failure_does_not_break_removal():
    """A raising listener is logged and swallowed; removal still completes."""
    # First Party
    from lmcache.v1.multiprocess.session import Session, SessionManager

    def _boom(session: Session) -> None:
        raise RuntimeError("listener failure")

    manager = SessionManager(hasher=MagicMock(), cleanup_interval=None)
    manager.destroy_listeners.append(_boom)
    manager.get_or_create("req-x")
    assert manager.remove("req-x") is not None
    assert manager.get("req-x") is None


# ---------------------------------------------------------------------------
# Sparse classify: found / partial / stale chunk accounting
# ---------------------------------------------------------------------------


def _classify_engine():
    """Engine with the real ``_sparse_classify`` bound over mocked state."""
    # Standard
    import threading

    eng = MagicMock(spec=BlendModule)
    eng._sparse_classify = BlendModule._sparse_classify.__get__(eng)
    eng.UNRETRIEVED_KEYS_EXTRA = BlendModule.UNRETRIEVED_KEYS_EXTRA
    eng._STALE_STRIKE_THRESHOLD = 2
    eng._pending_fp_lock = threading.Lock()
    eng._pending_fp_hashes = set()
    eng._stale_strike = {}
    eng._ctx = MagicMock()
    eng._ctx.session_manager.get_or_create.return_value = SimpleNamespace(extras={})
    eng._event_bus = MagicMock()
    eng._token_range_matcher = MagicMock()
    return eng


class _Key(str):
    """A stand-in object key: a name with the object group it belongs to."""

    object_group_id = 0


def _classify_key(request_id: str = "req-classify"):
    # First Party
    from lmcache.v1.common.custom_types import IPCCacheServerKey

    return IPCCacheServerKey(
        model_name="m",
        world_size=1,
        worker_id=None,
        token_bytes=pack_token_ids((1, 2, 3)),
        start=0,
        end=3,
        request_id=request_id,
    )


def _classify_match(col: int, h: bytes):
    # First Party
    from lmcache.v1.common.custom_types import CBMatchResult

    n = _UNRETRIEVED_CHUNK
    return CBMatchResult(
        old_st=0, old_ed=n, cur_st=col * n, cur_ed=(col + 1) * n, hash=h
    )


@pytest.mark.parametrize("l1_owners", [None, {"k-partial-r0": 1}])
def test_sparse_classify_partial_column_releases_and_takes_no_strike(l1_owners):
    """A chunk with some but not all rows loaded is not blendable and not
    stale: its landed keys' locks are released immediately (not held for the
    read TTL) and it takes no eviction strike -- the content is still stored,
    it merely did not fit L1."""
    # First Party
    from lmcache.lmcache_native import Bitmap

    eng = _classify_engine()
    # Eight ranks share each object, so the lookup took eight locks per key.
    registration = MagicMock(shard_replication_desc=ShardReplicationDesc((8,)))
    key = _classify_key()
    matches = [_classify_match(0, b"whole"), _classify_match(1, b"partial")]
    per_hash_obj_keys = {
        b"whole": [_Key("k-whole-r0"), _Key("k-whole-r1")],
        b"partial": [_Key("k-partial-r0"), _Key("k-partial-r1")],
    }
    hash_to_col = {b"whole": 0, b"partial": 1}
    # Row 0 loaded both columns; row 1 only column 0.
    row0 = Bitmap(2, 2)
    row1 = Bitmap(2)
    row1.set(0)

    found = eng._sparse_classify(
        key,
        matches,
        [row0, row1],
        per_hash_obj_keys,
        hash_to_col,
        l1_owners=l1_owners,
        registration=registration,
    )

    assert [r.hash for r in found] == [b"whole"]
    # The partial chunk's landed key released the whole reservation, now.
    eng._ctx.storage_manager.finish_read.assert_called_once_with(
        ["k-partial-r0"], read_locks=8, l1_owners=l1_owners
    )
    # No strike and no matcher eviction for the partial chunk.
    assert eng._stale_strike == {}
    eng._token_range_matcher.remove_chunks.assert_not_called()


def test_sparse_classify_fully_missing_chunk_still_strikes():
    """A chunk with NO rows loaded keeps the stale-strike path: struck once
    below the threshold, evicted from the matcher at the threshold."""
    # First Party
    from lmcache.lmcache_native import Bitmap

    eng = _classify_engine()
    key = _classify_key()
    matches = [_classify_match(0, b"gone")]
    per_hash_obj_keys = {b"gone": [_Key("k-gone-r0"), _Key("k-gone-r1")]}
    hash_to_col = {b"gone": 0}
    empty_rows = [Bitmap(1), Bitmap(1)]

    assert (
        eng._sparse_classify(key, matches, empty_rows, per_hash_obj_keys, hash_to_col)
        == []
    )
    assert eng._stale_strike == {b"gone": 1}
    eng._token_range_matcher.remove_chunks.assert_not_called()
    eng._ctx.storage_manager.finish_read.assert_not_called()

    assert (
        eng._sparse_classify(key, matches, empty_rows, per_hash_obj_keys, hash_to_col)
        == []
    )
    eng._token_range_matcher.remove_chunks.assert_called_once_with([b"gone"])
    assert eng._stale_strike == {}


def test_sparse_classify_unstaged_but_found_chunk_takes_no_strike():
    """With the prefetch's found view available, a chunk that exists in
    storage (pinned by the L2 lookup) but landed NO rows is skipped -- no
    strike, nothing to release -- while a chunk absent from the found view
    keeps the stale path."""
    # First Party
    from lmcache.lmcache_native import Bitmap

    eng = _classify_engine()
    key = _classify_key()
    matches = [_classify_match(0, b"unstaged"), _classify_match(1, b"gone")]
    per_hash_obj_keys = {
        b"unstaged": [_Key("k-u-r0"), _Key("k-u-r1")],
        b"gone": [_Key("k-g-r0"), _Key("k-g-r1")],
    }
    hash_to_col = {b"unstaged": 0, b"gone": 1}
    landed_rows = [Bitmap(2), Bitmap(2)]  # nothing landed at all
    avail0 = Bitmap(2)
    avail0.set(0)  # column 0 exists in both rows; column 1 nowhere
    avail1 = Bitmap(2)
    avail1.set(0)

    found = eng._sparse_classify(
        key, matches, landed_rows, per_hash_obj_keys, hash_to_col, [avail0, avail1]
    )

    assert found == []
    # "unstaged" exists -> skipped without a strike or a release.
    eng._ctx.storage_manager.finish_read.assert_not_called()
    # "gone" is absent from every tier -> the stale path, unchanged.
    assert eng._stale_strike == {b"gone": 1}


def test_sparse_classify_repeated_missing_chunk_takes_one_strike():
    """A missing chunk matched at two positions is struck once per lookup."""
    # First Party
    from lmcache.lmcache_native import Bitmap

    eng = _classify_engine()
    matches = [_classify_match(0, b"gone"), _classify_match(2, b"gone")]
    eng._sparse_classify(
        _classify_key(), matches, [Bitmap(1)], {b"gone": [_Key("k")]}, {b"gone": 0}
    )

    assert eng._stale_strike == {b"gone": 1}


def test_shift_align_is_the_lcm_of_the_ratios():
    """Retrieve needs a shift every group's ratio divides: ratios 4 and 6 give
    12, not 6. A group with no slots is ignored."""
    eng = MagicMock()
    eng._cb_shift_align = BlendModule._cb_shift_align.__get__(eng)
    groups = [
        SimpleNamespace(tokens_per_block=64, slots_per_block=16),
        SimpleNamespace(tokens_per_block=96, slots_per_block=16),
        SimpleNamespace(tokens_per_block=64, slots_per_block=0),
    ]
    eng._transfer_module.context_entries_snapshot.return_value = {
        0: SimpleNamespace(
            model_name="m",
            world_size=1,
            cache_context=SimpleNamespace(
                kv_layer_groups_manager=SimpleNamespace(kernel_groups=groups)
            ),
        )
    }
    assert eng._cb_shift_align(SimpleNamespace(model_name="m", world_size=1)) == 12


def test_plan_rotates_a_viewed_uint8_row_and_copies_its_side_plane():
    """One engine group, window (224, 64) on a bf16 view: the 584-byte main KV
    row is rotated with its offset in bytes; the 132-byte indexer row is too
    narrow for the window, so it is staged and scattered without rope."""
    # Third Party
    import torch

    eng, gpu_context, _, _ = _build_plan_engine_and_context(num_groups=2)
    rows = (584, 132)
    kgm = gpu_context.kv_layer_groups_manager
    kgm.kernel_groups = [
        SimpleNamespace(
            tokens_per_block=4,
            slots_per_block=4,
            engine_group_idx=0,
            engine_kv_format=fmt,
            shape_desc=SimpleNamespace(nb=100),
        )
        for fmt in (
            lmcache_native.EngineKVFormat.NL_X_NB_BS_HS,
            lmcache_native.EngineKVFormat.NL_X_NB_BSV_BSS,
        )
    ]
    bufs = {
        (s, g): torch.zeros(1, 2, 4, rows[g], dtype=torch.uint8)
        for s in range(2)
        for g in range(2)
    }
    gpu_context.get_temp_kernel_group_buffer.side_effect = lambda s, g: bufs[(s, g)]
    gpu_context.get_engine_kv_format.side_effect = lambda g: kgm.kernel_groups[
        g
    ].engine_kv_format
    obj = [torch.zeros(2 * 4 * sum(rows), dtype=torch.uint8) for _ in range(2)]
    gpu_context.get_temp_object_group_buffer.side_effect = lambda s, og: obj[s]
    rope_state = _CBRopeState(
        head_size=584,
        is_neox_style=False,
        cos_sin_caches=[torch.zeros(64, 64, dtype=torch.bfloat16)],
        group_to_cache=[0],
        group_rot=[(224, 64, 15)],
    )

    # Capture the spec arguments: the native spec hides most fields.
    with patch.object(
        retrieve_mod.device_ops,
        "CBGroupSpec",
        lambda **kw: SimpleNamespace(**kw),
        create=True,
    ):
        plan = eng._resolve_cb_plan_invariants(gpu_context, rope_state, 2)

    assert plan is not None
    main, side = plan[0]
    assert main.rot_dim == 64
    assert main.rope_base_offset == 224 * 2  # bf16 elements -> bytes
    assert main.key_scalar_type == 15
    assert side.cos_sin_cache == 0


# ---------------------------------------------------------------------------
# Retrieve: read-lock release when the scatter does not complete
# ---------------------------------------------------------------------------


class _ReadingStorageManager(_LockCountingStorageManager):
    """Lock counter that also serves reads. A key in ``lost`` has lost its
    read lock (an eviction race), so ``unsafe_read`` leaves it out.
    Records every released key."""

    def __init__(self) -> None:
        super().__init__()
        self.lost: set = set()
        self.released: list = []

    def query_prefetch_status(self, handle):
        # Every found key lives in the first L1, as a real prefetch reports.
        return replace(
            super().query_prefetch_status(handle),
            l1_owners={
                key: L1ManagerId(0) for row in handle.key_groups for key in row.keys
            },
        )

    def unsafe_read(self, keys, l1_owners=None):
        found = [k for k in keys if k not in self.lost and k in self.locks]
        return found, [MagicMock() for _ in found]

    def finish_read(self, keys, read_locks: int = 1, l1_owners=None) -> None:
        self.released.extend(keys)
        super().finish_read(keys, read_locks, l1_owners)


_REAL_PLAN = object()


def _retrieve_after_lookup(
    storage: _ReadingStorageManager, request_id: str, plan_flat=_REAL_PLAN
):
    """Run a sparse lookup, then a CB retrieve of every match it found.
    ``plan_flat``, when given, replaces the native plan builder's result.

    Returns ``(retrieve result, keys the lookup locked)``.
    """
    ctx = _unretrieved_ctx(storage)
    blend = _unretrieved_blend(ctx)
    key, lookup = _run_unretrieved_lookup_with_result(blend, request_id)
    locked = list(storage.locks)
    matches = lookup.non_prefix_segments

    _, gpu_context, rope, _ = _build_plan_engine_and_context(num_groups=1)
    entry = blend._transfer_module.get_and_touch_context_entry.return_value
    entry.cache_context, entry.engine_id = gpu_context, None
    blend._cb_rope_state[1] = rope
    n_blocks = max(m.cur_ed for m in matches) // 4 + 1
    if plan_flat is not _REAL_PLAN:
        blend._build_cb_retrieve_plan_flat = MagicMock(return_value=plan_flat)
    # The fake context is on the CPU, which a GPU build's device and stream
    # guards reject: stub them so the test runs on any host.
    with patch.object(retrieve_mod, "torch_dev", MagicMock()):
        result = blend.cb_retrieve_pre_computed(
            replace(key, worker_id=0), matches, [list(range(n_blocks))], 1, b""
        )
    return result, locked


def test_cb_retrieve_partial_read_releases_exactly_the_read_keys():
    """A prefetched key that is no longer readable fails the retrieve: the
    keys that were read are released once, the unreadable one is not."""
    storage = _ReadingStorageManager()
    original_read = storage.unsafe_read

    def read_with_one_lost(keys, l1_owners=None):
        storage.lost = {keys[1]}
        del storage.locks[keys[1]]
        return original_read(keys, l1_owners)

    storage.unsafe_read = read_with_one_lost
    (_, scatter_ran), locked = _retrieve_after_lookup(storage, "req-partial")

    assert scatter_ran is False
    assert Counter(storage.released) == Counter(k for k in locked if k != locked[1])
    assert storage.outstanding() == 0


def test_cb_retrieve_failure_after_read_releases_each_read_key_once():
    """A failure after the read (here: no native plan) releases every key
    the retrieve read, exactly once."""
    storage = _ReadingStorageManager()
    (_, scatter_ran), locked = _retrieve_after_lookup(
        storage, "req-no-plan", plan_flat=None
    )

    assert scatter_ran is False
    assert Counter(storage.released) == Counter(locked)
    assert storage.outstanding() == 0


def test_cb_retrieve_failed_release_enqueue_still_releases_the_read_keys():
    """If queuing the stream-ordered release fails, the retrieve releases
    the keys it read instead of leaving them locked."""
    storage = _ReadingStorageManager()
    with (
        patch.object(
            retrieve_mod.device_ops,
            "execute_cb_retrieve_plan_flat",
            create=True,
        ),
        patch.object(
            retrieve_mod,
            "submit_callback_to_stream",
            side_effect=RuntimeError("enqueue failed"),
        ),
    ):
        (_, scatter_ran), locked = _retrieve_after_lookup(
            storage, "req-enqueue", plan_flat=([], [], None)
        )

    assert scatter_ran is False
    assert Counter(storage.released) == Counter(locked)
    assert storage.outstanding() == 0
