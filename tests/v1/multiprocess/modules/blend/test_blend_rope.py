# SPDX-License-Identifier: Apache-2.0
"""CB re-RoPE on MLA latents: declared rotation windows.

An MLA cache row is one latent plane ``[c_kv | k_pe]`` — content dims first,
rope dims trailing — not a ``[n_heads, head_size]`` K plane. Width-based
geometry inference cannot tell the two apart (GLM's 576-wide latent divides
into nine phantom 64-dim "heads" and passes every legacy check), so MLA
groups *declare* their rotation window ``(offset, width)`` at registration
and only that window rotates.

Three layers under test:

1. ``_cb_group_rope_geometry`` — the declared-window branch and its guards
   (CPU, no CUDA).
2. ``rotary_embedding_k_fused_strided`` on a trailing-window slice — the
   kernel-level window contract: the slice advances ``data_ptr`` to the
   window, ``head_stride`` hops full latent rows, and the content dims must
   come back bit-identical.
3. ``execute_cb_retrieve_plan_flat`` with ``CBGroupSpec.rope_base_offset`` —
   the native-plan path: same window expressed as a byte offset off each tmp
   slot's base pointer (staging + rope only; scatter is a separate concern).
"""

# Standard
from types import SimpleNamespace

# Third Party
import numpy as np
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type
from lmcache.v1.multiprocess.modules.blend import _cb_group_rope_geometry
from lmcache.v1.multiprocess.modules.blend.rope import (
    RopeWindowDoesNotFit,
    _CBRopeState,
)
import lmcache.lmcache_native as lmcache_native

_CONTENT, _ROPE = 24, 8  # latent = [content | rope], hidden = 32
_HIDDEN = _CONTENT + _ROPE
_DTYPE = torch.bfloat16


def _group(tokens_per_block=4):
    """Minimal kernel-group stand-in for the geometry helper."""
    return SimpleNamespace(
        tokens_per_block=tokens_per_block,
        slots_per_block=tokens_per_block,
        engine_kv_format=None,
    )


# --------------------------------------------------------------------------
# 1. Geometry rules (CPU)
# --------------------------------------------------------------------------


def test_declared_mla_window_yields_single_head():
    fused, per_head, n_heads, rot_offset = _cb_group_rope_geometry(
        _group(), 1, 576, 64, 0, rot=(512, 64)
    )
    assert (fused, per_head, n_heads, rot_offset) == (False, 576, 1, 512)


def test_declared_window_must_end_the_row():
    with pytest.raises(RuntimeError, match="does not end the row"):
        _cb_group_rope_geometry(_group(), 1, 576, 64, 0, rot=(500, 64))


def test_declared_window_requires_single_plane():
    with pytest.raises(RuntimeError, match="kv_size=2"):
        _cb_group_rope_geometry(_group(), 2, 576, 64, 0, rot=(512, 64))


def test_legacy_inference_unchanged_and_offset_zero():
    fused, per_head, n_heads, rot_offset = _cb_group_rope_geometry(
        _group(), 2, 8 * 64, 64, 0
    )
    assert (fused, per_head, n_heads, rot_offset) == (False, 64, 8, 0)


def test_undeclared_mla_width_still_infers_phantom_heads():
    """The hazard the declaration exists for: without ``rot``, a 576-wide
    single plane is indistinguishable from a key-only cache and infers nine
    64-dim heads. If this ever starts raising instead, the declaration
    plumbing may be removable — until then it must stay declared."""
    fused, per_head, n_heads, rot_offset = _cb_group_rope_geometry(
        _group(), 1, 576, 64, 0
    )
    assert (fused, per_head, n_heads, rot_offset) == (False, 64, 9, 0)


# --------------------------------------------------------------------------
# 2/3. Kernel + native plan (GPU)
# --------------------------------------------------------------------------

_gpu = pytest.mark.skipif(
    not torch_dev.is_available(), reason=f"needs available {torch_device_type}"
)


def _cuda_ops():
    cuda_ops = pytest.importorskip("lmcache.cuda_ops")
    if not hasattr(cuda_ops, "rotary_embedding_k_fused_strided"):
        pytest.skip("cuda_ops build lacks rotary_embedding_k_fused_strided")
    return cuda_ops


def _cos_sin_cache(max_pos, width, device):
    """[max_pos, width] fp32->bf16 cache, cos in the first half, sin second
    (the vLLM layout both the kernel and the blend server assume)."""
    half = width // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(half, dtype=torch.float64) * 2 / width))
    ang = torch.arange(max_pos, dtype=torch.float64)[:, None] * inv_freq[None, :]
    return (
        torch.cat([ang.cos(), ang.sin()], dim=1).to(_DTYPE).to(device),
        torch.cat([ang.cos(), ang.sin()], dim=1).to(torch.float32).to(device),
    )


def _reference_rerope(rows_f32, old_pos, new_pos, cache_f32):
    """Interleaved (GPT-J) re-rotation of the trailing window, fp32.

    Inverse-rotate each (2i, 2i+1) pair by the stored position, forward-rotate
    by the new one — the exact op the fused kernel performs in one pass.
    """
    out = rows_f32.clone()
    half = _ROPE // 2
    win = out[:, _CONTENT:]
    x, y = win[:, 0::2].clone(), win[:, 1::2].clone()
    co, so = cache_f32[old_pos, :half], cache_f32[old_pos, half:]
    cn, sn = cache_f32[new_pos, :half], cache_f32[new_pos, half:]
    xr = x * co + y * so
    yr = y * co - x * so
    win[:, 0::2] = xr * cn - yr * sn
    win[:, 1::2] = yr * cn + xr * sn
    return out


@_gpu
def test_strided_kernel_rotates_only_the_trailing_window():
    """The batched-rope path's MLA launch: slice the trailing window off a
    (tokens, 1, hidden) latent view and rotate in place. Content dims must be
    bit-identical afterwards; the window must match the fp32 reference."""
    cuda_ops = _cuda_ops()
    torch.manual_seed(0)
    device = torch_device_type
    n_tok, max_pos = 64, 4096

    cache_bf16, cache_f32 = _cos_sin_cache(max_pos, _ROPE, device)
    latents = torch.randn(n_tok, 1, _HIDDEN, dtype=_DTYPE, device=device)
    before = latents.clone()
    old_pos = torch.randint(0, max_pos, (n_tok,), device=device)
    new_pos = torch.randint(0, max_pos, (n_tok,), device=device)

    ref = _reference_rerope(before[:, 0].to(torch.float32), old_pos, new_pos, cache_f32)

    cuda_ops.rotary_embedding_k_fused_strided(
        old_pos,
        new_pos,
        latents[..., _CONTENT:],  # data_ptr advances to the window start
        _ROPE,  # window width
        _HIDDEN,  # head_stride: the full latent row
        cache_bf16,
        False,  # GLM/DeepSeek MLA is interleaved (GPT-J), not NeoX
    )
    torch_dev.synchronize()

    assert torch.equal(latents[:, 0, :_CONTENT], before[:, 0, :_CONTENT]), (
        "content dims were rotated — the exact corruption the declared "
        "window exists to prevent"
    )
    torch.testing.assert_close(
        latents[:, 0, _CONTENT:].to(torch.float32),
        ref[:, _CONTENT:],
        atol=2e-2,
        rtol=2e-2,
    )


@_gpu
def test_native_plan_rope_base_offset():
    """The native-plan path: same window as a byte offset in CBGroupSpec.
    Stage two host chunks into tmp slots and re-RoPE them (no scatters);
    the slots must match the strided-kernel result."""
    cuda_ops = _cuda_ops()
    if not hasattr(cuda_ops, "execute_cb_retrieve_plan_flat"):
        pytest.skip("cuda_ops build lacks execute_cb_retrieve_plan_flat")
    torch.manual_seed(1)
    device = torch.device(torch_device_type)
    nl, spc, max_pos = 2, 8, 4096  # layers, slot tokens
    n_chunks = 2

    cache_bf16, cache_f32 = _cos_sin_cache(max_pos, _ROPE, device)
    host = [
        torch.randn(1, nl, spc, _HIDDEN, dtype=_DTYPE, device=torch_device_type)
        .cpu()
        .pin_memory()
        for _ in range(n_chunks)
    ]
    slots = [
        torch.zeros(1, nl, spc, _HIDDEN, dtype=_DTYPE, device=device)
        for _ in range(n_chunks)
    ]
    old_sts, cur_sts = [128, 512], [640, 96]

    try:
        spec = cuda_ops.CBGroupSpec(
            paged_kv_ptrs=0,
            temp_buffer_ptrs=[s.data_ptr() for s in slots],
            num_layers=nl,
            slot_tokens=spc,
            hidden_elems=_HIDDEN,
            element_size=_DTYPE.itemsize,
            engine_kv_format=lmcache_native.EngineKVFormat.NL_X_NB_BS_HS,
            page_buffer_size=1,
            block_size=1,
            head_size=_ROPE,
            slot_mapping_base=0,
            slot_mapping_capacity=0,
            cos_sin_cache=cache_bf16.data_ptr(),
            rot_dim=_ROPE,
            rope_num_kv_heads=1,
            rope_head_stride=_HIDDEN,
            key_scalar_type=15,  # at::ScalarType::BFloat16
            is_neox=False,
            rope_base_offset=_CONTENT * _DTYPE.itemsize,
        )
    except TypeError:
        pytest.skip("cuda_ops build predates CBGroupSpec.rope_base_offset")

    chunk_bytes = nl * spc * _HIDDEN * _DTYPE.itemsize
    staging = [
        (slots[i].data_ptr(), host[i].data_ptr(), chunk_bytes, 0)
        for i in range(n_chunks)
    ]
    ropes = [(0, i, old_sts[i], cur_sts[i]) for i in range(n_chunks)]
    step_offsets = [(len(staging), len(ropes), 0)]
    cuda_ops.execute_cb_retrieve_plan_flat(
        device,
        1 << 26,
        [spec],
        np.asarray(staging, dtype=np.int64),
        np.asarray(ropes, dtype=np.int64),
        np.zeros((0, 4), dtype=np.int64),
        np.asarray(step_offsets, dtype=np.int64),
    )
    torch_dev.synchronize()

    for i in range(n_chunks):
        # Positions ramp per slot token and repeat across layers (the ramp
        # kernel derives them in-kernel); layers share the same ramp.
        rows = host[i][0].reshape(nl * spc, _HIDDEN).to(torch.float32).to(device)
        ramp = torch.arange(spc, device=device).repeat(nl)
        ref = _reference_rerope(rows, old_sts[i] + ramp, cur_sts[i] + ramp, cache_f32)
        got = slots[i][0].reshape(nl * spc, _HIDDEN)
        assert torch.equal(
            got[:, :_CONTENT],
            host[i][0].reshape(nl * spc, _HIDDEN)[:, :_CONTENT].to(device),
        ), f"chunk {i}: content dims were rotated"
        torch.testing.assert_close(
            got[:, _CONTENT:].to(torch.float32),
            ref[:, _CONTENT:],
            atol=2e-2,
            rtol=2e-2,
        )


def test_rot_for_group_dtype_skip_under_declared_map():
    """One engine group, two kernel groups (GLM): under a declared map the
    quantized kernel group is skipped by dtype; the float one gets the
    window. Legacy maps keep today's behavior (no dtype skip)."""
    # First Party
    from lmcache.v1.multiprocess.modules.blend import _CBRopeState

    declared = _CBRopeState(
        head_size=64,
        is_neox_style=False,
        cos_sin_caches=[],
        group_to_cache=[],
        group_rot=[(512, 64)],
    )
    assert declared.rot_for_group(0, torch.bfloat16) == (512, 64)
    assert declared.rot_for_group(0, torch.uint8) is None

    legacy = _CBRopeState(
        head_size=64, is_neox_style=False, cos_sin_caches=[], group_to_cache=[]
    )
    assert legacy.rot_for_group(0, torch.uint8) == (0, 64)


def test_rot_for_group_rotates_a_per_tensor_fp8_latent():
    """A uint8 fp8 MLA latent takes the window; the uint8 index cache beside
    it, and a uint8 plane with no declared fp8 flavor, stay skipped."""
    # First Party
    from lmcache.v1.multiprocess.modules.blend.rope import _CBRopeState

    def state(**kw):
        return _CBRopeState(
            head_size=64,
            is_neox_style=False,
            cos_sin_caches=[],
            group_to_cache=[],
            group_rot=[(512, 64)],
            **kw,
        )

    fp8 = state(kv_quant="fp8_e4m3")
    assert fp8.rot_for_group(0, torch.uint8, 576) == (512, 64)  # latent
    assert fp8.rot_for_group(0, torch.uint8, 132) is None  # index cache
    assert fp8.rot_for_group(0, torch.uint8) is None  # row width unknown
    assert state().rot_for_group(0, torch.uint8, 576) is None  # no flavor


def test_rot_for_group_rotates_a_packed_record_through_its_view():
    """The window counts bf16 elements and must end the row."""
    # First Party
    from lmcache.v1.multiprocess.modules.blend.rope import _CBRopeState

    state = _CBRopeState(
        head_size=64,
        is_neox_style=False,
        cos_sin_caches=[],
        group_to_cache=[],
        group_rot=[(264, 64, 15), (512, 64), None],
    )
    assert state.rot_for_group(0, torch.uint8, 656) == (264, 64)
    assert state.rot_for_group(0, torch.uint8, 132) is None  # index cache
    assert state.rot_for_group(0, torch.uint8, 328) is None  # bytes, not elements
    assert state.rot_for_group(0, torch.uint8) is None  # row width unknown
    assert [state.view_scalar_for_group(g) for g in range(4)] == [15, None, None, None]


def test_ropeless_group_sentinel_skips_rerope():
    """A ``-1`` group is rope-less: both accessors return ``None``, so the
    retrieve planner skips it instead of applying the geometry rules."""
    # First Party
    from lmcache.v1.multiprocess.modules.blend.rope import _CBRopeState

    cache = torch.zeros((128, 64), dtype=torch.bfloat16)
    state = _CBRopeState(
        head_size=256,
        is_neox_style=True,
        cos_sin_caches=[cache],
        # 3 rope-less + 1 attention KV
        group_to_cache=[-1, -1, 0, -1],
    )
    for gi in (0, 1, 3):
        assert state.rot_for_group(gi, torch.bfloat16) is None
        assert state.cache_for_group(gi) is None
    # The mapped group is unaffected.
    assert state.rot_for_group(2, torch.bfloat16) == (0, 256)
    assert state.cache_for_group(2) is cache


# --------------------------------------------------------------------------
# 4. fp8 KV (per-tensor): dtype resolution + dequant-rotate-requant
# --------------------------------------------------------------------------


def test_fp8_at_scalar_maps():
    """The plan builder resolves a uint8 K plane through the declared flavor
    (enum values guarded C++-side by a static_assert in pos_kernels.cu)."""
    # First Party
    from lmcache.v1.multiprocess.modules.blend.rope import (
        _FP8_FLAVOR_TO_AT_SCALAR,
        _TORCH_TO_AT_SCALAR,
    )

    assert _FP8_FLAVOR_TO_AT_SCALAR == {"fp8_e4m3": 24, "fp8_e5m2": 23}
    # An undeclared uint8 plane must resolve to nothing (plan unavailable).
    assert torch.uint8 not in _TORCH_TO_AT_SCALAR
    assert "" not in _FP8_FLAVOR_TO_AT_SCALAR


def _reference_rerope_fp8(rows_u8, old_pos, new_pos, cache_bf16, n_heads, hs):
    """Emulate the kernel's fp8 path op-for-op: dequant e4m3 -> bf16 (the
    cache dtype), interleaved re-rotation with per-op bf16 rounding (c10
    scalar ops round back after every multiply/add, as torch bf16 tensor ops
    do), requant to e4m3."""
    out = rows_u8.view(torch.float8_e4m3fn).to(torch.bfloat16).clone()
    half = hs // 2
    co, so = cache_bf16[old_pos, :half], cache_bf16[old_pos, half:]
    cn, sn = cache_bf16[new_pos, :half], cache_bf16[new_pos, half:]
    for h in range(n_heads):
        win = out[:, h * hs : (h + 1) * hs]
        x, y = win[:, 0::2].clone(), win[:, 1::2].clone()
        xr = x * co + y * so
        yr = y * co - x * so
        win[:, 0::2] = xr * cn - yr * sn
        win[:, 1::2] = yr * cn + xr * sn
    return out.to(torch.float8_e4m3fn)


@_gpu
def test_native_plan_fp8_key_bf16_cache():
    """The fp8 KV path end to end through the native plan: uint8 slots
    holding e4m3 bits, a bf16 cos/sin cache (key_scalar_type=24,
    cache_scalar_type=15), legacy full-head rotation. The kernel must
    dequant-rotate-requant; uint8 math or a cache misread would be wildly
    off the reference."""
    cuda_ops = _cuda_ops()
    if not hasattr(cuda_ops, "execute_cb_retrieve_plan_flat"):
        pytest.skip("cuda_ops build lacks execute_cb_retrieve_plan_flat")
    torch.manual_seed(2)
    device = torch.device(torch_device_type)
    nl, spc, n_heads, hs, max_pos = 2, 8, 2, 8, 4096
    hidden = n_heads * hs
    n_chunks = 2

    cache_bf16, _ = _cos_sin_cache(max_pos, hs, device)
    host_u8 = [
        torch.randn(1, nl, spc, hidden, dtype=_DTYPE, device=device)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .cpu()
        .pin_memory()
        for _ in range(n_chunks)
    ]
    slots = [
        torch.zeros(1, nl, spc, hidden, dtype=torch.uint8, device=device)
        for _ in range(n_chunks)
    ]
    old_sts, cur_sts = [128, 512], [640, 96]

    try:
        spec = cuda_ops.CBGroupSpec(
            paged_kv_ptrs=0,
            temp_buffer_ptrs=[s.data_ptr() for s in slots],
            num_layers=nl,
            slot_tokens=spc,
            hidden_elems=hidden,
            element_size=1,
            engine_kv_format=lmcache_native.EngineKVFormat.NL_X_NB_BS_HS,
            page_buffer_size=1,
            block_size=1,
            head_size=hs,
            slot_mapping_base=0,
            slot_mapping_capacity=0,
            cos_sin_cache=cache_bf16.data_ptr(),
            rot_dim=hs,
            rope_num_kv_heads=n_heads,
            rope_head_stride=hs,
            key_scalar_type=24,  # at::ScalarType::Float8_e4m3fn
            cache_scalar_type=15,  # at::ScalarType::BFloat16
            is_neox=False,
        )
    except TypeError:
        pytest.skip("cuda_ops build predates CBGroupSpec.cache_scalar_type")

    chunk_bytes = nl * spc * hidden
    staging = [
        (slots[i].data_ptr(), host_u8[i].data_ptr(), chunk_bytes, 0)
        for i in range(n_chunks)
    ]
    ropes = [(0, i, old_sts[i], cur_sts[i]) for i in range(n_chunks)]
    step_offsets = [(len(staging), len(ropes), 0)]
    cuda_ops.execute_cb_retrieve_plan_flat(
        device,
        1 << 26,
        [spec],
        np.asarray(staging, dtype=np.int64),
        np.asarray(ropes, dtype=np.int64),
        np.zeros((0, 4), dtype=np.int64),
        np.asarray(step_offsets, dtype=np.int64),
    )
    torch_dev.synchronize()

    for i in range(n_chunks):
        rows = host_u8[i][0].reshape(nl * spc, hidden).to(device)
        ramp = torch.arange(spc, device=device).repeat(nl)
        ref = _reference_rerope_fp8(
            rows, old_sts[i] + ramp, cur_sts[i] + ramp, cache_bf16, n_heads, hs
        )
        got = slots[i][0].reshape(nl * spc, hidden).view(torch.float8_e4m3fn)
        # One e4m3 quantization step of slack for round-to-nearest-even ties.
        torch.testing.assert_close(
            got.to(torch.float32), ref.to(torch.float32), atol=0.07, rtol=0.07
        )


@_gpu
def test_native_plan_fp8_latent_window():
    """A per-tensor fp8 MLA latent through the native plan: uint8 rows of
    e4m3 bits with the rope dims trailing the content. Only the window is
    dequant-rotate-requanted; the content bytes are staged verbatim."""
    cuda_ops = _cuda_ops()
    if not hasattr(cuda_ops, "execute_cb_retrieve_plan_flat"):
        pytest.skip("cuda_ops build lacks execute_cb_retrieve_plan_flat")
    torch.manual_seed(3)
    device = torch.device(torch_device_type)
    nl, spc, max_pos = 2, 8, 4096
    n_chunks = 2

    cache_bf16, _ = _cos_sin_cache(max_pos, _ROPE, device)
    host_u8 = [
        torch.randn(1, nl, spc, _HIDDEN, dtype=_DTYPE, device=device)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .cpu()
        .pin_memory()
        for _ in range(n_chunks)
    ]
    slots = [
        torch.zeros(1, nl, spc, _HIDDEN, dtype=torch.uint8, device=device)
        for _ in range(n_chunks)
    ]
    old_sts, cur_sts = [128, 512], [640, 96]

    try:
        spec = cuda_ops.CBGroupSpec(
            paged_kv_ptrs=0,
            temp_buffer_ptrs=[s.data_ptr() for s in slots],
            num_layers=nl,
            slot_tokens=spc,
            hidden_elems=_HIDDEN,
            element_size=1,
            engine_kv_format=lmcache_native.EngineKVFormat.NL_X_NB_BS_HS,
            page_buffer_size=1,
            block_size=1,
            head_size=_ROPE,
            slot_mapping_base=0,
            slot_mapping_capacity=0,
            cos_sin_cache=cache_bf16.data_ptr(),
            rot_dim=_ROPE,
            rope_num_kv_heads=1,
            rope_head_stride=_HIDDEN,
            key_scalar_type=24,  # at::ScalarType::Float8_e4m3fn
            cache_scalar_type=15,  # at::ScalarType::BFloat16
            is_neox=False,
            rope_base_offset=_CONTENT,  # bytes: one per fp8 element
        )
    except TypeError:
        pytest.skip("cuda_ops build predates the fp8 / offset CBGroupSpec fields")

    chunk_bytes = nl * spc * _HIDDEN
    staging = [
        (slots[i].data_ptr(), host_u8[i].data_ptr(), chunk_bytes, 0)
        for i in range(n_chunks)
    ]
    ropes = [(0, i, old_sts[i], cur_sts[i]) for i in range(n_chunks)]
    step_offsets = [(len(staging), len(ropes), 0)]
    cuda_ops.execute_cb_retrieve_plan_flat(
        device,
        1 << 26,
        [spec],
        np.asarray(staging, dtype=np.int64),
        np.asarray(ropes, dtype=np.int64),
        np.zeros((0, 4), dtype=np.int64),
        np.asarray(step_offsets, dtype=np.int64),
    )
    torch_dev.synchronize()

    for i in range(n_chunks):
        rows = host_u8[i][0].reshape(nl * spc, _HIDDEN).to(device)
        ramp = torch.arange(spc, device=device).repeat(nl)
        ref = _reference_rerope_fp8(
            rows[:, _CONTENT:].contiguous(),
            old_sts[i] + ramp,
            cur_sts[i] + ramp,
            cache_bf16,
            1,
            _ROPE,
        )
        got = slots[i][0].reshape(nl * spc, _HIDDEN)
        assert torch.equal(got[:, :_CONTENT], rows[:, :_CONTENT]), (
            f"chunk {i}: content bytes changed"
        )
        assert not torch.equal(got[:, _CONTENT:], rows[:, _CONTENT:]), (
            f"chunk {i}: rope window was not rotated"
        )
        # One e4m3 quantization step of slack for round-to-nearest-even ties.
        torch.testing.assert_close(
            got[:, _CONTENT:].contiguous().view(torch.float8_e4m3fn).to(torch.float32),
            ref.to(torch.float32),
            atol=0.07,
            rtol=0.07,
        )


@_gpu
def test_native_plan_packed_record_bf16_view():
    """``fp8_ds_mla`` rotated through its bf16 view: content and scale bytes
    survive, rope dims match the fp32 reference."""
    cuda_ops = _cuda_ops()
    if not hasattr(cuda_ops, "execute_cb_retrieve_plan_flat"):
        pytest.skip("cuda_ops build lacks execute_cb_retrieve_plan_flat")
    torch.manual_seed(4)
    device = torch.device(torch_device_type)
    nl, spc, max_pos, n_chunks = 2, 8, 4096, 2
    head_bytes, rope = 512 + 4 * 4, 64
    row_bytes = head_bytes + rope * 2
    assert row_bytes == 656

    cache_bf16, cache_f32 = _cos_sin_cache(max_pos, rope, device)
    host = []
    for _ in range(n_chunks):
        content = torch.randint(0, 256, (1, nl, spc, head_bytes), dtype=torch.uint8)
        window = torch.randn(1, nl, spc, rope, dtype=_DTYPE).view(torch.uint8)
        host.append(torch.cat([content, window], dim=-1).pin_memory())
    slots = [
        torch.zeros(1, nl, spc, row_bytes, dtype=torch.uint8, device=device)
        for _ in range(n_chunks)
    ]
    old_sts, cur_sts = [128, 512], [640, 96]
    spec = cuda_ops.CBGroupSpec(
        paged_kv_ptrs=0,
        temp_buffer_ptrs=[s.data_ptr() for s in slots],
        num_layers=nl,
        slot_tokens=spc,
        hidden_elems=row_bytes,
        element_size=1,
        engine_kv_format=lmcache_native.EngineKVFormat.NL_X_NB_BS_HS,
        page_buffer_size=1,
        block_size=1,
        head_size=row_bytes,
        slot_mapping_base=0,
        slot_mapping_capacity=0,
        cos_sin_cache=cache_bf16.data_ptr(),
        rot_dim=rope,
        rope_num_kv_heads=1,
        rope_head_stride=row_bytes // 2,
        key_scalar_type=15,
        cache_scalar_type=15,
        is_neox=False,
        rope_base_offset=head_bytes,
    )
    cuda_ops.execute_cb_retrieve_plan_flat(
        device,
        1 << 26,
        [spec],
        np.asarray(
            [
                (slots[i].data_ptr(), host[i].data_ptr(), nl * spc * row_bytes, 0)
                for i in range(n_chunks)
            ],
            dtype=np.int64,
        ),
        np.asarray(
            [(0, i, old_sts[i], cur_sts[i]) for i in range(n_chunks)], dtype=np.int64
        ),
        np.zeros((0, 4), dtype=np.int64),
        np.asarray([(n_chunks, n_chunks, 0)], dtype=np.int64),
    )
    torch_dev.synchronize()

    half = rope // 2
    ramp = torch.arange(spc, device=device).repeat(nl)
    for i in range(n_chunks):
        rows = host[i][0].reshape(nl * spc, row_bytes).to(device)
        got = slots[i][0].reshape(nl * spc, row_bytes)
        assert torch.equal(got[:, :head_bytes], rows[:, :head_bytes])
        win = rows[:, head_bytes:].contiguous().view(_DTYPE).to(torch.float32)
        z = torch.complex(win[:, 0::2], win[:, 1::2])
        old, new = cache_f32[old_sts[i] + ramp], cache_f32[cur_sts[i] + ramp]
        z = z * torch.complex(old[:, :half], old[:, half:]).conj()
        z = z * torch.complex(new[:, :half], new[:, half:])
        torch.testing.assert_close(
            got[:, head_bytes:].contiguous().view(_DTYPE).to(torch.float32),
            torch.view_as_real(z).flatten(1),
            atol=3e-2,
            rtol=3e-2,
        )


def test_declared_view_window_fits_the_row():
    """584-byte uint8 row viewed as 292 bf16 elements, 64 rope dims at element 224:
    the 8 scale bytes trail the window, so it fits without ending the row."""
    fused, per_head, n_heads, rot_offset = _cb_group_rope_geometry(
        _group(), 1, 584, 64, 0, rot=(224, 64), row_elems=292
    )
    assert (fused, per_head, n_heads, rot_offset) == (False, 292, 1, 224)


def test_view_window_past_the_row_is_a_side_plane():
    """A 132-byte indexer row (66 bf16 elements) cannot hold the main-KV window:
    a distinct error so the planner skips the plane instead of declining."""
    with pytest.raises(RopeWindowDoesNotFit):
        _cb_group_rope_geometry(_group(), 1, 132, 64, 0, rot=(224, 64), row_elems=66)


def test_float_window_past_the_row_declines_the_plan():
    """On a float row the same misfit is a misdeclared window, not a side plane:
    a plain error, so the planner declines instead of scattering un-rotated KV."""
    with pytest.raises(RuntimeError) as excinfo:
        _cb_group_rope_geometry(_group(), 1, 66, 64, 0, rot=(224, 64))
    assert not isinstance(excinfo.value, RopeWindowDoesNotFit)


def test_compressed_group_is_rotatable():
    """Compressed groups are no longer refused (the kernel steps positions)."""
    group = SimpleNamespace(
        tokens_per_block=64, slots_per_block=32, engine_kv_format=None
    )
    assert _cb_group_rope_geometry(group, 1, 576, 64, 0, rot=(512, 64)) == (
        False,
        576,
        1,
        512,
    )


def test_rot_for_group_view_entry_rotates_uint8():
    state = _CBRopeState(
        head_size=584,
        is_neox_style=False,
        cos_sin_caches=[torch.zeros(8, 64)],
        group_to_cache=[0, 0],
        group_rot=[(224, 64, 15), (512, 64)],
    )
    assert state.rot_for_group(0, torch.uint8, 584) == (224, 64)
    assert state.view_scalar_for_group(0) == 15
    assert state.rot_for_group(1, torch.uint8) is None  # no view: quantized skip
    assert state.rot_for_group(1, torch.bfloat16) == (512, 64)
    assert state.view_scalar_for_group(1) is None


@_gpu
def test_native_plan_view_window_with_stride():
    """uint8 584-byte rows, bf16 rope dims at byte 448, one slot per two tokens: the
    plan rotates the view at element 224 by positions st + 2*j, nothing else."""
    cuda_ops = _cuda_ops()
    if not hasattr(cuda_ops, "execute_cb_retrieve_plan_flat"):
        pytest.skip("cuda_ops build lacks execute_cb_retrieve_plan_flat")
    torch.manual_seed(2)
    device = torch.device(torch_device_type)
    nl, spc, max_pos = 2, 8, 4096
    row, view_off, width, stride = 584, 224, _ROPE, 2
    n_chunks = 2
    cache_bf16, cache_f32 = _cos_sin_cache(max_pos, width, device)
    host = [
        torch.randint(0, 255, (1, nl, spc, row), dtype=torch.uint8).pin_memory()
        for _ in range(n_chunks)
    ]
    # Make the viewed window finite bf16 values (random bytes may be NaN/Inf).
    for h in host:
        win = h[0].view(nl * spc, row)[:, 2 * view_off : 2 * (view_off + width)]
        win.copy_(torch.randn(nl * spc, width).to(torch.bfloat16).view(torch.uint8))
    slots = [
        torch.zeros(1, nl, spc, row, dtype=torch.uint8, device=device)
        for _ in range(n_chunks)
    ]
    old_sts, cur_sts = [128, 512], [640, 96]
    try:
        spec = cuda_ops.CBGroupSpec(
            paged_kv_ptrs=0,
            temp_buffer_ptrs=[s.data_ptr() for s in slots],
            num_layers=nl,
            slot_tokens=spc,
            hidden_elems=row,
            element_size=1,
            engine_kv_format=lmcache_native.EngineKVFormat.NL_X_NB_BSV_BSS,
            page_buffer_size=1,
            block_size=1,
            head_size=row,
            slot_mapping_base=0,
            slot_mapping_capacity=0,
            cos_sin_cache=cache_bf16.data_ptr(),
            rot_dim=width,
            rope_num_kv_heads=1,
            rope_head_stride=row // 2,  # 292 bf16 elements per row
            key_scalar_type=15,  # the bf16 VIEW of the uint8 row
            is_neox=False,
            rope_base_offset=2 * view_off,
            cache_scalar_type=15,
            pos_stride=stride,
        )
    except TypeError:
        pytest.skip("cuda_ops build predates CBGroupSpec.pos_stride")
    chunk_bytes = nl * spc * row
    staging = [
        (slots[i].data_ptr(), host[i].data_ptr(), chunk_bytes, 0)
        for i in range(n_chunks)
    ]
    ropes = [(0, i, old_sts[i], cur_sts[i]) for i in range(n_chunks)]
    cuda_ops.execute_cb_retrieve_plan_flat(
        device,
        1 << 26,
        [spec],
        np.asarray(staging, dtype=np.int64),
        np.asarray(ropes, dtype=np.int64),
        np.zeros((0, 4), dtype=np.int64),
        np.asarray([(len(staging), len(ropes), 0)], dtype=np.int64),
    )
    torch_dev.synchronize()
    half = width // 2
    for i in range(n_chunks):
        before = host[i][0].view(nl * spc, row).to(device)
        after = slots[i][0].view(nl * spc, row)
        lo, hi = 2 * view_off, 2 * (view_off + width)
        assert torch.equal(after[:, :lo], before[:, :lo]), (
            f"chunk {i}: fp8 bytes changed"
        )
        assert torch.equal(after[:, hi:], before[:, hi:]), (
            f"chunk {i}: trailing bytes changed"
        )
        win_before = (
            before[:, lo:hi].contiguous().view(torch.bfloat16).to(torch.float32)
        )
        ramp = (torch.arange(spc, device=device) * stride).repeat(nl)
        old_pos, new_pos = old_sts[i] + ramp, cur_sts[i] + ramp
        x, y = win_before[:, 0::2], win_before[:, 1::2]
        co, so = cache_f32[old_pos, :half], cache_f32[old_pos, half:]
        cn, sn = cache_f32[new_pos, :half], cache_f32[new_pos, half:]
        xr, yr = x * co + y * so, y * co - x * so
        ref = torch.empty_like(win_before)
        ref[:, 0::2] = xr * cn - yr * sn
        ref[:, 1::2] = yr * cn + xr * sn
        got = after[:, lo:hi].contiguous().view(torch.bfloat16).to(torch.float32)
        torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


def test_register_rope_accepts_view_windows():
    """(offset, width, at_scalar) registers as a view window, (offset, width) stays
    plain, and a bad scalar fails at registration."""
    # Standard
    from unittest.mock import MagicMock

    # First Party
    from lmcache.v1.multiprocess.modules.blend.module import BlendModule

    def _engine():
        eng = MagicMock()
        eng._cb_rope_state = {}
        eng._transfer_module.get_and_touch_context_entry.return_value = SimpleNamespace(
            cache_context=SimpleNamespace(
                kv_layer_groups_manager=SimpleNamespace(
                    kernel_groups=[SimpleNamespace(engine_group_idx=0)]
                )
            )
        )
        eng.cb_register_rope = BlendModule.cb_register_rope.__get__(eng)
        return eng

    cache = SimpleNamespace(to_tensor=lambda: torch.ones(16, 8))
    eng = _engine()
    eng.cb_register_rope(
        instance_id=7,
        cos_sin_caches_ipc=[cache],
        head_size=584,
        is_neox_style=False,
        group_to_cache=[0],
        group_rot=[[224, 64, 15], [512, 64], []],
    )
    state = eng._cb_rope_state[7]
    assert state.group_rot == [(224, 64, 15), (512, 64), None]
    assert state.view_scalar_for_group(0) == 15
    assert state.rot_for_group(0, torch.uint8, 584) == (224, 64)
    assert state.rot_for_group(1, torch.uint8) is None

    with pytest.raises(ValueError, match="scalar type"):
        _engine().cb_register_rope(
            instance_id=8,
            cos_sin_caches_ipc=[cache],
            head_size=584,
            is_neox_style=False,
            group_to_cache=[0],
            group_rot=[[224, 64, 99]],
        )
    # A view window must name its offset: offset 0 would take the head path.
    with pytest.raises(ValueError, match="offset > 0"):
        _engine().cb_register_rope(
            instance_id=9,
            cos_sin_caches_ipc=[cache],
            head_size=584,
            is_neox_style=False,
            group_to_cache=[0],
            group_rot=[[0, 64, 15]],
        )
    # A uint8 group past the declared map is skipped, as before views.
    assert state.rot_for_group(5, torch.uint8) is None
