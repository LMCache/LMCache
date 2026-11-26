# SPDX-License-Identifier: Apache-2.0
"""vLLM CPU attention KV layout: K transposed per (block, head) (#6748).

vLLM's CPU attention registers ``[NB, NH, BS, 2 * HS]`` and declares HND, like a
standard fused-K/V cache, but its ``vec`` / ``vec16`` kernels store each
(block, head) region as K transposed (``[HS, BS]``) then V (``[BS, HS]``), not
``BS`` rows of ``[K | V]``. The connector declares this packing in
``LayoutHints``.

These tests pin that a declared CPU packing is converted to standard
``[K | V]`` rows on gather and back on scatter, bit-exact against
independently built bytes, and that caches without the hint are unchanged.
"""

# Standard
from typing import cast

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_device_type
from lmcache.v1.client.transfer_context.base import (
    gather_paged_kv_to_cpu,
    scatter_cpu_to_paged_kv,
)
from lmcache.v1.common.kv_format.types import LayoutHints

# TODO(piluiz): hint key and value names are placeholders until settled in #6748.
PACKING_KEY = "head_packing"
CPU_PACKING = "kt_v"  # K transposed, then V (vLLM CPU ISA vec / vec16)
CPU_HINTS = {"kv_layout": "HND", PACKING_KEY: CPU_PACKING}
STANDARD_HINTS = {"kv_layout": "HND"}

NL, NB, NH = 2, 8, 2
BLOCKS_PER_CHUNK = 4
# Shuffled, so a mix-up between logical and physical block order shows.
BLOCK_IDS = [5, 2, 7, 0, 3, 6, 1, 4]
DTYPE = torch.bfloat16

# vec uses head sizes divisible by 32; vec16 those divisible by 16 but not 32.
HEAD_SIZES = [64, 80, 112]
BLOCK_SIZES = [16, 32]


# ---------------------------------------------------------------- helpers


def _kv_per_block(hs: int, bs: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Known K and V for every physical block: ``[NL, NB, BS, NH, HS]`` each."""
    torch.manual_seed(0)
    k = torch.randn(NL, NB, bs, NH, hs).to(DTYPE)
    v = torch.randn(NL, NB, bs, NH, hs).to(DTYPE)
    return k, v


def _caches_in_cpu_layout(k: torch.Tensor, v: torch.Tensor) -> list[torch.Tensor]:
    """Per-layer caches ``[NB, NH, BS, 2 * HS]`` as vLLM's CPU kernel writes
    them: per (block, head), K as ``[HS, BS]`` then V as ``[BS, HS]``."""
    nl, nb, bs, nh, hs = k.shape
    # One region per (layer, block, head): K as [HS, BS], then V as [BS, HS].
    k_t = k.permute(0, 1, 3, 4, 2).reshape(nl, nb, nh, hs * bs)
    v_rows = v.permute(0, 1, 3, 2, 4).reshape(nl, nb, nh, bs * hs)
    regions = torch.cat([k_t, v_rows], dim=-1).view(nl, nb, nh, bs, 2 * hs)
    return [regions[layer].clone() for layer in range(nl)]


def _caches_in_standard_layout(k: torch.Tensor, v: torch.Tensor) -> list[torch.Tensor]:
    """Per-layer caches ``[NB, NH, BS, 2 * HS]`` with ``[K | V]`` per token."""
    rows = torch.cat([k, v], dim=-1).permute(0, 1, 3, 2, 4)  # [NL, NB, NH, BS, 2HS]
    return [rows[layer].contiguous() for layer in range(k.shape[0])]


def _standard_chunks(k: torch.Tensor, v: torch.Tensor) -> list[torch.Tensor]:
    """What LMCache should store: per chunk ``[NL, tokens, NH * 2 * HS]``,
    ``[K | V]`` per (token, head), blocks in ``BLOCK_IDS`` order."""
    nl, _, bs, nh, hs = k.shape
    rows = torch.cat([k, v], dim=-1)  # [NL, NB, BS, NH, 2HS]
    chunks = []
    for start in range(0, len(BLOCK_IDS), BLOCKS_PER_CHUNK):
        ids = BLOCK_IDS[start : start + BLOCKS_PER_CHUNK]
        chunks.append(rows[:, ids].reshape(nl, len(ids) * bs, nh * 2 * hs))
    return chunks


def _as_dict(caches: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    """vLLM-style ``{layer name: cache}`` mapping."""
    return {f"model.layers.{i}.self_attn.attn": c for i, c in enumerate(caches)}


# TODO(piluiz): drop the casts once LayoutHints declares the packing key.
def _gather(caches: list[torch.Tensor], hints: dict[str, str]) -> list[torch.Tensor]:
    return gather_paged_kv_to_cpu(
        _as_dict(caches),
        BLOCK_IDS,
        BLOCKS_PER_CHUNK,
        layout_hints=cast(LayoutHints, hints),
    )


def _scatter(
    caches: list[torch.Tensor],
    chunks: list[torch.Tensor],
    hints: dict[str, str],
    skip_first_n_tokens: int = 0,
) -> None:
    scatter_cpu_to_paged_kv(
        _as_dict(caches),
        BLOCK_IDS,
        chunks,
        BLOCKS_PER_CHUNK,
        skip_first_n_tokens=skip_first_n_tokens,
        layout_hints=cast(LayoutHints, hints),
    )


def _same_values(chunk: torch.Tensor, expected: torch.Tensor) -> bool:
    # Chunks may carry an extra size-1 plane axis; compare the values.
    return torch.equal(chunk.reshape(expected.shape), expected)


# ---------------------------------------------------------------- store (gather)


@pytest.mark.parametrize("bs", BLOCK_SIZES)
@pytest.mark.parametrize("hs", HEAD_SIZES)
def test_gather_cpu_packing_gives_standard_rows(hs: int, bs: int) -> None:
    k, v = _kv_per_block(hs, bs)
    chunks = _gather(_caches_in_cpu_layout(k, v), CPU_HINTS)
    expected = _standard_chunks(k, v)
    assert len(chunks) == len(expected)
    for chunk, want in zip(chunks, expected, strict=True):
        assert _same_values(chunk, want)


@pytest.mark.parametrize("hs", HEAD_SIZES)
def test_gather_without_hint_is_unchanged(hs: int) -> None:
    """A standard HND cache (no packing hint) is stored exactly as before."""
    k, v = _kv_per_block(hs, 32)
    chunks = _gather(_caches_in_standard_layout(k, v), STANDARD_HINTS)
    for chunk, want in zip(chunks, _standard_chunks(k, v), strict=True):
        assert _same_values(chunk, want)


# ---------------------------------------------------------------- load (scatter)


@pytest.mark.parametrize("bs", BLOCK_SIZES)
@pytest.mark.parametrize("hs", HEAD_SIZES)
def test_scatter_standard_rows_into_cpu_packing(hs: int, bs: int) -> None:
    k, v = _kv_per_block(hs, bs)
    caches = [torch.zeros(NB, NH, bs, 2 * hs, dtype=DTYPE) for _ in range(NL)]
    _scatter(caches, _standard_chunks(k, v), CPU_HINTS)
    for got, want in zip(caches, _caches_in_cpu_layout(k, v), strict=True):
        assert torch.equal(got, want)


def test_scatter_leaves_chunks_unchanged() -> None:
    """The chunks may be views of LMCache's shared memory: loading must not
    convert them in place."""
    k, v = _kv_per_block(64, 32)
    chunks = _standard_chunks(k, v)
    before = [c.clone() for c in chunks]
    caches = [torch.zeros(NB, NH, 32, 128, dtype=DTYPE) for _ in range(NL)]
    _scatter(caches, chunks, CPU_HINTS)
    for chunk, original in zip(chunks, before, strict=True):
        assert torch.equal(chunk, original)


def test_scatter_skips_prefix_blocks() -> None:
    """Blocks already in the engine's cache (skip_first_n_tokens) are left
    alone; the rest are written in the CPU layout."""
    hs, bs, skip_blocks = 64, 32, 2
    k, v = _kv_per_block(hs, bs)
    caches = [torch.zeros(NB, NH, bs, 2 * hs, dtype=DTYPE) for _ in range(NL)]
    _scatter(
        caches, _standard_chunks(k, v), CPU_HINTS, skip_first_n_tokens=skip_blocks * bs
    )
    want = _caches_in_cpu_layout(k, v)
    # skip_first_n_tokens counts from the start of the request, i.e. the
    # first chunk's first blocks.
    skipped = set(BLOCK_IDS[:skip_blocks])
    for got, expected in zip(caches, want, strict=True):
        for block in range(NB):
            if block in skipped:
                assert not got[block].any()
            else:
                assert torch.equal(got[block], expected[block])


# ---------------------------------------------------- round trip, hint values


def test_round_trip_restores_cpu_bytes() -> None:
    """CPU -> LMCache -> CPU gives back the same bytes. Copying the regions
    unchanged both ways would too, so the tests above compare against
    standard rows instead."""
    k, v = _kv_per_block(80, 32)
    source = _caches_in_cpu_layout(k, v)
    chunks = _gather(source, CPU_HINTS)
    target = [torch.zeros_like(c) for c in source]
    _scatter(target, chunks, CPU_HINTS)
    for got, want in zip(target, source, strict=True):
        assert torch.equal(got, want)


def test_unknown_packing_is_rejected() -> None:
    """An undeclared packing must fail loudly, not be copied as standard."""
    k, v = _kv_per_block(64, 32)
    with pytest.raises(ValueError):
        _gather(_caches_in_cpu_layout(k, v), {"kv_layout": "HND", PACKING_KEY: "bogus"})


# ---------------------------------------------------------------- vLLM's own CPU kernel

requires_vllm_cpu = pytest.mark.skipif(
    torch_device_type != "cpu", reason="needs vLLM's CPU build (CPU attention kernels)"
)


def _caches_from_vllm_kernel(k: torch.Tensor, v: torch.Tensor) -> list[torch.Tensor]:
    """Write ``k``/``v`` with vLLM's own CPU kernel, as vLLM does in prefill."""
    ops = pytest.importorskip("vllm._custom_ops")
    cpu_attn = pytest.importorskip("vllm.v1.attention.backends.cpu_attn")
    nl, nb, bs, nh, hs = k.shape
    isa = cpu_attn._get_attn_isa(DTYPE, bs, hs)
    if isa not in ("vec", "vec16"):
        pytest.skip(f"vLLM picked CPU attention ISA {isa!r}, not vec / vec16")
    slots = torch.arange(nb * bs)  # token t -> block t // bs, offset t % bs
    caches = []
    for layer in range(nl):
        cache = torch.zeros(nb, nh, bs, 2 * hs, dtype=DTYPE)  # declared shape
        k_cache, v_cache = cache.view(nb, nh, 2 * bs, hs).chunk(2, dim=2)  # vLLM's view
        ops.cpu_attn_reshape_and_cache(
            k[layer].reshape(nb * bs, nh, hs),
            v[layer].reshape(nb * bs, nh, hs),
            k_cache,
            v_cache,
            slots,
            isa,
        )
        caches.append(cache)
    return caches


@requires_vllm_cpu
@pytest.mark.parametrize("hs", HEAD_SIZES)
def test_helper_matches_vllm_kernel(hs: int) -> None:
    """The CPU layout the tests above build by hand is what vLLM writes."""
    k, v = _kv_per_block(hs, 32)
    for got, want in zip(
        _caches_from_vllm_kernel(k, v), _caches_in_cpu_layout(k, v), strict=True
    ):
        assert torch.equal(got, want)


@requires_vllm_cpu
@pytest.mark.parametrize("hs", HEAD_SIZES)
def test_gather_vllm_kernel_caches_gives_standard_rows(hs: int) -> None:
    """Bit-exact against vLLM's kernel: KV written by vLLM's CPU attention is
    stored as LMCache's standard rows."""
    k, v = _kv_per_block(hs, 32)
    chunks = _gather(_caches_from_vllm_kernel(k, v), CPU_HINTS)
    for chunk, want in zip(chunks, _standard_chunks(k, v), strict=True):
        assert _same_values(chunk, want)
