# SPDX-License-Identifier: Apache-2.0
"""GPU tests for the direct copy-engine transfer (``cudaMemcpyBatchAsync``).

``execute_direct_copy_transfer`` must produce exactly the bytes the staged
kernel path produces: for each eligible layout and both directions, the same
pinned host objects and the same random paged buffers are pushed through the
block transfer kernel (via a GPU staging copy) and through the direct path, and
the results are compared bit for bit. The plan exercises several chunks, a
skipped block prefix, a two-kernel-group object (non-zero byte offset in the
object), a padded MLA block stride, and a small pin-chunk alignment so entries
are split at the allocator's virtual boundaries. Layers packed side by side in
every block (vLLM's block-outermost layouts) take the 2-D copy path; those
tests also check how many copies were issued.
"""

# Standard
from dataclasses import dataclass, replace
import random

# Third Party
import pytest
import torch

# First Party
from lmcache import torch_dev, torch_device_type

pytest.importorskip(
    "lmcache.cuda_ops",
    reason="Requires CUDA extension lmcache.cuda_ops",
)

# First Party
import lmcache.cuda_ops as cuda_ops  # noqa: E402
import lmcache.lmcache_native as lmcache_native  # noqa: E402

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not (torch_dev.is_available() and torch_device_type == "cuda"),
        reason="Requires CUDA backend",
    ),
    pytest.mark.skipif(
        not hasattr(cuda_ops, "execute_direct_copy_transfer")
        or not cuda_ops.batch_memcpy_supported(),
        reason=(
            "cudaMemcpyBatchAsync unavailable (needs CUDA >= 12.8 or ROCm/HIP >= 7.15)"
        ),
    ),
]

Fmt = lmcache_native.EngineKVFormat
H2D = lmcache_native.TransferDirection.H2D
D2H = lmcache_native.TransferDirection.D2H

_NB = 64  # paged blocks per layer
_DTYPE = torch.bfloat16


@dataclass(frozen=True)
class _Geometry:
    """One kernel group's paged layout."""

    fmt: "Fmt"
    nl: int
    kv_size: int
    nh: int
    hs: int
    bs: int
    block_stride_elems: int = 0  # padded dim-0 stride (MLA only), 0 = tight
    dtype: torch.dtype = _DTYPE

    @property
    def row_elems(self) -> int:
        return self.nh * self.hs

    @property
    def tight_block_elems(self) -> int:
        return self.bs * self.row_elems


def _rand(shape: list[int], dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if dtype.is_floating_point:
        return torch.rand(shape, dtype=dtype, device=device)
    return torch.randint(0, 256, shape, dtype=dtype, device=device)


def _paged_tensors(g: _Geometry, device: torch.device) -> list[torch.Tensor]:
    """Random paged buffers in the physical layout of ``g.fmt``."""
    nb, bs, nh, hs, nl = _NB, g.bs, g.nh, g.hs, g.nl

    def rnd(shape: list[int]) -> torch.Tensor:
        return _rand(shape, g.dtype, device)

    if g.fmt == Fmt.NL_X_TWO_NB_BS_NH_HS:
        return [rnd([2, nb, bs, nh, hs]) for _ in range(nl)]
    if g.fmt == Fmt.NL_X_NB_TWO_BS_NH_HS:
        return [rnd([nb, 2, bs, nh, hs]) for _ in range(nl)]
    if g.fmt == Fmt.NB_NL_TWO_BS_NH_HS:
        return [rnd([nb, nl, 2, bs, nh, hs])]
    if g.fmt == Fmt.NL_X_NB_BS_HS:
        if g.block_stride_elems:
            # Pool-shared rows: each block row is wider than bs * hs, the
            # group views the leading bs * hs elements (dim-0 stride padded,
            # tokens contiguous inside the block).
            return [
                rnd([nb, g.block_stride_elems])[:, : bs * hs].view(nb, bs, hs)
                for _ in range(nl)
            ]
        return [rnd([nb, bs, hs]) for _ in range(nl)]
    if g.fmt in (
        Fmt.NL_X_NB_BS_NH_TWO_HS,
        Fmt.NL_X_NB_BS_NH_CS,
        Fmt.NL_X_NB_BS_NH_HS,
    ):
        return [rnd([nb, bs, nh, hs]) for _ in range(nl)]
    # HND layouts: heads before block tokens.
    if g.fmt == Fmt.NL_X_TWO_NB_NH_BS_HS:
        return [rnd([2, nb, nh, bs, hs]) for _ in range(nl)]
    if g.fmt == Fmt.NL_X_NB_TWO_NH_BS_HS:
        return [rnd([nb, 2, nh, bs, hs]) for _ in range(nl)]
    if g.fmt == Fmt.NB_NL_TWO_NH_BS_HS:
        return [rnd([nb, nl, 2, nh, bs, hs])]
    if g.fmt == Fmt.NL_X_NB_NH_BS_CS:
        return [rnd([nb, nh, bs, hs]) for _ in range(nl)]
    raise ValueError(f"unsupported test format {g.fmt}")


def _shape_desc(g: _Geometry) -> "lmcache_native.PageBufferShapeDesc":
    sd = lmcache_native.PageBufferShapeDesc()
    sd.kv_size = g.kv_size
    sd.nl = g.nl
    sd.nb = _NB
    sd.bs = g.bs
    sd.nh = g.nh
    sd.hs = g.hs
    sd.element_size = g.dtype.itemsize
    sd.block_stride_elems = g.block_stride_elems
    return sd


def _object_bytes(g: _Geometry, slots: int) -> int:
    return g.kv_size * g.nl * slots * g.row_elems * g.dtype.itemsize


_GEOMETRIES = {
    "vllm_nhd": _Geometry(Fmt.NL_X_TWO_NB_BS_NH_HS, nl=3, kv_size=2, nh=2, hs=16, bs=8),
    "flashinfer": _Geometry(
        Fmt.NL_X_NB_TWO_BS_NH_HS, nl=3, kv_size=2, nh=2, hs=16, bs=8
    ),
    "cross_layer": _Geometry(
        Fmt.NB_NL_TWO_BS_NH_HS, nl=3, kv_size=2, nh=2, hs=16, bs=8
    ),
    "mla": _Geometry(Fmt.NL_X_NB_BS_HS, nl=3, kv_size=1, nh=1, hs=64, bs=8),
    "mla_padded": _Geometry(
        Fmt.NL_X_NB_BS_HS, nl=3, kv_size=1, nh=1, hs=64, bs=8, block_stride_elems=8 * 96
    ),
    "fused_nhd": _Geometry(
        Fmt.NL_X_NB_BS_NH_TWO_HS, nl=3, kv_size=1, nh=2, hs=32, bs=8
    ),
    "cs_nhd": _Geometry(Fmt.NL_X_NB_BS_NH_CS, nl=3, kv_size=1, nh=2, hs=32, bs=8),
    "sglang_component": _Geometry(
        Fmt.NL_X_NB_BS_NH_HS, nl=3, kv_size=1, nh=2, hs=16, bs=8
    ),
    # With a single head, HND and NHD blocks hold the same bytes, so these
    # take the direct path like their NHD twins.
    "hnd_nh1_vllm": _Geometry(
        Fmt.NL_X_TWO_NB_NH_BS_HS, nl=3, kv_size=2, nh=1, hs=64, bs=8
    ),
    "hnd_nh1_flashinfer": _Geometry(
        Fmt.NL_X_NB_TWO_NH_BS_HS, nl=3, kv_size=2, nh=1, hs=64, bs=8
    ),
    "hnd_nh1_cross_layer": _Geometry(
        Fmt.NB_NL_TWO_NH_BS_HS, nl=3, kv_size=2, nh=1, hs=64, bs=8
    ),
    "hnd_nh1_cs": _Geometry(Fmt.NL_X_NB_NH_BS_CS, nl=3, kv_size=1, nh=1, hs=64, bs=8),
}

_CHUNK_TOKENS = 32  # 4 blocks of 8 tokens per chunk
_NUM_CHUNKS = 3
_SKIP_BLOCKS_FIRST_CHUNK = 1
_PIN_ALIGNMENT = 1 << 12  # 4 KB: forces entry splitting in the test objects


def _kernel_reference(
    groups: list[_Geometry],
    paged: list[list[torch.Tensor]],
    host_objs: list[torch.Tensor],
    block_ids: list[list[int]],
    direction: "lmcache_native.TransferDirection",
    device: torch.device,
) -> None:
    """Run the staged kernel path chunk by chunk (batch size 1)."""
    offsets = [0]
    for g in groups:
        offsets.append(offsets[-1] + _object_bytes(g, _CHUNK_TOKENS))
    blocks_per_chunk = _CHUNK_TOKENS // groups[0].bs
    for chunk_idx, host_obj in enumerate(host_objs):
        # Zeroed so the skipped block prefix reads back as zero, like the
        # untouched pinned object on the direct path.
        staging = torch.zeros_like(host_obj, device=device)
        if direction == H2D:
            staging.copy_(host_obj)
        skip = _SKIP_BLOCKS_FIRST_CHUNK if chunk_idx == 0 else 0
        for gi, g in enumerate(groups):
            ptrs = torch.tensor(
                [t.data_ptr() for t in paged[gi]], dtype=torch.int64, device=device
            )
            ids = torch.tensor(
                block_ids[gi][
                    chunk_idx * blocks_per_chunk : (chunk_idx + 1) * blocks_per_chunk
                ],
                dtype=torch.int64,
                device=device,
            )
            region = staging[offsets[gi] : offsets[gi + 1]]
            cuda_ops.multi_layer_block_kv_transfer(
                ptrs,
                [region.data_ptr()],
                ids,
                device,
                direction,
                _shape_desc(g),
                _CHUNK_TOKENS,
                g.fmt,
                skip,
            )
        if direction == D2H:
            host_obj.copy_(staging)
    torch_dev.synchronize(device)


def _direct(
    groups: list[_Geometry],
    paged: list[list[torch.Tensor]],
    host_objs: list[torch.Tensor],
    block_ids: list[list[int]],
    direction: "lmcache_native.TransferDirection",
    device: torch.device,
    alignment: int = _PIN_ALIGNMENT,
) -> int:
    """Run the direct path; returns the number of copies it submitted."""
    offset = 0
    specs = []
    for gi, g in enumerate(groups):
        specs.append(
            cuda_ops.DirectCopyGroupSpec(
                [t.data_ptr() for t in paged[gi]],
                _shape_desc(g),
                g.fmt,
                _CHUNK_TOKENS,
                offset,
                block_ids[gi],
            )
        )
        offset += _object_bytes(g, _CHUNK_TOKENS)
    objects = []
    for chunk_idx, host_obj in enumerate(host_objs):
        skip = _SKIP_BLOCKS_FIRST_CHUNK if chunk_idx == 0 else 0
        objects.append(
            cuda_ops.DirectCopyObject(
                host_obj.data_ptr(),
                # Distinct virtual offsets so pin-boundary splitting differs
                # per object and is not aligned with the object start.
                chunk_idx * host_obj.nbytes + 1000,
                host_obj.nbytes,
                chunk_idx,
                [skip] * len(groups),
            )
        )
    num_copies = cuda_ops.execute_direct_copy_transfer(
        direction, device, alignment, specs, objects
    )
    torch_dev.synchronize(device)
    return num_copies


def _pinned_objects(groups: list[_Geometry], fill: bool) -> list[torch.Tensor]:
    nbytes = sum(_object_bytes(g, _CHUNK_TOKENS) for g in groups)
    objs = []
    for _ in range(_NUM_CHUNKS):
        t = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        if fill:
            t.copy_(torch.randint(0, 256, (nbytes,), dtype=torch.uint8))
        else:
            t.zero_()
        objs.append(t)
    return objs


def _block_ids(groups: list[_Geometry]) -> list[list[int]]:
    blocks_per_chunk = _CHUNK_TOKENS // groups[0].bs
    total = blocks_per_chunk * _NUM_CHUNKS
    return [random.sample(range(_NB), total) for _ in groups]


def _clone_paged(paged: list[list[torch.Tensor]]) -> list[list[torch.Tensor]]:
    """Clone keeping the physical strides (the padded MLA case)."""
    return [
        [
            torch.empty_strided(
                t.shape, t.stride(), dtype=t.dtype, device=t.device
            ).copy_(t)
            for t in layer_ptrs
        ]
        for layer_ptrs in paged
    ]


def _flat_paged(paged: list[list[torch.Tensor]]) -> list[torch.Tensor]:
    return [t for layer_ptrs in paged for t in layer_ptrs]


def _bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Compare raw bits: the host objects hold random bytes, some of which
    decode to bf16 NaNs that ``torch.equal`` would report as unequal."""
    return torch.equal(a.view(torch.uint8), b.view(torch.uint8))


@pytest.fixture(autouse=True)
def _seed() -> None:
    random.seed(1234)
    torch.manual_seed(1234)


@pytest.mark.parametrize("name", sorted(_GEOMETRIES))
@pytest.mark.parametrize("direction", [H2D, D2H], ids=["retrieve", "store"])
def test_direct_matches_kernel_single_group(name: str, direction) -> None:
    """Each eligible layout scatters/gathers exactly like the kernel path."""
    device = torch.device("cuda:0")
    groups = [_GEOMETRIES[name]]
    paged_kernel = [_paged_tensors(groups[0], device)]
    paged_direct = _clone_paged(paged_kernel)
    block_ids = _block_ids(groups)

    if direction == H2D:
        host_kernel = _pinned_objects(groups, fill=True)
        host_direct = [t.clone().pin_memory() for t in host_kernel]
    else:
        host_kernel = _pinned_objects(groups, fill=False)
        host_direct = _pinned_objects(groups, fill=False)

    _kernel_reference(groups, paged_kernel, host_kernel, block_ids, direction, device)
    _direct(groups, paged_direct, host_direct, block_ids, direction, device)

    if direction == H2D:
        for a, b in zip(
            _flat_paged(paged_kernel), _flat_paged(paged_direct), strict=True
        ):
            assert _bitwise_equal(a, b)
    else:
        for a, b in zip(host_kernel, host_direct, strict=True):
            assert _bitwise_equal(a, b)
        # The skipped prefix block of chunk 0 must stay untouched (zero).
        g = groups[0]
        first_block_bytes = g.tight_block_elems * g.dtype.itemsize
        assert int(host_direct[0][:first_block_bytes].sum()) == 0


@pytest.mark.parametrize("direction", [H2D, D2H], ids=["retrieve", "store"])
def test_direct_matches_kernel_two_groups_in_one_object(direction) -> None:
    """A second kernel group lives at a non-zero byte offset in the object."""
    device = torch.device("cuda:0")
    groups = [_GEOMETRIES["mla"], _GEOMETRIES["vllm_nhd"]]
    paged_kernel = [_paged_tensors(g, device) for g in groups]
    paged_direct = _clone_paged(paged_kernel)
    block_ids = _block_ids(groups)

    if direction == H2D:
        host_kernel = _pinned_objects(groups, fill=True)
        host_direct = [t.clone().pin_memory() for t in host_kernel]
    else:
        host_kernel = _pinned_objects(groups, fill=False)
        host_direct = _pinned_objects(groups, fill=False)

    _kernel_reference(groups, paged_kernel, host_kernel, block_ids, direction, device)
    _direct(groups, paged_direct, host_direct, block_ids, direction, device)

    if direction == H2D:
        for a, b in zip(
            _flat_paged(paged_kernel), _flat_paged(paged_direct), strict=True
        ):
            assert _bitwise_equal(a, b)
    else:
        for a, b in zip(host_kernel, host_direct, strict=True):
            assert _bitwise_equal(a, b)


def _block_outer_paged(
    groups: list[_Geometry], pads: list[int], device: torch.device
) -> tuple[torch.Tensor, list[list[torch.Tensor]]]:
    """Random buffer whose every block packs all layers of all groups side by
    side, each page padded to ``pads[g]`` elements (vLLM's block-outermost
    layouts, e.g. DeepSeek-V4). Returns the buffer and per-layer views."""
    base = _rand([_NB, groups[0].block_stride_elems], groups[0].dtype, device)
    return base, _block_outer_views(base, groups, pads)


def _block_outer_views(
    base: torch.Tensor, groups: list[_Geometry], pads: list[int]
) -> list[list[torch.Tensor]]:
    views, off = [], 0
    for g, pad in zip(groups, pads, strict=True):
        tight = g.tight_block_elems
        views.append(
            [
                base[:, off + i * pad : off + i * pad + tight].view(
                    _NB, g.bs, g.nh, g.hs
                )
                for i in range(g.nl)
            ]
        )
        off += g.nl * pad
    return views


def _block_outer_groups(fmt: "Fmt") -> tuple[list[_Geometry], list[int]]:
    """Two kernel groups sharing every block, like DeepSeek-V4's indexer and
    latent groups: pages padded, a few spare elements at the block end."""
    groups = [
        _Geometry(fmt, nl=5, kv_size=1, nh=1, hs=72, bs=8),
        _Geometry(fmt, nl=4, kv_size=1, nh=1, hs=40, bs=8),
    ]
    pads = [
        g.tight_block_elems + extra for g, extra in zip(groups, (16, 8), strict=True)
    ]
    block_elems = sum(g.nl * p for g, p in zip(groups, pads, strict=True)) + 24
    return [replace(g, block_stride_elems=block_elems) for g in groups], pads


def _dsv41_swa_group() -> tuple[list[_Geometry], list[int]]:
    """DeepSeek-V4.1's sliding-window group as vLLM registers it: HND with one
    head, uint8, 6 layers of 32 x 584 B packed in a 116928 B block."""
    g = _Geometry(
        Fmt.NL_X_NB_NH_BS_CS,
        nl=6,
        kv_size=1,
        nh=1,
        hs=584,
        bs=32,
        block_stride_elems=116928,
        dtype=torch.uint8,
    )
    return [g], [g.tight_block_elems]


_BLOCK_OUTER_CASES = {
    "nhd": lambda: _block_outer_groups(Fmt.NL_X_NB_BS_NH_CS),
    "hnd_nh1": lambda: _block_outer_groups(Fmt.NL_X_NB_NH_BS_CS),
    "dsv41_swa": _dsv41_swa_group,
}


@pytest.mark.parametrize("case", sorted(_BLOCK_OUTER_CASES))
@pytest.mark.parametrize("direction", [H2D, D2H], ids=["retrieve", "store"])
def test_direct_block_outer_layout_matches_kernel(
    case: str, direction: "lmcache_native.TransferDirection"
) -> None:
    """Layers packed side by side in each block move as split 2-D copies."""
    device = torch.device("cuda:0")
    groups, pads = _BLOCK_OUTER_CASES[case]()
    base_kernel, paged_kernel = _block_outer_paged(groups, pads, device)
    base_direct = base_kernel.clone()
    paged_direct = _block_outer_views(base_direct, groups, pads)
    ids = _block_ids(groups[:1])[0]
    block_ids = [ids] * len(groups)  # one engine group: kernel groups share blocks

    if direction == H2D:
        host_kernel = _pinned_objects(groups, fill=True)
        host_direct = [t.clone().pin_memory() for t in host_kernel]
    else:
        host_kernel = _pinned_objects(groups, fill=False)
        host_direct = _pinned_objects(groups, fill=False)

    _kernel_reference(groups, paged_kernel, host_kernel, block_ids, direction, device)
    _direct(groups, paged_direct, host_direct, block_ids, direction, device)

    if direction == H2D:
        assert _bitwise_equal(base_kernel, base_direct)  # padding untouched too
    else:
        for a, b in zip(host_kernel, host_direct, strict=True):
            assert _bitwise_equal(a, b)


@pytest.mark.skipif(torch.version.hip is not None, reason="2-D copies are CUDA-only")
@pytest.mark.parametrize("case", sorted(_BLOCK_OUTER_CASES))
def test_direct_block_outer_layout_issues_one_copy_per_block(case: str) -> None:
    """Without pin-boundary splits, each (kernel group, block) is one copy."""
    device = torch.device("cuda:0")
    groups, pads = _BLOCK_OUTER_CASES[case]()
    _, paged = _block_outer_paged(groups, pads, device)
    ids = _block_ids(groups[:1])[0]
    host = _pinned_objects(groups, fill=True)
    blocks_per_chunk = _CHUNK_TOKENS // groups[0].bs
    expected = len(groups) * (_NUM_CHUNKS * blocks_per_chunk - _SKIP_BLOCKS_FIRST_CHUNK)
    num_copies = _direct(groups, paged, host, [ids] * len(groups), H2D, device, 1 << 30)
    assert num_copies == expected


@pytest.mark.parametrize(
    "hnd", [Fmt.NL_X_TWO_NB_NH_BS_HS, Fmt.NL_X_NB_NH_BS_CS], ids=["kv_split", "cs"]
)
def test_direct_rejects_multi_head_hnd_layout(hnd: "Fmt") -> None:
    """HND layouts with several heads are refused up front instead of copying
    garbage: a paged block is not one contiguous token-major run."""
    device = torch.device("cuda:0")
    g = replace(_GEOMETRIES["vllm_nhd"], fmt=hnd)
    if hnd == Fmt.NL_X_NB_NH_BS_CS:
        g = replace(g, kv_size=1)
    assert g.nh > 1
    assert not cuda_ops.direct_copy_format_supported(hnd, _shape_desc(g))
    paged = _paged_tensors(g, device)
    host = torch.zeros(_object_bytes(g, _CHUNK_TOKENS), dtype=torch.uint8).pin_memory()
    spec = cuda_ops.DirectCopyGroupSpec(
        [t.data_ptr() for t in paged], _shape_desc(g), hnd, _CHUNK_TOKENS, 0, [0] * 4
    )
    obj = cuda_ops.DirectCopyObject(host.data_ptr(), 0, host.nbytes, 0, [0])
    with pytest.raises(RuntimeError, match="not eligible"):
        cuda_ops.execute_direct_copy_transfer(
            H2D, device, _PIN_ALIGNMENT, [spec], [obj]
        )


def test_direct_rejects_out_of_range_block_and_short_object() -> None:
    """Bounds are checked on the host before anything is enqueued."""
    device = torch.device("cuda:0")
    g = _GEOMETRIES["mla"]
    paged = [_paged_tensors(g, device)]
    before = [t.clone() for t in paged[0]]
    host = torch.full(
        (_object_bytes(g, _CHUNK_TOKENS),), 0x5A, dtype=torch.uint8
    ).pin_memory()

    for bad_tail in (_NB, -1):
        spec = cuda_ops.DirectCopyGroupSpec(
            [t.data_ptr() for t in paged[0]],
            _shape_desc(g),
            g.fmt,
            _CHUNK_TOKENS,
            0,
            [0, 1, 2, bad_tail],
        )
        obj = cuda_ops.DirectCopyObject(host.data_ptr(), 0, host.nbytes, 0, [0])
        with pytest.raises(RuntimeError, match="block id"):
            cuda_ops.execute_direct_copy_transfer(
                H2D, device, _PIN_ALIGNMENT, [spec], [obj]
            )
    torch_dev.synchronize(device)
    for orig, cur in zip(before, paged[0], strict=True):
        assert _bitwise_equal(orig, cur)

    spec_ok = cuda_ops.DirectCopyGroupSpec(
        [t.data_ptr() for t in paged[0]],
        _shape_desc(g),
        g.fmt,
        _CHUNK_TOKENS,
        0,
        [0, 1, 2, 3],
    )
    short = cuda_ops.DirectCopyObject(host.data_ptr(), 0, host.nbytes - 1, 0, [0])
    with pytest.raises(RuntimeError, match="past the object size"):
        cuda_ops.execute_direct_copy_transfer(
            H2D, device, _PIN_ALIGNMENT, [spec_ok], [short]
        )


_HND_TWINS = {
    Fmt.NL_X_TWO_NB_NH_BS_HS,
    Fmt.NL_X_NB_TWO_NH_BS_HS,
    Fmt.NB_NL_TWO_NH_BS_HS,
    Fmt.NL_X_NB_NH_BS_CS,
}


def _probe(nh: int) -> "lmcache_native.PageBufferShapeDesc":
    return _shape_desc(_Geometry(Fmt.NL_X_NB_BS_HS, nl=2, kv_size=1, nh=nh, hs=8, bs=4))


@pytest.mark.parametrize("nh", [1, 2])
def test_format_eligibility_table(nh: int) -> None:
    """Token-major contiguous-block layouts qualify; blocked-scale does not;
    HND qualifies only with a single head, where its block holds the same
    bytes as the NHD twin."""
    eligible = {
        Fmt.NB_NL_TWO_BS_NH_HS,
        Fmt.NL_X_TWO_NB_BS_NH_HS,
        Fmt.NL_X_NB_TWO_BS_NH_HS,
        Fmt.NL_X_NB_BS_HS,
        Fmt.NL_X_NB_BS_NH_TWO_HS,
        Fmt.NL_X_NB_BS_NH_CS,
        Fmt.NL_X_NB_BS_NH_HS,
    }
    if nh == 1:
        eligible |= _HND_TWINS
    for fmt in Fmt.__members__.values():
        supported = cuda_ops.direct_copy_format_supported(fmt, _probe(nh))
        assert supported == (fmt in eligible), fmt


def _run_direct_vs_kernel(
    groups: list[_Geometry],
    paged_kernel: list[list[torch.Tensor]],
    paged_direct: list[list[torch.Tensor]],
    host_kernel: list[torch.Tensor],
    block_ids: list[list[int]],
    direction,
    device: torch.device,
) -> int:
    host_direct = (
        [t.clone().pin_memory() for t in host_kernel]
        if direction == H2D
        else _pinned_objects(groups, fill=False)
    )
    _kernel_reference(groups, paged_kernel, host_kernel, block_ids, direction, device)
    num_copies = _direct(
        groups, paged_direct, host_direct, block_ids, direction, device, 1 << 30
    )
    if direction == H2D:
        for a, b in zip(
            _flat_paged(paged_kernel), _flat_paged(paged_direct), strict=True
        ):
            assert _bitwise_equal(a, b)
    else:
        for a, b in zip(host_kernel, host_direct, strict=True):
            assert _bitwise_equal(a, b)
    return num_copies


@pytest.mark.parametrize(
    ("name", "should_coalesce"),
    [
        ("vllm_nhd", True),
        ("mla", True),
        ("cs_nhd", True),
        ("sglang_component", True),
        ("mla_padded", False),
        ("flashinfer", False),
    ],
)
@pytest.mark.parametrize("direction", [H2D, D2H], ids=["retrieve", "store"])
def test_direct_coalesces_contiguous_blocks_and_preserves_padded_stride(
    name: str, should_coalesce: bool, direction
) -> None:
    """Sequential physical block ids coalesce on tight 1-D layouts (fewer ops),
    never coalesce on padded/interleaved strides, and remain bit-exact."""
    device = torch.device("cuda:0")
    g = _GEOMETRIES[name]
    blocks_per_chunk = _CHUNK_TOKENS // g.bs
    block_ids = [list(range(_NUM_CHUNKS * blocks_per_chunk))]
    if g.block_stride_elems:
        raw_k = [
            _rand([_NB, g.block_stride_elems], g.dtype, device) for _ in range(g.nl)
        ]
        raw_d = [t.clone() for t in raw_k]
        paged_k = [[t[:, : g.tight_block_elems].view(_NB, g.bs, g.hs) for t in raw_k]]
        paged_d = [[t[:, : g.tight_block_elems].view(_NB, g.bs, g.hs) for t in raw_d]]
    else:
        raw_k = raw_d = []
        paged_k = [_paged_tensors(g, device)]
        paged_d = _clone_paged(paged_k)
    host_k = _pinned_objects([g], fill=(direction == H2D))
    num_copies = _run_direct_vs_kernel(
        [g], paged_k, paged_d, host_k, block_ids, direction, device
    )
    uncoalesced = (
        g.kv_size * g.nl * (_NUM_CHUNKS * blocks_per_chunk - _SKIP_BLOCKS_FIRST_CHUNK)
    )
    coalesced = g.kv_size * g.nl * _NUM_CHUNKS
    assert num_copies == (coalesced if should_coalesce else uncoalesced)
    if direction == H2D:
        for a, b in zip(raw_k, raw_d, strict=True):
            assert _bitwise_equal(a, b)


@pytest.mark.parametrize("direction", [H2D, D2H], ids=["retrieve", "store"])
def test_direct_duplicate_block_ids_not_coalesced(direction) -> None:
    """Duplicate block ids (e.g. [2, 2, 3, 4]) are never coalesced together."""
    device = torch.device("cuda:0")
    g = _GEOMETRIES["mla"]
    # Chunk 0: 3 runs; chunk 1 ([2, 2, 3, 4]): 2 runs; chunk 2 ([20..23]): 1 run.
    block_ids = [[10, 12, 14, 16, 2, 2, 3, 4, 20, 21, 22, 23]]
    paged_k = [_paged_tensors(g, device)]
    paged_d = _clone_paged(paged_k)
    host_k = _pinned_objects([g], fill=(direction == H2D))
    if direction == H2D:
        blk_bytes = g.tight_block_elems * g.dtype.itemsize
        layer_bytes = (_CHUNK_TOKENS // g.bs) * blk_bytes
        for layer in range(g.nl):
            base = layer * layer_bytes
            host_k[1][base + blk_bytes : base + 2 * blk_bytes].copy_(
                host_k[1][base : base + blk_bytes]
            )
    num_copies = _run_direct_vs_kernel(
        [g], paged_k, paged_d, host_k, block_ids, direction, device
    )
    assert num_copies == (3 + 2 + 1) * g.nl
