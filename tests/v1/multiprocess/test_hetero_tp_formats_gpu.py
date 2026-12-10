# SPDX-License-Identifier: Apache-2.0
"""Cross-TP head spans rebuild a rank's KV in every per-head KV format.

Each source rank's paged KV is a contiguous head range of one full-head cache.
The real block kernel stores every source rank's cache into an object; the
planner's head spans (:func:`head_row_spans` of :func:`plan_head_reshard`)
assemble a destination rank's object from them; the kernel loads it into a
destination-rank cache, which must equal that rank's head range of the full
cache, byte for byte. This checks that, in each format, an object row is the
rank's heads one after another, which the spans assume.
"""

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
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.multiprocess.tp_reshard import head_row_spans, plan_head_reshard
import lmcache.cuda_ops as cuda_ops
import lmcache.lmcache_native as lmcache_native

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(
        not (torch_dev.is_available() and torch_device_type == "cuda"),
        reason="Requires CUDA backend",
    ),
]

_FMT = lmcache_native.EngineKVFormat
_HEADS = 8
_NL = 3
_NB = 4
_BS = 16
_HS = 64
_TOKENS = _NB * _BS  # one object holds every block

# (format, kv_size, per-head width, paged shape); "nl" in a shape marks a
# cross-layer tensor, whose layers are one tensor.
_FORMATS = [
    (_FMT.NL_X_TWO_NB_BS_NH_HS, 2, _HS, ["2", "nb", "bs", "nh", "hs"]),
    (_FMT.NL_X_TWO_NB_NH_BS_HS, 2, _HS, ["2", "nb", "nh", "bs", "hs"]),
    (_FMT.NB_NL_TWO_BS_NH_HS, 2, _HS, ["nb", "nl", "2", "bs", "nh", "hs"]),
    (_FMT.NL_X_NB_TWO_BS_NH_HS, 2, _HS, ["nb", "2", "bs", "nh", "hs"]),
    (_FMT.NL_X_NB_TWO_NH_BS_HS, 2, _HS, ["nb", "2", "nh", "bs", "hs"]),
    (_FMT.NL_X_NB_NH_BS_TWO_HS, 1, 2 * _HS, ["nb", "nh", "bs", "hs"]),
    (_FMT.NL_X_NB_BS_NH_TWO_HS, 1, 2 * _HS, ["nb", "bs", "nh", "hs"]),
    (_FMT.NL_X_NB_NH_BS_CS, 1, 2 * _HS, ["nb", "nh", "bs", "hs"]),
    (_FMT.NL_X_NB_BS_NH_CS, 1, 2 * _HS, ["nb", "bs", "nh", "hs"]),
    (_FMT.NL_X_NB_BS_NH_HS, 1, _HS, ["nb", "bs", "nh", "hs"]),
]


def _shape(dims: list[str], nh: int, hs: int) -> list[int]:
    sizes = {"2": 2, "nb": _NB, "nl": _NL, "bs": _BS, "nh": nh, "hs": hs}
    return [sizes[d] for d in dims]


def _full_cache(dims: list[str], hs: int, dtype: torch.dtype) -> list[torch.Tensor]:
    """A full-head paged cache, one tensor per layer or one cross-layer one."""
    count = 1 if "nl" in dims else _NL
    shape = _shape(dims, _HEADS, hs)
    return [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16).to(dtype)
        for _ in range(count)
    ]


def _rank_cache(
    full: list[torch.Tensor], dims: list[str], tp: int, rank: int
) -> list[torch.Tensor]:
    """A rank's paged cache: its contiguous head range of the full cache."""
    n = _HEADS // tp
    axis = dims.index("nh")
    return [t.narrow(axis, rank * n, n).contiguous() for t in full]


def _transfer(
    cache: list[torch.Tensor],
    obj: torch.Tensor,
    fmt: "lmcache_native.EngineKVFormat",
    kv_size: int,
    nh: int,
    hs: int,
    direction: "lmcache_native.TransferDirection",
) -> None:
    """Copy every block of the paged ``cache`` to or from the object ``obj``
    with the block kernel, in format ``fmt``."""
    shape_desc = lmcache_native.PageBufferShapeDesc()
    shape_desc.kv_size = kv_size
    shape_desc.nl = _NL
    shape_desc.nb = _NB
    shape_desc.bs = _BS
    shape_desc.nh = nh
    shape_desc.hs = hs
    shape_desc.element_size = cache[0].element_size()
    ptrs = torch.tensor([t.data_ptr() for t in cache], dtype=torch.int64, device="cuda")
    block_ids = torch.arange(_NB, dtype=torch.int64, device="cuda")
    cuda_ops.multi_layer_block_kv_transfer(
        ptrs,
        [obj.data_ptr()],
        block_ids,
        torch.device("cuda"),
        direction,
        shape_desc,
        _TOKENS,
        fmt,
        0,
    )
    torch.cuda.synchronize()


def _rows(obj: torch.Tensor) -> torch.Tensor:
    return obj.view(torch.uint8).view(-1, obj.shape[-1] * obj.element_size())


@pytest.mark.parametrize(
    "fmt, kv_size, hs, dims", _FORMATS, ids=[f[0].name for f in _FORMATS]
)
@pytest.mark.parametrize("src_tp, dst_tp", [(1, 2), (2, 1), (4, 2), (2, 4)])
@pytest.mark.parametrize(
    "dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16", "fp8"]
)
def test_head_spans_rebuild_every_rank(
    fmt: "lmcache_native.EngineKVFormat",
    kv_size: int,
    hs: int,
    dims: list[str],
    src_tp: int,
    dst_tp: int,
    dtype: torch.dtype,
) -> None:
    """Store at one TP size, assemble by head spans, load at another: exact."""
    torch.manual_seed(0)
    full = _full_cache(dims, hs, dtype)
    src_n = _HEADS // src_tp
    dst_n = _HEADS // dst_tp

    sources = []
    for rank in range(src_tp):
        obj = torch.zeros(
            [kv_size, _NL, _TOKENS, src_n * hs], dtype=dtype, device="cuda"
        )
        _transfer(
            _rank_cache(full, dims, src_tp, rank),
            obj,
            fmt,
            kv_size,
            src_n,
            hs,
            lmcache_native.TransferDirection.D2H,
        )
        sources.append(obj)

    dst_shape = torch.Size([kv_size, _NL, _TOKENS, dst_n * hs])
    layout = MemoryLayoutDesc(shapes=[dst_shape], dtypes=[dtype])
    for rank in range(dst_tp):
        dst = torch.zeros(dst_shape, dtype=dtype, device="cuda")
        for copy in plan_head_reshard(_HEADS, src_tp, dst_tp, rank):
            (span,) = head_row_spans(copy, layout, dst_n)
            _rows(dst)[:, span.dst_offset : span.dst_offset + span.width] = _rows(
                sources[copy.src_rank]
            )[:, span.src_offset : span.src_offset + span.width]
        expected = _rank_cache(full, dims, dst_tp, rank)
        loaded = [torch.zeros_like(t) for t in expected]
        _transfer(
            loaded,
            dst,
            fmt,
            kv_size,
            dst_n,
            hs,
            lmcache_native.TransferDirection.H2D,
        )
        for got, want in zip(loaded, expected, strict=True):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8))
