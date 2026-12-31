# SPDX-License-Identifier: Apache-2.0
"""1-byte dtype reinterpretation across every block-transfer layout.

Engine pages can be typed ``uint8`` while LMCache staging objects carry a
1-byte quantized dtype such as ``float8_e4m3fn``. A mismatch makes the H2D
scatter raise from ``index_copy_`` and makes the D2H store cast (or, on some
backends, bit-reinterpret) the packed bytes instead of copying them
(LMCache/LMCache#6617). Every dispatch branch must route 1-byte mismatches
through the reinterpret helper instead of casting them, so each format is
round-tripped through the public block-transfer entry point and compared byte
for byte. The D2H store is checked on its own against a uint8 reference
transfer before the load round-trip. The host-register boundary part of the
same issue is handled separately in #6885.

``_transfer_kv_list`` has no registered ``EngineKVFormat`` today, so it cannot
be reached from this entry point and has no case here.
"""

# Standard
from typing import TypeAlias

# Third Party
import pytest
import torch

# First Party
from lmcache.lmcache_native import EngineKVFormat, TransferDirection
from lmcache.v1.common.kv_format.specs.registry import get_spec_class
from lmcache.v1.common.ops_types import PageBufferShapeDesc
from lmcache.v1.platform import torch_ops

_NB = 4
_BS = 4
_NL = 2
_TOKENS = 8  # two blocks per staging object
_OBJECTS = 2  # two objects cover every block

# (id, format, nh, hs, kv_size), one entry per modified dispatch branch.
_CASES = [
    ("nhd_two_major", EngineKVFormat.NL_X_TWO_NB_BS_NH_HS, 2, 8, 2),
    ("hnd_two_major", EngineKVFormat.NL_X_TWO_NB_NH_BS_HS, 2, 8, 2),
    ("nhd_flash_infer", EngineKVFormat.NL_X_NB_TWO_BS_NH_HS, 2, 8, 2),
    ("hnd_flash_infer", EngineKVFormat.NL_X_NB_TWO_NH_BS_HS, 2, 8, 2),
    ("cross_layer_nhd", EngineKVFormat.NB_NL_TWO_BS_NH_HS, 2, 8, 2),
    ("cross_layer_hnd", EngineKVFormat.NB_NL_TWO_NH_BS_HS, 2, 8, 2),
    ("per_layer_tuple", EngineKVFormat.NL_X_TWO_X_NB_BS_NH_HS, 2, 8, 2),
    ("mla", EngineKVFormat.NL_X_NB_BS_HS, 1, 8, 1),
    ("mla_blocked_scale", EngineKVFormat.NL_X_NB_BSV_BSS, 1, 12, 1),
    ("fused_nhd", EngineKVFormat.NL_X_NB_BS_NH_TWO_HS, 2, 8, 1),
    ("fused_hnd", EngineKVFormat.NL_X_NB_NH_BS_TWO_HS, 2, 8, 1),
    ("single_kv", EngineKVFormat.NL_X_NB_BS_NH_HS, 2, 8, 1),
]
_IDS = [case[0] for case in _CASES]


def _devices() -> list[str]:
    return ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]


def _shape_desc(nh: int, hs: int, kv_size: int, nb: int = _NB) -> PageBufferShapeDesc:
    shape_desc = PageBufferShapeDesc()
    shape_desc.nl = _NL
    shape_desc.nb = nb
    shape_desc.bs = _BS
    shape_desc.nh = nh
    shape_desc.hs = hs
    shape_desc.element_size = 1
    shape_desc.kv_size = kv_size
    return shape_desc


_Pages: TypeAlias = (
    torch.Tensor | list[torch.Tensor] | list[tuple[torch.Tensor, torch.Tensor]]
)


def _filled(shape: tuple[int, ...], seed: int, device: str) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator).to(
        device
    )


def _pages(
    fmt: EngineKVFormat,
    nh: int,
    hs: int,
    kv_size: int,
    device: str,
    *,
    zero: bool = False,
    nb: int = _NB,
) -> _Pages:
    """Build paged tensors for *fmt*, one distinct byte pattern per tensor."""
    spec = get_spec_class(fmt)
    seed = [0]

    def make(shape: tuple[int, ...]) -> torch.Tensor:
        seed[0] += 1
        if zero:
            return torch.zeros(shape, dtype=torch.uint8, device=device)
        return _filled(shape, seed[0], device)

    if spec.is_cross_layer:
        shape = (nb, _NL, 2, nh, _BS, hs) if spec.is_hnd else (nb, _NL, 2, _BS, nh, hs)
        return make(shape)
    if spec.is_kv_second_tuple:
        leaf = (nb, _BS, nh, hs)
        return [(make(leaf), make(leaf)) for _ in range(_NL)]
    return [make(spec.paged_layer_shape(nb, _BS, nh, hs)) for _ in range(_NL)]


def _staging(
    fmt: EngineKVFormat, nh: int, hs: int, kv_size: int, device: str
) -> list[torch.Tensor]:
    """Staging objects: float8 over zeroed bytes, mimicking a quantized chunk."""
    shape = get_spec_class(fmt).staging_shape(_NL, _TOKENS, nh * hs, kv_size)
    return [
        torch.zeros(shape, dtype=torch.uint8, device=device).view(torch.float8_e4m3fn)
        for _ in range(_OBJECTS)
    ]


def _transfer(
    pages: _Pages,
    staging: list[torch.Tensor],
    fmt: EngineKVFormat,
    nh: int,
    hs: int,
    kv_size: int,
    direction: TransferDirection,
    device: str,
    *,
    nb: int = _NB,
) -> None:
    torch_ops.multi_layer_block_kv_transfer(
        pages,
        staging,
        list(range(nb)),
        torch.device(device),
        direction,
        _shape_desc(nh, hs, kv_size, nb=nb),
        _TOKENS,
        fmt,
        0,
    )


def _leaves(pages: _Pages) -> list[torch.Tensor]:
    if isinstance(pages, torch.Tensor):
        return [pages]
    leaves: list[torch.Tensor] = []
    for entry in pages:
        if isinstance(entry, (tuple, list)):
            leaves.extend(entry)
        else:
            leaves.append(entry)
    return leaves


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("fmt,nh,hs,kv_size", [case[1:] for case in _CASES], ids=_IDS)
def test_roundtrip_preserves_packed_bytes(fmt, nh, hs, kv_size, device):
    source = _pages(fmt, nh, hs, kv_size, device)
    staging = _staging(fmt, nh, hs, kv_size, device)

    _transfer(source, staging, fmt, nh, hs, kv_size, TransferDirection.D2H, device)
    # Same-shape uint8 staging: with matching dtypes the store is a plain byte
    # copy, so it yields the exact bytes the fp8 store must produce.
    reference = [torch.zeros_like(obj.view(torch.uint8)) for obj in staging]
    _transfer(source, reference, fmt, nh, hs, kv_size, TransferDirection.D2H, device)
    assert all(torch.any(obj != 0) for obj in reference), (
        "D2H store left a staging object untouched"
    )
    for expected, actual in zip(reference, staging, strict=True):
        assert torch.equal(actual.view(torch.uint8), expected), (
            "D2H store changed byte values instead of copying them"
        )

    restored = _pages(fmt, nh, hs, kv_size, device, zero=True)
    _transfer(restored, staging, fmt, nh, hs, kv_size, TransferDirection.H2D, device)
    for expected, actual in zip(_leaves(source), _leaves(restored), strict=True):
        assert torch.equal(actual.view(torch.uint8), expected)


@pytest.mark.parametrize("device", _devices())
def test_single_block_flash_infer_nhd(device):
    """NB=1: the FlashInfer NHD per-layer branch must not index a second block."""
    fmt, nh, hs, kv_size = EngineKVFormat.NL_X_NB_TWO_BS_NH_HS, 2, 8, 2
    source = _pages(fmt, nh, hs, kv_size, device, nb=1)
    staging = _staging(fmt, nh, hs, kv_size, device)

    _transfer(
        source, staging, fmt, nh, hs, kv_size, TransferDirection.D2H, device, nb=1
    )
    restored = _pages(fmt, nh, hs, kv_size, device, zero=True, nb=1)
    _transfer(
        restored, staging, fmt, nh, hs, kv_size, TransferDirection.H2D, device, nb=1
    )
    for expected, actual in zip(_leaves(source), _leaves(restored), strict=True):
        assert torch.equal(actual.view(torch.uint8), expected)
