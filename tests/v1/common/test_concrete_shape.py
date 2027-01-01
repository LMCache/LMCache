# SPDX-License-Identifier: Apache-2.0
"""Unit tests for :func:`get_concrete_engine_kv_shape_from_shape_desc`.

These run without a CUDA build: ``lmcache.device_ops`` still exposes the
shared native descriptor and ``EngineKVFormat`` surface needed by the
geometry helpers.
"""

# First Party
from lmcache import device_ops
from lmcache.v1.common.ops_types import PageBufferShapeDesc
from lmcache.v1.common.utils import (
    get_concrete_engine_kv_shape_from_shape_desc,
)
import lmcache.lmcache_native as lmcache_native


def _make_shape_desc(
    *, kv_size: int, nl: int, nb: int, bs: int, nh: int, hs: int
) -> PageBufferShapeDesc:
    """Build a ``PageBufferShapeDesc`` with the given geometry."""
    sd = device_ops.PageBufferShapeDesc()
    sd.kv_size = kv_size
    sd.nl = nl
    sd.nb = nb
    sd.bs = bs
    sd.nh = nh
    sd.hs = hs
    sd.element_size = 2
    sd.block_stride_elems = 0
    return sd


def test_concrete_shape_vllm_flash_attn():
    sd = _make_shape_desc(kv_size=2, nl=32, nb=2048, bs=16, nh=8, hs=128)
    out = get_concrete_engine_kv_shape_from_shape_desc(
        sd, lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS
    )
    assert out == "32 x [2, 2048, 16, 8, 128]"


def test_concrete_shape_vllm_mla():
    sd = _make_shape_desc(kv_size=1, nl=61, nb=1024, bs=64, nh=1, hs=512)
    out = get_concrete_engine_kv_shape_from_shape_desc(
        sd, lmcache_native.EngineKVFormat.NL_X_NB_BS_HS
    )
    assert out == "61 x [1024, 64, 512]"


def test_concrete_shape_is_group_accurate():
    # Two groups with different layer counts produce different shapes for
    # the same format — the whole-context helper could not do this.
    fmt = lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS
    g0 = _make_shape_desc(kv_size=2, nl=4, nb=128, bs=16, nh=8, hs=64)
    g1 = _make_shape_desc(kv_size=2, nl=2, nb=128, bs=16, nh=16, hs=64)
    assert get_concrete_engine_kv_shape_from_shape_desc(g0, fmt) == (
        "4 x [2, 128, 16, 8, 64]"
    )
    assert get_concrete_engine_kv_shape_from_shape_desc(g1, fmt) == (
        "2 x [2, 128, 16, 16, 64]"
    )


def test_concrete_shape_nhd_fused_kv():
    # Fused K/V: kv_size is 1 and hs is the packed width
    # (2 * head_size; 256 = head_size 128).
    sd = _make_shape_desc(kv_size=1, nl=32, nb=2048, bs=16, nh=8, hs=256)
    out = get_concrete_engine_kv_shape_from_shape_desc(
        sd, lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS
    )
    assert out == "32 x [2048, 16, 8, 256]"


def test_concrete_shape_hnd_fused_kv():
    # Fused K/V is packed into one CS dimension.
    sd = _make_shape_desc(kv_size=1, nl=32, nb=2048, bs=16, nh=8, hs=256)
    out = get_concrete_engine_kv_shape_from_shape_desc(
        sd, lmcache_native.EngineKVFormat.NL_X_NB_NH_BS_CS
    )
    assert out == "32 x [2048, 8, 16, 256]"
