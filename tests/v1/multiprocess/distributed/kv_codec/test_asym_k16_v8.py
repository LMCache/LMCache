# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the asymmetric K16/V8 KV codec and encoded wire format."""

# Future
from __future__ import annotations

# Standard
import struct
import zlib

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.multiprocess.distributed.kv_codec import (
    AsymK16V8Codec,
    CorruptEncodedKVError,
    ScaleScope,
    UnsupportedConfigError,
    compute_v_scales,
    dequantize_v_fp8,
    deserialize_header,
    quantize_v_fp8,
)


def _make_hnd_v_tensor() -> torch.Tensor:
    """Create an HND (head, page, block, dim) tensor with distinct cell scales."""
    magnitudes = torch.tensor(
        [
            [1.0, 100.0],
            [0.01, 10.0],
            [50.0, 0.1],
            [0.5, 200.0],
        ],
        dtype=torch.bfloat16,
    )
    return magnitudes[:, :, None, None].expand(4, 2, 8, 16).contiguous()


def test_per_page_head_hnd_layout_live_scales() -> None:
    """PER_PAGE_HEAD with page_axis > head_axis must not crash on live scales."""
    v = _make_hnd_v_tensor()
    scales = compute_v_scales(
        v,
        ScaleScope.PER_PAGE_HEAD,
        head_axis=0,
        page_axis=1,
    )
    assert scales.shape == (2, 4)

    q_live = quantize_v_fp8(
        v,
        scales,
        ScaleScope.PER_PAGE_HEAD,
        head_axis=0,
        page_axis=1,
    )
    dq_live = dequantize_v_fp8(
        q_live,
        scales,
        ScaleScope.PER_PAGE_HEAD,
        out_dtype=torch.bfloat16,
        head_axis=0,
        page_axis=1,
    )
    torch.testing.assert_close(dq_live.float(), v.float(), rtol=2e-2, atol=1e-4)

    # Full AsymK16V8Codec encode -> wire -> decode round-trip
    k = torch.randn_like(v)
    codec = AsymK16V8Codec(scale_scope=ScaleScope.PER_PAGE_HEAD)
    enc = codec.encode(k, v, head_axis=0, page_axis=1)
    enc_rt = codec.from_bytes(codec.to_bytes(enc))
    k_dec, v_dec, s_dec = codec.decode(
        enc_rt,
        out_v_dtype=torch.bfloat16,
        v_shape=tuple(v.shape),
        head_axis=0,
        page_axis=1,
    )
    assert torch.equal(k_dec.reshape(k.shape), k)
    assert v_dec.shape == v.shape
    assert s_dec.shape == (2, 4)
    torch.testing.assert_close(v_dec.float(), v.float(), rtol=2e-2, atol=1e-4)


def test_per_page_head_hnd_layout_contiguous_scales_no_silent_corruption() -> None:
    """Contiguous (n_pages, n_heads) scales in HND layout must not scramble axes."""
    v = _make_hnd_v_tensor()
    scales_contig = compute_v_scales(
        v,
        ScaleScope.PER_PAGE_HEAD,
        head_axis=0,
        page_axis=1,
    ).contiguous()
    assert scales_contig.shape == (2, 4)

    q_contig = quantize_v_fp8(
        v,
        scales_contig,
        ScaleScope.PER_PAGE_HEAD,
        head_axis=0,
        page_axis=1,
    )
    dq_contig = dequantize_v_fp8(
        q_contig,
        scales_contig,
        ScaleScope.PER_PAGE_HEAD,
        out_dtype=torch.bfloat16,
        head_axis=0,
        page_axis=1,
    )
    torch.testing.assert_close(dq_contig.float(), v.float(), rtol=2e-2, atol=1e-4)


def test_per_page_head_nhd_layout_round_trip() -> None:
    """PER_PAGE_HEAD with page_axis < head_axis (NHD) round-trips accurately."""
    v = _make_hnd_v_tensor().permute(1, 2, 0, 3).contiguous()  # (P=2, B=8, H=4, D=16)
    k = torch.randn_like(v)
    codec = AsymK16V8Codec(scale_scope=ScaleScope.PER_PAGE_HEAD)
    enc = codec.encode(k, v, head_axis=2, page_axis=0)
    enc_rt = codec.from_bytes(codec.to_bytes(enc))
    k_dec, v_dec, s_dec = codec.decode(
        enc_rt,
        out_v_dtype=torch.bfloat16,
        v_shape=tuple(v.shape),
        head_axis=2,
        page_axis=0,
    )
    assert s_dec.shape == (2, 4)
    assert torch.equal(k_dec.reshape(k.shape), k)
    torch.testing.assert_close(v_dec.float(), v.float(), rtol=2e-2, atol=1e-4)


@pytest.mark.parametrize(
    ("shape", "head_axis", "page_axis", "expected_scale_shape"),
    [
        ((2, 4), 1, 0, (2, 4)),
        ((4, 2), 0, 1, (2, 4)),
    ],
)
def test_per_page_head_2d_empty_reduce_dims(
    shape: tuple[int, int],
    head_axis: int,
    page_axis: int,
    expected_scale_shape: tuple[int, int],
) -> None:
    """2D tensors have empty reduce_dims and must keep both surviving axes."""
    v = torch.tensor(
        [1.0, 100.0, 0.01, 10.0, 50.0, 0.1, 0.5, 200.0], dtype=torch.bfloat16
    ).reshape(shape)
    scales = compute_v_scales(
        v,
        ScaleScope.PER_PAGE_HEAD,
        head_axis=head_axis,
        page_axis=page_axis,
    )
    assert tuple(scales.shape) == expected_scale_shape
    q = quantize_v_fp8(
        v, scales, ScaleScope.PER_PAGE_HEAD, head_axis=head_axis, page_axis=page_axis
    )
    dq = dequantize_v_fp8(
        q,
        scales,
        ScaleScope.PER_PAGE_HEAD,
        out_dtype=torch.bfloat16,
        head_axis=head_axis,
        page_axis=page_axis,
    )
    torch.testing.assert_close(dq.float(), v.float(), rtol=2e-2, atol=1e-4)


def test_per_layer_head_1d_empty_reduce_dims() -> None:
    """1D tensor with PER_LAYER_HEAD has empty reduce_dims and keeps its head axis."""
    v = torch.tensor([1.0, 100.0, 0.01, 50.0], dtype=torch.bfloat16)
    scales = compute_v_scales(v, ScaleScope.PER_LAYER_HEAD, head_axis=0)
    assert tuple(scales.shape) == (4,)
    q = quantize_v_fp8(v, scales, ScaleScope.PER_LAYER_HEAD, head_axis=0)
    dq = dequantize_v_fp8(
        q, scales, ScaleScope.PER_LAYER_HEAD, out_dtype=torch.bfloat16, head_axis=0
    )
    torch.testing.assert_close(dq.float(), v.float(), rtol=2e-2, atol=1e-4)


def test_per_page_head_rejects_identical_page_and_head_axes() -> None:
    """PER_PAGE_HEAD must reject page_axis resolving to the same dim as head_axis."""
    v = torch.ones((2, 4), dtype=torch.bfloat16)
    scales = torch.ones((2, 4), dtype=torch.float32)
    q = torch.ones((2, 4), dtype=torch.float8_e4m3fn)

    with pytest.raises(UnsupportedConfigError, match="distinct"):
        compute_v_scales(v, ScaleScope.PER_PAGE_HEAD, head_axis=-2, page_axis=0)
    with pytest.raises(UnsupportedConfigError, match="distinct"):
        quantize_v_fp8(v, scales, ScaleScope.PER_PAGE_HEAD, head_axis=-2, page_axis=0)
    with pytest.raises(UnsupportedConfigError, match="distinct"):
        dequantize_v_fp8(q, scales, ScaleScope.PER_PAGE_HEAD, head_axis=-2, page_axis=0)


def test_codec_decode_per_layer_head_and_raw_fp8() -> None:
    """AsymK16V8Codec.decode supports PER_LAYER_HEAD with v_shape and raw FP8."""
    magnitudes = torch.tensor([1.0, 100.0, 0.01, 50.0], dtype=torch.bfloat16)
    v = magnitudes[None, None, :, None].expand(2, 4, 4, 16).contiguous()
    k = torch.randn_like(v)

    codec = AsymK16V8Codec(scale_scope=ScaleScope.PER_LAYER_HEAD)
    enc = codec.encode(k, v, head_axis=-2)
    enc_rt = codec.from_bytes(codec.to_bytes(enc))

    # Raw FP8 decode works without v_shape
    k_raw, v_raw, s_raw = codec.decode(enc_rt, out_v_dtype=None)
    assert v_raw.dtype == torch.float8_e4m3fn
    assert s_raw.shape == (4,)
    assert torch.equal(k_raw.reshape(k.shape), k)

    # Dequant without v_shape raises a clear UnsupportedConfigError
    with pytest.raises(UnsupportedConfigError, match="v_shape"):
        codec.decode(enc_rt, out_v_dtype=torch.bfloat16)

    # Dequant with v_shape succeeds accurately
    k_dec, v_dec, _ = codec.decode(
        enc_rt,
        out_v_dtype=torch.bfloat16,
        v_shape=tuple(v.shape),
        head_axis=-2,
    )
    assert torch.equal(k_dec.reshape(k.shape), k)
    assert v_dec.shape == v.shape
    torch.testing.assert_close(v_dec.float(), v.float(), rtol=2e-2, atol=1e-4)


@pytest.mark.parametrize(
    ("k_len", "v_len", "s_len"),
    [
        (-4, 4, 0),
        (4, -4, 0),
        (0, 4, -4),
    ],
)
def test_deserialize_header_rejects_negative_payload_lengths(
    k_len: int, v_len: int, s_len: int
) -> None:
    """Negative payload lengths must raise CorruptEncodedKVError even if CRC matches."""
    codec = AsymK16V8Codec(scale_scope=ScaleScope.PER_TENSOR)
    k = torch.ones((1, 1, 1, 4), dtype=torch.bfloat16)
    v = torch.ones((1, 1, 1, 4), dtype=torch.bfloat16)
    enc = codec.encode(k, v)
    assert enc.header_bytes is not None

    # Fixed header is 76 bytes; PER_TENSOR has scale_shape_n == 0,
    # so payload lengths start at offset 76 and CRC is the last 4 bytes of header.
    hdr = bytearray(enc.header_bytes)
    struct.pack_into("<qqq", hdr, 76, k_len, v_len, s_len)
    empty_crc = zlib.crc32(b"") & 0xFFFFFFFF
    struct.pack_into("<I", hdr, len(hdr) - 4, empty_crc)

    with pytest.raises(CorruptEncodedKVError, match="negative"):
        deserialize_header(bytes(hdr))


def test_deserialize_header_rejects_negative_scale_shape_dim() -> None:
    """Negative scale_shape dimensions must raise CorruptEncodedKVError."""
    codec = AsymK16V8Codec(scale_scope=ScaleScope.PER_LAYER_HEAD)
    k = torch.ones((1, 2, 4, 8), dtype=torch.bfloat16)
    v = torch.ones((1, 2, 4, 8), dtype=torch.bfloat16)
    blob = bytearray(codec.to_bytes(codec.encode(k, v)))

    # scale_shape starts right after the 76-byte fixed header
    struct.pack_into("<q", blob, 76, -4)
    with pytest.raises(CorruptEncodedKVError, match="negative"):
        deserialize_header(bytes(blob))


def test_deserialize_header_rejects_null_dtype_id() -> None:
    """dtype_id == 0 (None in protocol map) must raise CorruptEncodedKVError."""
    codec = AsymK16V8Codec(scale_scope=ScaleScope.PER_TENSOR)
    k = torch.ones((1, 1, 1, 4), dtype=torch.bfloat16)
    v = torch.ones((1, 1, 1, 4), dtype=torch.bfloat16)
    blob = bytearray(codec.to_bytes(codec.encode(k, v)))

    # Fixed header: 8s magic, H version, H scale_scope, H k_dtype_id (offset 12)
    struct.pack_into("<H", blob, 12, 0)
    with pytest.raises(CorruptEncodedKVError, match="unknown dtype"):
        deserialize_header(bytes(blob))


def test_deserialize_header_allows_trailing_zero_padding() -> None:
    """1 KB trailing zero padding (from size-estimate buffer) must still succeed."""
    codec = AsymK16V8Codec(scale_scope=ScaleScope.PER_TENSOR)
    k = torch.randn((2, 4, 4, 8), dtype=torch.bfloat16)
    v = torch.randn((2, 4, 4, 8), dtype=torch.bfloat16)
    enc = codec.encode(k, v)
    raw = codec.to_bytes(enc)
    padded = raw + b"\x00" * 1024

    parsed = deserialize_header(padded)
    assert len(parsed.payload) == enc.expected_payload_len()
    k_dec, v_dec, _ = codec.decode(parsed, out_v_dtype=torch.bfloat16)
    assert torch.equal(k_dec.reshape(k.shape), k)
    assert v_dec.numel() == v.numel()
