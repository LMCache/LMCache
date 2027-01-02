# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AsymK16V8Codec, encoded_kv, and multi-output serde paths."""

# Future
from __future__ import annotations

# Standard
from dataclasses import dataclass
from typing import cast
import warnings

# Third Party
import pytest
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.serde.asym_k16_v8 import (
    AsymK16V8MultiDeserializer,
    AsymK16V8MultiSerializer,
    AsymK16V8VOnlyMultiDeserializer,
    AsymK16V8VOnlyMultiSerializer,
)
from lmcache.v1.distributed.serde.multi import MemoryObjGroup
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.distributed.kv_codec import (
    AsymK16V8Codec,
    CodecHashes,
    ScaleScope,
    compute_v_scales,
    dequantize_v_fp8,
    deserialize_header,
    quantize_v_fp8,
    serialize_header,
)
from lmcache.v1.multiprocess.distributed.kv_codec.errors import CorruptEncodedKVError

_TEST_KEY = ObjectKey(chunk_hash=b"\x01" * 32, model_name="codec-test", kv_rank=0)


@dataclass
class _FakeMemoryObj:
    tensor: torch.Tensor


def _byte_buffer(num_bytes: int) -> MemoryObj:
    return cast(
        MemoryObj, _FakeMemoryObj(tensor=torch.zeros(num_bytes, dtype=torch.uint8))
    )


def _grp(*objs: object) -> MemoryObjGroup:
    return cast(MemoryObjGroup, objs)


def _ref_compute_v_scales(
    v: torch.Tensor,
    scope: ScaleScope,
    *,
    head_axis: int = -2,
    page_axis: int | None = None,
) -> torch.Tensor:
    qmax = float(torch.finfo(torch.float8_e4m3fn).max)
    v32 = v.detach().to(torch.float32)
    if scope == ScaleScope.PER_TENSOR:
        amax = v32.abs().amax()
        return torch.where(amax > 0, amax / qmax, torch.tensor(1.0)).reshape(())
    ndim = v32.ndim
    head = head_axis if head_axis >= 0 else ndim + head_axis
    if scope == ScaleScope.PER_LAYER_HEAD:
        dims = tuple(d for d in range(ndim) if d != head)
        amax = v32.abs().amax(dim=dims)
        return torch.where(amax > 0, amax / qmax, torch.full_like(amax, 1.0))
    assert page_axis is not None
    page = page_axis if page_axis >= 0 else ndim + page_axis
    dims = tuple(d for d in range(ndim) if d not in (page, head))
    amax = v32.abs().amax(dim=dims)
    if page > head:
        amax = amax.transpose(-1, -2)
    return torch.where(amax > 0, amax / qmax, torch.full_like(amax, 1.0))


def _ref_quantize_v_fp8(
    v: torch.Tensor,
    scales: torch.Tensor,
    scope: ScaleScope,
    *,
    head_axis: int = -2,
    page_axis: int | None = None,
) -> torch.Tensor:
    qmax = float(torch.finfo(torch.float8_e4m3fn).max)
    v32 = v.detach().to(torch.float32)
    if scope == ScaleScope.PER_TENSOR:
        scaled = v32 / scales.to(torch.float32).reshape(())
    elif scope == ScaleScope.PER_LAYER_HEAD:
        ndim = v32.ndim
        head = head_axis if head_axis >= 0 else ndim + head_axis
        view_shape = [1] * ndim
        view_shape[head] = scales.shape[0]
        scaled = v32 / scales.to(torch.float32).view(*view_shape)
    else:
        assert page_axis is not None
        ndim = v32.ndim
        head = head_axis if head_axis >= 0 else ndim + head_axis
        page = page_axis if page_axis >= 0 else ndim + page_axis
        view_shape = [1] * ndim
        view_shape[page] = scales.shape[0]
        view_shape[head] = scales.shape[1]
        scaled = v32 / scales.to(torch.float32).view(*view_shape)
    return torch.clamp(scaled, min=-qmax, max=qmax).to(torch.float8_e4m3fn)


def _ref_dequantize_v_fp8(
    q: torch.Tensor,
    scales: torch.Tensor,
    scope: ScaleScope,
    *,
    out_dtype: torch.dtype,
    head_axis: int = -2,
    page_axis: int | None = None,
) -> torch.Tensor:
    q32 = q.detach().to(torch.float32)
    if scope == ScaleScope.PER_TENSOR:
        out = q32 * scales.to(torch.float32).reshape(())
    elif scope == ScaleScope.PER_LAYER_HEAD:
        ndim = q32.ndim
        head = head_axis if head_axis >= 0 else ndim + head_axis
        view_shape = [1] * ndim
        view_shape[head] = scales.shape[0]
        out = q32 * scales.to(torch.float32).view(*view_shape)
    else:
        assert page_axis is not None
        ndim = q32.ndim
        head = head_axis if head_axis >= 0 else ndim + head_axis
        page = page_axis if page_axis >= 0 else ndim + page_axis
        view_shape = [1] * ndim
        view_shape[page] = scales.shape[0]
        view_shape[head] = scales.shape[1]
        out = q32 * scales.to(torch.float32).view(*view_shape)
    return out.to(out_dtype)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("scope", "shape", "head_axis", "page_axis"),
    [
        (ScaleScope.PER_TENSOR, (3, 5, 4, 8), -2, None),
        (ScaleScope.PER_LAYER_HEAD, (3, 5, 4, 8), -2, None),
        (ScaleScope.PER_LAYER_HEAD, (4, 3, 5, 8), 0, None),
        (ScaleScope.PER_PAGE_HEAD, (5, 4, 3, 8), -2, 0),
        (ScaleScope.PER_PAGE_HEAD, (3, 5, 4, 8), -2, 1),
    ],
)
def test_quant_dequant_bit_exact_against_reference(
    dtype: torch.dtype,
    scope: ScaleScope,
    shape: tuple[int, ...],
    head_axis: int,
    page_axis: int | None,
) -> None:
    gen = torch.Generator().manual_seed(123)
    v = torch.randn(shape, dtype=dtype, generator=gen)

    ref_s = _ref_compute_v_scales(v, scope, head_axis=head_axis, page_axis=page_axis)
    got_s = compute_v_scales(v, scope, head_axis=head_axis, page_axis=page_axis)
    assert torch.equal(got_s, ref_s)

    ref_q = _ref_quantize_v_fp8(
        v, ref_s, scope, head_axis=head_axis, page_axis=page_axis
    )
    got_q = quantize_v_fp8(v, got_s, scope, head_axis=head_axis, page_axis=page_axis)
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))

    ref_dq = _ref_dequantize_v_fp8(
        ref_q, ref_s, scope, out_dtype=dtype, head_axis=head_axis, page_axis=page_axis
    )
    got_dq = dequantize_v_fp8(
        got_q, got_s, scope, out_dtype=dtype, head_axis=head_axis, page_axis=page_axis
    )
    assert torch.equal(got_dq.view(torch.uint8), ref_dq.view(torch.uint8))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("scope", "shape", "head_axis", "page_axis"),
    [
        (ScaleScope.PER_TENSOR, (262_144 + 4096,), -2, None),
        (ScaleScope.PER_LAYER_HEAD, (4, 8, 16, 1024), -2, None),
        (ScaleScope.PER_LAYER_HEAD, (2, 3, 100_000), -1, None),
        (ScaleScope.PER_PAGE_HEAD, (3, 4, 8, 4096), -2, 0),
        (ScaleScope.PER_PAGE_HEAD, (4, 3, 8, 4096), -1, 0),
    ],
)
def test_cpu_tiled_quant_dequant_bit_exact_for_large_tensors(
    dtype: torch.dtype,
    scope: ScaleScope,
    shape: tuple[int, ...],
    head_axis: int,
    page_axis: int | None,
) -> None:
    gen = torch.Generator().manual_seed(456)
    v = torch.randn(shape, dtype=dtype, generator=gen)

    ref_s = _ref_compute_v_scales(v, scope, head_axis=head_axis, page_axis=page_axis)
    got_s = compute_v_scales(v, scope, head_axis=head_axis, page_axis=page_axis)
    assert torch.equal(got_s, ref_s)

    ref_q = _ref_quantize_v_fp8(
        v, ref_s, scope, head_axis=head_axis, page_axis=page_axis
    )
    got_q = quantize_v_fp8(v, got_s, scope, head_axis=head_axis, page_axis=page_axis)
    assert torch.equal(got_q.view(torch.uint8), ref_q.view(torch.uint8))

    ref_dq = _ref_dequantize_v_fp8(
        ref_q, ref_s, scope, out_dtype=dtype, head_axis=head_axis, page_axis=page_axis
    )
    got_dq = dequantize_v_fp8(
        got_q, got_s, scope, out_dtype=dtype, head_axis=head_axis, page_axis=page_axis
    )
    assert torch.equal(got_dq.view(torch.uint8), ref_dq.view(torch.uint8))


def test_all_zeros_and_nan_scale_handling() -> None:
    zeros = torch.zeros((2, 4, 8, 16), dtype=torch.float16)
    for scope, page_axis in (
        (ScaleScope.PER_TENSOR, None),
        (ScaleScope.PER_LAYER_HEAD, None),
        (ScaleScope.PER_PAGE_HEAD, 0),
    ):
        s = compute_v_scales(zeros, scope, page_axis=page_axis)
        assert torch.all(s == 1.0)
        q = quantize_v_fp8(zeros, s, scope, page_axis=page_axis)
        dq = dequantize_v_fp8(q, s, scope, out_dtype=torch.float16, page_axis=page_axis)
        assert torch.equal(dq, zeros)

    with_nan = torch.ones((4, 4), dtype=torch.float16)
    with_nan[1, 2] = float("nan")
    assert torch.equal(
        compute_v_scales(with_nan, ScaleScope.PER_TENSOR),
        _ref_compute_v_scales(with_nan, ScaleScope.PER_TENSOR),
    )


def test_codec_encode_decode_zero_warning_and_memoryview() -> None:
    codec = AsymK16V8Codec(scale_scope=ScaleScope.PER_TENSOR)
    gen = torch.Generator().manual_seed(7)
    k = torch.randn((2, 8, 4, 16), dtype=torch.float16, generator=gen)
    v = torch.randn((2, 8, 4, 16), dtype=torch.float16, generator=gen)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        enc = codec.encode(k, v, hashes=CodecHashes(model_id="m1"))
        blob = codec.to_bytes(enc)
        parsed = codec.from_bytes(memoryview(blob))
        k_out, v_out, scales = codec.decode(
            parsed, out_k_dtype=torch.float16, out_v_dtype=torch.float16
        )

    assert torch.equal(k_out, k.view(-1))
    assert scales.shape == ()
    assert v_out.shape == k_out.shape
    assert (v_out.float() - v.view(-1).float()).abs().mean().item() < 0.05


def test_multi_serde_per_layer_head_round_trip_zero_warning() -> None:
    s_multi = AsymK16V8MultiSerializer(scale_scope=ScaleScope.PER_LAYER_HEAD)
    d_multi = AsymK16V8MultiDeserializer(scale_scope=ScaleScope.PER_LAYER_HEAD)
    gen = torch.Generator().manual_seed(17)
    k = torch.randn((2, 8, 4, 32), dtype=torch.bfloat16, generator=gen)
    v = torch.randn((2, 8, 4, 32), dtype=torch.bfloat16, generator=gen)
    cap = 1024 + k.numel() * k.element_size() + v.numel() + 4 * 4
    dst_buf = _byte_buffer(cap)
    k_out = _FakeMemoryObj(tensor=torch.zeros_like(k))
    v_out = _FakeMemoryObj(tensor=torch.zeros_like(v))

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        s_multi.serialize(
            _grp(_FakeMemoryObj(tensor=k), _FakeMemoryObj(tensor=v)), dst_buf, _TEST_KEY
        )
        d_multi.deserialize(dst_buf, _grp(k_out, v_out), _TEST_KEY)

    assert torch.equal(k_out.tensor, k)
    ref_s = _ref_compute_v_scales(v, ScaleScope.PER_LAYER_HEAD, head_axis=-2)
    ref_q = _ref_quantize_v_fp8(v, ref_s, ScaleScope.PER_LAYER_HEAD, head_axis=-2)
    ref_dq = _ref_dequantize_v_fp8(
        ref_q, ref_s, ScaleScope.PER_LAYER_HEAD, out_dtype=torch.bfloat16, head_axis=-2
    )
    assert torch.equal(v_out.tensor, ref_dq)


def test_deserialize_header_accepts_memoryview_and_rejects_negative_lengths() -> None:
    codec = AsymK16V8Codec(scale_scope=ScaleScope.PER_TENSOR)
    k = torch.ones((2, 4), dtype=torch.bfloat16)
    v = torch.ones((2, 4), dtype=torch.bfloat16)
    blob = codec.to_bytes(codec.encode(k, v))

    buf = bytearray(blob)
    enc = deserialize_header(memoryview(buf))
    buf[0] ^= 0xFF  # verify memoryview export was released
    assert enc.k_payload_len == k.numel() * k.element_size()

    # Corrupt the k_payload_len field to a negative value -> CorruptEncodedKVError
    bad = bytearray(blob)
    # fixed(76) + scale_shape_n(0) -> k_payload_len is at offset 76..84
    bad[76:84] = (-8).to_bytes(8, "little", signed=True)
    with pytest.raises(CorruptEncodedKVError, match="negative payload lengths"):
        deserialize_header(bad)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_multi_serde_zero_warning_and_wire_compatible_with_codec(
    dtype: torch.dtype,
) -> None:
    codec = AsymK16V8Codec(scale_scope=ScaleScope.PER_TENSOR)
    s_multi = AsymK16V8MultiSerializer()
    d_multi = AsymK16V8MultiDeserializer()
    s_vonly = AsymK16V8VOnlyMultiSerializer()
    d_vonly = AsymK16V8VOnlyMultiDeserializer()

    gen = torch.Generator().manual_seed(99)
    k = torch.randn((2, 8, 4, 32), dtype=dtype, generator=gen)
    v = torch.randn((2, 8, 4, 32), dtype=dtype, generator=gen)

    layout = (
        MemoryLayoutDesc(shapes=[k.shape], dtypes=[k.dtype]),
        MemoryLayoutDesc(shapes=[v.shape], dtypes=[v.dtype]),
    )
    cap = s_multi.estimate_serialized_size(layout)
    dst_buf = _byte_buffer(cap)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        n_multi = s_multi.serialize(
            _grp(_FakeMemoryObj(tensor=k), _FakeMemoryObj(tensor=v)), dst_buf, _TEST_KEY
        )
        k_out = _FakeMemoryObj(tensor=torch.zeros_like(k))
        v_out = _FakeMemoryObj(tensor=torch.zeros_like(v))
        d_multi.deserialize(dst_buf, _grp(k_out, v_out), _TEST_KEY)

        v_buf = _byte_buffer(s_vonly.estimate_serialized_size((None, layout[1])))
        n_vonly = s_vonly.serialize(
            _grp(None, _FakeMemoryObj(tensor=v)), v_buf, _TEST_KEY
        )
        v_only_out = _FakeMemoryObj(tensor=torch.zeros_like(v))
        d_vonly.deserialize(v_buf, _grp(None, v_only_out), _TEST_KEY)

    assert torch.equal(k_out.tensor, k)
    assert torch.equal(v_out.tensor, v_only_out.tensor)

    # Wire compatibility: codec.to_bytes(codec.encode) produces identical bytes
    codec_blob = codec.to_bytes(codec.encode(k, v))
    multi_blob = bytes(cast(_FakeMemoryObj, dst_buf).tensor[:n_multi].numpy().tobytes())
    assert multi_blob == codec_blob
    assert n_vonly < n_multi
    assert serialize_header(deserialize_header(codec_blob)) == serialize_header(
        deserialize_header(multi_blob)
    )
