# SPDX-License-Identifier: Apache-2.0
"""Asymmetric K16/V8 KV codec.

K is stored at FP16 or BF16 (the model's native dtype), V is
quantized to FP8 e4m3fn with per-tensor / per-layer-head /
per-page-head scales.  The codec is pure PyTorch; GPU support is
inherited automatically from the device of the input tensors.

Quant convention:
  scale = max(|V|) / finfo(fp8).max
  q     = clamp(V / scale, -finfo.max, +finfo.max).to(fp8)
  V_hat = q.to(fp32) * scale
"""

# Future
from __future__ import annotations

# Standard
from typing import Optional, Tuple, Union
import warnings

# Third Party
import torch

# First Party
from lmcache.v1.multiprocess.distributed.kv_codec.encoded_kv import (
    CodecHashes,
    EncodedKV,
    ScaleScope,
    _serialize_header_from_parts,
    deserialize_header,
    serialize_header,
)
from lmcache.v1.multiprocess.distributed.kv_codec.errors import (
    CodecMismatchError,
    UnsupportedConfigError,
)

# Sentinel scale used when an entire tensor / head / page is all
# zero.  Picking 1.0 keeps `dequant(quant(0)) == 0` exact and avoids
# a 0/0 NaN.
_ZERO_SCALE_SENTINEL = 1.0

# Tile size (elements) for CPU FP32 scratch buffers (~1 MiB) so intermediate
# widen/scale/clamp passes stay resident in per-core L2 cache rather than
# spilling multi-megabyte FP32 buffers to L3/DRAM.
_CPU_FP32_TILE_ELEMS = 262_144


def _tensor_to_bytes_fast(t: torch.Tensor) -> bytes:
    """Convert a contiguous CPU tensor to bytes via a single C-level memcpy.

    Reinterpreting the tensor as uint8 and calling numpy's ``.tobytes()``
    emits exactly the tensor's bytes -- including for tensors whose dtype
    numpy doesn't natively know about (FP8, BF16), and crucially for
    slices, where ``t.untyped_storage()`` would return the underlying
    storage of the parent tensor (including sibling-slice bytes) rather
    than just this slice's bytes.

    Much faster than ``bytes(tensor.untyped_storage())``, which routes
    through Python's bytes() constructor and iterates byte-by-byte at the
    Python level.
    """
    return t.contiguous().view(-1).view(torch.uint8).numpy().tobytes()


def _bytes_to_owned_tensor(
    raw: Union[bytes, bytearray, memoryview], dtype: torch.dtype
) -> torch.Tensor:
    """Copy raw bytes into a freshly owned writable 1-D tensor."""
    n = len(raw)
    if n == 0:
        return torch.empty(0, dtype=dtype)
    if n % dtype.itemsize != 0:
        raise ValueError(
            f"Buffer length {n} is not a multiple of dtype itemsize {dtype.itemsize}"
        )
    return torch.frombuffer(bytearray(raw), dtype=dtype)


def _bytes_to_readonly_tensor(
    raw: Union[bytes, bytearray, memoryview], dtype: torch.dtype
) -> torch.Tensor:
    """Create a zero-copy read-only 1-D view over raw bytes without warnings.

    Callers must never mutate the returned tensor or expose it directly
    without cloning.
    """
    n = len(raw)
    if n == 0:
        return torch.empty(0, dtype=dtype)
    if n % dtype.itemsize != 0:
        raise ValueError(
            f"Buffer length {n} is not a multiple of dtype itemsize {dtype.itemsize}"
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(raw, dtype=dtype)


def _quantize_tiled_scalar(
    v_flat: torch.Tensor,
    s: torch.Tensor,
    qmax: float,
    fp8_dtype: torch.dtype,
) -> torch.Tensor:
    n = v_flat.numel()
    out = torch.empty(n, dtype=fp8_dtype, device=v_flat.device)
    if n == 0:
        return out
    step = min(n, _CPU_FP32_TILE_ELEMS)
    buf = torch.empty(step, dtype=torch.float32, device=v_flat.device)
    for start in range(0, n, step):
        end = min(start + step, n)
        chunk = buf[: end - start]
        chunk.copy_(v_flat[start:end])
        chunk.div_(s)
        chunk.clamp_(-qmax, qmax)
        out[start:end].copy_(chunk)
    return out


def _quantize_tiled_axis0(
    v_axis0: torch.Tensor,
    scales_vec: torch.Tensor,
    qmax: float,
    fp8_dtype: torch.dtype,
) -> torch.Tensor:
    """Tiled CPU quantization where dim 0 indexes per-slice scales."""
    n_slices = v_axis0.shape[0]
    out = torch.empty(v_axis0.shape, dtype=fp8_dtype, device=v_axis0.device)
    if n_slices == 0:
        return out
    slice_shape = v_axis0.shape[1:]
    elems_per_slice = 1
    for dim in slice_shape:
        elems_per_slice *= dim
    if elems_per_slice == 0:
        return out

    s_vec = scales_vec.to(torch.float32).reshape(n_slices)
    if elems_per_slice <= _CPU_FP32_TILE_ELEMS:
        step = max(1, _CPU_FP32_TILE_ELEMS // elems_per_slice)
        buf = torch.empty(
            (min(step, n_slices), *slice_shape),
            dtype=torch.float32,
            device=v_axis0.device,
        )
        view_tail = (1,) * (v_axis0.ndim - 1)
        for start in range(0, n_slices, step):
            end = min(start + step, n_slices)
            count = end - start
            chunk = buf[:count]
            chunk.copy_(v_axis0[start:end])
            s_view = s_vec[start:end].view(count, *view_tail)
            chunk.div_(s_view)
            chunk.clamp_(-qmax, qmax)
            out[start:end].copy_(chunk)
    else:
        buf = torch.empty(
            _CPU_FP32_TILE_ELEMS, dtype=torch.float32, device=v_axis0.device
        )
        for idx in range(n_slices):
            vf = v_axis0[idx].view(-1)
            of = out[idx].view(-1)
            s = s_vec[idx]
            for start in range(0, elems_per_slice, _CPU_FP32_TILE_ELEMS):
                end = min(start + _CPU_FP32_TILE_ELEMS, elems_per_slice)
                chunk = buf[: end - start]
                chunk.copy_(vf[start:end])
                chunk.div_(s)
                chunk.clamp_(-qmax, qmax)
                of[start:end].copy_(chunk)
    return out


def _dequantize_tiled_scalar(
    q_flat: torch.Tensor,
    s: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    n = q_flat.numel()
    out = torch.empty(n, dtype=out_dtype, device=q_flat.device)
    if n == 0:
        return out
    step = min(n, _CPU_FP32_TILE_ELEMS)
    buf = torch.empty(step, dtype=torch.float32, device=q_flat.device)
    for start in range(0, n, step):
        end = min(start + step, n)
        chunk = buf[: end - start]
        chunk.copy_(q_flat[start:end])
        chunk.mul_(s)
        out[start:end].copy_(chunk)
    return out


def _dequantize_tiled_axis0(
    q_axis0: torch.Tensor,
    scales_vec: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Tiled CPU dequantization where dim 0 indexes per-slice scales."""
    n_slices = q_axis0.shape[0]
    out = torch.empty(q_axis0.shape, dtype=out_dtype, device=q_axis0.device)
    if n_slices == 0:
        return out
    slice_shape = q_axis0.shape[1:]
    elems_per_slice = 1
    for dim in slice_shape:
        elems_per_slice *= dim
    if elems_per_slice == 0:
        return out

    s_vec = scales_vec.to(torch.float32).reshape(n_slices)
    if elems_per_slice <= _CPU_FP32_TILE_ELEMS:
        step = max(1, _CPU_FP32_TILE_ELEMS // elems_per_slice)
        buf = torch.empty(
            (min(step, n_slices), *slice_shape),
            dtype=torch.float32,
            device=q_axis0.device,
        )
        view_shape = (1,) * q_axis0.ndim
        for start in range(0, n_slices, step):
            end = min(start + step, n_slices)
            count = end - start
            chunk = buf[:count]
            chunk.copy_(q_axis0[start:end])
            s_view = s_vec[start:end].view(count, *view_shape[1:])
            chunk.mul_(s_view)
            out[start:end].copy_(chunk)
    else:
        buf = torch.empty(
            _CPU_FP32_TILE_ELEMS, dtype=torch.float32, device=q_axis0.device
        )
        for idx in range(n_slices):
            qf = q_axis0[idx].view(-1)
            of = out[idx].view(-1)
            s = s_vec[idx]
            for start in range(0, elems_per_slice, _CPU_FP32_TILE_ELEMS):
                end = min(start + _CPU_FP32_TILE_ELEMS, elems_per_slice)
                chunk = buf[: end - start]
                chunk.copy_(qf[start:end])
                chunk.mul_(s)
                of[start:end].copy_(chunk)
    return out


def _fp8_max(dtype: torch.dtype) -> float:
    """FP8 representable absolute max via torch.finfo."""
    if dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
        raise UnsupportedConfigError(
            f"compute_v_scales: dtype {dtype} is not an FP8 dtype"
        )
    return float(torch.finfo(dtype).max)


def compute_v_scales(
    v: torch.Tensor,
    scope: ScaleScope,
    *,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    head_axis: int = -2,
    page_axis: Optional[int] = None,
) -> torch.Tensor:
    """Compute FP32 V scales according to the requested scope.

    Args:
        v: the V tensor.  Layout-agnostic; `head_axis` and
            `page_axis` index the dimensions for the chosen scope.
        scope: PER_TENSOR / PER_LAYER_HEAD / PER_PAGE_HEAD.
        fp8_dtype: float8_e4m3fn or float8_e5m2.
        head_axis: which dim is "kv head" for per-head scales.
            Default -2 covers (..., heads, dim) layouts.
        page_axis: which dim is "page" for per-page scales.  Required
            when scope is PER_PAGE_HEAD.

    Returns:
        FP32 scale tensor whose shape depends on scope:
            PER_TENSOR     -> ()
            PER_LAYER_HEAD -> (n_heads,)
            PER_PAGE_HEAD  -> (n_pages, n_heads)
    """
    qmax = _fp8_max(fp8_dtype)
    v_det = v.detach()

    if scope == ScaleScope.PER_TENSOR:
        lo, hi = v_det.aminmax()
        amax = torch.maximum(lo.abs(), hi.abs()).to(torch.float32)
        return torch.where(
            amax > 0,
            amax / qmax,
            _ZERO_SCALE_SENTINEL,
        ).reshape(())

    if scope == ScaleScope.PER_LAYER_HEAD:
        ndim = v_det.ndim
        head = head_axis if head_axis >= 0 else ndim + head_axis
        reduce_dims = tuple(d for d in range(ndim) if d != head)
        amax = v_det.abs().amax(dim=reduce_dims).to(torch.float32)
        return torch.where(
            amax > 0,
            amax / qmax,
            _ZERO_SCALE_SENTINEL,
        )

    if scope == ScaleScope.PER_PAGE_HEAD:
        if page_axis is None:
            raise UnsupportedConfigError(
                "compute_v_scales(PER_PAGE_HEAD) requires page_axis"
            )
        ndim = v_det.ndim
        head = head_axis if head_axis >= 0 else ndim + head_axis
        page = page_axis if page_axis >= 0 else ndim + page_axis
        keep = (page, head)
        reduce_dims = tuple(d for d in range(ndim) if d not in keep)
        amax = v_det.abs().amax(dim=reduce_dims).to(torch.float32)
        if page > head:
            amax = amax.transpose(-1, -2)
        return torch.where(
            amax > 0,
            amax / qmax,
            _ZERO_SCALE_SENTINEL,
        )

    if scope == ScaleScope.EXTERNAL:
        raise UnsupportedConfigError(
            "compute_v_scales does not produce EXTERNAL scales; the "
            "caller is expected to attach them."
        )

    raise UnsupportedConfigError(f"unknown scale scope: {scope}")


def quantize_v_fp8(
    v: torch.Tensor,
    scales: torch.Tensor,
    scope: ScaleScope,
    *,
    fp8_dtype: torch.dtype = torch.float8_e4m3fn,
    head_axis: int = -2,
    page_axis: Optional[int] = None,
) -> torch.Tensor:
    """Quantize V to FP8 using the given scales.

    Saturates at +/- finfo(fp8).max (via clamp before cast).
    Returns a tensor with dtype=fp8_dtype, same shape as v.
    """
    qmax = _fp8_max(fp8_dtype)
    v_det = v.detach()
    use_cpu_tiling = v_det.device.type == "cpu" and v_det.numel() > _CPU_FP32_TILE_ELEMS

    if scope == ScaleScope.PER_TENSOR:
        s = scales.to(torch.float32).reshape(())
        if use_cpu_tiling:
            v_contig = v_det.contiguous()
            return _quantize_tiled_scalar(v_contig.view(-1), s, qmax, fp8_dtype).view(
                v_det.shape
            )
        v32 = v_det.to(torch.float32, copy=True)
        v32.div_(s)
        v32.clamp_(-qmax, qmax)
        return v32.to(fp8_dtype)

    if scope == ScaleScope.PER_LAYER_HEAD:
        ndim = v_det.ndim
        head = head_axis if head_axis >= 0 else ndim + head_axis
        if use_cpu_tiling:
            v_work = v_det if head == 0 else v_det.movedim(head, 0)
            if not v_work.is_contiguous():
                v_work = v_work.contiguous()
            out = _quantize_tiled_axis0(v_work, scales, qmax, fp8_dtype)
            return out if head == 0 else out.movedim(0, head).contiguous()
        v32 = v_det.to(torch.float32, copy=True)
        view_shape = [1] * ndim
        view_shape[head] = scales.shape[0]
        s = scales.to(torch.float32).view(*view_shape)
        v32.div_(s)
        v32.clamp_(-qmax, qmax)
        return v32.to(fp8_dtype)

    if scope == ScaleScope.PER_PAGE_HEAD:
        if page_axis is None:
            raise UnsupportedConfigError(
                "quantize_v_fp8(PER_PAGE_HEAD) requires page_axis"
            )
        ndim = v_det.ndim
        head = head_axis if head_axis >= 0 else ndim + head_axis
        page = page_axis if page_axis >= 0 else ndim + page_axis
        if use_cpu_tiling:
            if page == 0 and head == 1:
                v_work = v_det
            else:
                perm = [page, head] + [d for d in range(ndim) if d not in (page, head)]
                v_work = v_det.permute(*perm)
            if not v_work.is_contiguous():
                v_work = v_work.contiguous()
            flat_work = v_work.reshape(
                v_work.shape[0] * v_work.shape[1], *v_work.shape[2:]
            )
            out_flat = _quantize_tiled_axis0(
                flat_work, scales.reshape(-1), qmax, fp8_dtype
            )
            out_work = out_flat.view(v_work.shape)
            if page == 0 and head == 1:
                return out_work
            inv_perm = [0] * ndim
            for new_d, orig_d in enumerate(perm):
                inv_perm[orig_d] = new_d
            return out_work.permute(*inv_perm).contiguous()
        v32 = v_det.to(torch.float32, copy=True)
        view_shape = [1] * ndim
        view_shape[page] = scales.shape[0]
        view_shape[head] = scales.shape[1]
        s = scales.to(torch.float32).view(*view_shape)
        v32.div_(s)
        v32.clamp_(-qmax, qmax)
        return v32.to(fp8_dtype)

    raise UnsupportedConfigError(f"unsupported scope: {scope}")


def dequantize_v_fp8(
    q: torch.Tensor,
    scales: torch.Tensor,
    scope: ScaleScope,
    *,
    out_dtype: torch.dtype = torch.float16,
    head_axis: int = -2,
    page_axis: Optional[int] = None,
) -> torch.Tensor:
    """Inverse of quantize_v_fp8.  Returns out_dtype."""
    q_det = q.detach()
    use_cpu_tiling = q_det.device.type == "cpu" and q_det.numel() > _CPU_FP32_TILE_ELEMS

    if scope == ScaleScope.PER_TENSOR:
        s = scales.to(torch.float32).reshape(())
        if use_cpu_tiling:
            q_contig = q_det.contiguous()
            return _dequantize_tiled_scalar(q_contig.view(-1), s, out_dtype).view(
                q_det.shape
            )
        q32 = q_det.to(torch.float32)
        q32.mul_(s)
        return q32.to(out_dtype)

    if scope == ScaleScope.PER_LAYER_HEAD:
        ndim = q_det.ndim
        head = head_axis if head_axis >= 0 else ndim + head_axis
        if use_cpu_tiling:
            q_work = q_det if head == 0 else q_det.movedim(head, 0)
            if not q_work.is_contiguous():
                q_work = q_work.contiguous()
            out = _dequantize_tiled_axis0(q_work, scales, out_dtype)
            return out if head == 0 else out.movedim(0, head).contiguous()
        q32 = q_det.to(torch.float32)
        view_shape = [1] * ndim
        view_shape[head] = scales.shape[0]
        s = scales.to(torch.float32).view(*view_shape)
        q32.mul_(s)
        return q32.to(out_dtype)

    if scope == ScaleScope.PER_PAGE_HEAD:
        if page_axis is None:
            raise UnsupportedConfigError(
                "dequantize_v_fp8(PER_PAGE_HEAD) requires page_axis"
            )
        ndim = q_det.ndim
        head = head_axis if head_axis >= 0 else ndim + head_axis
        page = page_axis if page_axis >= 0 else ndim + page_axis
        if use_cpu_tiling:
            if page == 0 and head == 1:
                q_work = q_det
            else:
                perm = [page, head] + [d for d in range(ndim) if d not in (page, head)]
                q_work = q_det.permute(*perm)
            if not q_work.is_contiguous():
                q_work = q_work.contiguous()
            flat_work = q_work.reshape(
                q_work.shape[0] * q_work.shape[1], *q_work.shape[2:]
            )
            out_flat = _dequantize_tiled_axis0(flat_work, scales.reshape(-1), out_dtype)
            out_work = out_flat.view(q_work.shape)
            if page == 0 and head == 1:
                return out_work
            inv_perm = [0] * ndim
            for new_d, orig_d in enumerate(perm):
                inv_perm[orig_d] = new_d
            return out_work.permute(*inv_perm).contiguous()
        q32 = q_det.to(torch.float32)
        view_shape = [1] * ndim
        view_shape[page] = scales.shape[0]
        view_shape[head] = scales.shape[1]
        s = scales.to(torch.float32).view(*view_shape)
        q32.mul_(s)
        return q32.to(out_dtype)

    raise UnsupportedConfigError(f"unsupported scope: {scope}")


class AsymK16V8Codec:
    """Concrete codec for FP16/BF16-K + FP8-V asymmetric KV cache.

    The codec is stateless aside from configuration (fp8 variant,
    expected scale scope).  Instances are cheap; one per
    (kv_storage_codec, kv_scale_scope) pair is fine.
    """

    def __init__(
        self,
        *,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        scale_dtype: torch.dtype = torch.float32,
        scale_scope: ScaleScope = ScaleScope.PER_TENSOR,
    ):
        # Default is PER_TENSOR because PER_PAGE_HEAD also needs a
        # page_axis argument every time `encode` is called.  Callers
        # operating on paged caches construct the codec with
        # `scale_scope=PER_PAGE_HEAD` and pass `page_axis` to encode.
        if fp8_dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            raise UnsupportedConfigError(
                f"AsymK16V8Codec: fp8_dtype must be float8_e4m3fn "
                f"(or e5m2 reserved); got {fp8_dtype}"
            )
        if fp8_dtype == torch.float8_e5m2:
            raise UnsupportedConfigError(
                "float8_e5m2 is reserved-but-not-implemented in v1; use float8_e4m3fn"
            )
        self.fp8_dtype = fp8_dtype
        self.scale_dtype = scale_dtype
        self.scale_scope = scale_scope

    def encode(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        hashes: Optional[CodecHashes] = None,
        layer_id: int = -1,
        chunk_id: int = -1,
        chunk_size: int = -1,
        page_size: int = -1,
        kv_head_count: int = -1,
        head_dim: int = -1,
        head_axis: int = -2,
        page_axis: Optional[int] = None,
        precomputed_v_scales: Optional[torch.Tensor] = None,
        precomputed_v_quant: Optional[torch.Tensor] = None,
    ) -> EncodedKV:
        """Encode an asymmetric (K, V) pair into one EncodedKV blob.

        If `precomputed_v_quant` is provided it is used as-is: the
        caller has already produced V in FP8 and we copy bytes
        without re-quanting.  Otherwise V is quantized here from
        FP16/BF16.

        `precomputed_v_scales` must be supplied alongside
        `precomputed_v_quant` since we cannot recompute scales from
        already-quantized V.

        K is always copied at its native dtype; we never quantize K
        in this codec (that's the whole asymmetric point).
        """
        if k.shape != v.shape:
            raise UnsupportedConfigError(
                f"encode: K and V shapes must match; got K={tuple(k.shape)} "
                f"vs V={tuple(v.shape)}"
            )

        if precomputed_v_quant is not None:
            if precomputed_v_scales is None:
                raise UnsupportedConfigError(
                    "encode: precomputed_v_quant requires precomputed_v_scales"
                )
            if precomputed_v_quant.dtype != self.fp8_dtype:
                raise UnsupportedConfigError(
                    f"encode: precomputed_v_quant dtype "
                    f"{precomputed_v_quant.dtype} != codec "
                    f"{self.fp8_dtype}"
                )
            v_quant = precomputed_v_quant
            v_scales = precomputed_v_scales.to(self.scale_dtype)
        else:
            v_scales = compute_v_scales(
                v,
                self.scale_scope,
                fp8_dtype=self.fp8_dtype,
                head_axis=head_axis,
                page_axis=page_axis,
            ).to(self.scale_dtype)
            v_quant = quantize_v_fp8(
                v,
                v_scales,
                self.scale_scope,
                fp8_dtype=self.fp8_dtype,
                head_axis=head_axis,
                page_axis=page_axis,
            )

        k_cpu = k.detach().to("cpu").contiguous()
        v_cpu = v_quant.detach().to("cpu").contiguous()
        s_cpu = v_scales.detach().to("cpu").contiguous()
        k_len = k_cpu.numel() * k_cpu.element_size()
        v_len = v_cpu.numel() * v_cpu.element_size()
        s_len = s_cpu.numel() * s_cpu.element_size()

        enc = EncodedKV(
            k_dtype=k.dtype,
            v_dtype=self.fp8_dtype,
            scale_dtype=self.scale_dtype,
            scale_scope=self.scale_scope,
            hashes=hashes if hashes is not None else CodecHashes(),
            layer_id=layer_id,
            chunk_id=chunk_id,
            chunk_size=chunk_size,
            page_size=page_size,
            kv_head_count=kv_head_count,
            head_dim=head_dim,
            scale_shape=tuple(v_scales.shape),
            k_payload_len=k_len,
            v_payload_len=v_len,
            scale_payload_len=s_len,
            payload=b"",
        )

        mv_k = memoryview(k_cpu.view(-1).view(torch.uint8).numpy())
        mv_v = memoryview(v_cpu.view(-1).view(torch.uint8).numpy())
        mv_s = memoryview(s_cpu.view(-1).view(torch.uint8).numpy())
        try:
            enc.header_bytes = _serialize_header_from_parts(enc, (mv_k, mv_v, mv_s))
            enc.payload = b"".join((mv_k, mv_v, mv_s))
        finally:
            mv_k.release()
            mv_v.release()
            mv_s.release()
        return enc

    def to_bytes(self, enc: EncodedKV) -> bytes:
        """Concatenate header + payload for on-disk write."""
        if enc.header_bytes is None:
            enc.header_bytes = serialize_header(enc)
        # Join header and payload in one allocation even when payload is a
        # memoryview, avoiding an intermediate bytes(enc.payload) copy.
        if isinstance(enc.payload, memoryview):
            return b"".join((enc.header_bytes, enc.payload))
        return enc.header_bytes + enc.payload

    def from_bytes(
        self,
        buf: Union[bytes, bytearray, memoryview],
        *,
        expected_hashes: Optional[CodecHashes] = None,
    ) -> EncodedKV:
        """Parse a byte buffer into an EncodedKV.

        Cross-config gates: if `expected_hashes` is provided, any
        non-empty mismatch raises `CodecMismatchError`.  Empty
        strings are wildcards on either side.
        """
        enc = deserialize_header(buf)
        if expected_hashes is not None:
            self._check_hash_match(enc.hashes, expected_hashes)
        return enc

    @staticmethod
    def _check_hash_match(got: CodecHashes, expected: CodecHashes) -> None:
        for key in CodecHashes._CHECK_ORDER:
            ev = getattr(expected, key)
            gv = getattr(got, key)
            if ev and gv and ev != gv:
                raise CodecMismatchError(
                    f"codec hash mismatch on {key!r}: encoded={gv!r}, expected={ev!r}"
                )

    def decode(
        self,
        enc: EncodedKV,
        *,
        out_k_dtype: Optional[torch.dtype] = None,
        out_v_dtype: Optional[torch.dtype] = None,
        device: Optional[torch.device] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Decode an EncodedKV into (K, V_quant_or_dequant, scales).

        If `out_v_dtype` is None, V is returned at its native FP8
        dtype (storage_only=False, native asym pathway).  If
        `out_v_dtype` is FP16/BF16, V is dequantized into that
        dtype.

        K is returned at `out_k_dtype` if specified, else at the
        encoded dtype.
        """
        if out_k_dtype is None:
            out_k_dtype = enc.k_dtype
        device = device or torch.device("cpu")

        k_off = 0
        v_off = enc.k_payload_len
        s_off = v_off + enc.v_payload_len
        k_bytes = enc.payload[k_off:v_off]
        v_bytes = enc.payload[v_off:s_off]
        s_bytes = enc.payload[s_off:]

        if out_k_dtype != enc.k_dtype:
            k_tensor = _bytes_to_readonly_tensor(k_bytes, enc.k_dtype).to(
                device=device, dtype=out_k_dtype
            )
        else:
            k_tensor = _bytes_to_owned_tensor(k_bytes, enc.k_dtype)
            if device.type != "cpu":
                k_tensor = k_tensor.to(device)

        scale_tensor = _bytes_to_owned_tensor(s_bytes, enc.scale_dtype).reshape(
            enc.scale_shape
        )
        if device.type != "cpu":
            scale_tensor = scale_tensor.to(device)

        if out_v_dtype is None or out_v_dtype == enc.v_dtype:
            v_q = _bytes_to_owned_tensor(v_bytes, enc.v_dtype)
            if device.type != "cpu":
                v_q = v_q.to(device)
            return k_tensor, v_q, scale_tensor

        if not out_v_dtype.is_floating_point:
            raise UnsupportedConfigError(
                f"decode: out_v_dtype {out_v_dtype} is not floating-point"
            )

        # Dequantize directly from a zero-copy read-only FP8 view so we do not
        # clone V bytes before widening.
        v_q = _bytes_to_readonly_tensor(v_bytes, enc.v_dtype)
        if device.type != "cpu":
            v_q = v_q.to(device)
        v_dq = dequantize_v_fp8(
            v_q,
            scale_tensor,
            enc.scale_scope,
            out_dtype=out_v_dtype,
        )
        return k_tensor, v_dq, scale_tensor
