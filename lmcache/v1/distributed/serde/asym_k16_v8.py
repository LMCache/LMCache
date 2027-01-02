# SPDX-License-Identifier: Apache-2.0
"""
Asymmetric K16/V8 multi-output serde.

Concrete :class:`MultiSerializer` / :class:`MultiDeserializer`
pair that bridges :class:`AsymK16V8Codec` (in
``lmcache/v1/multiprocess/distributed/kv_codec``) into the tuple-shaped serde contract
from ``multi.py``.

**Storage-only-dequant mode.** Group of size 2 on both endpoints:

* serialize input ``src = (K, V)`` -- both at the model's native
  dtype (fp16 / bf16). The codec quantizes V to FP8 internally
  and writes a single byte buffer containing K bytes, V FP8
  bytes, and the codec header with V's scale.
* deserialize output ``dst = (K_out, V_out)`` -- both at the
  model's native dtype, with V dequantized from the stored FP8.

Compresses the bytes that ship to L2 storage; the consumer-visible
view on read is unchanged.

**Split-tier / V-only mode.** Group of size 2 on both endpoints;
K is held in L1 (CPU-pinned host memory) and only V flows through
this serde to L2:

* serialize input ``src = (None, V)`` -- the K slot MUST be
  ``None``. Emits an :class:`EncodedKV` with ``k_payload_len = 0``;
  the ``k_dtype`` tag is still recorded so cross-config gating
  works on the eventual restore.
* deserialize output ``dst = (None | K_skip, V_out)`` -- slot 0
  is a no-op regardless of input (K is sourced from L1); slot 1
  is dequantized from the stored FP8.
"""

# Future
from __future__ import annotations

# Standard
from typing import Sequence
import math
import warnings

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import ObjectKey
from lmcache.v1.distributed.serde.multi import (
    LayoutDescGroup,
    MemoryObjGroup,
    MultiDeserializer,
    MultiSerializer,
    validate_group_size,
)
from lmcache.v1.memory_management import MemoryObj
from lmcache.v1.multiprocess.distributed.kv_codec import (
    AsymK16V8Codec,
    CodecHashes,
    EncodedKV,
    ScaleScope,
)
from lmcache.v1.multiprocess.distributed.kv_codec.asym_k16_v8 import (
    _bytes_to_readonly_tensor,
    compute_v_scales,
    dequantize_v_fp8,
    quantize_v_fp8,
)
from lmcache.v1.multiprocess.distributed.kv_codec.encoded_kv import (
    _serialize_header_from_parts,
)

_GROUP_SIZE_STORAGE_ONLY = 2  # (K, V) on both sides for this mode.
_GROUP_SIZE_V_ONLY = 2  # (None, V) on serialize ; (None|K_out, V_out) on deserialize.


def _v_fp8_max_for_dtype(fp8_dtype: torch.dtype) -> float:
    return float(torch.finfo(fp8_dtype).max)


def _write_parts_to_u8_tensor(
    dst_u8: torch.Tensor,
    header: bytes,
    payload_parts: Sequence[memoryview],
) -> int:
    """Copy header and payload memoryviews directly into a flat uint8 tensor."""
    offset = len(header)
    total = offset + sum(len(part) for part in payload_parts)
    dst_flat = dst_u8.view(-1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        dst_flat[:offset].copy_(torch.frombuffer(header, dtype=torch.uint8))
        for part in payload_parts:
            part_len = len(part)
            if part_len:
                dst_flat[offset : offset + part_len].copy_(
                    torch.frombuffer(part, dtype=torch.uint8)
                )
                offset += part_len
    return total


class AsymK16V8MultiSerializer(MultiSerializer):
    """Encode ``(K, V)`` into a single asymmetric K16/V8 byte blob.

    Slot semantics:

    * ``slot 0 = K`` (required, fp16 or bf16, native model dtype).
    * ``slot 1 = V`` (required, fp16 or bf16, native model dtype).

    ``None`` is not admitted in either slot for this mode -- both K
    and V must be supplied.

    The codec produces a self-describing blob: header (dtype tags,
    scale scope, scale tensor, optional shape metadata) followed by
    K bytes (native dtype), V bytes (FP8 e4m3), and scale bytes.
    The exact byte layout is owned by ``serialize_header`` /
    ``deserialize_header`` in ``encoded_kv``; this serializer is
    just glue so the codec is reachable through the
    :class:`MultiSerializer` interface.
    """

    def __init__(
        self,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        scale_scope: ScaleScope = ScaleScope.PER_TENSOR,
        scale_dtype: torch.dtype = torch.float32,
    ) -> None:
        self._codec = AsymK16V8Codec(
            fp8_dtype=fp8_dtype,
            scale_scope=scale_scope,
            scale_dtype=scale_dtype,
        )
        self._fp8_dtype = fp8_dtype

    @property
    def group_size(self) -> int:
        return _GROUP_SIZE_STORAGE_ONLY

    def serialize(self, src: MemoryObjGroup, dst: MemoryObj, key: ObjectKey) -> int:
        # ``key`` unused: this serde is content-agnostic.
        validate_group_size(src, _GROUP_SIZE_STORAGE_ONLY, role="src")
        k_obj, v_obj = src
        if k_obj is None or v_obj is None:
            raise ValueError(
                "AsymK16V8MultiSerializer (storage-only-dequant): both K "
                "and V must be provided"
            )
        if k_obj.tensor is None or v_obj.tensor is None:
            raise ValueError(
                "AsymK16V8MultiSerializer: src MemoryObjs must have tensors set"
            )
        if dst.tensor is None:
            raise ValueError("AsymK16V8MultiSerializer: dst.tensor is None")

        k_cpu = k_obj.tensor.detach().to("cpu").contiguous()
        v_scales = compute_v_scales(
            v_obj.tensor,
            self._codec.scale_scope,
            fp8_dtype=self._fp8_dtype,
        ).to(self._codec.scale_dtype)
        v_quant = quantize_v_fp8(
            v_obj.tensor,
            v_scales,
            self._codec.scale_scope,
            fp8_dtype=self._fp8_dtype,
        )
        v_cpu = v_quant.detach().to("cpu").contiguous()
        s_cpu = v_scales.detach().to("cpu").contiguous()

        k_len = k_cpu.numel() * k_cpu.element_size()
        v_len = v_cpu.numel() * v_cpu.element_size()
        s_len = s_cpu.numel() * s_cpu.element_size()
        enc = EncodedKV(
            k_dtype=k_cpu.dtype,
            v_dtype=self._fp8_dtype,
            scale_dtype=self._codec.scale_dtype,
            scale_scope=self._codec.scale_scope,
            hashes=CodecHashes(),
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
            header = _serialize_header_from_parts(enc, (mv_k, mv_v, mv_s))
            required = len(header) + k_len + v_len + s_len
            if dst.tensor.numel() < required:
                raise ValueError(
                    f"AsymK16V8MultiSerializer: dst capacity {dst.tensor.numel()} "
                    f"below required {required}"
                )
            dst_u8 = dst.tensor.view(torch.uint8)
            return _write_parts_to_u8_tensor(dst_u8, header, (mv_k, mv_v, mv_s))
        finally:
            mv_k.release()
            mv_v.release()
            mv_s.release()

    def estimate_serialized_size(
        self,
        layout_descs: LayoutDescGroup,
    ) -> int:
        validate_group_size(layout_descs, _GROUP_SIZE_STORAGE_ONLY, role="layout")
        k_layout, v_layout = layout_descs
        if k_layout is None or v_layout is None:
            raise ValueError(
                "AsymK16V8MultiSerializer.estimate_serialized_size "
                "(storage-only-dequant): both K and V layouts required"
            )

        # Bytes accounting:
        #   K: sum(numel(shape)) * itemsize(K_dtype)
        #   V: sum(numel(shape)) * 1          (FP8 = 1 byte / elem)
        #   scales: scope-dependent; only PER_TENSOR and EXTERNAL are
        #           bounded by layout alone. PER_LAYER_HEAD and
        #           PER_PAGE_HEAD need head/page metadata that the
        #           layout descriptor does not carry, so they are
        #           rejected here -- callers with those scopes must
        #           extend the API rather than risk a silent undersize.
        #   header: <= 1 KB allowance for dtype tags + hashes + shape
        scope = self._codec.scale_scope
        scale_dtype = self._codec.scale_dtype
        if scope == ScaleScope.PER_TENSOR:
            scales_bytes = scale_dtype.itemsize
        elif scope == ScaleScope.EXTERNAL:
            scales_bytes = 0
        else:
            raise ValueError(
                f"AsymK16V8MultiSerializer.estimate_serialized_size: "
                f"scale_scope {scope} requires per-head/per-page metadata "
                f"that MemoryLayoutDesc does not carry; only PER_TENSOR "
                f"and EXTERNAL are supported here"
            )
        k_bytes = sum(
            math.prod(s) * d.itemsize
            for s, d in zip(k_layout.shapes, k_layout.dtypes, strict=True)
        )
        v_bytes = sum(math.prod(s) for s in v_layout.shapes)
        header_allowance = 1024
        return header_allowance + k_bytes + v_bytes + scales_bytes


class AsymK16V8MultiDeserializer(MultiDeserializer):
    """Decode an asymmetric K16/V8 byte blob into ``(K_out, V_out)``.

    Slot semantics (storage-only-dequant mode):

    * ``slot 0 = K_out`` — caller-provided MemoryObj at the model's
      native dtype, populated bit-exact from the blob.
    * ``slot 1 = V_out`` — caller-provided MemoryObj at the model's
      native dtype, populated by dequantizing the stored FP8 V.

    A ``None`` slot is treated as a deliberate skip (the corresponding
    output is left untouched), matching the contract documented in
    ``multi.py``. This provides the V-only-read shape: pass
    ``(K_out, None)`` to load K only; pass ``(None, V_out)`` to load
    V only.
    """

    def __init__(
        self,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        scale_scope: ScaleScope = ScaleScope.PER_TENSOR,
        scale_dtype: torch.dtype = torch.float32,
    ) -> None:
        self._codec = AsymK16V8Codec(
            fp8_dtype=fp8_dtype,
            scale_scope=scale_scope,
            scale_dtype=scale_dtype,
        )

    @property
    def group_size(self) -> int:
        return _GROUP_SIZE_STORAGE_ONLY

    def deserialize(self, src: MemoryObj, dst: MemoryObjGroup, key: ObjectKey) -> None:
        # ``key`` unused: this serde is content-agnostic.
        validate_group_size(dst, _GROUP_SIZE_STORAGE_ONLY, role="dst")
        if src.tensor is None:
            raise ValueError("AsymK16V8MultiDeserializer: src.tensor is None")

        k_obj, v_obj = dst
        if k_obj is None and v_obj is None:
            # Both slots skipped — nothing to do.
            return
        if k_obj is not None and k_obj.tensor is None:
            raise ValueError(
                "AsymK16V8MultiDeserializer: non-None K dst slot must have a tensor set"
            )
        if v_obj is not None and v_obj.tensor is None:
            raise ValueError(
                "AsymK16V8MultiDeserializer: non-None V dst slot must have a tensor set"
            )

        src_cpu = src.tensor.detach().view(torch.uint8).contiguous()
        if src_cpu.device.type != "cpu":
            src_cpu = src_cpu.cpu()

        mv_src = memoryview(src_cpu.view(-1).numpy())
        payload_mv: memoryview | None = None
        try:
            enc = self._codec.from_bytes(mv_src)
            payload_mv = enc.payload if isinstance(enc.payload, memoryview) else None
            payload_u8 = _bytes_to_readonly_tensor(enc.payload, torch.uint8)
            try:
                if k_obj is not None and k_obj.tensor is not None:
                    k_dst = k_obj.tensor
                    expected_k_bytes = k_dst.numel() * k_dst.element_size()
                    if enc.k_payload_len != expected_k_bytes:
                        raise ValueError(
                            f"AsymK16V8MultiDeserializer: decoded K has "
                            f"{enc.k_payload_len} bytes, dst K shape "
                            f"{tuple(k_dst.shape)} expects {expected_k_bytes}"
                        )
                    if enc.k_dtype == k_dst.dtype:
                        k_dst.view(torch.uint8).view(-1).copy_(
                            payload_u8[: enc.k_payload_len]
                        )
                    else:
                        k_src = payload_u8[: enc.k_payload_len].view(enc.k_dtype)
                        k_dst.copy_(k_src.to(k_dst.dtype).view(k_dst.shape))

                if v_obj is not None and v_obj.tensor is not None:
                    v_dst = v_obj.tensor
                    v_off = enc.k_payload_len
                    s_off = v_off + enc.v_payload_len
                    if enc.v_payload_len != v_dst.numel():
                        raise ValueError(
                            f"AsymK16V8MultiDeserializer: decoded V has "
                            f"{enc.v_payload_len} elements, dst V shape "
                            f"{tuple(v_dst.shape)} expects {v_dst.numel()}"
                        )
                    scale_tensor = (
                        payload_u8[s_off:]
                        .view(enc.scale_dtype)
                        .reshape(enc.scale_shape)
                    )
                    v_q = payload_u8[v_off:s_off].view(enc.v_dtype)
                    if v_dst.dtype == enc.v_dtype:
                        v_dst.copy_(v_q.view(v_dst.shape))
                    else:
                        if not v_dst.dtype.is_floating_point:
                            raise ValueError(
                                "AsymK16V8MultiDeserializer: target V dtype "
                                f"{v_dst.dtype} is not floating-point"
                            )
                        if (
                            enc.scale_scope == ScaleScope.PER_LAYER_HEAD
                            and v_dst.ndim >= 2
                            and len(enc.scale_shape) == 1
                            and v_dst.shape[-2] == enc.scale_shape[0]
                        ):
                            v_dq = dequantize_v_fp8(
                                v_q.view(v_dst.shape),
                                scale_tensor,
                                enc.scale_scope,
                                out_dtype=v_dst.dtype,
                                head_axis=-2,
                            )
                        else:
                            v_dq = dequantize_v_fp8(
                                v_q,
                                scale_tensor,
                                enc.scale_scope,
                                out_dtype=v_dst.dtype,
                            )
                        v_dst.copy_(v_dq.view(v_dst.shape))
            finally:
                del payload_u8
        finally:
            if payload_mv is not None:
                payload_mv.release()
            mv_src.release()


class AsymK16V8VOnlyMultiSerializer(MultiSerializer):
    """Encode V-only into a split-tier asymmetric byte blob.

    Split-tier path: K stays in L1 (CPU-pinned host memory) and is
    not written to the byte buffer; only the FP8-quantized V plus
    its scales hit L2.  The blob is a regular :class:`EncodedKV`
    with ``k_payload_len = 0`` and the ``k_dtype`` tag set to
    whatever dtype K would have been (so cross-config gating still
    works on the eventual restore).

    Slot semantics:

    * ``slot 0 = K`` MUST be ``None``.  Passing a tensor here is a
      contract error: this serde does not write K bytes by design.
      Use :class:`AsymK16V8MultiSerializer` instead if you want a
      self-contained restorable object.
    * ``slot 1 = V`` (required, fp16 or bf16, native model dtype).

    Byte ratio vs FP16 KV: ``V_8 / (K_16 + V_16) = 1/4``,
    equivalently ``1/3`` of the corresponding storage-only-dequant
    blob (which carries both K and V).
    """

    def __init__(
        self,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        scale_scope: ScaleScope = ScaleScope.PER_TENSOR,
        scale_dtype: torch.dtype = torch.float32,
        # The k_dtype tag is recorded in the header so a future
        # restore that pairs this V blob with its CPU-resident K can
        # cross-check dtype agreement.  Defaults to bfloat16.
        k_dtype_tag: torch.dtype = torch.bfloat16,
    ) -> None:
        # Reuse the same codec instance for header serialization.
        self._codec = AsymK16V8Codec(
            fp8_dtype=fp8_dtype,
            scale_scope=scale_scope,
            scale_dtype=scale_dtype,
        )
        self._fp8_dtype = fp8_dtype
        self._scale_dtype = scale_dtype
        self._scale_scope = scale_scope
        self._k_dtype_tag = k_dtype_tag

    @property
    def group_size(self) -> int:
        return _GROUP_SIZE_V_ONLY

    def serialize(self, src: MemoryObjGroup, dst: MemoryObj, key: ObjectKey) -> int:
        # ``key`` unused: this serde is content-agnostic.
        validate_group_size(src, _GROUP_SIZE_V_ONLY, role="src")
        k_obj, v_obj = src
        if k_obj is not None:
            raise ValueError(
                "AsymK16V8VOnlyMultiSerializer (split-tier): K slot must "
                "be None.  K stays in host RAM in this mode and is not "
                "written to the byte buffer.  Use "
                "AsymK16V8MultiSerializer for the self-contained "
                "(K, V) write path."
            )
        if v_obj is None or v_obj.tensor is None:
            raise ValueError(
                "AsymK16V8VOnlyMultiSerializer: V slot is required and "
                "must have a tensor set"
            )
        if dst.tensor is None:
            raise ValueError("AsymK16V8VOnlyMultiSerializer: dst.tensor is None")

        v = v_obj.tensor

        # Compute per-tensor (or per-scope) V scales and quantize V.
        v_scales = compute_v_scales(
            v,
            self._scale_scope,
            fp8_dtype=self._fp8_dtype,
        ).to(self._scale_dtype)
        v_quant = quantize_v_fp8(
            v,
            v_scales,
            self._scale_scope,
            fp8_dtype=self._fp8_dtype,
        )

        v_cpu = v_quant.detach().to("cpu").contiguous()
        s_cpu = v_scales.detach().to("cpu").contiguous()
        v_len = v_cpu.numel() * v_cpu.element_size()
        s_len = s_cpu.numel() * s_cpu.element_size()

        enc = EncodedKV(
            k_dtype=self._k_dtype_tag,
            v_dtype=self._fp8_dtype,
            scale_dtype=self._scale_dtype,
            scale_scope=self._scale_scope,
            k_payload_len=0,
            v_payload_len=v_len,
            scale_payload_len=s_len,
            scale_shape=tuple(v_scales.shape),
            payload=b"",
        )

        mv_v = memoryview(v_cpu.view(-1).view(torch.uint8).numpy())
        mv_s = memoryview(s_cpu.view(-1).view(torch.uint8).numpy())
        try:
            header = _serialize_header_from_parts(enc, (mv_v, mv_s))
            required = len(header) + v_len + s_len
            if dst.tensor.numel() < required:
                raise ValueError(
                    f"AsymK16V8VOnlyMultiSerializer: dst capacity "
                    f"{dst.tensor.numel()} below required {required}"
                )
            dst_u8 = dst.tensor.view(torch.uint8)
            return _write_parts_to_u8_tensor(dst_u8, header, (mv_v, mv_s))
        finally:
            mv_v.release()
            mv_s.release()

    def estimate_serialized_size(
        self,
        layout_descs: LayoutDescGroup,
    ) -> int:
        validate_group_size(layout_descs, _GROUP_SIZE_V_ONLY, role="layout")
        k_layout, v_layout = layout_descs
        if k_layout is not None:
            raise ValueError(
                "AsymK16V8VOnlyMultiSerializer.estimate_serialized_size: "
                "K layout must be None — this mode does not write K bytes"
            )
        if v_layout is None:
            raise ValueError(
                "AsymK16V8VOnlyMultiSerializer.estimate_serialized_size: "
                "V layout is required"
            )

        # Bytes accounting:
        #   V (fp8): sum(numel(shape)) * 1 byte/elem
        #   scales : scope-dependent; only PER_TENSOR and EXTERNAL are
        #            bounded by layout alone (see the storage-only
        #            estimator for the reasoning).
        #   header : <= 1 KB allowance for dtype tags / hashes / shape
        scope = self._codec.scale_scope
        scale_dtype = self._codec.scale_dtype
        if scope == ScaleScope.PER_TENSOR:
            scales_bytes = scale_dtype.itemsize
        elif scope == ScaleScope.EXTERNAL:
            scales_bytes = 0
        else:
            raise ValueError(
                f"AsymK16V8VOnlyMultiSerializer.estimate_serialized_size: "
                f"scale_scope {scope} requires per-head/per-page metadata "
                f"that MemoryLayoutDesc does not carry; only PER_TENSOR "
                f"and EXTERNAL are supported here"
            )
        v_bytes = sum(math.prod(s) for s in v_layout.shapes)
        header_allowance = 1024
        return header_allowance + v_bytes + scales_bytes


class AsymK16V8VOnlyMultiDeserializer(MultiDeserializer):
    """Decode a split-tier (V-only) asymmetric blob into ``V_out``.

    The blob carries V_fp8 + V_scales only; there is no K payload to
    return.  The K slot is the no-op slot — passing a tensor there
    is permitted but ignored (the slot is left untouched), which
    lets the caller use the same dst-group shape as the storage-only
    deserializer when convenient.

    Slot semantics (split-tier mode):

    * ``slot 0 = K_out`` — caller-provided MemoryObj, **left
      untouched** by this deserializer regardless of whether the
      slot is ``None`` or has a tensor set.  K must be supplied
      from a separate source (typically the host-resident K cache).
    * ``slot 1 = V_out`` — caller-provided MemoryObj at the model's
      native dtype, populated by dequantizing the stored FP8 V.
      ``None`` here is a deliberate skip (a no-op call).
    """

    def __init__(
        self,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        scale_scope: ScaleScope = ScaleScope.PER_TENSOR,
        scale_dtype: torch.dtype = torch.float32,
    ) -> None:
        self._codec = AsymK16V8Codec(
            fp8_dtype=fp8_dtype,
            scale_scope=scale_scope,
            scale_dtype=scale_dtype,
        )

    @property
    def group_size(self) -> int:
        return _GROUP_SIZE_V_ONLY

    def deserialize(self, src: MemoryObj, dst: MemoryObjGroup, key: ObjectKey) -> None:
        # ``key`` unused: this serde is content-agnostic.
        validate_group_size(dst, _GROUP_SIZE_V_ONLY, role="dst")
        if src.tensor is None:
            raise ValueError("AsymK16V8VOnlyMultiDeserializer: src.tensor is None")

        _k_obj, v_obj = dst
        if v_obj is None:
            # Nothing to materialize.  The K slot is a no-op for this
            # mode regardless, so a (None, None) call is a deliberate
            # skip rather than an error.
            return
        if v_obj.tensor is None:
            raise ValueError(
                "AsymK16V8VOnlyMultiDeserializer: non-None V dst slot "
                "must have a tensor set"
            )

        src_cpu = src.tensor.detach().view(torch.uint8).contiguous()
        if src_cpu.device.type != "cpu":
            src_cpu = src_cpu.cpu()

        mv_src = memoryview(src_cpu.view(-1).numpy())
        payload_mv: memoryview | None = None
        try:
            enc = self._codec.from_bytes(mv_src)
            payload_mv = enc.payload if isinstance(enc.payload, memoryview) else None
            if enc.k_payload_len != 0:
                raise ValueError(
                    "AsymK16V8VOnlyMultiDeserializer: blob has k_payload_len="
                    f"{enc.k_payload_len} (>0); this is a storage-only-dequant "
                    "blob.  Use AsymK16V8MultiDeserializer to decode it."
                )

            target_v_dtype = v_obj.tensor.dtype
            target_shape = v_obj.tensor.shape
            if enc.v_payload_len != v_obj.tensor.numel():
                raise ValueError(
                    f"AsymK16V8VOnlyMultiDeserializer: decoded V has "
                    f"{enc.v_payload_len} elements, dst V shape "
                    f"{tuple(target_shape)} expects {v_obj.tensor.numel()}"
                )

            payload_u8 = _bytes_to_readonly_tensor(enc.payload, torch.uint8)
            try:
                v_off = enc.k_payload_len
                s_off = v_off + enc.v_payload_len
                scale_tensor = (
                    payload_u8[s_off:].view(enc.scale_dtype).reshape(enc.scale_shape)
                )
                v_q = payload_u8[v_off:s_off].view(enc.v_dtype)
                if target_v_dtype == enc.v_dtype:
                    v_dq_flat = v_q
                else:
                    if not target_v_dtype.is_floating_point:
                        raise ValueError(
                            "AsymK16V8VOnlyMultiDeserializer: target V dtype "
                            f"{target_v_dtype} is not floating-point"
                        )
                    if (
                        enc.scale_scope == ScaleScope.PER_LAYER_HEAD
                        and len(target_shape) >= 2
                        and len(enc.scale_shape) == 1
                        and target_shape[-2] == enc.scale_shape[0]
                    ):
                        v_dq_flat = dequantize_v_fp8(
                            v_q.view(target_shape),
                            scale_tensor,
                            enc.scale_scope,
                            out_dtype=target_v_dtype,
                            head_axis=-2,
                        )
                    else:
                        v_dq_flat = dequantize_v_fp8(
                            v_q,
                            scale_tensor,
                            enc.scale_scope,
                            out_dtype=target_v_dtype,
                        )
                v_obj.tensor.copy_(v_dq_flat.reshape(target_shape))
            finally:
                del payload_u8
        finally:
            if payload_mv is not None:
                payload_mv.release()
            mv_src.release()
