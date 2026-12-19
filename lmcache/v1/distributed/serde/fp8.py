# SPDX-License-Identifier: Apache-2.0
"""
Simple fp8 quantization serde.

Casts KV cache tensors to fp8 (1 byte per element) on serialize, and
casts back to the destination's original dtype on deserialize.
KV caches that are already 1 byte per element (fp8) are stored verbatim.

Lossy: precision below fp8's representable range is lost.
"""

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.serde.async_processor import AsyncSerdeProcessor
from lmcache.v1.distributed.serde.base import Deserializer, SerdeProcessor, Serializer
from lmcache.v1.distributed.serde.factory import register_serde_factory
from lmcache.v1.distributed.serde.hybrid_utils import (
    RecurrentStateAware,
    deserialize_recurrent_state,
    recurrent_state_frame_nbytes,
    serialize_recurrent_state,
)
from lmcache.v1.memory_management import MemoryObj


class Fp8QuantizationSerializer(RecurrentStateAware, Serializer):
    """Quantize KV cache tensors to fp8 for L2 storage.

    Objects whose object group is declared ``"recurrent"`` (Mamba/GDN conv +
    FP32 SSM state) are stored verbatim in a versioned frame instead: unscaled
    FP8 would corrupt them.

    Args:
        fp8_dtype: torch fp8 dtype to use. Defaults to float8_e4m3fn
            (4-bit exponent, 3-bit mantissa, finite-only — good range
            for inference activations).
        mamba_int8: If True, compress multi-tensor ``[conv, ssm_fp32]``
            recurrent states using CPU per-row-128 symmetric INT8 on the FP32
            SSM tensor while preserving conv state verbatim. Defaults to False
            (lossless verbatim passthrough).
    """

    def __init__(
        self,
        fp8_dtype: torch.dtype = torch.float8_e4m3fn,
        mamba_int8: bool = False,
    ):
        self._fp8_dtype = fp8_dtype
        self._mamba_int8 = mamba_int8

    def serialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> int:
        """Cast src tensor to fp8 and copy bytes into dst buffer.

        ``key`` selects the verbatim recurrent-state frame when its object
        group is declared recurrent.
        """
        if self._is_recurrent_state(key):
            return serialize_recurrent_state(src, dst, mamba_int8=self._mamba_int8)

        src_tensor = src.tensor
        dst_tensor = dst.tensor
        if src_tensor is None or dst_tensor is None:
            raise ValueError("Fp8 serde requires src and dst to have tensors")

        # A 1-byte source is already fp8 (vLLM stores an fp8 KV cache as
        # uint8 codes); casting would treat the codes as numbers, so copy
        # its bytes as-is.
        if src_tensor.element_size() == 1:
            fp8_tensor = src_tensor.contiguous()
        else:
            fp8_tensor = src_tensor.to(self._fp8_dtype).contiguous()
        n_bytes = fp8_tensor.numel()

        # Reinterpret fp8 bytes as uint8 and copy into dst byte buffer
        fp8_as_bytes = fp8_tensor.view(torch.uint8).flatten()
        dst_tensor.flatten()[:n_bytes].copy_(fp8_as_bytes)
        return n_bytes

    def estimate_serialized_size(self, layout_desc: MemoryLayoutDesc) -> int:
        """Return buffer size for fp8 output: exactly 1 byte per element.

        fp8 has a fixed 1:1 element-to-byte mapping, so the size is
        deterministic — no margin is needed. Inflating the estimate
        would inflate the bytes the wrapped L2 adapter persists (it
        stores the whole MemoryObj), eroding the storage savings fp8
        is meant to provide.
        """
        total_elements = 0
        for shape in layout_desc.shapes:
            n = 1
            for dim in shape:
                n *= int(dim)
            total_elements += n
        return total_elements

    def estimate_serialized_size_for_key(
        self, layout_desc: MemoryLayoutDesc, key: ObjectKey
    ) -> int:
        """Return the framed recurrent-state size (INT8 SSM when
        ``mamba_int8`` applies) for recurrent state, else the fp8 size."""
        if self._is_recurrent_state(key):
            return recurrent_state_frame_nbytes(
                layout_desc, mamba_int8=self._mamba_int8
            )
        return self.estimate_serialized_size(layout_desc)


class Fp8QuantizationDeserializer(RecurrentStateAware, Deserializer):
    """Dequantize fp8 bytes back into the dst's original dtype."""

    def __init__(self, fp8_dtype: torch.dtype = torch.float8_e4m3fn):
        self._fp8_dtype = fp8_dtype

    def deserialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> None:
        """Read fp8 bytes from src, cast to dst's dtype, copy into dst.

        Recurrent-state objects (selected by ``key``'s object group kind) are
        restored from their versioned frame.

        Raises:
            ValueError: A recurrent-state entry is not a current-version frame,
                e.g. a legacy entry stored as one FP8 byte per element, or the
                installed resolver has no kind for ``key``; the wrapper
                reports it as a load miss.
        """
        if self._is_recurrent_state(key):
            deserialize_recurrent_state(src, dst)
            return

        src_tensor = src.tensor
        dst_tensor = dst.tensor
        if src_tensor is None or dst_tensor is None:
            raise ValueError("Fp8 serde requires src and dst to have tensors")

        n_elements = dst_tensor.numel()

        # Read n_elements bytes from src, reinterpret as fp8, reshape, cast back
        fp8_bytes = src_tensor.flatten()[:n_elements]
        if dst_tensor.element_size() == 1:
            # Mirror of serialize: 1-byte KV was stored verbatim.
            dst_tensor.view(torch.uint8).copy_(fp8_bytes.reshape(dst_tensor.shape))
            return
        fp8_tensor = fp8_bytes.view(self._fp8_dtype).reshape(dst_tensor.shape)
        dst_tensor.copy_(fp8_tensor.to(dst_tensor.dtype))


def _create_fp8_serde(kwargs: dict[str, object]) -> SerdeProcessor:
    dtype_name = str(kwargs.get("fp8_dtype", "float8_e4m3fn"))
    fp8_dtype = getattr(torch, dtype_name, None)
    if fp8_dtype is None:
        raise ValueError(f"Unknown torch dtype: {dtype_name!r}")

    max_workers = int(kwargs.get("max_workers", 1))  # type: ignore[call-overload]
    mamba_int8 = bool(kwargs.get("mamba_int8", False))
    return AsyncSerdeProcessor(
        Fp8QuantizationSerializer(fp8_dtype, mamba_int8=mamba_int8),
        Fp8QuantizationDeserializer(fp8_dtype),
        max_workers=max_workers,
    )


register_serde_factory("fp8", _create_fp8_serde)
