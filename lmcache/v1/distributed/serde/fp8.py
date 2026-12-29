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
from lmcache.v1.memory_management import MemoryObj


def _flat_uint8_view(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype == torch.uint8:
        return tensor.flatten()
    return tensor.view(torch.uint8).flatten()


def _get_group_tensors(obj: MemoryObj) -> list[torch.Tensor]:
    """Return per-group tensor views for single- or multi-group MemoryObjs."""
    metadata = getattr(obj, "metadata", None)
    shapes = getattr(metadata, "shapes", None)
    get_tensor = getattr(obj, "get_tensor", None)
    if shapes is not None and len(shapes) > 1 and callable(get_tensor):
        tensors: list[torch.Tensor] = []
        for idx in range(len(shapes)):
            group = get_tensor(idx)
            if group is None:
                raise ValueError(
                    "Fp8 serde requires all tensor groups to be present "
                    f"(group {idx} is None)"
                )
            tensors.append(group)
        return tensors
    tensor = obj.tensor
    if tensor is None:
        raise ValueError("Fp8 serde requires src and dst to have tensors")
    return [tensor]


class Fp8QuantizationSerializer(Serializer):
    """Quantize KV cache tensors to fp8 for L2 storage.

    Args:
        fp8_dtype: torch fp8 dtype to use. Defaults to float8_e4m3fn
            (4-bit exponent, 3-bit mantissa, finite-only — good range
            for inference activations).
    """

    def __init__(self, fp8_dtype: torch.dtype = torch.float8_e4m3fn):
        self._fp8_dtype = fp8_dtype

    def serialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> int:
        """Cast each src tensor group to fp8 and pack bytes into dst (key unused)."""
        src_groups = _get_group_tensors(src)
        dst_tensor = dst.tensor
        if dst_tensor is None:
            raise ValueError("Fp8 serde requires src and dst to have tensors")

        total_elements = sum(group.numel() for group in src_groups)
        dst_flat = _flat_uint8_view(dst_tensor)
        if dst_flat.numel() < total_elements:
            raise ValueError(
                f"Fp8 destination buffer too small: got {dst_flat.numel()} "
                f"bytes, need {total_elements}"
            )

        offset = 0
        for group in src_groups:
            # A 1-byte source is already fp8 (vLLM stores an fp8 KV cache as
            # uint8 codes); casting would treat the codes as numbers, so copy
            # its bytes as-is.
            if group.element_size() == 1:
                fp8_tensor = group.contiguous()
            else:
                fp8_tensor = group.to(self._fp8_dtype).contiguous()
            n_bytes = fp8_tensor.numel()
            dst_flat[offset : offset + n_bytes].copy_(
                fp8_tensor.view(torch.uint8).flatten()
            )
            offset += n_bytes
        return offset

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


class Fp8QuantizationDeserializer(Deserializer):
    """Dequantize fp8 bytes back into the dst's original dtype."""

    def __init__(self, fp8_dtype: torch.dtype = torch.float8_e4m3fn):
        self._fp8_dtype = fp8_dtype

    def deserialize(self, src: MemoryObj, dst: MemoryObj, key: ObjectKey) -> None:
        """Read fp8 bytes from src and restore each dst tensor group (key unused)."""
        src_tensor = src.tensor
        if src_tensor is None:
            raise ValueError("Fp8 serde requires src and dst to have tensors")
        dst_groups = _get_group_tensors(dst)

        total_elements = sum(group.numel() for group in dst_groups)
        src_flat = _flat_uint8_view(src_tensor)
        if src_flat.numel() < total_elements:
            raise ValueError(
                f"Fp8 source buffer too small: got {src_flat.numel()} "
                f"bytes, need {total_elements}"
            )

        offset = 0
        for group in dst_groups:
            n_elements = group.numel()
            fp8_bytes = src_flat[offset : offset + n_elements]
            if group.element_size() == 1:
                # Mirror of serialize: 1-byte KV was stored verbatim.
                group.view(torch.uint8).copy_(fp8_bytes.reshape(group.shape))
            else:
                fp8_tensor = fp8_bytes.view(self._fp8_dtype).reshape(group.shape)
                group.copy_(fp8_tensor.to(group.dtype))
            offset += n_elements


def _create_fp8_serde(kwargs: dict[str, object]) -> SerdeProcessor:
    dtype_name = str(kwargs.get("fp8_dtype", "float8_e4m3fn"))
    fp8_dtype = getattr(torch, dtype_name, None)
    if fp8_dtype is None:
        raise ValueError(f"Unknown torch dtype: {dtype_name!r}")

    max_workers = int(kwargs.get("max_workers", 1))  # type: ignore[call-overload]
    return AsyncSerdeProcessor(
        Fp8QuantizationSerializer(fp8_dtype),
        Fp8QuantizationDeserializer(fp8_dtype),
        max_workers=max_workers,
    )


register_serde_factory("fp8", _create_fp8_serde)
