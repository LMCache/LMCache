# SPDX-License-Identifier: Apache-2.0
"""Helpers for hybrid (attention + recurrent-state) serde codecs."""

# Standard
from collections.abc import Sequence
import math

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc
from lmcache.v1.memory_management import MemoryObj


def is_recurrent_state_layout(
    shapes: Sequence[torch.Size],
    dtypes: Sequence[torch.dtype],
) -> bool:
    """Return True for single-slot 4-D recurrent-state objects (e.g., Mamba/GDN).

    SGLang registers recurrent state (conv + SSM) as single-slot 4-D planes
    ``[1, num_layers, 1, elements]`` (often packed into a multi-tensor
    ``MemoryObj`` with mixed BF16 + FP32 dtypes). Attention KV objects have
    ``num_tokens > 1`` along axis 2.
    """
    if not shapes or len(shapes) != len(dtypes):
        return False
    return all(len(shape) == 4 and int(shape[2]) == 1 for shape in shapes)


def memory_obj_is_recurrent_state(obj: MemoryObj) -> bool:
    """Check whether ``obj`` carries a recurrent-state layout without accessing
    ``.tensor`` (which fails on multi-tensor ``TensorMemoryObj`` instances)."""
    get_shapes = getattr(obj, "get_shapes", None)
    get_dtypes = getattr(obj, "get_dtypes", None)
    if not callable(get_shapes) or not callable(get_dtypes):
        return False
    return is_recurrent_state_layout(get_shapes(), get_dtypes())


def raw_layout_nbytes(layout_desc: MemoryLayoutDesc) -> int:
    """Exact uncompressed byte count across all tensors in ``layout_desc``."""
    total = 0
    for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True):
        total += math.prod(int(dim) for dim in shape) * dtype.itemsize
    return total


def _raw_uint8_view(obj: MemoryObj, *, logical_only: bool) -> torch.Tensor:
    raw = getattr(obj, "raw_data", None)
    if isinstance(raw, torch.Tensor):
        flat = raw.view(torch.uint8).flatten()
        if logical_only:
            return flat[: obj.get_size()]
        return flat
    tensor = obj.tensor
    if tensor is None:
        raise ValueError("Serde passthrough requires raw_data or tensor")
    return tensor.contiguous().view(torch.uint8).flatten()


def serialize_raw_passthrough(src: MemoryObj, dst: MemoryObj) -> int:
    """Copy ``src``'s raw logical bytes verbatim into ``dst``."""
    src_bytes = _raw_uint8_view(src, logical_only=True)
    dst_bytes = _raw_uint8_view(dst, logical_only=False)
    n_bytes = src_bytes.numel()
    if dst_bytes.numel() < n_bytes:
        raise ValueError(
            f"Destination buffer too small: got {dst_bytes.numel()} bytes, "
            f"need {n_bytes}"
        )
    dst_bytes[:n_bytes].copy_(src_bytes)
    return n_bytes


def deserialize_raw_passthrough(src: MemoryObj, dst: MemoryObj) -> None:
    """Restore ``dst``'s raw logical bytes verbatim from ``src``."""
    src_bytes = _raw_uint8_view(src, logical_only=False)
    dst_bytes = _raw_uint8_view(dst, logical_only=True)
    n_bytes = dst_bytes.numel()
    if src_bytes.numel() < n_bytes:
        raise ValueError(
            f"Source buffer too small: got {src_bytes.numel()} bytes, need {n_bytes}"
        )
    dst_bytes.copy_(src_bytes[:n_bytes])
