# SPDX-License-Identifier: Apache-2.0
"""Helpers for hybrid (attention + recurrent-state) serde codecs.

Recurrent-state objects (Mamba/GDN conv + SSM snapshots) are identified by
their object group's declared kind (``AttnWindowDesc.group_kinds``), never by
tensor geometry: a single-token attention chunk (``[2, L, 1, D]`` or SGLang's
``[1, 2 * L, 1, D]``) has the same ``num_tokens == 1`` shape as a
recurrent-state plane.

Recurrent-state payloads are stored as a self-describing frame::

    [magic (6 B) | version (1 B) | encoding (1 B) | payload]

The header lets a deserializer reject entries written in an older or unknown
encoding -- e.g. pre-frame entries whose FP32 recurrent state was cast to one
FP8 byte per element -- so they surface as a load miss instead of being
restored as corrupted state. It also records the payload encoding (verbatim or
opt-in CPU per-row-128 symmetric INT8 SSM), so an entry decodes correctly
whatever the reader's ``mamba_int8`` setting.
"""

# Standard
from collections.abc import Sequence
import math

# Third Party
import torch

# First Party
from lmcache.v1.distributed.api import MemoryLayoutDesc, ObjectKey
from lmcache.v1.distributed.serde.base import ObjectGroupKindResolver
from lmcache.v1.memory_management import MemoryObj

RECURRENT_STATE_FRAME_MAGIC = b"LMCRS\x00"
"""Leading bytes of every recurrent-state frame."""

RECURRENT_STATE_FRAME_VERSION = 1
"""Bump when the frame layout changes; older frames are then rejected."""

RECURRENT_STATE_ENCODING_RAW = 0
"""Payload is the object's raw bytes, verbatim."""

RECURRENT_STATE_ENCODING_INT8_SSM = 1
"""Payload is ``[conv bytes | INT8 SSM | FP32 scale per 128-element row]``."""

_MAMBA_INT8_GROUP = 128

RECURRENT_STATE_FRAME_HEADER_NBYTES = 8
"""Header size; a multiple of 8 so the payload keeps FP32/FP64 alignment."""


class RecurrentStateAware:
    """Mixin for codecs that route recurrent-state object groups separately.

    The resolver is installed through ``set_object_group_kind_resolver``
    (see :class:`~lmcache.v1.distributed.serde.base.Serializer`). Without
    one, every object is treated as attention KV. With one, a key whose kind
    it cannot resolve is an error, never attention KV: decoding a
    recurrent-state frame as attention values would report corrupted state
    as a hit.
    """

    requires_object_group_kind = True

    _object_group_kind_resolver: ObjectGroupKindResolver | None = None

    def set_object_group_kind_resolver(self, resolver: ObjectGroupKindResolver) -> None:
        """Install the resolver mapping an object key to its group's kind."""
        self._object_group_kind_resolver = resolver

    def _is_recurrent_state(self, key: ObjectKey) -> bool:
        """Whether ``key``'s object group is declared as recurrent state.

        Raises:
            ValueError: A resolver is installed but has no kind for ``key``
                (e.g. its model was unregistered); the serde task fails and
                a load reports a miss.
        """
        resolver = self._object_group_kind_resolver
        if resolver is None:
            return False
        kind = resolver(key)
        if kind is None:
            raise ValueError(
                f"Object group {key.object_group_id} of model "
                f"{key.model_name!r} has no registered kind; refusing to "
                "guess its encoding"
            )
        return kind == "recurrent"


def raw_layout_nbytes(layout_desc: MemoryLayoutDesc) -> int:
    """Exact uncompressed byte count across all tensors in ``layout_desc``."""
    total = 0
    for shape, dtype in zip(layout_desc.shapes, layout_desc.dtypes, strict=True):
        total += math.prod(int(dim) for dim in shape) * dtype.itemsize
    return total


def is_mamba_conv_ssm_layout(
    shapes: Sequence[torch.Size],
    dtypes: Sequence[torch.dtype],
) -> bool:
    """Return True for 2-tensor Mamba/GDN state ``[conv, ssm_fp32]`` whose FP32
    SSM payload is divisible by ``_MAMBA_INT8_GROUP`` (128)."""
    if len(shapes) != 2 or len(dtypes) != 2 or dtypes[1] != torch.float32:
        return False
    n_ssm = math.prod(int(dim) for dim in shapes[1])
    return n_ssm > 0 and n_ssm % _MAMBA_INT8_GROUP == 0


def _int8_ssm_sizes(
    shapes: Sequence[torch.Size], dtypes: Sequence[torch.dtype]
) -> tuple[int, int, int]:
    """Return ``(conv_bytes, n_ssm, n_rows)`` of a ``[conv, ssm_fp32]`` layout."""
    conv_bytes = math.prod(int(dim) for dim in shapes[0]) * dtypes[0].itemsize
    n_ssm = math.prod(int(dim) for dim in shapes[1])
    return conv_bytes, n_ssm, n_ssm // _MAMBA_INT8_GROUP


def recurrent_state_frame_nbytes(
    layout_desc: MemoryLayoutDesc,
    *,
    mamba_int8: bool = False,
) -> int:
    """Exact framed size of a recurrent-state object: header + payload.

    When ``mamba_int8`` is enabled and ``layout_desc`` matches
    ``[conv, ssm_fp32]``, the payload is verbatim conv + 1-byte INT8 SSM
    elements + 1 FP32 scale per 128-element row (~3.64x smaller for Qwen3.6
    GDN checkpoints). Otherwise it is the uncompressed bytes.
    """
    if mamba_int8 and is_mamba_conv_ssm_layout(layout_desc.shapes, layout_desc.dtypes):
        conv_bytes, n_ssm, n_rows = _int8_ssm_sizes(
            layout_desc.shapes, layout_desc.dtypes
        )
        payload = conv_bytes + n_ssm + n_rows * 4
    else:
        payload = raw_layout_nbytes(layout_desc)
    return RECURRENT_STATE_FRAME_HEADER_NBYTES + payload


def _frame_header(encoding: int) -> torch.Tensor:
    header = RECURRENT_STATE_FRAME_MAGIC + bytes(
        (RECURRENT_STATE_FRAME_VERSION, encoding)
    )
    return torch.frombuffer(bytearray(header), dtype=torch.uint8)


def _read_frame_encoding(src_bytes: torch.Tensor) -> int:
    """Validate the frame header in ``src_bytes`` and return its encoding.

    Raises:
        ValueError: The buffer does not start with a current-version
            recurrent-state frame (e.g. a legacy pre-frame entry).
    """
    n = RECURRENT_STATE_FRAME_HEADER_NBYTES
    header = bytes(src_bytes[:n].tolist()) if src_bytes.numel() >= n else b""
    magic_len = len(RECURRENT_STATE_FRAME_MAGIC)
    if (
        len(header) != n
        or header[:magic_len] != RECURRENT_STATE_FRAME_MAGIC
        or header[magic_len] != RECURRENT_STATE_FRAME_VERSION
    ):
        raise ValueError(
            "Recurrent-state entry is not a version "
            f"{RECURRENT_STATE_FRAME_VERSION} frame (legacy or foreign "
            "encoding); treating it as a cache miss"
        )
    return header[magic_len + 1]


def _raw_uint8_view(obj: MemoryObj, *, logical_only: bool) -> torch.Tensor:
    raw = getattr(obj, "raw_data", None)
    if isinstance(raw, torch.Tensor):
        flat = raw.view(torch.uint8).flatten()
        if logical_only:
            return flat[: obj.get_size()]
        return flat
    tensor = obj.tensor
    if tensor is None:
        raise ValueError("Recurrent-state serde requires raw_data or tensor")
    return tensor.contiguous().view(torch.uint8).flatten()


def _serialize_int8_ssm(
    src: MemoryObj, src_bytes: torch.Tensor, dst_bytes: torch.Tensor
) -> int:
    """Write ``[conv | INT8 SSM | row scales]`` into ``dst_bytes``.

    Quantization runs on CPU so recurrent-state workers never contend with
    GPU-accelerated attention codecs (e.g., TurboQuant).
    """
    conv_bytes, n_ssm, n_rows = _int8_ssm_sizes(src.get_shapes(), src.get_dtypes())
    ssm_bytes = n_ssm * 4
    out_bytes = conv_bytes + n_ssm + n_rows * 4
    if src_bytes.numel() < conv_bytes + ssm_bytes:
        raise ValueError(
            f"Source recurrent buffer too small: got {src_bytes.numel()} bytes, "
            f"need {conv_bytes + ssm_bytes}"
        )
    if dst_bytes.numel() < out_bytes:
        raise ValueError(
            f"Destination buffer too small: got {dst_bytes.numel()} bytes, "
            f"need {out_bytes}"
        )

    dst_bytes[:conv_bytes].copy_(src_bytes[:conv_bytes])
    ssm = (
        src_bytes[conv_bytes : conv_bytes + ssm_bytes]
        .view(torch.float32)
        .view(n_rows, _MAMBA_INT8_GROUP)
    )
    scales = (ssm.abs().amax(dim=1, keepdim=True) / 127.0).clamp(min=1e-12)
    q_bytes = (
        torch.round(ssm / scales)
        .clamp(-127.0, 127.0)
        .to(torch.int8)
        .view(torch.uint8)
        .flatten()
    )
    scale_bytes = scales.squeeze(1).contiguous().view(torch.uint8).flatten()
    dst_bytes[conv_bytes : conv_bytes + n_ssm].copy_(q_bytes)
    dst_bytes[conv_bytes + n_ssm : out_bytes].copy_(scale_bytes)
    return out_bytes


def _deserialize_int8_ssm(
    dst: MemoryObj, src_bytes: torch.Tensor, dst_bytes: torch.Tensor
) -> None:
    """Restore ``dst_bytes`` from a ``[conv | INT8 SSM | row scales]`` payload."""
    shapes, dtypes = dst.get_shapes(), dst.get_dtypes()
    if not is_mamba_conv_ssm_layout(shapes, dtypes):
        raise ValueError(
            "INT8 SSM recurrent-state frame does not match the destination "
            "layout [conv, ssm_fp32]"
        )
    conv_bytes, n_ssm, n_rows = _int8_ssm_sizes(shapes, dtypes)
    ssm_bytes = n_ssm * 4
    in_bytes = conv_bytes + n_ssm + n_rows * 4
    if src_bytes.numel() < in_bytes:
        raise ValueError(
            f"Source buffer too small: got {src_bytes.numel()} bytes, need {in_bytes}"
        )
    if dst_bytes.numel() < conv_bytes + ssm_bytes:
        raise ValueError(
            f"Destination recurrent buffer too small: got {dst_bytes.numel()} bytes, "
            f"need {conv_bytes + ssm_bytes}"
        )

    dst_bytes[:conv_bytes].copy_(src_bytes[:conv_bytes])
    q = (
        src_bytes[conv_bytes : conv_bytes + n_ssm]
        .view(torch.int8)
        .view(n_rows, _MAMBA_INT8_GROUP)
    )
    scales = (
        src_bytes[conv_bytes + n_ssm : in_bytes].view(torch.float32).view(n_rows, 1)
    )
    ssm = (q.to(torch.float32) * scales).contiguous().view(torch.uint8).flatten()
    dst_bytes[conv_bytes : conv_bytes + ssm_bytes].copy_(ssm)


def serialize_recurrent_state(
    src: MemoryObj,
    dst: MemoryObj,
    *,
    mamba_int8: bool = False,
) -> int:
    """Write ``src`` into ``dst`` as a framed recurrent-state payload.

    Args:
        src: Recurrent-state object to store.
        dst: Byte buffer sized by :func:`recurrent_state_frame_nbytes`.
        mamba_int8: Compress a ``[conv, ssm_fp32]`` layout's SSM tensor with
            CPU per-row-128 symmetric INT8; other layouts stay verbatim.

    Returns:
        Number of bytes written (header + payload).
    """
    src_bytes = _raw_uint8_view(src, logical_only=True)
    dst_bytes = _raw_uint8_view(dst, logical_only=False)
    hdr = RECURRENT_STATE_FRAME_HEADER_NBYTES
    if mamba_int8 and is_mamba_conv_ssm_layout(src.get_shapes(), src.get_dtypes()):
        dst_bytes[:hdr].copy_(_frame_header(RECURRENT_STATE_ENCODING_INT8_SSM))
        return hdr + _serialize_int8_ssm(src, src_bytes, dst_bytes[hdr:])
    n_bytes = hdr + src_bytes.numel()
    if dst_bytes.numel() < n_bytes:
        raise ValueError(
            f"Destination buffer too small: got {dst_bytes.numel()} bytes, "
            f"need {n_bytes}"
        )
    dst_bytes[:hdr].copy_(_frame_header(RECURRENT_STATE_ENCODING_RAW))
    dst_bytes[hdr:n_bytes].copy_(src_bytes)
    return n_bytes


def deserialize_recurrent_state(src: MemoryObj, dst: MemoryObj) -> None:
    """Restore ``dst``'s raw logical bytes from a framed ``src`` payload.

    The payload encoding is read from the frame header, so verbatim and INT8
    SSM entries both decode regardless of the reader's ``mamba_int8`` setting.
    Only ``src``'s logical bytes (``src.get_size()``) are read: its
    allocation may extend past them with stale bytes, which must never pad
    out a truncated payload.

    Raises:
        ValueError: ``src`` is not a current-version frame (legacy entry),
            uses an unknown encoding, does not match ``dst``'s layout, or its
            logical bytes are too few for ``dst``. ``dst`` is untouched.
    """
    src_bytes = _raw_uint8_view(src, logical_only=True)
    dst_bytes = _raw_uint8_view(dst, logical_only=True)
    encoding = _read_frame_encoding(src_bytes)
    hdr = RECURRENT_STATE_FRAME_HEADER_NBYTES
    if encoding == RECURRENT_STATE_ENCODING_INT8_SSM:
        _deserialize_int8_ssm(dst, src_bytes[hdr:], dst_bytes)
        return
    if encoding != RECURRENT_STATE_ENCODING_RAW:
        raise ValueError(f"Unknown recurrent-state frame encoding {encoding}")
    n_bytes = dst_bytes.numel()
    if src_bytes.numel() < hdr + n_bytes:
        raise ValueError(
            f"Source buffer too small: got {src_bytes.numel()} bytes, "
            f"need {hdr + n_bytes}"
        )
    dst_bytes.copy_(src_bytes[hdr : hdr + n_bytes])
