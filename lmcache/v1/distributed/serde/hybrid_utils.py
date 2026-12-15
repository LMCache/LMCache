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
restored as corrupted state.
"""

# Standard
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


def recurrent_state_frame_nbytes(layout_desc: MemoryLayoutDesc) -> int:
    """Exact framed size of a recurrent-state object: header + raw bytes."""
    return RECURRENT_STATE_FRAME_HEADER_NBYTES + raw_layout_nbytes(layout_desc)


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


def serialize_recurrent_state(src: MemoryObj, dst: MemoryObj) -> int:
    """Write ``src``'s raw logical bytes into ``dst`` as a framed payload.

    Returns:
        Number of bytes written (header + payload).
    """
    src_bytes = _raw_uint8_view(src, logical_only=True)
    dst_bytes = _raw_uint8_view(dst, logical_only=False)
    hdr = RECURRENT_STATE_FRAME_HEADER_NBYTES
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

    Only ``src``'s logical bytes (``src.get_size()``) are read: its
    allocation may extend past them with stale bytes, which must never pad
    out a truncated payload.

    Raises:
        ValueError: ``src`` is not a current-version frame (legacy entry) or
            uses an unknown encoding, or its logical bytes are too few for
            ``dst``. ``dst`` is untouched.
    """
    src_bytes = _raw_uint8_view(src, logical_only=True)
    dst_bytes = _raw_uint8_view(dst, logical_only=True)
    encoding = _read_frame_encoding(src_bytes)
    if encoding != RECURRENT_STATE_ENCODING_RAW:
        raise ValueError(f"Unknown recurrent-state frame encoding {encoding}")
    hdr = RECURRENT_STATE_FRAME_HEADER_NBYTES
    n_bytes = dst_bytes.numel()
    if src_bytes.numel() < hdr + n_bytes:
        raise ValueError(
            f"Source buffer too small: got {src_bytes.numel()} bytes, "
            f"need {hdr + n_bytes}"
        )
    dst_bytes.copy_(src_bytes[hdr : hdr + n_bytes])
