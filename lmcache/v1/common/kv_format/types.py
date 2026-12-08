# SPDX-License-Identifier: Apache-2.0
"""Foundational types for the KV-cache format layer.

``DiscoverableKVCache`` is the canonical KV-cache structure every ``kv_format``
module operates on; ``LayoutHints`` carries the engine-supplied registration
hints. The ``utils.py`` facade re-exports both for backward-compatible call
sites.
"""

# Standard
from typing import Literal, TypedDict, Union, get_args

# Third Party
import torch

# Canonical recursive type consumed by ``detect_format`` and the
# downstream format-aware helpers. A value is either a single
# :class:`torch.Tensor` (e.g. vLLM cross-layer, TRT-LLM) or a list of
# nested ``DiscoverableKVCache`` values (per-layer lists or deeper nesting).
# Engine adapters that hand us other
# containers (e.g. vLLM's ``dict[str, torch.Tensor]``) are responsible
# for unwrapping to this form before calling the helpers.
DiscoverableKVCache = Union[torch.Tensor, list["DiscoverableKVCache"]]

KVLayoutName = Literal["NHD", "HND", "BLHNC", "BLNHC"]
KV_LAYOUT_NAMES: tuple[str, ...] = get_args(KVLayoutName)


class LayoutHints(TypedDict, total=False):
    """Hints passed from a serving engine to LMCache during KV cache
    registration (``REGISTER_KV_CACHE``).

    Serving engines may pass a plain ``dict`` that satisfies this
    schema -- importing this type is optional.

    Keys:
        kv_layout: Physical ordering of the KV cache dimensions.
            ``"NHD"`` -- heads after block-size (default for most
            vLLM builds).
            ``"HND"`` -- heads before block-size (``VLLM_KV_CACHE_LAYOUT=HND``).
            ``"BLHNC"`` / ``"BLNHC"`` -- blocks outermost, all layers
            packed per block (vLLM standardized layouts).
        num_kv_heads: Number of KV heads per layer. Used by TRT-LLM to
            reshape its 4-D pool tensor into the canonical 6-D form.
        tokens_per_block: Tokens per paged block. Used by TRT-LLM to reshape
            its pool tensor.
        head_dim: Per-head dimension. Used by TRT-LLM (same).
    """

    kv_layout: KVLayoutName
    num_kv_heads: int
    tokens_per_block: int
    head_dim: int


def blocked_scale_geometry(row_bytes: int) -> tuple[int, int]:
    """Split a blocked-scale record into values and scale.

    Args:
        row_bytes: Bytes of one token's record.

    Returns:
        ``(value_bytes, scale_bytes)``; the scale is 8 B if the row divides by
        8, else 4.
    """
    scale_bytes = 8 if row_bytes % 8 == 0 else 4
    return row_bytes - scale_bytes, scale_bytes


#: ``STORED_LAYOUT_TAG`` value for blocked-scale rows older LMCache stored in
#: engine block order (68 B MXFP4 indexer, 584 B DeepSeek-V4 main KV). The
#: 132 B indexer row was always blocked-scale and stays untagged.
BLOCKED_SCALE_LAYOUT_TAG = "blocked_scale_v1"
RELAID_BLOCKED_SCALE_ROWS = frozenset({68, 584})
#: Every vLLM row width paged as values then scales.
VLLM_BLOCKED_SCALE_ROWS = frozenset({132}) | RELAID_BLOCKED_SCALE_ROWS


def blocked_scale_layout_tag(row_bytes: int) -> str:
    """The ``STORED_LAYOUT_TAG`` value for a blocked-scale row.

    Args:
        row_bytes: Bytes of one token's record.

    Returns:
        ``BLOCKED_SCALE_LAYOUT_TAG`` for rows whose stored layout changed, else
        ``""``.
    """
    return BLOCKED_SCALE_LAYOUT_TAG if row_bytes in RELAID_BLOCKED_SCALE_ROWS else ""
