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


# uint8 rows vLLM pages as [BS x values][BS x scales] (NL_X_NB_BSV_BSS): fp8 / MXFP4
# indexer K and the DeepSeek-V4 SM90 main KV. The per-token scale is one transfer word.
BLOCKED_SCALE_ROWS: frozenset[int] = frozenset({132, 68, 584})


def transfer_word_bytes(row_bytes: int) -> int:
    """The transfer word the native kernels pick for a ``row_bytes`` row."""
    for word in (8, 4, 2):
        if row_bytes % word == 0:
            return word
    return 1


def is_blocked_scale_row(row_bytes: int) -> bool:
    """Whether ``row_bytes``-wide uint8 rows are a blocked-scale record."""
    return int(row_bytes) in BLOCKED_SCALE_ROWS


def blocked_scale_geometry(row_bytes: int) -> tuple[int, int]:
    """Split one blocked-scale record into its value and scale widths.

    The single place that knows the geometry: every backend that repacks a
    blocked-scale page (native kernels, the torch fallback, device backends)
    must take the widths from here instead of assuming a 4-byte scale.

    Args:
        row_bytes: Bytes of one token's record (values plus scale).

    Returns:
        ``(value_bytes, scale_bytes)``: 132 -> (128, 4), 68 -> (64, 4),
        584 -> (576, 8). The scale is one transfer word.

    Raises:
        ValueError: If ``row_bytes`` is not a known blocked-scale record.
    """
    row_bytes = int(row_bytes)
    if not is_blocked_scale_row(row_bytes):
        raise ValueError(
            f"{row_bytes}-byte rows are not a blocked-scale record "
            f"(known: {sorted(BLOCKED_SCALE_ROWS)})"
        )
    scale_bytes = transfer_word_bytes(row_bytes)
    return row_bytes - scale_bytes, scale_bytes
