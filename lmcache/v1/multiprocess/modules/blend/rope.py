# SPDX-License-Identifier: Apache-2.0
"""Blend re-RoPE state and geometry (pure: no server context or streams)."""

# Standard
from dataclasses import dataclass, field
from typing import Any

# Third Party
import torch

# First Party
from lmcache.v1.common.kv_format import get_spec_class

# torch dtype -> at::ScalarType (rope dispatch); missing -> Python fallback.
_TORCH_TO_AT_SCALAR = {
    torch.float16: 5,  # at::ScalarType::Half
    torch.float32: 6,  # at::ScalarType::Float
    torch.bfloat16: 15,  # at::ScalarType::BFloat16
}

# Declared fp8 flavor -> at::ScalarType (vLLM's uint8 KV can't name its own
# bit layout). Values pinned by a static_assert in csrc/cuda/pos_kernels.cu.
_FP8_FLAVOR_TO_AT_SCALAR = {
    "fp8_e4m3": 24,  # at::ScalarType::Float8_e4m3fn
    "fp8_e5m2": 23,  # at::ScalarType::Float8_e5m2
}

# at::ScalarType -> item size of the float view a uint8 row can be rotated through.
_VIEW_SCALAR_ITEMSIZE = {
    scalar: dtype.itemsize for dtype, scalar in _TORCH_TO_AT_SCALAR.items()
}


class RopeWindowDoesNotFit(RuntimeError):
    """A rope window ends past a viewed uint8 row: a side plane, skipped."""


@dataclass
class _CBRopeState:
    """Per-instance RoPE state IPC-shared from vLLM; dangles on reallocate.

    Models with per-layer-type RoPE (distinct local/global theta)
    register one cache per distinct rope and a per-layer index into
    ``cos_sin_caches``.
    """

    head_size: int
    is_neox_style: bool  # NeoX = contiguous halves; else GPT-J.
    cos_sin_caches: list[torch.Tensor]
    group_to_cache: list[int]  # engine group idx -> cache idx; empty = cache 0
    # Per-group rotation window ``(offset_elems, width_elems)``; ``None``
    # skips re-RoPE for the group, empty list = legacy inferred geometry.
    # Required for MLA: inference would rotate the latent's content dims.
    # A third element is a packed uint8 record's rope at::ScalarType.
    group_rot: "list[tuple[int, ...] | None]" = field(default_factory=list)
    group_head_size: list[int] = field(default_factory=list)
    # fp8 flavor of the paged KV ("fp8_e4m3"/"fp8_e5m2"); "" = unquantized.
    kv_quant: str = ""

    def head_size_for_group(self, engine_group_idx: int) -> int:
        """The scatter head size for one engine group.

        Args:
            engine_group_idx: The kernel group's engine group index.

        Returns:
            The group's head size, or the model-wide ``head_size`` when no
            per-group map was registered.
        """
        if not self.group_head_size:
            return self.head_size
        if 0 <= engine_group_idx < len(self.group_head_size):
            return self.group_head_size[engine_group_idx]
        return self.head_size

    def rot_for_group(
        self,
        engine_group_idx: int,
        dtype: "torch.dtype | None" = None,
        hidden_dim: "int | None" = None,
    ) -> "tuple[int, int] | None":
        """The rotation window for one kernel group.

        A ``-1`` group is rope-less: ``None`` regardless of ``group_rot``
        (checked first, so the legacy ``(0, head_size)`` cannot claim it).

        Under a declared map, a non-float kernel group returns ``None``: one
        engine group can hold several kernel groups (e.g. a bf16 latent plus
        a uint8 fp8 index cache), and the rope kernel cannot rotate quantized
        rows. Exceptions: a per-tensor fp8 latent whose window ends its
        ``hidden_dim``-byte row, and a packed record (a declared float view)
        whose window fits its row. Legacy registrations (empty
        ``group_rot``) get ``(0, head_size)`` with no dtype-based skip.

        Returns:
            ``(offset_elems, width_elems)``, in view elements for a packed
            record, or ``None`` when the group's re-RoPE is skipped.

        Raises:
            RuntimeError: If ``engine_group_idx`` is outside a non-empty map.
        """
        if (
            self.group_to_cache
            and 0 <= engine_group_idx < len(self.group_to_cache)
            and self.group_to_cache[engine_group_idx] < 0
        ):
            return None  # rope-less group
        if not self.group_rot:
            return (0, self.head_size)
        if dtype is not None and not dtype.is_floating_point:
            if dtype != torch.uint8 or engine_group_idx >= len(self.group_rot):
                return None
            rot = self.group_rot[engine_group_idx]
            view_scalar = self.view_scalar_for_group(engine_group_idx)
            if view_scalar is None and self.kv_quant not in _FP8_FLAVOR_TO_AT_SCALAR:
                return None
            if rot is None or rot[0] <= 0 or hidden_dim is None:
                return None
            if view_scalar is None:
                # Per-tensor fp8 latent: the window ends the row.
                return (rot[0], rot[1]) if rot[0] + rot[1] == hidden_dim else None
            # Packed record: the window must fit the row. A blocked-scale
            # record keeps its scales after the rope dims, so it need not end
            # it; a narrower side plane (an index row) does not fit.
            end = (rot[0] + rot[1]) * _VIEW_SCALAR_ITEMSIZE[view_scalar]
            return (rot[0], rot[1]) if end <= hidden_dim else None
        if engine_group_idx >= len(self.group_rot):
            raise RuntimeError(
                f"CB re-RoPE: engine group {engine_group_idx} has no rope "
                f"geometry (map covers {len(self.group_rot)} groups)."
            )
        rot = self.group_rot[engine_group_idx]
        return None if rot is None else (rot[0], rot[1])

    def view_scalar_for_group(self, engine_group_idx: int) -> "int | None":
        """The group's packed-record float view (``at::ScalarType``), or ``None``."""
        if not 0 <= engine_group_idx < len(self.group_rot):
            return None
        rot = self.group_rot[engine_group_idx]
        return rot[2] if rot is not None and len(rot) == 3 else None

    def cache_for_group(self, engine_group_idx: int) -> "torch.Tensor | None":
        """The cos/sin cache for one engine group.

        Rope follows attention type, so each engine group has exactly one
        cache. NoPE models register zero caches; every group then returns
        ``None`` and re-RoPE is skipped, as does a rope-less (``-1``) group.

        Raises:
            RuntimeError: If ``engine_group_idx`` is outside the map.
        """
        if not self.cos_sin_caches:
            return None
        if not self.group_to_cache:
            return self.cos_sin_caches[0]
        if (
            0 <= engine_group_idx < len(self.group_to_cache)
            and self.group_to_cache[engine_group_idx] < 0
        ):
            return None  # rope-less group
        if engine_group_idx >= len(self.group_to_cache):
            raise RuntimeError(
                f"CB re-RoPE: engine group {engine_group_idx} has no rope "
                f"cache mapping (map covers {len(self.group_to_cache)} groups)."
            )
        return self.cos_sin_caches[self.group_to_cache[engine_group_idx]]


def _cb_group_rope_geometry(
    group: Any,
    kv_size: int,
    hidden_dim: int,
    head_size: int,
    group_idx: int,
    rot: "tuple[int, int] | None" = None,
    row_elems: "int | None" = None,
) -> "tuple[bool, int, int, int]":
    """Per-group re-RoPE geometry rules, shared by the batched rope path and
    the retrieve-plan builder so they cannot drift.

    Only the K plane is ever rotated. Fused blocks-first K/V packs K+V into a
    doubled head dim, detected so only the K half is re-RoPE'd in place.
    ``rot`` with offset > 0 means MLA (rope dims trail the row); MLA groups
    must arrive with ``rot`` set, or the latent would pass the head-inference
    checks below and its content dims get rotated. ``row_elems``: the row width in
    view elements for a viewed uint8 row.

    Returns:
        ``(fused_packed, per_head, n_heads, rot_offset)`` — per-head width is
        ``2 * head_size`` for fused-packed layouts (the row width in view
        elements for a viewed row); ``rot_offset`` is 0 for every non-MLA
        layout.

    Raises:
        RopeWindowDoesNotFit: If a declared window ends past a viewed uint8 row.
        RuntimeError: On an unsupported kv_size, a head_size/hidden_dim
            mismatch, or a declared window that does not fit the row.
    """
    if rot is not None and rot[0] > 0:
        rot_offset, rot_width = rot
        if kv_size != 1:
            raise RuntimeError(
                f"CB: group {group_idx} declares an MLA rope window "
                f"{rot} but has kv_size={kv_size}; MLA latents are a "
                "single plane (kv_size 1)."
            )
        if row_elems is not None:
            if rot_offset + rot_width > row_elems:
                raise RopeWindowDoesNotFit(
                    f"CB: group {group_idx} rope window {rot} ends past the "
                    f"{row_elems}-element view of its row."
                )
        elif rot_offset + rot_width != hidden_dim:
            raise RuntimeError(
                f"CB: group {group_idx} rope window {rot} does not end "
                f"the row (hidden_dim={hidden_dim}); MLA latents are "
                "[content | rope]."
            )
        return False, row_elems or hidden_dim, 1, rot_offset
    if kv_size not in (1, 2):
        raise RuntimeError(
            f"CB: group {group_idx} has kv_size={kv_size}; only K/V "
            "(2), fused-packed K/V, key-only (1), and declared-MLA "
            "layouts are supported."
        )
    # Use the spec fact, not a format list: a missed fused format would be
    # treated as split K/V and the V half of every head would get re-RoPE'd.
    engine_kv_format = getattr(group, "engine_kv_format", None)
    fused_format = (
        engine_kv_format is not None
        and get_spec_class(engine_kv_format).is_fused_packed
    )
    declared_hs = getattr(getattr(group, "shape_desc", None), "hs", None)
    fused_packed = fused_format and (
        declared_hs is None or declared_hs == 2 * head_size
    )
    per_head = head_size * (2 if fused_packed else 1)
    n_heads = hidden_dim // per_head
    if n_heads * per_head != hidden_dim:
        raise RuntimeError(
            f"CB rope: group {group_idx} hidden_dim ({hidden_dim}) not a "
            f"multiple of per-head width ({per_head}; fused={fused_packed})."
        )
    return fused_packed, per_head, n_heads, 0
