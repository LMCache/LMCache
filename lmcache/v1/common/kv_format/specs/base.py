# SPDX-License-Identifier: Apache-2.0
"""Per-format geometry interface for GPU KV caches.

Each :class:`KVFormatSpec` owns everything that is true of one
``EngineKVFormat``: the geometry accessors (methods that read shape off a
normalized ``kv_caches``) plus the static layout facts (``is_mla``, ``is_hnd``,
the structural shape, ...) as class attributes. Kernel-relevant facts are
mirrored for the device kernels in ``csrc/engine_kv_format.h``; Python call
sites read them from the spec via ``get_spec_class`` instead of re-listing
formats inline, and
``tests/v1/gpu_connector/test_kv_format_classification.py`` pins the two sides
together. The enum is the single source of truth for which formats exist;
engine identity lives only in detection. The format -> spec table is in
``registry.py``.
"""

# Standard
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

# Third Party
import torch

# First Party
from lmcache.v1.common.kv_format.types import DiscoverableKVCache
import lmcache.lmcache_native as lmcache_native

# A format's enum name *is* its shape: ``_``-joined tokens, with ``X`` marking a
# list level. ``NL_X_TWO_X_NB_BS_NH_HS`` reads as
# ``NL x 2 x [NB, BS, NH, HS]``.
# describe_shape and concrete_shape both render from it, so they can never drift.
_LABELS = {
    "ONE": "1",
    "TWO": "2",
    "NP": "NP",
    "NBBS": "PBS",
    "NB": "NB",
    "NL": "NL",
    "BS": "BS",
    "NH": "NH",
    "HS": "HS",
    "CS": "CS",
    # Blocked-scale indexer cache: per-block value / scale regions. Rendered
    # symbolically; the logical per-layer tensor is [NB, BS, HS(=132)].
    "BSV": "BSxVALS",
    "BSS": "BSxSCALES",
    # vLLM CPU K-transposed packing: the tensor is [NB, NH, BS, CS]; the KT_V
    # tokens name how each (block, head) region is packed inside it.
    "KT": "BS",
    "V": "CS",
}
_ACCESSORS = {
    "NB": "num_blocks",
    "NL": "num_layers",
    "BS": "block_size",
    "NH": "num_heads",
    "HS": "head_size",
    "CS": "head_size",
    "PBS": "page_buffer_size",
    # Blocked-scale regions: sized by tokens per block (the value/scale byte
    # widths are format constants, not per-model geometry).
    "BSxVALS": "block_size",
    "BSxSCALES": "block_size",
}


def _render_shape(
    fmt: "lmcache_native.EngineKVFormat", token: Callable[[str], str]
) -> str:
    *lists, inner = fmt.name.split("_X_")
    body = ", ".join(token(t) for t in inner.split("_"))
    return " x ".join([token(t) for t in lists] + [f"[{body}]"])


def describe_shape(fmt: "lmcache_native.EngineKVFormat") -> str:
    """Symbolic shape of a format, e.g. ``NL_X_NB_BS_HS`` -> ``NL x [NB, BS, HS]``.

    Named ``describe_shape`` (not ``shape_desc``) to avoid confusion with the
    unrelated :class:`device_ops.PageBufferShapeDesc` and its ``shape_desc``
    instances used on the transfer path.
    """
    return _render_shape(fmt, lambda t: _LABELS[t])


def concrete_shape(
    fmt: "lmcache_native.EngineKVFormat", size: Callable[[str], int]
) -> str:
    """Numeric shape of a format; ``size(label)`` gives each axis's dimension.

    E.g. ``NL_X_TWO_NB_BS_NH_HS`` with ``NL=32, NB=2048, BS=16, NH=8, HS=128``
    -> ``32 x [2, 2048, 16, 8, 128]``.
    """
    return _render_shape(
        fmt,
        lambda t: _LABELS[t] if t in ("ONE", "TWO", "NP") else str(size(_LABELS[t])),
    )


class KVFormatSpec(ABC):
    """Pure geometry accessors for one ``EngineKVFormat``.

    Wraps an already-normalized ``kv_caches`` (from ``detect_format``) and
    answers geometry questions about it. Layout only -- no engine identity,
    since one format may come from many (engine, backend) pairs.

    Class attributes: ``engine_kv_format`` (the format this describes, its
    identity), ``attention_backends`` (diagnostic labels; first is the
    representative) and the format's **static layout facts** -- the structural
    shape (``is_cross_layer`` / ``is_kv_list`` / ``is_layer_list``, exactly one
    true) plus the ``is_mla`` / ``is_hnd`` / ``is_fused_packed`` /
    ``is_two_major`` / ``is_pbs_fused`` / ``is_kv_second_tuple`` /
    ``is_single_kv`` / ``requires_blocked_scale_repacking`` /
    ``is_k_transposed`` / ``supports_dim0_padding`` modifiers. They default to
    ``False``, so a spec only declares what applies to it, and every consumer
    reads them through ``get_spec_class(fmt)`` -- no format lists at call
    sites. Kernel-relevant facts are mirrored in ``csrc/engine_kv_format.h``;
    facts read only by Python call sites (e.g. ``is_single_kv``,
    ``requires_blocked_scale_repacking``, ``is_k_transposed``,
    ``supports_dim0_padding``) are not.

    Method usage by mode -- every spec is consumed through the ``get_*``
    facade in ``common.utils``:

    * Used by **both** MP (multiprocess) and non-MP (in-process) connectors:
      :meth:`num_layers`, :meth:`num_blocks`, :meth:`block_size`,
      :meth:`num_heads`, :meth:`hidden_dim`, :meth:`head_size`, :meth:`dtype`,
      :meth:`data_ptrs`.
    * Used by **non-MP only** (the legacy in-process GPU/XPU/HPU/MUSA
      connectors, none of the MP transfer path): :meth:`page_buffer_size`,
      :meth:`tokens_per_layer`, :meth:`elements_per_layer`. The MP path derives
      these from a per-group :class:`PageBufferShapeDesc` instead.
    * Used by pointer-backed paged-buffer reconstruction:
      :meth:`paged_layer_shape` and :meth:`paged_pointer_shape`. They are class
      methods because they use declared format facts and caller-provided
      geometry, not borrowed KV tensors.
    * Used by staging allocation: :meth:`staging_shape` centralizes the
      leading K/V-plane axis and retains the legacy inference for descriptors
      whose ``kv_size`` is not populated.

    Lifetime: a spec **borrows** ``kv_caches`` -- it does not own the GPU KV
    tensors. ``get_spec`` builds a fresh instance per call and callers use it
    transiently (``get_spec(...).num_layers()``), so the borrowed reference is
    released as soon as the spec is dropped. Never cache a spec on a long-lived
    object: that would keep the engine's GPU KV tensors alive past disconnect.
    """

    engine_kv_format: ClassVar["lmcache_native.EngineKVFormat"]
    attention_backends: ClassVar[tuple[str, ...]] = ()

    # ── Static layout facts (see the class docstring) ──────────────────
    # Structural shape of the normalized ``kv_caches``: exactly one is true.
    # All layers in one fused tensor.
    is_cross_layer: ClassVar[bool] = False
    # Keys and values in two top-level lists: ``[key_layers, value_layers]``.
    is_kv_list: ClassVar[bool] = False
    # One list entry per layer: ``kv_caches[layer_idx]`` is that layer.
    is_layer_list: ClassVar[bool] = False

    # Modifiers, orthogonal to the structural shape.
    # Multi-head Latent Attention: one latent plane, no K/V split.
    is_mla: ClassVar[bool] = False
    # Heads stored before block tokens within a layer (HND, not NHD).
    is_hnd: ClassVar[bool] = False
    # K and V packed into the trailing content dim, so ``kv_size == 1``.
    is_fused_packed: ClassVar[bool] = False
    # The size-2 K/V axis comes before the block axis (``TWO_NB``, not
    # ``NB_TWO``), so K and V are two contiguous planes per layer.
    is_two_major: ClassVar[bool] = False
    # ``num_blocks`` and ``block_size`` are folded into one PBS axis, which
    # leaves both of them undefined for this format.
    is_pbs_fused: ClassVar[bool] = False
    # Each per-layer list entry is a ``(K, V)`` tuple of paged tensors, rather
    # than a single stacked per-layer tensor.
    is_kv_second_tuple: ClassVar[bool] = False
    # Each list entry is one independent K or V tensor rather than a K/V pair.
    is_single_kv: ClassVar[bool] = False
    # Each block stores all tokens' values before all tokens' scales, so a
    # token-major chunk needs the two regions repacked rather than the block
    # copied whole.
    requires_blocked_scale_repacking: ClassVar[bool] = False
    # Each (block, head) region of a fused-K/V cache stores K transposed
    # (``[head_size, block_size]``) then V (``[block_size, head_size]``), so a
    # token-major chunk needs K transposed back rather than the rows copied.
    is_k_transposed: ClassVar[bool] = False
    # Dim-0 is the per-block axis and downstream kernels honor ``stride(0)``
    # even when it exceeds the tight per-block payload (dim-0 padding).
    # Explicit opt-in: only set it for layouts verified end to end.
    supports_dim0_padding: ClassVar[bool] = False

    @classmethod
    def paged_layer_shape(cls, nb: int, bs: int, nh: int, hs: int) -> tuple[int, ...]:
        """Return one pointer-addressable paged tensor's physical shape.

        This applies only to per-layer formats whose list entry is one tensor.
        Callers that handle cross-layer tensors, top-level K/V lists, or
        per-layer K/V tuples must reconstruct those structures themselves.

        Args:
            nb: Number of paged blocks.
            bs: Tokens in each block.
            nh: Number of attention heads.
            hs: Per-head content size (the packed K/V width when applicable).

        Returns:
            The physical tensor shape for one paged layer.

        Raises:
            ValueError: If this format does not use one tensor per layer.
        """
        if not cls.is_layer_list or cls.is_kv_second_tuple:
            raise ValueError(
                f"{cls.engine_kv_format!r} does not have one paged tensor per layer"
            )
        if cls.is_pbs_fused:
            return (nb * bs, 1, hs)
        if cls.is_mla:
            return (nb, bs, hs)
        if cls.is_fused_packed and cls.is_hnd:
            return (nb, nh, bs, hs)
        if cls.is_fused_packed:
            return (nb, bs, nh, hs)
        if cls.is_single_kv:
            return (nb, bs, nh, hs)
        if cls.is_two_major and cls.is_hnd:
            return (2, nb, nh, bs, hs)
        if cls.is_two_major:
            return (2, nb, bs, nh, hs)
        if cls.is_hnd:
            return (nb, 2, nh, bs, hs)
        return (nb, 2, bs, nh, hs)

    @classmethod
    def paged_pointer_shape(cls, nb: int, bs: int, nh: int, hs: int) -> tuple[int, ...]:
        """Return the physical shape represented by one paged data pointer.

        Per-layer formats use their complete layer shape. For K/V-list formats,
        one pointer represents one K or V leaf, so the leading K/V axis is not
        included. Cross-layer and per-layer tuple formats do not have the
        pointer contract required by this accessor.

        Args:
            nb: Number of paged blocks.
            bs: Tokens in each block.
            nh: Number of attention heads.
            hs: Per-head content size.

        Returns:
            The physical shape for one pointer-backed paged tensor.

        Raises:
            ValueError: If the format uses a cross-layer or tuple pointer
                structure.
        """
        if cls.is_cross_layer or cls.is_kv_second_tuple:
            raise ValueError(
                f"{cls.engine_kv_format!r} does not have a single paged pointer shape"
            )
        if cls.is_kv_list:
            if cls.is_pbs_fused:
                return (nb * bs, nh, hs)
            return (nb, bs, nh, hs)
        return cls.paged_layer_shape(nb, bs, nh, hs)

    @classmethod
    def staging_shape(
        cls,
        num_layers: int,
        num_slots: int,
        hidden_dim: int,
        kv_size: int,
    ) -> tuple[int, ...]:
        """Return the logical shape of one LMCache staging chunk.

        Args:
            num_layers: Number of transformer layers in the kernel group.
            num_slots: Number of token slots represented by the chunk.
            hidden_dim: Flattened hidden width of one K or V plane.
            kv_size: Number of K/V planes represented by the format. A
                non-positive value infers the axis from static format facts
                for legacy descriptors.

        Returns:
            ``(num_layers, num_slots, hidden_dim)`` for a single plane, or
            ``(kv_size, num_layers, num_slots, hidden_dim)`` for split planes.
        """
        if kv_size <= 0:
            kv_size = (
                1 if (cls.is_mla or cls.is_fused_packed or cls.is_single_kv) else 2
            )
        if kv_size == 1:
            return (num_layers, num_slots, hidden_dim)
        return (kv_size, num_layers, num_slots, hidden_dim)

    def __init__(self, kv_caches: DiscoverableKVCache) -> None:
        # Borrowed, not owned: see the class docstring's "Lifetime" note. The
        # spec must stay transient so it never outlives the engine's KV tensors.
        self.kv_caches = kv_caches

    @abstractmethod
    def num_layers(self) -> int:
        """Return the number of transformer layers."""

    @abstractmethod
    def num_blocks(self) -> int:
        """Return the number of paged blocks (raises for NBBS-fused formats)."""

    @abstractmethod
    def block_size(self, layer_idx: int = 0) -> int:
        """Return the block size (tokens per block; raises for NBBS-fused)."""

    @abstractmethod
    def page_buffer_size(self) -> int:
        """Return ``num_blocks * block_size`` (or the fused PBS axis).

        Non-MP only (see the class docstring).
        """

    @abstractmethod
    def kv_size(self) -> int:
        """Return the number of dimensions for "KV". For normal specs, it's 2.
        Some specs has a fused KV (e.g., MLA, or new vLLM format), so it's 1.
        """

    @abstractmethod
    def num_heads(self, layer_idx: int = 0) -> int:
        """Return the number of KV heads for ``layer_idx`` (1 for MLA)."""

    @abstractmethod
    def hidden_dim(self, layer_idx: int = 0) -> int:
        """Return the hidden dimension (``num_heads * head_size``) for a layer."""

    @abstractmethod
    def head_size(self, layer_idx: int = 0) -> int:
        """Return the per-head dimension for ``layer_idx``."""

    @abstractmethod
    def tokens_per_layer(self) -> int:
        """Return the token capacity per layer (``num_blocks * block_size``).

        Non-MP only (see the class docstring).
        """

    @abstractmethod
    def elements_per_layer(self) -> int:
        """Return the element count per layer (both K and V for non-MLA).

        Non-MP only (see the class docstring).
        """

    @abstractmethod
    def dtype(self, layer_idx: int = 0) -> torch.dtype:
        """Return the tensor dtype for ``layer_idx``."""

    @abstractmethod
    def data_ptrs(self, layer_indices: list[int]) -> list[int]:
        """Return device pointers for ``layer_indices`` in kernel-expected order.

        Per-layer formats: one pointer per layer.

        SGLang two-list MHA: all K pointers, then all V pointers.

        Cross-layer with a K/V axis: a single base pointer; the kernel walks
        layers itself, so ``layer_indices`` is ignored.
        """

    def concrete_shape_str(self) -> str:
        """``describe_shape`` with real dims, e.g. ``80 x [2, 2048, 128, 8, 128]``."""
        return concrete_shape(
            self.engine_kv_format, lambda label: getattr(self, _ACCESSORS[label])()
        )
