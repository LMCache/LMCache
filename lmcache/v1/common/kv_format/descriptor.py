# SPDX-License-Identifier: Apache-2.0
"""Declarative KV-cache layout descriptor (RFC #3560, step 1).

A :class:`KVLayoutDescriptor` states a physical KV-cache layout as data: an
ordered partition of the logical axes (``KV``, ``L``, ``B``, ``N``, ``H``,
``C``) into physical tensor dimensions, plus the list grouping, the K/V packing
mode, dtypes, sparse per-dim stride overrides, and an optional quantization
spec. Everything the classification predicates answer today (``is_mla``,
``is_hnd``, the structural shape, ...) is derived from that structure instead
of being declared per format.

The single-letter axes are the letters of vLLM's standardized ``KVCacheLayout``
names, which ``lmcache.v1.common.kv_format.types.KVLayoutName`` adopts
(``LBHNC``, ``BLNHC``, ...): a standardized name spells one ordering of these
axes, see :func:`kv_layout_axes`. Its blocks-first members (``BLHNC`` /
``BLNHC``) are not new structures: a per-layer view into a blocks-first pool
has the unified-cache dims with ``B``'s stride spanning every layer's bytes,
which is one ``dim_strides`` entry here (:func:`with_block_stride`) and
``block_stride_elems`` on the transfer path.

This module is **additive**: ``EngineKVFormat`` stays the authoritative
currency everywhere in LMCache, and nothing existing changes behavior. The
compat shim is the bijection at the bottom -- ``from_engine_kv_format`` /
``to_engine_kv_format`` map every current enum member to a canonical
descriptor and back, pinned by
``tests/v1/gpu_connector/test_kv_layout_descriptor.py`` in the style of
``test_kv_format_classification.py``. Later steps can emit descriptors from
detection and derive the enum as a view without changing this contract.

The module deliberately imports neither ``torch`` nor the compiled
``lmcache.lmcache_native`` extension at module level (the one use is a lazy
import inside :func:`to_engine_kv_format`), so the descriptor vocabulary
stays usable in contexts where the native extension is absent.
"""

# Standard
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # First Party
    import lmcache.lmcache_native as lmcache_native


class Axis(Enum):
    """Logical KV-cache axes (RFC #3560 coordinates plus ``KV``).

    ``L``, ``B``, ``H``, ``N``, ``C`` are the letters of vLLM's standardized
    layout names (``LBHNC`` is layers, blocks, heads, tokens, content), so a
    standardized name spells an ordering of these axes.
    ``N`` is the addressing unit inside a block: tokens per block for paged
    attention caches, number of recurrent states (1) for state-space caches.
    ``C`` is the per-head state content: ``head_size`` for split K/V,
    ``2 * head_size`` when K/V are fused into the content dim.
    """

    KV = "KV"  # the K/V pair
    L = "L"  # layers
    B = "B"  # blocks / pages
    N = "N"  # tokens per block / number of states
    H = "H"  # KV heads
    C = "C"  # per-head state content


# The five axes a standardized layout name orders (``KV`` is never spelled).
_TENSOR_AXES: frozenset[Axis] = frozenset({Axis.L, Axis.B, Axis.H, Axis.N, Axis.C})

# LMCache's pre-standardization names, as vLLM's standardized spellings.
_KV_LAYOUT_ALIASES: Mapping[str, str] = MappingProxyType(
    {"NHD": "LBNHC", "HND": "LBHNC"}
)


def kv_layout_axes(kv_layout: str) -> tuple[Axis, ...]:
    """Return the axis order a KV layout name spells, outermost first.

    Accepts vLLM's standardized ``KVCacheLayout`` names, i.e. every ordering
    of the letters ``L``, ``B``, ``H``, ``N``, ``C``, and LMCache's
    ``KVLayoutName`` aliases ``NHD`` (``LBNHC``) and ``HND`` (``LBHNC``).
    Whether LMCache can transfer a layout is a separate question answered by
    ``lmcache.integration.vllm.utils.translate_vllm_kv_cache_layout``; this
    only reads the name.

    Args:
        kv_layout: A standardized layout name or one of the two aliases.

    Returns:
        The five axes in the order the name lists them.

    Raises:
        ValueError: If the name is not an ordering of the five letters.
    """
    spelled = _KV_LAYOUT_ALIASES.get(kv_layout, kv_layout)
    try:
        axes = tuple(Axis(letter) for letter in spelled)
    except ValueError:
        axes = ()
    if len(axes) != len(_TENSOR_AXES) or set(axes) != _TENSOR_AXES:
        raise ValueError(
            f"KV layout name {kv_layout!r} is not an ordering of L, B, H, N, C "
            "(or the NHD / HND aliases)"
        )
    return axes


class Grouping(Enum):
    """How the layout groups tensors outside the per-tensor dims.

    The list levels carry logical axes that therefore must not appear in
    ``dims``: ``PER_LAYER`` carries ``L``; ``KV_LISTS`` carries ``KV`` and
    ``L``; ``PER_LAYER_KV_PAIRS`` carries ``L`` and ``KV``.
    ``PER_LAYER_PLANE_TUPLES`` carries ``L`` only: its tuple level holds NP
    single-head planes whose widths partition the per-token content, so it
    splits ``C`` across tensors rather than carrying a whole axis, and each
    plane materializes its slice of ``C`` as a per-tensor dim.
    """

    SINGLE_TENSOR = "single_tensor"  # everything in one tensor
    PER_LAYER = "per_layer"  # list[NL] of per-layer tensors
    KV_LISTS = "kv_lists"  # [key_layers, value_layers] two-list form
    PER_LAYER_KV_PAIRS = "per_layer_kv_pairs"  # list[NL] of (K, V) tensor pairs
    PER_LAYER_PLANE_TUPLES = "per_layer_plane_tuples"  # list[NL] of NP-plane tuples


# Axes each grouping carries at its list levels.
_CARRIED_AXES: Mapping[Grouping, frozenset[Axis]] = MappingProxyType(
    {
        Grouping.SINGLE_TENSOR: frozenset(),
        Grouping.PER_LAYER: frozenset({Axis.L}),
        Grouping.KV_LISTS: frozenset({Axis.KV, Axis.L}),
        Grouping.PER_LAYER_KV_PAIRS: frozenset({Axis.L, Axis.KV}),
        Grouping.PER_LAYER_PLANE_TUPLES: frozenset({Axis.L}),
    }
)


class KVPacking(Enum):
    """Where the K/V pair lives relative to the per-token content."""

    # K and V are separately addressable: KV is a real axis, either its own
    # dim outside the token content or the KV_LISTS list level. kv_size == 2.
    SPLIT = "split"
    # K and V are packed inside the per-token content region (at or after
    # both N's and H's dims), so a token's KV is one contiguous run and
    # kv_size == 1.
    FUSED = "fused"
    # One shared plane, no K/V distinction (MLA latent cache). KV does not
    # appear in dims. kv_size == 1.
    SHARED = "shared"
    # One K or V plane per registration with its partner registered on its
    # own (SGLang's unified MP hands K and V over independently): the pairing
    # lives outside the layout, so KV appears nowhere and kv_size == 1, but
    # unlike SHARED the plane is not a latent.
    COMPONENT = "component"


class ScalePlacement(Enum):
    """Where a quantized cache stores its scales relative to the values."""

    # Per block: all tokens' values first, then all tokens' scales
    # (the DSA indexer k-cache's [BS x values][BS x scales] page regions).
    BLOCK_REGION = "block_region"
    # In-band inside each head's widened row (vLLM fp8 per-token-head).
    INLINE_PER_HEAD = "inline_per_head"


@dataclass(frozen=True)
class QuantSpec:
    """Quantization facts for a cache whose bytes are not plain elements.

    Attributes:
        scale_dtype: Dtype of the stored scales, e.g. ``"float32"``.
        values_per_scale: Number of quantized values covered by one scale.
        placement: Where the scales sit relative to the values.
    """

    scale_dtype: str
    values_per_scale: int
    placement: ScalePlacement


# ``storage_dtype`` value for canonical (enum-derived) descriptors: the enum
# does not constrain the element type, a concrete registration fills it.
DTYPE_UNSPECIFIED = ""

_EMPTY_STRIDES: Mapping[int, int] = MappingProxyType({})


@dataclass(frozen=True)
class KVLayoutDescriptor:
    """A physical KV-cache layout stated as data.

    Attributes:
        extents: Sizes of logical axes, where known. Canonical descriptors
            carry only the structurally forced entries (``KV``, ``H`` for MLA,
            ``C`` for the fixed-width indexer cache); a descriptor built from
            a concrete registration binds every axis it materializes.
        dims: Physical dims of one tensor, outermost first. Each entry is a
            tuple of logical axes folded row-major into that dim: ``(B, N)``
            is SGLang's fused page-buffer dim, ``(KV, C)`` is the unified
            content dim. A one-axis tuple is a plain dim; the empty tuple is
            a materialized size-1 dim that carries no logical axis (the
            RBLN singleton). Axes carried by the ``grouping`` list levels
            (``L`` for PER_LAYER, ``KV`` and ``L`` for KV_LISTS) must not
            appear.
        grouping: List structure around the tensor(s), see :class:`Grouping`.
        kv_packing: Where the K/V pair lives, see :class:`KVPacking`.
        storage_dtype: What ``tensor.dtype`` reports, e.g. ``"uint8"``.
            :data:`DTYPE_UNSPECIFIED` in canonical descriptors.
        logical_dtype: What the bytes mean when it differs from
            ``storage_dtype`` (quantized caches), else ``None``.
        dim_strides: Sparse per-dim physical strides in storage elements,
            keyed by index into ``dims``. A missing key means tight. This
            generalizes the transfer path's ``block_stride_elems`` (dim-0
            padding for pool-sharing layouts, see :func:`with_block_stride`)
            to any padded dim.
        quant: Quantization facts, or ``None`` for plain caches.

    Raises:
        ValueError: If the structure is inconsistent (duplicate axes, axes
            that the grouping or packing forbids in ``dims``, out-of-range
            ``dim_strides`` keys, non-positive extents, a bound ``KV`` extent
            other than 2 on a layout that carries the KV axis).
    """

    extents: Mapping[Axis, int]
    dims: tuple[tuple[Axis, ...], ...]
    grouping: Grouping
    kv_packing: KVPacking
    storage_dtype: str
    logical_dtype: str | None = None
    dim_strides: Mapping[int, int] = field(default_factory=lambda: _EMPTY_STRIDES)
    quant: QuantSpec | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "extents", MappingProxyType(dict(self.extents)))
        object.__setattr__(
            self, "dim_strides", MappingProxyType(dict(self.dim_strides))
        )
        self._validate()

    def _validate(self) -> None:
        seen: set[Axis] = set()
        for fold in self.dims:
            if not isinstance(fold, tuple):
                raise ValueError(f"dims entries must be tuples, got {fold!r}")
            for axis in fold:
                if not isinstance(axis, Axis):
                    raise ValueError(f"dims may only contain Axis, got {axis!r}")
                if axis in seen:
                    raise ValueError(f"axis {axis} appears in more than one dim")
                seen.add(axis)

        if Axis.C not in seen:
            raise ValueError("the content axis C must be materialized in dims")

        carried = _CARRIED_AXES[self.grouping]
        overlap = carried & seen
        if overlap:
            raise ValueError(
                f"{self.grouping} carries {sorted(a.name for a in overlap)} at "
                "the list level; the axis must not also appear in dims"
            )

        has_kv = Axis.KV in seen or Axis.KV in carried
        if self.kv_packing in (KVPacking.SHARED, KVPacking.COMPONENT) and has_kv:
            raise ValueError(
                f"{self.kv_packing.name} packing must not carry a KV axis, "
                "in dims or at a list level"
            )
        if self.kv_packing is KVPacking.SPLIT and not has_kv:
            raise ValueError(
                "SPLIT packing needs a KV axis in dims or at a list level "
                "(KV_LISTS or PER_LAYER_KV_PAIRS grouping)"
            )
        if self.kv_packing is KVPacking.FUSED:
            kv_dim = self.axis_dim(Axis.KV)
            if kv_dim is None:
                raise ValueError("FUSED packing needs the KV axis in dims")
            for axis in (Axis.N, Axis.H):
                axis_dim = self.axis_dim(axis)
                if axis_dim is not None and axis_dim > kv_dim:
                    raise ValueError(
                        f"FUSED packing puts KV inside the content region, but "
                        f"{axis.name}'s dim {axis_dim} comes after KV's {kv_dim}"
                    )

        for dim_idx in self.dim_strides:
            if not 0 <= dim_idx < len(self.dims):
                raise ValueError(
                    f"dim_strides key {dim_idx} out of range for {len(self.dims)} dims"
                )
        for axis, extent in self.extents.items():
            if not isinstance(axis, Axis):
                raise ValueError(f"extents keys must be Axis, got {axis!r}")
            if extent <= 0:
                raise ValueError(f"extent of {axis.name} must be positive: {extent}")
        kv_extent = self.extents.get(Axis.KV)
        if has_kv and kv_extent is not None and kv_extent != 2:
            raise ValueError(
                f"the KV axis describes a K/V pair, so a bound KV extent "
                f"must be 2: {kv_extent}"
            )

    # ── Structure accessors ────────────────────────────────────────────

    def axis_dim(self, axis: Axis) -> int | None:
        """Return the index of the dim whose fold contains *axis*, or None.

        Args:
            axis: The logical axis to locate.

        Returns:
            The 0-based index into ``dims``, or ``None`` when the axis is not
            materialized in this tensor (carried by a list level, dropped, or
            packed away).
        """
        for dim_idx, fold in enumerate(self.dims):
            if axis in fold:
                return dim_idx
        return None

    def dim_extent(self, dim_idx: int) -> int:
        """Return the size of physical dim *dim_idx* (product of its fold).

        Args:
            dim_idx: Index into ``dims``.

        Returns:
            The dim's extent; the empty fold has extent 1.

        Raises:
            ValueError: If any axis in the fold has no bound extent.
        """
        size = 1
        for axis in self.dims[dim_idx]:
            if axis not in self.extents:
                raise ValueError(f"axis {axis.name} has no bound extent")
            size *= self.extents[axis]
        return size

    def resolved_strides(self) -> tuple[int, ...]:
        """Return per-dim strides in storage elements, innermost tight.

        Strides are resolved outermost-last: each dim's stride is its inner
        neighbor's stride times that neighbor's extent, unless ``dim_strides``
        overrides it. An override therefore also shifts every dim outside it,
        which is how one ``B``-stride entry describes a per-layer view into a
        padded multi-layer pool.

        Returns:
            One stride per entry of ``dims``, outermost first.

        Raises:
            ValueError: If any materialized axis has no bound extent.
        """
        strides = [0] * len(self.dims)
        inner = 1
        for dim_idx in range(len(self.dims) - 1, -1, -1):
            strides[dim_idx] = self.dim_strides.get(dim_idx, inner)
            inner = strides[dim_idx] * self.dim_extent(dim_idx)
        return tuple(strides)

    # ── Derived classification facts ───────────────────────────────────
    # One definition each, derived from structure. The canonical descriptors
    # reproduce the per-format facts pinned in csrc/engine_kv_format.h and on
    # the KVFormatSpec classes (see the round-trip test).

    @property
    def is_cross_layer(self) -> bool:
        """All layers in one fused tensor."""
        return self.grouping is Grouping.SINGLE_TENSOR

    @property
    def is_kv_list(self) -> bool:
        """Keys and values in two top-level lists."""
        return self.grouping is Grouping.KV_LISTS

    @property
    def is_layer_list(self) -> bool:
        """One list entry per layer (a tensor, a (K, V) pair, or a plane tuple)."""
        return self.grouping in (
            Grouping.PER_LAYER,
            Grouping.PER_LAYER_KV_PAIRS,
            Grouping.PER_LAYER_PLANE_TUPLES,
        )

    @property
    def is_mla(self) -> bool:
        """Single shared latent plane, no K/V split."""
        return self.kv_packing is KVPacking.SHARED

    @property
    def is_hnd(self) -> bool:
        """Heads stored before block tokens within a tensor."""
        h_dim = self.axis_dim(Axis.H)
        n_dim = self.axis_dim(Axis.N)
        return h_dim is not None and n_dim is not None and h_dim < n_dim

    @property
    def is_fused_packed(self) -> bool:
        """K/V packed inside the per-token content region."""
        return self.kv_packing is KVPacking.FUSED

    @property
    def is_two_major(self) -> bool:
        """The size-2 K/V axis precedes the block axis within the tensor."""
        if self.kv_packing is not KVPacking.SPLIT:
            return False
        kv_dim = self.axis_dim(Axis.KV)
        b_dim = self.axis_dim(Axis.B)
        return kv_dim is not None and b_dim is not None and kv_dim < b_dim

    @property
    def is_pbs_fused(self) -> bool:
        """Blocks and tokens folded into one page-buffer axis."""
        return any(Axis.B in fold and Axis.N in fold for fold in self.dims)

    @property
    def is_kv_second_tuple(self) -> bool:
        """Each per-layer list entry is a tuple of tensors.

        A (K, V) pair under SPLIT packing or NP content planes under SHARED:
        the engine fact keeps one name for both tuple forms, and the transfer
        path tells them apart through ``is_mla``.
        """
        return self.grouping in (
            Grouping.PER_LAYER_KV_PAIRS,
            Grouping.PER_LAYER_PLANE_TUPLES,
        )

    @property
    def is_single_kv(self) -> bool:
        """Each list entry is one independent K or V plane, not a pair."""
        return self.kv_packing is KVPacking.COMPONENT

    @property
    def requires_blocked_scale_repacking(self) -> bool:
        """Each block stores all tokens' values before all tokens' scales.

        A token-major chunk row then needs the two block regions repacked
        rather than the block copied whole, which is what BLOCK_REGION scale
        placement states.
        """
        return (
            self.quant is not None
            and self.quant.placement is ScalePlacement.BLOCK_REGION
        )

    @property
    def kv_size(self) -> int:
        """Number of separately addressed K/V planes: 2 for SPLIT, else 1."""
        return 2 if self.kv_packing is KVPacking.SPLIT else 1


# ── Stride overrides ───────────────────────────────────────────────────


def with_block_stride(
    desc: KVLayoutDescriptor, block_stride_elems: int
) -> KVLayoutDescriptor:
    """Return *desc* with the block axis's physical stride overridden.

    This is the descriptor form of the transfer path's ``block_stride_elems``
    (``resolve_block_stride_and_log_layout`` reads it from a per-layer view's
    ``stride(0)``): a view into a pool that packs other layers or groups
    between consecutive blocks -- vLLM's blocks-first ``BLHNC`` / ``BLNHC``
    layouts, HMA-shared pools, kvcached -- keeps its canonical structure and
    therefore its ``EngineKVFormat`` member; only ``B``'s stride changes.

    Args:
        desc: A descriptor that materializes ``B`` as a plain dim.
        block_stride_elems: Storage elements between consecutive blocks.
            ``0`` means tight, as on the transfer path, and removes any
            existing override.

    Returns:
        A new descriptor equal to *desc* except for ``B``'s ``dim_strides``
        entry.

    Raises:
        ValueError: If *desc* folds ``B`` with another axis (the SGLang
            page-buffer dim), does not materialize ``B``, or
            ``block_stride_elems`` is negative.
    """
    if block_stride_elems < 0:
        raise ValueError(
            f"block_stride_elems must be non-negative: {block_stride_elems}"
        )
    b_dim = desc.axis_dim(Axis.B)
    if b_dim is None or desc.dims[b_dim] != (Axis.B,):
        raise ValueError(f"with_block_stride needs B as a plain dim, got {desc.dims}")
    strides = dict(desc.dim_strides)
    if block_stride_elems == 0:
        strides.pop(b_dim, None)
    else:
        strides[b_dim] = block_stride_elems
    return replace(desc, dim_strides=strides)


# ── Bijection with EngineKVFormat ──────────────────────────────────────
# One canonical descriptor per current enum member, keyed by member name (the
# native and pure-Python enums are distinct types with the same names, cf.
# specs/registry.py). Canonical descriptors bind only structurally forced
# extents; dtype stays DTYPE_UNSPECIFIED except where the format itself pins
# it (the blocked-scale indexer cache).

_KV = Axis.KV
_L = Axis.L
_B = Axis.B
_N = Axis.N
_H = Axis.H
_C = Axis.C

_SPLIT_EXTENTS: Mapping[Axis, int] = MappingProxyType({_KV: 2})
_MLA_EXTENTS: Mapping[Axis, int] = MappingProxyType({_KV: 1, _H: 1})
# One K or V plane per registration.
_COMPONENT_EXTENTS: Mapping[Axis, int] = MappingProxyType({_KV: 1})


def _split(
    dims: tuple[tuple[Axis, ...], ...],
    grouping: Grouping,
) -> KVLayoutDescriptor:
    """Build a canonical split-K/V descriptor.

    Args:
        dims: Physical dims, outermost first.
        grouping: List structure around the tensor(s).

    Returns:
        The canonical descriptor with ``KV`` extent 2 and unbound dtype.
    """
    return KVLayoutDescriptor(
        extents=_SPLIT_EXTENTS,
        dims=dims,
        grouping=grouping,
        kv_packing=KVPacking.SPLIT,
        storage_dtype=DTYPE_UNSPECIFIED,
    )


def _fused(dims: tuple[tuple[Axis, ...], ...]) -> KVLayoutDescriptor:
    """Build a canonical fused-K/V per-layer descriptor.

    Args:
        dims: Physical dims, outermost first, with ``KV`` in the content
            region.

    Returns:
        The canonical descriptor with ``KV`` extent 2 and unbound dtype.
    """
    return KVLayoutDescriptor(
        extents=_SPLIT_EXTENTS,
        dims=dims,
        grouping=Grouping.PER_LAYER,
        kv_packing=KVPacking.FUSED,
        storage_dtype=DTYPE_UNSPECIFIED,
    )


ENGINE_KV_FORMAT_DESCRIPTORS: Mapping[str, KVLayoutDescriptor] = MappingProxyType(
    {
        # vLLM cross-layer pool: [NB, NL, 2, BS, NH, HS] in one tensor.
        "NB_NL_TWO_BS_NH_HS": _split(
            ((_B,), (_L,), (_KV,), (_N,), (_H,), (_C,)), Grouping.SINGLE_TENSOR
        ),
        # vLLM flash attention: NL x [2, NB, BS, NH, HS].
        "NL_X_TWO_NB_BS_NH_HS": _split(
            ((_KV,), (_B,), (_N,), (_H,), (_C,)), Grouping.PER_LAYER
        ),
        # vLLM flash infer: NL x [NB, 2, BS, NH, HS].
        "NL_X_NB_TWO_BS_NH_HS": _split(
            ((_B,), (_KV,), (_N,), (_H,), (_C,)), Grouping.PER_LAYER
        ),
        # vLLM MLA: NL x [NB, BS, HS], head axis dropped.
        "NL_X_NB_BS_HS": KVLayoutDescriptor(
            extents=_MLA_EXTENTS,
            dims=((_B,), (_N,), (_C,)),
            grouping=Grouping.PER_LAYER,
            kv_packing=KVPacking.SHARED,
            storage_dtype=DTYPE_UNSPECIFIED,
        ),
        # SGLang MHA: 2 x NL x [PBS, NH, HS], page buffer fused.
        "TWO_X_NL_X_NBBS_NH_HS": _split(((_B, _N), (_H,), (_C,)), Grouping.KV_LISTS),
        # SGLang MLA: NL x [PBS, 1, HS], latent head materialized as 1.
        "NL_X_NBBS_ONE_HS": KVLayoutDescriptor(
            extents=_MLA_EXTENTS,
            dims=((_B, _N), (_H,), (_C,)),
            grouping=Grouping.PER_LAYER,
            kv_packing=KVPacking.SHARED,
            storage_dtype=DTYPE_UNSPECIFIED,
        ),
        # vLLM flash attention HND: NL x [2, NB, NH, BS, HS].
        "NL_X_TWO_NB_NH_BS_HS": _split(
            ((_KV,), (_B,), (_H,), (_N,), (_C,)), Grouping.PER_LAYER
        ),
        # vLLM flash infer HND: NL x [NB, 2, NH, BS, HS].
        "NL_X_NB_TWO_NH_BS_HS": _split(
            ((_B,), (_KV,), (_H,), (_N,), (_C,)), Grouping.PER_LAYER
        ),
        # TRT-LLM cross-layer HND: [NB, NL, 2, NH, BS, HS] in one tensor.
        "NB_NL_TWO_NH_BS_HS": _split(
            ((_B,), (_L,), (_KV,), (_H,), (_N,), (_C,)), Grouping.SINGLE_TENSOR
        ),
        # SGLang MHA via the MP daemon: 2 x NL x [NB, BS, NH, HS].
        "TWO_X_NL_X_NB_BS_NH_HS": _split(
            ((_B,), (_N,), (_H,), (_C,)), Grouping.KV_LISTS
        ),
        # DEPRECATED fused HND: NL x [NB, NH, BS, 2, HS], K/V axis materialized.
        "NL_X_NB_NH_BS_TWO_HS": _fused(((_B,), (_H,), (_N,), (_KV,), (_C,))),
        # DEPRECATED fused NHD: NL x [NB, BS, NH, 2, HS].
        "NL_X_NB_BS_NH_TWO_HS": _fused(((_B,), (_N,), (_H,), (_KV,), (_C,))),
        # vLLM unified KV cache HND: NL x [NB, NH, BS, CS], CS = (KV, C) folded.
        "NL_X_NB_NH_BS_CS": _fused(((_B,), (_H,), (_N,), (_KV, _C))),
        # vLLM unified KV cache NHD: NL x [NB, BS, NH, CS].
        "NL_X_NB_BS_NH_CS": _fused(((_B,), (_N,), (_H,), (_KV, _C))),
        # vLLM DSA indexer k-cache: NL x [NB, BS, 132] uint8; per block all
        # tokens' 128 fp8 values then all tokens' fp32 scales, so per-token
        # addressing does not exist and C's 132 is a format constant.
        "NL_X_NB_BSV_BSS": KVLayoutDescriptor(
            extents=MappingProxyType({_KV: 1, _H: 1, _C: 132}),
            dims=((_B,), (_N,), (_C,)),
            grouping=Grouping.PER_LAYER,
            kv_packing=KVPacking.SHARED,
            storage_dtype="uint8",
            logical_dtype="float8_e4m3fn",
            quant=QuantSpec(
                scale_dtype="float32",
                values_per_scale=128,
                placement=ScalePlacement.BLOCK_REGION,
            ),
        ),
        # vLLM-RBLN HND: NL x [2, NB, NH, 1, BS, HS]; the empty fold is the
        # backend-required singleton between heads and tokens.
        "NL_X_TWO_NB_NH_ONE_BS_HS": _split(
            ((_KV,), (_B,), (_H,), (), (_N,), (_C,)), Grouping.PER_LAYER
        ),
        # vLLM-Ascend per-layer (K, V) tuples: NL x 2 x [NB, BS, NH, HS]. The
        # pair is a list level, so KV precedes B outside the tensor and
        # is_two_major stays False.
        "NL_X_TWO_X_NB_BS_NH_HS": _split(
            ((_B,), (_N,), (_H,), (_C,)), Grouping.PER_LAYER_KV_PAIRS
        ),
        # vLLM-Ascend per-layer MLA / DSA plane tuples: NL x NP x [NB, BS, 1,
        # HS]. Each layer is a tuple of NP single-head planes -- 2 MLA
        # (latent, rope), 3 DSA (latent, rope, dsa) or 1 latent-only -- whose
        # widths partition the per-token content, so the tuple level carries
        # no whole axis and C stays unbound (it differs per plane); the latent
        # head is the materialized 1, as in the other MLA entries.
        "NL_X_NP_X_NB_BS_ONE_HS": KVLayoutDescriptor(
            extents=_MLA_EXTENTS,
            dims=((_B,), (_N,), (_H,), (_C,)),
            grouping=Grouping.PER_LAYER_PLANE_TUPLES,
            kv_packing=KVPacking.SHARED,
            storage_dtype=DTYPE_UNSPECIFIED,
        ),
        # SGLang unified MP independent components: NL x [NB, BS, NH, HS],
        # every list entry one K or V allocation registered on its own, so NL
        # counts registered planes rather than model layers and no KV axis
        # exists anywhere. Same per-tensor dims as the daemon KV_LISTS and
        # Ascend (K, V)-pair members above: the three differ only in how the
        # list structure pairs K with V, which grouping and packing record.
        "NL_X_NB_BS_NH_HS": KVLayoutDescriptor(
            extents=_COMPONENT_EXTENTS,
            dims=((_B,), (_N,), (_H,), (_C,)),
            grouping=Grouping.PER_LAYER,
            kv_packing=KVPacking.COMPONENT,
            storage_dtype=DTYPE_UNSPECIFIED,
        ),
        # vLLM-RBLN HND, blocks first: NL x [NB, 2, NH, 1, BS, HS]. Same
        # backend-required singleton between heads and tokens as
        # NL_X_TWO_NB_NH_ONE_BS_HS, with the block axis leading the K/V axis
        # as in the flash-infer orderings.
        "NL_X_NB_TWO_NH_ONE_BS_HS": _split(
            ((_B,), (_KV,), (_H,), (), (_N,), (_C,)), Grouping.PER_LAYER
        ),
    }
)


def _structural_key(
    desc: KVLayoutDescriptor,
) -> tuple[Grouping, KVPacking, tuple[tuple[Axis, ...], ...], ScalePlacement | None]:
    """Return the part of a descriptor the enum can represent.

    Args:
        desc: The descriptor to project.

    Returns:
        ``(grouping, kv_packing, dims, scale placement)``. Extents, dtypes
        and stride overrides are dropped: the enum is a lossy view, so any
        concrete descriptor sharing a canonical structure projects to that
        member.
    """
    return (
        desc.grouping,
        desc.kv_packing,
        desc.dims,
        desc.quant.placement if desc.quant is not None else None,
    )


_NAME_BY_STRUCTURE: Mapping[
    tuple[Grouping, KVPacking, tuple[tuple[Axis, ...], ...], ScalePlacement | None],
    str,
] = MappingProxyType(
    {_structural_key(desc): name for name, desc in ENGINE_KV_FORMAT_DESCRIPTORS.items()}
)


def from_engine_kv_format(
    fmt: "lmcache_native.EngineKVFormat",
) -> KVLayoutDescriptor:
    """Return the canonical descriptor for an ``EngineKVFormat`` member.

    Args:
        fmt: An ``EngineKVFormat`` member (native or pure-Python fallback;
            only its ``name`` is read).

    Returns:
        The canonical :class:`KVLayoutDescriptor` for the member.

    Raises:
        ValueError: If the member has no descriptor (a new format must be
            added to ``ENGINE_KV_FORMAT_DESCRIPTORS`` deliberately).
    """
    desc = ENGINE_KV_FORMAT_DESCRIPTORS.get(fmt.name)
    if desc is None:
        raise ValueError(f"EngineKVFormat member without a descriptor: {fmt}")
    return desc


def to_engine_kv_format_name(desc: KVLayoutDescriptor) -> str:
    """Return the ``EngineKVFormat`` member name matching a descriptor.

    Matching is structural (grouping, packing, dims, scale placement), so a
    concrete descriptor with bound extents, dtypes or stride overrides maps
    to the same member as its canonical template.

    Args:
        desc: The descriptor to classify.

    Returns:
        The matching member name.

    Raises:
        ValueError: If no current member has this structure.
    """
    name = _NAME_BY_STRUCTURE.get(_structural_key(desc))
    if name is None:
        raise ValueError(
            f"no EngineKVFormat member for layout {desc.grouping.value} / "
            f"{desc.kv_packing.value} with dims {desc.dims}"
        )
    return name


def to_engine_kv_format(desc: KVLayoutDescriptor) -> "lmcache_native.EngineKVFormat":
    """Return the ``EngineKVFormat`` member matching a descriptor.

    The native extension is imported lazily so that this module stays
    importable without it; use :func:`to_engine_kv_format_name` where the
    member name suffices.

    Args:
        desc: The descriptor to classify.

    Returns:
        The matching native ``EngineKVFormat`` member.

    Raises:
        ValueError: If no current member has this structure.
    """
    # First Party
    import lmcache.lmcache_native as lmcache_native

    return getattr(lmcache_native.EngineKVFormat, to_engine_kv_format_name(desc))
