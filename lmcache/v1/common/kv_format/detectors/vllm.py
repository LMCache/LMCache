# SPDX-License-Identifier: Apache-2.0
"""vLLM KV cache discovery."""

# mypy: disable-error-code="union-attr"
# Standard
from typing import Optional

# Third Party
import torch

# First Party
from lmcache.v1.common.custom_types import EngineType
from lmcache.v1.common.kv_format.detectors.base import (
    EngineDetector,
    measure_list_depth_until_tensor,
)
from lmcache.v1.common.kv_format.types import (
    KV_HEAD_PACKINGS,
    KV_LAYOUT_NAMES,
    DiscoverableKVCache,
    KVHeadPacking,
    LayoutHints,
)
from lmcache.v1.common.logging import init_logger
import lmcache.lmcache_native as lmcache_native

logger = init_logger(__name__)


def resolve_vllm_kv_layout(layout_hints: LayoutHints) -> str:
    """Validate the engine's ``kv_layout`` hint, defaulting to ``NHD``."""
    kv_layout = layout_hints.get("kv_layout")
    if kv_layout is None:
        return "NHD"
    if kv_layout not in KV_LAYOUT_NAMES:
        raise ValueError(
            f"kv_layout hint {kv_layout!r} is not a layout LMCache supports; "
            f"expected one of {', '.join(KV_LAYOUT_NAMES)}."
        )
    return kv_layout


def resolve_vllm_head_packing(layout_hints: LayoutHints) -> KVHeadPacking | None:
    """Validate the engine's ``head_packing`` hint.

    Args:
        layout_hints: Hints the engine passed at KV cache registration.

    Returns:
        The declared packing, or ``None`` when absent (``[K | V]`` rows).

    Raises:
        ValueError: For a packing LMCache does not know. Copying it as
            ``[K | V]`` rows would store bytes other engines misread.
    """
    head_packing = layout_hints.get("head_packing")
    if head_packing is not None and head_packing not in KV_HEAD_PACKINGS:
        raise ValueError(
            f"head_packing hint {head_packing!r} is not a packing LMCache "
            f"supports; expected one of {', '.join(KV_HEAD_PACKINGS)}."
        )
    return head_packing


def _is_blocked_indexer_plane(t: torch.Tensor) -> bool:
    """Whether a per-layer plane is the fp8 DSA indexer cache."""
    # Row: 128 fp8 values + one fp32 scale.
    return t.dtype == torch.uint8 and int(t.shape[-1]) == 132


class VLLM_Detector(EngineDetector):
    engine_type = EngineType.VLLM

    def discover(
        self,
        kv_caches: DiscoverableKVCache,
        layout_hints: LayoutHints,
    ) -> "tuple[Optional[lmcache_native.EngineKVFormat], DiscoverableKVCache]":
        kv_layout = resolve_vllm_kv_layout(layout_hints)
        head_packing = resolve_vllm_head_packing(layout_hints)
        is_hnd = kv_layout in ("HND", "BLHNC")

        # Fused K/V is the only rank-4 vLLM layout, so its raw rank
        # identifies it unambiguously (a 5-D split would collide with
        # flash-infer when num_heads == 2). The two middle axes are NH/BS
        # (HND) or BS/NH (NHD) -- indistinguishable from the shape alone, so the
        # resolved kv_layout decides. The tensor is kept raw: the trailing axis
        # is the per-head content size (2 * head_size, K/V packed). Blocks-first
        # views (BLHNC / BLNHC) have the same per-layer shape and differ only
        # in stride(0), which resolve_block_stride_and_log_layout reads.
        if (
            isinstance(kv_caches, list)
            and kv_caches
            and isinstance(kv_caches[0], torch.Tensor)
            and kv_caches[0].dim() == 4
        ):
            # vLLM >= 0.29 allocates the DSA indexer cache through the MLA
            # spec, so its plane carries a singleton head axis. Squeeze it so
            # the blocked page layout is addressed by its own format rather
            # than as fused K/V rows.
            head_axis = 1 if is_hnd else 2
            if int(kv_caches[0].shape[head_axis]) == 1 and _is_blocked_indexer_plane(
                kv_caches[0]
            ):
                return (
                    lmcache_native.EngineKVFormat.NL_X_NB_BSV_BSS,
                    [t.squeeze(head_axis) for t in kv_caches],
                )
            # Same shape as NL_X_NB_NH_BS_CS; only the declared packing says the
            # bytes inside each (block, head) region differ.
            if head_packing == "kt_v" and is_hnd:
                return lmcache_native.EngineKVFormat.NL_X_NB_NH_KT_V, kv_caches
            if head_packing is None:
                if is_hnd:
                    return lmcache_native.EngineKVFormat.NL_X_NB_NH_BS_CS, kv_caches
                return lmcache_native.EngineKVFormat.NL_X_NB_BS_NH_CS, kv_caches

        list_depth, tensor_ndim, first_tensor = measure_list_depth_until_tensor(
            kv_caches
        )

        # A declared packing that no format above matched would otherwise be
        # copied as [K | V] rows, which is the misread it exists to prevent.
        if head_packing is not None:
            raise ValueError(
                f"head_packing hint {head_packing!r} with kv_layout {kv_layout!r} "
                f"does not match a KV cache of shape {tuple(first_tensor.shape)}; "
                "it applies to HND fused K/V caches [NB, NH, BS, 2 * HS]."
            )

        if list_depth == 0:
            return lmcache_native.EngineKVFormat.NB_NL_TWO_BS_NH_HS, kv_caches
        # vLLM-RBLN: HND with a singleton between heads and block tokens that
        # its attention backend requires. Always HND, so the hint is not read.
        if (
            list_depth == 1
            and tensor_ndim == 6
            and first_tensor.shape[0] == 2
            and first_tensor.shape[3] == 1
        ):
            if first_tensor.shape[1] == 2:
                logger.warning(
                    "RBLN KV cache shape %s fits both the K/V-first and the "
                    "blocks-first layout (num_blocks == 2); assuming K/V-first.",
                    tuple(first_tensor.shape),
                )
            return lmcache_native.EngineKVFormat.NL_X_TWO_NB_NH_ONE_BS_HS, kv_caches
        # vLLM-RBLN's default attention kernels allocate the same layout
        # blocks-first. NB == 2 matches the branch above too, which keeps the
        # K/V-first reading and warns.
        if (
            list_depth == 1
            and tensor_ndim == 6
            and first_tensor.shape[1] == 2
            and first_tensor.shape[3] == 1
        ):
            return lmcache_native.EngineKVFormat.NL_X_NB_TWO_NH_ONE_BS_HS, kv_caches
        if list_depth == 1 and tensor_ndim == 5:
            if first_tensor.shape[0] == 2:  # K/V axis first
                if is_hnd:
                    return lmcache_native.EngineKVFormat.NL_X_TWO_NB_NH_BS_HS, kv_caches
                return lmcache_native.EngineKVFormat.NL_X_TWO_NB_BS_NH_HS, kv_caches
            if first_tensor.shape[1] == 2:  # num_blocks first
                if is_hnd:
                    return lmcache_native.EngineKVFormat.NL_X_NB_TWO_NH_BS_HS, kv_caches
                return lmcache_native.EngineKVFormat.NL_X_NB_TWO_BS_NH_HS, kv_caches
        if list_depth == 1 and tensor_ndim == 3:  # MLA (or DSA indexer cache)
            if _is_blocked_indexer_plane(first_tensor):
                return lmcache_native.EngineKVFormat.NL_X_NB_BSV_BSS, kv_caches
            return lmcache_native.EngineKVFormat.NL_X_NB_BS_HS, kv_caches
        if list_depth == 2 and tensor_ndim == 4:
            layer0_planes = kv_caches[0]
            single_head = all(int(t.shape[2]) == 1 for t in layer0_planes)
            widths = {int(t.shape[-1]) for t in layer0_planes}
            if single_head and (len(layer0_planes) in (1, 3) or len(widths) > 1):
                return (
                    lmcache_native.EngineKVFormat.NL_X_NP_X_NB_BS_ONE_HS,
                    kv_caches,
                )
            if len(layer0_planes) == 2:
                return (
                    lmcache_native.EngineKVFormat.NL_X_TWO_X_NB_BS_NH_HS,
                    kv_caches,
                )
        return None, kv_caches
