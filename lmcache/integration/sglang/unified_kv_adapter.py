# SPDX-License-Identifier: Apache-2.0
"""SGLang KV pool adapter for the unified LMCache connector."""

# Future
from __future__ import annotations

# Standard
from collections import defaultdict
from typing import Any, Optional

# Third Party
from sglang.srt.configs.model_config import AttentionArch, is_deepseek_v4
from sglang.srt.mem_cache.unified_cache.components import ComponentType
import torch

# First Party
from lmcache.integration.sglang.lmcache_mp_metadata import (
    SGLangKVComponentGroup,
)

_STATE_DTYPE_ROLES = {
    "conv": "mamba",
    "temporal": "ssm",
    "ple_short_conv": "ple.conv",
    "ple_ngram": "ple.ngram",
}


def _attention_cache_dtypes(
    pool: Any, tensors: tuple[torch.Tensor, ...], role: str
) -> tuple[tuple[str, tuple[torch.dtype, ...]], ...]:
    # Plain FP8 pools can expose raw byte views for indexing. Packed MLA and
    # scaled MHA carry additional data and cannot use the plain FP8 tag.
    pool_dtype = getattr(pool, "dtype", None)
    plain_fp8 = (
        pool_dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2)
        and getattr(pool, "store_dtype", None) == torch.uint8
        and not getattr(pool, "dsa_kv_cache_store_fp8", False)
    )
    if getattr(pool, "kv_buffer", None) is not None:
        mla_dtypes = tuple(
            pool_dtype if plain_fp8 and tensor.dtype == torch.uint8 else tensor.dtype
            for tensor in tensors
        )
        return ((role, mla_dtypes),)

    # vLLM describes K and V with one layer spec. SGLang allocates them
    # separately, so count the dtype only once when the two agree.
    scales = tensors[len(pool.k_buffer) + len(pool.v_buffer) :]
    keys = tuple(
        pool_dtype
        if plain_fp8 and not scales and tensor.dtype == torch.uint8
        else tensor.dtype
        for tensor in pool.k_buffer
    )
    values = tuple(
        pool_dtype
        if plain_fp8 and not scales and tensor.dtype == torch.uint8
        else tensor.dtype
        for tensor in pool.v_buffer
    )
    if values == keys:
        dtypes = [(role, keys)]
    else:
        dtypes = [(f"{role}.k", keys), (f"{role}.v", values)]
    if scales:
        dtypes.append((f"{role}.scale", tuple(tensor.dtype for tensor in scales)))
    return tuple(dtypes)


class SGLangUnifiedKVAdapter:
    """Map SGLang unified KV components to LMCache groups and block IDs."""

    def __init__(
        self,
        *,
        token_to_kv_pool_allocator: Any,
        req_to_token_pool: Any,
        tree_components: tuple[ComponentType, ...],
        mamba_component: Any,
        page_size: int,
        sliding_window_size: Optional[int],
    ) -> None:
        # check tree components
        if len(tree_components) <= 0:
            raise ValueError("tree_components must not be empty")
        if tree_components[0] is not ComponentType.FULL:
            raise ValueError("tree_components must start with FULL")
        if ComponentType.C128 in tree_components:
            raise NotImplementedError("C128 is not supported by LMCache")

        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.req_to_token_pool = req_to_token_pool
        self.tree_components = tree_components
        self.mamba_component = mamba_component
        self.page_size = page_size
        self.sliding_window_size = sliding_window_size

    def is_mla_enabled(self, model_config: Any) -> bool:
        """Return whether KV is TP-replicated for the MLA optimization."""
        return bool(
            model_config.attention_arch == AttentionArch.MLA
            or is_deepseek_v4(model_config.hf_config)
        )

    def reset_mamba_checkpoint_metadata(self, indices: torch.Tensor) -> None:
        """Reset ReplaySSM cursors that are not persisted by LMCache."""
        mamba_pool = self.req_to_token_pool.mamba_pool
        for name in (
            "replayssm_write_pos",
            "replayssm_cache_base",
            "replayssm_is_flush",
        ):
            value = getattr(mamba_pool, name, None)
            if value is not None:
                value[indices] = 0

    def resolve_registered_groups(self) -> list[SGLangKVComponentGroup]:
        """Map Unified tree components to LMCache engine KV groups."""
        kv_pool = self.token_to_kv_pool_allocator.get_kvcache()
        # Third Party
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DeepSeekV4TokenToKVPool,
        )

        if isinstance(kv_pool, DeepSeekV4TokenToKVPool):
            return self._resolve_dsv4_registered_groups(kv_pool)

        groups: list[SGLangKVComponentGroup] = []
        for component_type in self.tree_components:
            if component_type is ComponentType.FULL:
                component_pool = getattr(kv_pool, "full_kv_pool", kv_pool)
                tensors, tensor_rows_per_block = self._resolve_pool_tensors(
                    component_pool
                )
                attention_dtypes = _attention_cache_dtypes(
                    component_pool, tensors, "attention"
                )
                dsa_tensors, dsa_rows_per_block = self._resolve_dsa_indexer_tensors(
                    component_pool
                )
                if dsa_tensors:
                    tensors = (*tensors, *dsa_tensors)
                    tensor_rows_per_block += dsa_rows_per_block
                qsa_tensors, qsa_rows_per_block = self._resolve_qsa_indexer_tensors(
                    kv_pool,
                    expected_token_rows=tensors[0].shape[0],
                )
                if qsa_tensors:
                    tensors = (*tensors, *qsa_tensors)
                    tensor_rows_per_block += qsa_rows_per_block
                groups.append(
                    SGLangKVComponentGroup(
                        name=component_type.name.lower(),
                        kv_tensors=tensors,
                        sliding_window_size=-1,
                        tokens_per_block=self.page_size,
                        slots_per_block=self.page_size,
                        tensor_rows_per_block=tensor_rows_per_block,
                        recurrent_state=False,
                        cache_dtypes=(
                            *attention_dtypes,
                            (
                                "indexer",
                                tuple(
                                    tensor.dtype
                                    for tensor in (*dsa_tensors, *qsa_tensors)
                                ),
                            ),
                        ),
                    )
                )
            elif component_type is ComponentType.SWA:
                component_pool = getattr(kv_pool, "swa_kv_pool", None)
                if component_pool is None:
                    raise NotImplementedError(
                        f"SWA component requires an SWA KV sub-pool, got "
                        f"{type(kv_pool).__name__}"
                    )
                tensors, tensor_rows_per_block = self._resolve_pool_tensors(
                    component_pool
                )
                groups.append(
                    SGLangKVComponentGroup(
                        name=component_type.name.lower(),
                        kv_tensors=tensors,
                        sliding_window_size=self.aligned_swa_window_size(),
                        tokens_per_block=self.page_size,
                        slots_per_block=self.page_size,
                        tensor_rows_per_block=tensor_rows_per_block,
                        recurrent_state=False,
                        cache_dtypes=_attention_cache_dtypes(
                            component_pool, tensors, "swa"
                        ),
                    )
                )
            elif component_type is ComponentType.MAMBA:
                mamba_pool = self.req_to_token_pool.mamba_pool
                checkpoint_grid = self.mamba_component.mamba_checkpoint_grid
                tensors, cache_dtypes = self._resolve_mamba_pool_tensors(mamba_pool)
                groups.append(
                    SGLangKVComponentGroup(
                        name=component_type.name.lower(),
                        kv_tensors=tuple(
                            tensor.view(tensor.shape[0], 1, -1) for tensor in tensors
                        ),
                        sliding_window_size=checkpoint_grid,
                        tokens_per_block=checkpoint_grid,
                        slots_per_block=1,
                        recurrent_state=True,
                        cache_dtypes=cache_dtypes,
                    )
                )
            else:
                raise AssertionError(f"Unexpected LMCache component {component_type}")
        return groups

    def aligned_swa_window_size(self) -> int:
        assert self.sliding_window_size is not None
        return (
            (self.sliding_window_size + self.page_size - 1)
            // self.page_size
            * self.page_size
        )

    def device_indices_by_group(
        self,
        full_indices: torch.Tensor,
        *,
        mamba_value: Optional[torch.Tensor] = None,
        mamba_transfer_tokens: Optional[int] = None,
    ) -> list[torch.Tensor]:
        """Translate tree FULL ids into each component's physical address space."""
        allocator = self.token_to_kv_pool_allocator
        result: list[torch.Tensor] = []
        for component_type in self.tree_components:
            if component_type is ComponentType.FULL:
                result.append(allocator.translate_kv_indices_for_transfer(full_indices))
            elif component_type is ComponentType.SWA:
                result.append(allocator.translate_loc_from_full_to_swa(full_indices))
            elif component_type is ComponentType.MAMBA:
                checkpoint_grid = self.mamba_component.mamba_checkpoint_grid
                logical_tokens = (
                    len(full_indices)
                    if mamba_transfer_tokens is None
                    else mamba_transfer_tokens
                )
                if logical_tokens % checkpoint_grid:
                    raise ValueError(
                        "LMCache Mamba transfer range must align to checkpoint "
                        f"grid {checkpoint_grid}, got {logical_tokens} tokens"
                    )
                checkpoint_slots = torch.zeros(
                    logical_tokens // checkpoint_grid,
                    dtype=torch.int64,
                    device=full_indices.device,
                )
                if mamba_value is not None and checkpoint_slots.numel():
                    physical = self.req_to_token_pool.translate_mamba_indices(
                        mamba_value.view(-1)
                    )
                    if physical.numel() != 1:
                        raise ValueError(
                            "LMCache Mamba transfer expects exactly one state slot"
                        )
                    checkpoint_slots[-1] = physical[0]
                result.append(checkpoint_slots)
            else:
                raise AssertionError(f"Unexpected LMCache component {component_type}")
        return result

    def _resolve_pool_tensors(
        self, kv_pool: Any
    ) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
        # Page-interleaved sharded pools stripe logical pages across ranks, so
        # one rank's local tensor cannot be addressed by logical FULL page IDs.
        shard_size = getattr(kv_pool, "shard_size", None)
        if shard_size is not None and shard_size > 1:
            raise NotImplementedError(
                "LMCache MP does not support page-interleaved sharded SGLang KV pools"
            )

        kv_buffer = getattr(kv_pool, "kv_buffer", None)
        if kv_buffer is not None:
            if getattr(kv_pool, "kv_scale_buffer", None) is not None:
                raise NotImplementedError(
                    "LMCache MP does not yet support scaled MLA pool "
                    f"{type(kv_pool).__name__}"
                )
            if not kv_buffer:
                raise NotImplementedError("LMCache cannot register an empty MLA pool")
            tensors = tuple(
                tensor
                for tensor in kv_buffer
                if tensor.numel() > 0 or not getattr(kv_pool, "use_dsa", False)
            )
            if not tensors:
                raise NotImplementedError("DSA pool has no locally owned KV buffers")
            return tensors, (self.page_size,) * len(tensors)

        k_buffer = getattr(kv_pool, "k_buffer", None)
        v_buffer = getattr(kv_pool, "v_buffer", None)
        if not k_buffer or not v_buffer or len(k_buffer) != len(v_buffer):
            raise NotImplementedError(
                f"Unsupported SGLang KV pool for LMCache MP: {type(kv_pool).__name__}"
            )
        if getattr(kv_pool, "kv_cache_layout", "nhd") != "nhd":
            raise NotImplementedError(
                "LMCacheUnifiedRadixCache currently supports NHD MHA pools only"
            )
        tensors = tuple([*k_buffer, *v_buffer])
        rows_per_block = (self.page_size,) * len(tensors)
        scale_tensors, scale_rows_per_block = self._resolve_mha_scale_tensors(
            kv_pool,
            num_layers=len(k_buffer),
            expected_token_rows=k_buffer[0].shape[0],
        )
        if scale_tensors:
            tensors = (*tensors, *scale_tensors)
            rows_per_block += scale_rows_per_block
        return tensors, rows_per_block

    def _fold_mha_scale_buffer(
        self,
        tensor: torch.Tensor,
        *,
        expected_num_blocks: int,
    ) -> torch.Tensor:
        """Expose one contiguous MHA scale buffer as page-native 2-D uint8 bytes."""
        # Folding per-page scales into [pages, page_bytes] uint8 avoids CUDA
        # 2-byte transfer-unit crashes on odd per-head scale widths (e.g.
        # head_dim=96/160 MXFP8) and keeps UE8M0 (float8_e8m0fnu) scales opaque
        # to LMCache dtype tables without copying.
        folded = tensor.view(torch.uint8).reshape(expected_num_blocks, -1)
        if folded.shape[1] == 0 or folded.shape[1] % 2 != 0:
            raise NotImplementedError(
                "LMCache MP requires even, non-empty per-page MHA scale byte "
                f"widths, got {folded.shape[1]} bytes from shape "
                f"{tuple(tensor.shape)} ({tensor.dtype})"
            )
        return folded

    def _resolve_mha_scale_tensors(
        self,
        kv_pool: Any,
        *,
        num_layers: int,
        expected_token_rows: int,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
        """Return page-native uint8 scale tensors for a quantized NHD MHA pool."""
        k_scales = getattr(kv_pool, "k_scale_buffer", None)
        v_scales = getattr(kv_pool, "v_scale_buffer", None)
        native_k_scales = getattr(kv_pool, "native_k_scale_buffer", None)
        native_v_scales = getattr(kv_pool, "native_v_scale_buffer", None)

        if (k_scales is None) != (v_scales is None):
            raise NotImplementedError(
                f"MHA KV pool {type(kv_pool).__name__} must provide "
                "k_scale_buffer and v_scale_buffer together"
            )
        if (native_k_scales is None) != (native_v_scales is None):
            raise NotImplementedError(
                f"MHA KV pool {type(kv_pool).__name__} must provide "
                "native_k_scale_buffer and native_v_scale_buffer together"
            )
        if k_scales is None and native_k_scales is None:
            return (), ()

        if self.page_size <= 0 or expected_token_rows % self.page_size != 0:
            raise ValueError(
                "Scaled MHA KV pool rows must be page-aligned, got "
                f"rows={expected_token_rows}, page_size={self.page_size}"
            )
        expected_num_blocks = expected_token_rows // self.page_size

        tensors: list[torch.Tensor] = []

        if k_scales is not None and v_scales is not None:
            if len(k_scales) != num_layers or len(v_scales) != num_layers:
                raise ValueError(
                    f"MHA KV scale buffers must match layer count {num_layers}, "
                    f"got k={len(k_scales)}, v={len(v_scales)}"
                )
            linear_pair = (*k_scales, *v_scales)
            if any(not tensor.is_contiguous() for tensor in linear_pair):
                raise NotImplementedError(
                    "LMCache MP requires contiguous MHA KV scale buffers"
                )
            if getattr(kv_pool, "mxfp8_sf_interleaved", False):
                # Interleaved MXFP8 swizzles scale factors strictly within each
                # page in 5-D [pages, heads, 32, page_size // 32, sf_dim] order,
                # so dim 0 addresses complete pages 1:1 with FULL blocks.
                if any(
                    tensor.dim() != 5 or tensor.shape[0] != expected_num_blocks
                    for tensor in linear_pair
                ):
                    shapes = [tuple(tensor.shape) for tensor in linear_pair]
                    raise NotImplementedError(
                        "LMCache MP expects 5-D page-native interleaved MXFP8 "
                        f"scale buffers with {expected_num_blocks} pages, "
                        f"got {shapes}"
                    )
            else:
                if any(
                    tensor.dim() not in (2, 3) or tensor.shape[0] != expected_token_rows
                    for tensor in linear_pair
                ):
                    shapes = [tuple(tensor.shape) for tensor in linear_pair]
                    raise NotImplementedError(
                        "LMCache MP expects 2-D or 3-D token-row MHA scale "
                        f"buffers with {expected_token_rows} rows, got {shapes}"
                    )
            tensors.extend(
                self._fold_mha_scale_buffer(
                    tensor, expected_num_blocks=expected_num_blocks
                )
                for tensor in linear_pair
            )

        if native_k_scales is not None and native_v_scales is not None:
            if len(native_k_scales) != num_layers or len(native_v_scales) != num_layers:
                raise ValueError(
                    "Native FP4 KV scale buffers must match layer count "
                    f"{num_layers}, got k={len(native_k_scales)}, "
                    f"v={len(native_v_scales)}"
                )
            native_pair = (*native_k_scales, *native_v_scales)
            if any(not tensor.is_contiguous() for tensor in native_pair):
                raise NotImplementedError(
                    "LMCache MP requires contiguous native FP4 KV scale buffers"
                )
            # Native NVFP4 stores [pages, heads, page_size, scale_dim] with
            # V-scale 4-token interleave confined inside each page.
            if any(
                tensor.dim() != 4 or tensor.shape[0] != expected_num_blocks
                for tensor in native_pair
            ):
                shapes = [tuple(tensor.shape) for tensor in native_pair]
                raise NotImplementedError(
                    "LMCache MP expects 4-D page-native FP4 scale buffers with "
                    f"{expected_num_blocks} pages, got {shapes}"
                )
            tensors.extend(
                self._fold_mha_scale_buffer(
                    tensor, expected_num_blocks=expected_num_blocks
                )
                for tensor in native_pair
            )

        return tuple(tensors), (1,) * len(tensors)

    def _resolve_qsa_indexer_tensors(
        self,
        kv_pool: Any,
        *,
        expected_token_rows: int,
    ) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
        """Return QSA compressed-K indexer tensors that share FULL block IDs."""
        buffers = getattr(kv_pool, "qsa_compressed_k_buffer_pool", None)
        if buffers is None:
            return (), ()
        if not buffers:
            raise NotImplementedError(
                f"QSA pool {type(kv_pool).__name__} has no compressed indexer buffers"
            )
        compress_ratio = getattr(kv_pool, "qsa_compress_ratio", None)
        if (
            compress_ratio is None
            or int(compress_ratio) <= 0
            or self.page_size <= 0
            or self.page_size % int(compress_ratio) != 0
        ):
            raise ValueError(
                "QSA compressed indexer requires page_size to be a positive "
                f"multiple of qsa_compress_ratio, got page_size={self.page_size}, "
                f"qsa_compress_ratio={compress_ratio}"
            )
        rows_per_block = self.page_size // int(compress_ratio)
        compressed_page_size = getattr(kv_pool, "qsa_compressed_page_size", None)
        if (
            compressed_page_size is not None
            and int(compressed_page_size) != rows_per_block
        ):
            raise ValueError(
                "QSA qsa_compressed_page_size does not match "
                f"page_size // qsa_compress_ratio: {compressed_page_size} != "
                f"{rows_per_block}"
            )
        if expected_token_rows % self.page_size != 0:
            raise ValueError(
                "QSA FULL pool rows must be page-aligned, got "
                f"rows={expected_token_rows}, page_size={self.page_size}"
            )
        expected_rows = (expected_token_rows // self.page_size) * rows_per_block
        tensors = tuple(buffers)
        if any(tensor.dim() != 3 for tensor in tensors):
            shapes = [tuple(tensor.shape) for tensor in tensors]
            raise NotImplementedError(
                f"LMCache MP expects 3-D QSA compressed indexer buffers, got {shapes}"
            )
        if any(not tensor.is_contiguous() for tensor in tensors):
            raise NotImplementedError(
                "LMCache MP requires contiguous QSA compressed indexer buffers"
            )
        if any(tensor.shape[0] != expected_rows for tensor in tensors):
            shapes = [tuple(tensor.shape) for tensor in tensors]
            raise ValueError(
                "QSA compressed indexer capacity does not match FULL block "
                f"count: expected {expected_rows} rows, got {shapes}"
            )
        return tensors, (rows_per_block,) * len(tensors)

    def _resolve_dsa_indexer_tensors(
        self, kv_pool: Any
    ) -> tuple[tuple[torch.Tensor, ...], tuple[int, ...]]:
        """Return page-native DSA indexers that share FULL block IDs."""
        if not getattr(kv_pool, "use_dsa", False):
            return (), ()
        buffers = getattr(kv_pool, "index_k_with_scale_buffer", None)
        if buffers is None:
            raise NotImplementedError(
                f"DSA pool {type(kv_pool).__name__} has no indexer buffers"
            )
        tensors = tuple(tensor for tensor in buffers if tensor.numel() > 0)
        if not tensors:
            raise NotImplementedError("DSA pool has no locally owned indexer buffers")
        if any(tensor.dim() != 2 for tensor in tensors):
            shapes = [tuple(tensor.shape) for tensor in tensors]
            raise NotImplementedError(
                f"LMCache MP expects page-native 2-D DSA indexer buffers, got {shapes}"
            )
        return tensors, (1,) * len(tensors)

    def _validate_page_native_tensors(
        self, pool_name: str, tensors: tuple[torch.Tensor, ...]
    ) -> tuple[torch.Tensor, ...]:
        """Validate tensors whose leading row is one complete SGLang page."""
        if not tensors:
            return tensors
        shapes = [tuple(tensor.shape) for tensor in tensors]
        if any(tensor.dim() != 2 for tensor in tensors):
            raise NotImplementedError(
                f"LMCache MP expects 2-D page-native {pool_name} buffers, got {shapes}"
            )
        if any(not tensor.is_contiguous() for tensor in tensors):
            raise NotImplementedError(
                f"LMCache MP requires contiguous page-native {pool_name} buffers"
            )
        block_counts = {tensor.shape[0] for tensor in tensors}
        if len(block_counts) != 1:
            raise ValueError(
                f"DeepSeek V4 {pool_name} buffers expose different page counts: "
                f"{sorted(block_counts)}"
            )
        return tensors

    def _resolve_dsv4_full_page_tensors(
        self, kv_pool: Any
    ) -> tuple[
        tuple[torch.Tensor, ...], tuple[tuple[str, tuple[torch.dtype, ...]], ...]
    ]:
        """Resolve DS V4-family sidecars that share FULL block IDs."""
        if getattr(kv_pool, "_unified_kv", False):
            raise NotImplementedError(
                "LMCache DeepSeek V4 does not yet support ROCm unified_kv_triton; "
                "its request-scoped SWA ring has no content-stable block-id space"
            )

        full_size = kv_pool.full_size
        if full_size is None or full_size % self.page_size != 0:
            raise ValueError(
                "DeepSeek V4 requires a page-aligned FULL pool size, got "
                f"full_size={full_size}, page_size={self.page_size}"
            )
        full_block_count = full_size // self.page_size + 1

        tensors: list[torch.Tensor] = []
        dtypes: dict[str, list[torch.dtype]] = defaultdict(list)
        # Preserve V4's existing wire order, then append V4.1 source pools.
        for ratio in (4, 128, 1, 2):
            compressed_pool = kv_pool.kv_pools.get(ratio)
            if compressed_pool is not None:
                if ratio == 4 and hasattr(
                    compressed_pool, "full_to_hisparse_device_index_mapping"
                ):
                    raise NotImplementedError(
                        "LMCache DeepSeek V4 does not yet support HiSparse C4 remapping"
                    )
                for tensor in compressed_pool.kv_buffer:
                    if tensor.numel() > 0:
                        dtypes["attention"].append(tensor.dtype)
                        tensors.append(
                            self._fold_dsv4_full_page_rows(
                                f"C{ratio}",
                                tensor,
                                rows_per_full_block=1,
                                full_block_count=full_block_count,
                            )
                        )

            indexer_pool = kv_pool.index_pools.get(ratio)
            if indexer_pool is None:
                continue
            slots_per_full_block = self.page_size // ratio
            if slots_per_full_block % indexer_pool.page_size:
                raise ValueError(
                    f"DeepSeek V4 C{ratio} index pages of "
                    f"{indexer_pool.page_size} slots do not tile a FULL page "
                    f"of {slots_per_full_block} slots"
                )
            rows_per_full_block = slots_per_full_block // indexer_pool.page_size
            for tensor in indexer_pool.contiguous_page_row_buffers():
                if tensor.numel() > 0:
                    dtypes["indexer"].append(tensor.dtype)
                    tensors.append(
                        self._fold_dsv4_full_page_rows(
                            f"C{ratio} indexer",
                            tensor,
                            rows_per_full_block=rows_per_full_block,
                            full_block_count=full_block_count,
                        )
                    )

        resolved = self._validate_page_native_tensors("FULL sidecar", tuple(tensors))
        if not resolved:
            raise NotImplementedError(
                "DeepSeek V4 pool has no locally owned compressed/indexer buffers"
            )
        return resolved, tuple((role, tuple(codes)) for role, codes in dtypes.items())

    def _fold_dsv4_full_page_rows(
        self,
        pool_name: str,
        tensor: torch.Tensor,
        *,
        rows_per_full_block: int,
        full_block_count: int,
    ) -> torch.Tensor:
        """Expose physical sidecar rows in the logical FULL-page address space."""
        if tensor.dim() != 2 or not tensor.is_contiguous():
            raise NotImplementedError(
                f"LMCache MP requires a contiguous 2-D {pool_name} buffer, got "
                f"shape={tuple(tensor.shape)}, contiguous={tensor.is_contiguous()}"
            )
        if rows_per_full_block <= 0:
            raise ValueError(
                f"DeepSeek V4 {pool_name} has invalid rows per FULL block: "
                f"{rows_per_full_block}"
            )
        required_rows = full_block_count * rows_per_full_block
        if tensor.shape[0] < required_rows:
            raise ValueError(
                f"DeepSeek V4 {pool_name} buffer is shorter than the logical FULL "
                f"block space: rows={tensor.shape[0]}, required={required_rows}"
            )
        return tensor[:required_rows].view(torch.uint8).reshape(full_block_count, -1)

    def _resolve_dsv4_swa_page_tensors(self, kv_pool) -> tuple[torch.Tensor, ...]:
        """Resolve DS V4 SWA KV and C4 state with shared SWA block IDs."""
        swa_pool = getattr(kv_pool, "swa_kv_pool", None)
        if swa_pool is None:
            raise NotImplementedError(
                "LMCache DeepSeek V4 requires the standard page-addressed SWA pool"
            )

        swa_tensors = tuple(
            tensor
            for tensor in getattr(swa_pool, "kv_buffer", ())
            if tensor.numel() > 0
        )
        resolved_swa = self._validate_page_native_tensors("SWA", swa_tensors)
        if not resolved_swa:
            raise NotImplementedError(
                "DeepSeek V4 pool has no locally owned SWA buffers"
            )
        swa_page_count = resolved_swa[0].shape[0]
        tensors: list[torch.Tensor] = list(resolved_swa)
        for state_pools in (
            getattr(kv_pool, "compress_state_pools", ()),
            getattr(kv_pool, "indexer_compress_state_pools", ()),
        ):
            for state_pool in state_pools:
                if state_pool is None or state_pool.ratio != 4:
                    continue
                state = state_pool.kv_score_buffer.kv_score
                if not state.is_contiguous():
                    raise NotImplementedError(
                        "LMCache DeepSeek V4 requires contiguous C4 state buffers"
                    )
                ring_size = int(state_pool.ring_size)
                if ring_size <= 0:
                    raise ValueError(
                        f"DeepSeek V4 C4 state has invalid ring size {ring_size}"
                    )
                usable_rows = state.shape[0] // ring_size * ring_size
                state_bytes = state.view(torch.uint8).reshape(state.shape[0], -1)
                state_pages = state_bytes[:usable_rows].reshape(
                    usable_rows // ring_size, -1
                )
                if state_pages.shape[0] < swa_page_count:
                    raise ValueError(
                        "DeepSeek V4 C4 state exposes fewer pages than its SWA "
                        f"pool: {state_pages.shape[0]} < {swa_page_count}"
                    )
                tensors.append(state_pages[:swa_page_count])

        resolved = self._validate_page_native_tensors("SWA/state", tuple(tensors))
        if not resolved:
            raise NotImplementedError(
                "DeepSeek V4 pool has no locally owned SWA/state buffers"
            )
        return resolved

    def _resolve_dsv4_registered_groups(self, kv_pool) -> list[SGLangKVComponentGroup]:
        if tuple(self.tree_components) != (ComponentType.FULL, ComponentType.SWA):
            names = [component.name for component in self.tree_components]
            raise NotImplementedError(
                f"LMCache DeepSeek V4 expects FULL/SWA tree components, got {names}"
            )

        full_tensors, full_dtypes = self._resolve_dsv4_full_page_tensors(kv_pool)
        swa_tensors = self._resolve_dsv4_swa_page_tensors(kv_pool)
        return [
            SGLangKVComponentGroup(
                name="full",
                kv_tensors=full_tensors,
                sliding_window_size=-1,
                tokens_per_block=self.page_size,
                slots_per_block=self.page_size,
                tensor_rows_per_block=(1,) * len(full_tensors),
                cache_dtypes=full_dtypes,
            ),
            SGLangKVComponentGroup(
                name="swa",
                kv_tensors=swa_tensors,
                sliding_window_size=self.aligned_swa_window_size(),
                tokens_per_block=self.page_size,
                slots_per_block=self.page_size,
                tensor_rows_per_block=(1,) * len(swa_tensors),
            ),
        ]

    def _resolve_mamba_pool_tensors(
        self, mamba_pool: Any
    ) -> tuple[
        tuple[torch.Tensor, ...], tuple[tuple[str, tuple[torch.dtype, ...]], ...]
    ]:
        """Expose Mamba state as zero-copy LMCache tensors."""
        unified_buffer = getattr(mamba_pool, "_unified_buffer", None)
        sub_pool_name = getattr(mamba_pool, "_sub_pool_name", None)
        if unified_buffer is not None and sub_pool_name is not None:
            if unified_buffer.anchor_bytes(sub_pool_name) != 0:
                raise NotImplementedError(
                    "LMCache requires the unified Mamba pool to start at its "
                    "backing buffer base"
                )
            spec = unified_buffer.mamba_spec(sub_pool_name)
            entry_bytes = spec.entry_bytes()
            num_slots = mamba_pool._max_size + 1
            raw = unified_buffer._raw[: num_slots * entry_bytes]
            # The slot tensor is a byte view of typed recurrent state.
            dtypes = [("mamba", (spec.conv_dtype,) * len(spec.conv_state_shapes))]
            if all(spec.temporal_state_shape):
                dtypes.append(("ssm", (spec.temporal_dtype,)))
            dtypes.extend(
                (_STATE_DTYPE_ROLES.get(part.name, f"mamba.{part.name}"), (part.dtype,))
                for part in spec.extra_parts
            )
            return (raw.view(num_slots, 1, entry_bytes),), tuple(dtypes)

        tensors: list[torch.Tensor] = []
        state_dtypes: dict[str, list[torch.dtype]] = defaultdict(list)
        for (
            field,
            layer_tensor,
            _slice_axis,
            layer_id,
        ) in mamba_pool._iter_transfer_state_entries():
            # SGLang always exposes these tensors as [slot, ...]. slice_axis
            # describes TP slicing within one slot and does not affect LMCache's
            # same-TP full-slot store/retrieve layout.
            if not layer_tensor.is_contiguous():
                raise NotImplementedError(
                    f"LMCache MP requires contiguous {field} state for "
                    f"Mamba layer {layer_id}"
                )
            tensors.append(layer_tensor)
            role = _STATE_DTYPE_ROLES.get(field, f"mamba.{field}")
            state_dtypes[role].append(layer_tensor.dtype)
        return tuple(tensors), tuple(
            (role, tuple(dtypes)) for role, dtypes in state_dtypes.items()
        )
