# SPDX-License-Identifier: Apache-2.0
"""Per-layer ``(K, V)`` pairs of separate 4-D paged tensors."""

# Each spec indexes ``kv_caches`` (Tensor | nested list/tuple) per its format,
# so the ``.shape`` / ``[...]`` access is well-defined though mypy cannot prove it.
# mypy: disable-error-code="union-attr"
# Standard
from typing import cast

# Third Party
import torch

# First Party
from lmcache.v1.common.kv_format.specs.base import KVFormatSpec
import lmcache.lmcache_native as lmcache_native


class NL_X_TWO_X_NB_BS_NH_HS_Spec(KVFormatSpec):
    engine_kv_format = lmcache_native.EngineKVFormat.NL_X_TWO_X_NB_BS_NH_HS
    attention_backends = ("vLLM-Ascend: per-layer (K, V) tuples",)
    is_layer_list = True
    is_kv_second_tuple = True
    # vLLM-Ascend interleaves K/V block by block; per-plane pointers keep
    # each plane's padded stride(0) addressable.
    supports_dim0_padding = True

    def num_layers(self) -> int:
        return len(self.kv_caches)

    def num_blocks(self) -> int:
        return self.kv_caches[0][0].shape[0]

    def block_size(self, layer_idx: int = 0) -> int:
        return self.kv_caches[layer_idx][0].shape[2 if self.is_hnd else 1]

    def page_buffer_size(self) -> int:
        return self.tokens_per_layer()

    def kv_size(self) -> int:
        # Each layer carries its own (K, V) pair -- two planes per layer.
        return 2

    def num_heads(self, layer_idx: int = 0) -> int:
        return self.kv_caches[layer_idx][0].shape[1 if self.is_hnd else 2]

    def hidden_dim(self, layer_idx: int = 0) -> int:
        return self.num_heads(layer_idx) * self.head_size(layer_idx)

    def head_size(self, layer_idx: int = 0) -> int:
        return self.kv_caches[layer_idx][0].shape[-1]

    def tokens_per_layer(self) -> int:
        return self.num_blocks() * self.block_size()

    def elements_per_layer(self) -> int:
        return self.kv_caches[0][0].numel() * 2

    def dtype(self, layer_idx: int = 0) -> torch.dtype:
        return self.kv_caches[layer_idx][0].dtype

    def data_ptrs(self, layer_indices: list[int]) -> list[int]:
        # Interleaved [K_i, V_i, ...] per layer -- the order the
        # multi_layer_kv_transfer kernel iterates planes.
        layers = cast(list[tuple[torch.Tensor, torch.Tensor]], self.kv_caches)
        ptrs: list[int] = []
        for i in layer_indices:
            ptrs.append(layers[i][0].data_ptr())  # K
            ptrs.append(layers[i][1].data_ptr())  # V
        return ptrs


class _NL_X_TWO_X_NB_NH_BS_HS_Spec(NL_X_TWO_X_NB_BS_NH_HS_Spec):
    """Separate K and V planes, each ``[NB, NH, BS, HS]``."""

    engine_kv_format = lmcache_native.EngineKVFormat.NL_X_TWO_X_NB_NH_BS_HS
    attention_backends = ("vLLM: per-layer HND (K, V) tuples",)
    is_hnd = True
    supports_dim0_padding = False
