# SPDX-License-Identifier: Apache-2.0
"""Blocked-scale pages: ``NL x [NB, BS, row]`` uint8, values then scales.

Logically identical to the per-layer MLA layout (one plane, ``num_heads ==
1``), which is what vLLM's ``get_kv_cache_shape`` reports and how the tensor
registers. The PHYSICAL page layout differs: per block, all tokens' values
first, then all tokens' scales — ``[BS x values][BS x scale]``. Records in
use: the DSA indexer k-cache (132-byte row: 128 fp8 values + a 4-byte fp32
scale; 68-byte for MXFP4) and the DeepSeek-V4 packed main KV (584-byte row:
576 value bytes + 8 scale bytes). The split comes from
``blocked_scale_geometry``. Only the transfer kernels care (they address
values and scales separately); every geometry accessor here matches the MLA
spec.
"""

# First Party
from lmcache.v1.common.kv_format.specs.nl_x_nb_bs_hs import (
    NL_X_NB_BS_HS_Spec,
)
import lmcache.lmcache_native as lmcache_native


class NL_X_NB_BSV_BSS_Spec(NL_X_NB_BS_HS_Spec):
    engine_kv_format = lmcache_native.EngineKVFormat.NL_X_NB_BSV_BSS
    attention_backends = ("vLLM MLA",)
    is_layer_list = True
    is_mla = True
    requires_blocked_scale_repacking = True
    supports_dim0_padding = True
