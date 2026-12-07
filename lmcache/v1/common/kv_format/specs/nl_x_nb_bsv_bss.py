# SPDX-License-Identifier: Apache-2.0
"""Blocked-scale pages: ``NL x [NB, BS, row]`` uint8, values then scales.

Logically identical to the per-layer MLA layout (one plane, ``num_heads ==
1``), which is what vLLM's ``get_kv_cache_shape`` reports and how the tensor
registers. The physical page differs: per block, all values, then all
scales. Rows: 132 (indexer, 128 + 4), 68 (MXFP4 indexer) and 584 (DeepSeek-V4
main KV, 576 + 8); see ``blocked_scale_geometry``. Only the transfer kernels
care; every geometry accessor matches the MLA spec.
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
