# SPDX-License-Identifier: Apache-2.0
"""vLLM CPU attention KV cache: ``NL x [NB, NH, BS, CS]``, K transposed.

Registered with the same shape as :mod:`nl_x_nb_nh_bs_cs` (HND, K/V fused in
the content axis, ``CS == 2 * head_size``), which the shape alone cannot tell
apart, so the engine declares it with the ``head_packing="kt_v"`` layout hint.
The PHYSICAL layout of each (block, head) region differs (vLLM's CPU
``reshape_and_cache``, ISA ``vec`` / ``vec16``): K transposed
(``[head_size, block_size]``) then V (``[block_size, head_size]``), not
``block_size`` rows of ``[K | V]``. Only the transfer path cares; every
geometry accessor here matches the fused-K/V HND spec.
"""

# First Party
from lmcache.v1.common.kv_format.specs.nl_x_nb_nh_bs_cs import (
    NL_X_NB_NH_BS_CS_Spec,
)
import lmcache.lmcache_native as lmcache_native


class NL_X_NB_NH_KT_V_Spec(NL_X_NB_NH_BS_CS_Spec):
    engine_kv_format = lmcache_native.EngineKVFormat.NL_X_NB_NH_KT_V
    attention_backends = ("vLLM CPU attention (vec / vec16)",)
    is_layer_list = True
    is_hnd = True
    is_fused_packed = True
    is_k_transposed = True
    # vLLM's CPU caches are not padded views; not verified with padding.
    supports_dim0_padding = False
