Hybrid Attention Models
=======================

Some models interleave more than one attention type across their layers — most
commonly **sliding-window attention** on most layers and **full attention** on a
few. vLLM serves these with its *hybrid KV cache manager*, which splits the
model's layers into multiple **KV cache groups** (one per attention behavior).

The LMCache multiprocess connector (``LMCacheMPConnector``) supports these
hybrid models: it stores and retrieves the KV cache for every group, so prefix
caching and KV reuse work the same way they do for plain models.

.. contents::
   :local:
   :depth: 2

Validated hybrid models
-----------------------

Recipe pages for the validated hybrid-attention architectures:

.. list-table::
   :header-rows: 1
   :widths: 34 34 32

   * - Model
     - Attention layout
     - Recipe
   * - Gemma 3
     - Sliding-window + full
     - :doc:`/recipes/gemma3`
   * - Gemma 4
     - Sliding-window + full
     - :doc:`/recipes/gemma4`
   * - gpt-oss
     - Sliding-window + full
     - :doc:`/recipes/gpt_oss`
   * - Qwen3.5 / Qwen3.6 / Qwen3.8 series
     - Mamba / GDN + full
     - :doc:`/recipes/qwen3_5`
   * - Qwen3.8-Flash-Next
     - GDN linear-attention + QSA sparse full (scratch ring)
     - :doc:`/recipes/qwen3_8_flash_next`
   * - Qwen4-35B-A3B
     - GDN linear-attention + QSA sparse full
     - :doc:`/recipes/qwen4_35b_a3b`
   * - Kimi-Linear
     - KDA linear-attention + MLA full
     - :doc:`/recipes/kimi_linear`
   * - Kimi K3
     - KDA linear-attention + MLA full
     - :doc:`/recipes/kimi_k3`
   * - DeepSeek-V4-Flash
     - Sparse-MLA (multiple KV groups)
     - :doc:`/recipes/deepseek_v4_flash`
   * - DeepSeek-V4.1-Flash
     - Sparse-MLA + per-layer sliding window (9 KV groups, scratch ring)
     - :doc:`/recipes/deepseek_v41_flash`
   * - GLM 5.1/5.2
     - Dynamic Sparse Attention (multiple KV groups)
     - :doc:`/recipes/glm5_2`
   * - GLM-5.3
     - Dynamic Sparse Attention (single KV group)
     - :doc:`/recipes/glm5_3`
   * - GLM-5.3-Flash
     - KDA linear-attention + NoPE sparse MLA (kpool-tail scratch group)
     - :doc:`/recipes/glm5_3_flash`
   * - GLM-5.4
     - Loop Transformer, DSA sparse MLA + sliding-window MLA
     - :doc:`/recipes/glm5_4`
   * - MiniMax-M3
     - Sparse attention + lightning indexer (mixed KV formats in one group)
     - :doc:`/recipes/minimax_m3`
   * - Inkling 2
     - Short convolution + sliding-window + full (DSpark drafter layers)
     - :doc:`/recipes/inkling2`
   * - Step-5-Preview
     - Sliding-window + sparse GQA with per-region summaries (tail ring)
     - :doc:`/recipes/step5_preview`

.. toctree::
   :hidden:
   :maxdepth: 1

   /recipes/gemma3
   /recipes/gemma4
   /recipes/gpt_oss
   /recipes/qwen3_5
   /recipes/qwen3_8_flash_next
   /recipes/qwen4_35b_a3b
   /recipes/kimi_linear
   /recipes/kimi_k3
   /recipes/deepseek_v4_flash
   /recipes/deepseek_v41_flash
   /recipes/glm5_2
   /recipes/glm5_3
   /recipes/glm5_3_flash
   /recipes/glm5_4
   /recipes/minimax_m3
   /recipes/inkling2
   /recipes/step5_preview

What Works
----------

Models whose layers all use **standard paged attention** — including hybrids
that mix sliding-window and full attention — are supported with no special
configuration. Examples:

.. list-table::
   :header-rows: 1
   :widths: 35 30 35

   * - Model family
     - Attention layout
     - Status
   * - Gemma 2 / Gemma 3
     - Interleaved sliding-window + full
     - Supported
   * - gpt-oss
     - Interleaved sliding-window + full
     - Supported
   * - Qwen3.5 (and other Gated-DeltaNet hybrids)
     - Interleaved Mamba/GDN + full
     - Supported (see below)
   * - Llama, Qwen2/Qwen3 (dense), Mistral, …
     - Single attention type
     - Supported

Just point vLLM at the LMCache server as usual (see :doc:`/getting_started/quickstart`); LMCache
detects the model's KV cache groups automatically at registration time.

Per-request scratch groups are excluded from caching, including on older vLLM
forks that mark them with ``participates_in_prefix_caching=False`` instead of
``prefix_cacheable=False``.

.. note::

   Because ``LMCacheMPConnector`` advertises hybrid support to vLLM, vLLM keeps
   its hybrid KV cache manager **enabled** for these models (it does not fall
   back to a single unified group). You do not need
   ``--no-disable-hybrid-kv-cache-manager`` or any related flag.

Object-group separation
-----------------------

At KV-cache registration LMCache can bucket a hybrid model's layers into
**object groups** — the unit it stores and retrieves as one object. By default,
each distinct cross-chunk attention window becomes its own object group:
full-attention layers form one group, and each sliding-window size (mamba / GDN
included) forms another. Pass ``--no-separate-object-groups`` to make every
layer share a single full-attention object group.

.. code-block:: bash

   # default: one object group per attention window
   lmcache server --chunk-size 256 --l1-size-gb 100

   # explicitly disable object-group separation
   lmcache server --chunk-size 256 --l1-size-gb 100 --no-separate-object-groups

For a non-hybrid model (a single attention behavior) the setting makes no
difference — every layer resolves to one object group either way. For a
**Mamba / linear-attention hybrid it is required** (see below): it gives the
linear-attention layers their own cache objects so their recurrent state is
stored and loaded independently of the full-attention layers.

Mamba / Linear-Attention Hybrids
--------------------------------

Models that interleave **Mamba / Gated-DeltaNet (GDN) linear-attention layers**
with full attention — the Qwen3.5, Qwen3.6 and Qwen3.8 series
(``Qwen/Qwen3.5-0.8B``, ``Qwen/Qwen3.6-27B``, ``Qwen/Qwen3.8-27B``, …),
Qwen3-Next, Kimi-Linear
(``moonshotai/Kimi-Linear-48B-A3B-Instruct``), Kimi K3
(``moonshotai/Kimi-K3``), GLM-5.3-Flash (``zai-org/GLM-5.3-Flash``), and other
GDN hybrids — are supported.
Unlike a paged key/value cache, their linear-attention layers keep a recurrent
**state cache** (a convolution + SSM state). LMCache reinterprets that state as
an opaque page at registration time, so prefix caching and KV reuse work end to
end without any model-specific transfer code.

This section is the **general procedure for any such model**; the settings
are identical across models.

.. _mamba-block-size:

Unified block size and chunk size
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For a Mamba / GDN hybrid, vLLM forces **one** block size ``N`` across all KV
cache groups, chosen large enough that an attention page is at least as big as
a Mamba state page. It depends on the model's head dimensions and GDN state
size (and, when the recurrent state is sharded, on the tensor-parallel size),
so it is model-specific. ``N`` is also rounded up to a multiple of the
attention block alignment, which is the larger of vLLM's ``--block-size``
(default 64 since vLLM 0.34.0, previously 16) and the attention backend's
smallest kernel block. With prefix caching, which puts vLLM's Mamba cache in
align mode, the GDN prefill's checkpoint alignment (64 tokens for the
FlashInfer prefill) also applies. The Qwen values below are for vLLM 0.34.0
and later. On vLLM 0.32 and earlier the Qwen rows are 784 (27B) and 544
(0.8B); on 0.33 they are 832 and 576 with the FlashInfer GDN prefill (the
default on Hopper) and 784 and 544 with the Triton prefill (for example, on
A100). vLLM prints ``N`` once at startup::

    INFO ... interface.py:...] Setting attention block size to 832 tokens to
    ensure that attention page size is >= mamba page size.

Nothing has to be derived from ``N`` by hand: the LMCache server's
``--chunk-size`` is a minimum, and the connector resolves the smallest
multiple of ``N`` that is at least that value (``N = 832`` resolves the default
minimum of 256 to 832, while ``N = 576`` resolves it to 576). See
:doc:`chunk_size_negotiation` for the full lifecycle and mixed-model
constraints. For reference, values grow with model size:

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Model
     - Unified block size ``N``
     - GPUs
   * - ``Qwen/Qwen3.6-27B``
     - 832
     - 1
   * - ``Qwen/Qwen3.8-27B``
     - 832
     - 1
   * - ``Qwen/Qwen3.5-0.8B``
     - 576
     - 1
   * - ``moonshotai/Kimi-Linear-48B-A3B-Instruct``
     - 944
     - 2
   * - ``moonshotai/Kimi-K3``
     - 768
     - 8
   * - ``zai-org/GLM-5.3-Flash``
     - 1152
     - 4

Required settings
^^^^^^^^^^^^^^^^^

#. **LMCache server object-group separation** — enabled by default, this gives
   the linear-attention layers their own cache objects so their recurrent state
   is stored and loaded independently of the full-attention layers. Do not pass
   ``--no-separate-object-groups`` for these models. ``--chunk-size`` can stay
   at its default; the connector resolves an effective size that is a multiple
   of ``N``::

       lmcache server --chunk-size 256 \
           --l1-size-gb 100 --eviction-policy LRU

#. **vLLM** ``--mamba-cache-mode align --enable-prefix-caching`` — ``align`` is
   mandatory (GDN backends do not support the ``all`` mode)::

       vllm serve <model> \
           --enable-prefix-caching --mamba-cache-mode align \
           --kv-transfer-config \
           '{"kv_connector":"LMCacheMPConnector", "kv_role":"kv_both"}'

No ``--no-disable-hybrid-kv-cache-manager`` or attention-backend flag is needed;
``LMCacheMPConnector`` advertises hybrid support and vLLM auto-selects the GDN
backend.

Caveats
^^^^^^^

- Generation is **not bit-exact** between a cached and a fresh run: GDN
  backends do not support vLLM's batch-invariant mode. Validate with a
  **score-level** comparison (see `Verifying Correctness`_), not a token-level
  diff.
- The cached pages are **byte-opaque**, so content-aware features (CacheGen
  compression, CacheBlend) do not apply, and cache entries must not be shared
  across engines with different attention backends or kernel block sizes.
- Several of these models are **vision-language** (they load a vision tower).
  The validated, supported path is **text** KV caching; image/video KV caching
  is not validated.
- vLLM's Mamba prefix caching in ``align`` mode is marked experimental upstream.

See the :doc:`Qwen3.5 / Qwen3.6 / Qwen3.8 recipe <../recipes/qwen3_5>` for the
validated end-to-end commands and the per-model block sizes.

What Is Not Supported Yet
-------------------------

At registration the connector rejects only the group specs the transfer path
cannot serve correctly (``validate_kv_cache_groups`` in
``lmcache/integration/vllm/kv_cache_group_edits.py``):

- **Encoder-decoder cross-attention caches** (``CrossAttentionSpec``).
- **Mamba groups in** ``none`` **mode** (``mamba_cache_mode`` other than
  ``"align"`` or ``"all"``): they keep no reusable per-block state snapshots.

DeepSeek-V4-style **compressed / indexer caches are supported** — specs that
declare slot compression (``compress_ratio > 1`` / ``tq_slot_size > 0``) are
served by the compression path in ``lmcache.v1.common.kv_layer_groups`` and are *not*
rejected. See the :doc:`DeepSeek-V4-Flash <../recipes/deepseek_v4_flash>` and
:doc:`GLM 5.2 <../recipes/glm5_2>` recipes for validated end-to-end commands.

Verifying Correctness
---------------------

To convince yourself that a hybrid model's KV is being cached and reused
correctly, you can compare a cold run against a run served from LMCache:

#. Run an evaluation (e.g. ``lm_eval`` on ``gsm8k``) against vLLM + LMCache.
   This computes the KV cache and **stores** it in LMCache.
#. Reset *only* vLLM's local prefix cache, leaving the LMCache-managed cache
   intact (requires launching vLLM with ``VLLM_SERVER_DEV_MODE=1``)::

       curl -X POST http://localhost:8000/reset_prefix_cache

   Omit the ``reset_external=true`` query parameter so the LMCache cache is
   preserved.
#. Re-run the same evaluation. vLLM now misses in its local cache, so the prefix
   KV is **retrieved** from LMCache. The score should match the first run.

The project ships this as the ``hma_lm_eval`` continuous-integration test (see
``.buildkite/k3_tests/multiprocess``).

See Also
--------

- :doc:`/getting_started/quickstart` — launching the LMCache server and a vLLM client.
- Design notes on how groups are detected and addressed:
  ``docs/design/integration/vllm/hybrid-kv-cache-groups.md`` in the source tree.
