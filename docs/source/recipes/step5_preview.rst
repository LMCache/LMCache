.. _recipe_step5_preview:

Step-5-Preview
==============

A multimodal MoE (about 604B parameters) that interleaves **sliding-window
attention** layers (window 512) with **sparse full-attention** layers. Each
sparse layer keeps, next to its GQA KV cache, a compact *summary* (one 256-byte
FP8 record per 8 tokens) that its indexer scores to choose which regions of the
history to attend to, and a small per-request tail ring for the region still
being filled.

LMCache stores the summaries in the same cache objects as the main KV of those
layers (vLLM addresses both through one block table), stores the
sliding-window layers as their own object group, and skips the tail ring, which
vLLM marks non-prefix-cacheable and recomputes on a hit.

Validated models
----------------

- `stepfun-ai/Step-5-Preview <https://huggingface.co/stepfun-ai/Step-5-Preview>`_ (FP8, 8x H200)

.. tab-set::
   :sync-group: engine

   .. tab-item:: vLLM

      **Engine documentation:**
      `Step-5-Preview vLLM recipe <https://recipes.vllm.ai/stepfun-ai/Step-5-Preview>`_
      (architecture ``Step5ForConditionalGeneration``).

      **Status:** Validated with LMCache on 8x H200 (TP 8), with and without
      MTP.

      Start the LMCache MP server:

      .. code-block:: bash

         lmcache server \
             --chunk-size 256 \
             --l1-size-gb 100 \
             --eviction-policy LRU

      |

      Start vLLM with the LMCache MP connector (8x H200, FP8):

      .. code-block:: bash

         vllm serve stepfun-ai/Step-5-Preview \
             --tensor-parallel-size 8 \
             --enable-prefix-caching \
             --kv-transfer-config \
             '{"kv_connector":"LMCacheMPConnector", "kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector", "kv_role":"kv_both"}'

      .. note::
         **Open-file limit.** Each GPU registers every KV cache tensor with the
         LMCache server through one file descriptor: 138 per GPU for Step5
         (92 layers, plus a summary and a tail ring per sparse layer), about
         1100 at TP 8. That exceeds the common default soft limit of 1024, and
         vLLM then fails at startup with ``fd channel closed before
         acknowledging an fd`` while the server logs ``Dropping fd channel
         connection after a malformed message (16 payload bytes, 0 fds, flags
         0x8)``. Raise the limit with ``ulimit -n "$(ulimit -Hn)"`` in
         the shells of both processes before starting them.

      .. note::
         **Connector module.** ``kv_connector_module_path`` selects the
         connector shipped with the installed LMCache. vLLM's builtin copy
         is meant to defer to it, but it imports ``lmcache.banner``, which
         LMCache 0.5.9 moved, so without this field vLLM fails at startup
         with ``No module named 'lmcache.banner'``.

      |

      **Chunk size.** The connector rounds the configured minimum up to a
      multiple of the model's block size; see
      :doc:`/mp/chunk_size_negotiation`. It logs the geometry it resolved at
      startup as ``group_tokens_per_block=[...], scheduler_block_size=...``.
      Prefer a minimum well below your typical prompt length: only **whole**
      chunks are stored, and the remainder is recomputed on every request.

      **L1 size.** At TP 8 with BF16 KV, Step5 stores about 560 KB of KV per
      token across the node (92 layers, one 192-dim KV head per rank, plus
      32 bytes of summary per token in the 23 sparse layers), so
      ``--l1-size-gb 100`` holds about 175K tokens: less than one request at
      the 1M-token context limit (about 600 GB). For long-context workloads,
      give L1 as much host memory as the node can spare after vLLM; see
      :doc:`/mp/deployment`.

      Adjust ``--tensor-parallel-size`` to match your hardware. For the generic
      LMCache + vLLM wiring (ports, remote hosts), see
      :doc:`../getting_started/quickstart`. Step5's serving extras
      (``--reasoning-parser``, ``--tool-call-parser``, MoE backend, context
      length) are orthogonal to LMCache; see the vLLM Step-5-Preview recipe.

   .. tab-item:: SGLang

      **Status:** Not validated with LMCache.

   .. tab-item:: TRT-LLM

      **Status:** Not validated with LMCache.

CacheBlend support
------------------

Not supported: the sparse summaries and sliding-window pages are byte-opaque.

Compression support
-------------------

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Method
     - Status
     - Notes
   * - :doc:`CacheGen <../mp/cachegen>`
     - Not supported
     - Cached pages are byte-opaque.

MTP (speculative decoding) support
----------------------------------

**Status:** Validated with LMCache (``--spec-method mtp --spec-tokens 3``):
outputs and the number of accepted draft tokens match vLLM's own prefix cache.

With MTP, vLLM's prefix cache stops one block (64 tokens) early, because a
block's hash covers the lookahead tokens after it; LMCache restores that
block, so a resent prompt shows 64 external hit tokens. LMCache's chunk keys
do not include the lookahead tokens, so requests that diverge right after a
chunk boundary may accept fewer drafts there; the output is unaffected.

Caveats
-------

- **Summaries matter only for long prompts.** A sparse layer reads the
  summaries only when a sequence has more 8-token regions than the
  checkpoint's ``sparse_config.topk``; shorter sequences attend densely. A
  correctness check therefore needs prompts longer than ``topk * 8`` tokens to
  cover summary restore.
- **Tail ring is not cached.** The server registers 138 KV tensors per GPU
  but logs kernel groups for only 115 (four groups of 23 KV layers and one
  ``uint8`` summary group); the 23 tail rings are registered and skipped,
  which is expected.
- **NVIDIA only.** On ROCm, vLLM keeps the summaries in a separate KV cache
  group, and its startup check still rejects LMCache.
- Cached pages are byte-opaque views, so cache entries must not be shared
  across engines with different attention backends or kernel block sizes.
- The LMCache validation covers **text** generation; image and video KV
  caching is not validated.
