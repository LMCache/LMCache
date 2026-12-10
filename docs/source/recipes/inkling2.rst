.. _recipe_inkling2:

Inkling 2
=========

Thinking Machines' hybrid Mixture-of-Experts model. Inkling 2 mixes three kinds
of layers: **short-convolution** layers that keep a 4-token convolution state,
**sliding-window attention** layers with a 1,024-token window, and a few
**full-attention** layers. Its built-in **DSpark** speculative-decoding drafter
adds one full-attention layer and a group of sliding-window layers. vLLM pages all
of them, so LMCache stores and restores every group, the drafter's included, with
no model-specific server configuration. See :doc:`../mp/hybrid_models` for the
general handling of hybrid models.

Validated models
----------------

- `thinkingmachines/Inkling-2-Small
  <https://huggingface.co/thinkingmachines/Inkling-2-Small>`_
  (NVFP4, 4× NVIDIA H200, ``--tensor-parallel-size 4``)

.. tab-set::
   :sync-group: engine

   .. tab-item:: vLLM

      **Engine documentation:**
      `Inkling 2 in vLLM supported models
      <https://docs.vllm.ai/en/latest/models/supported_models.html#text-generation>`_.

      **Status:** Validated with LMCache on 4× NVIDIA H200 (TP 4).

      .. note::

         **Version requirements.** Inkling 2 needs vLLM 0.35 or newer. The
         validated stack is the LMCache nightly image from 2026-12-08, which
         bundles a vLLM 0.35 development build (see
         :doc:`../getting_started/installation`):

         .. code-block:: bash

            docker pull lmcache/vllm-openai:nightly-2026-12-08

         On the LMCache side, use a **nightly build from 2026-12-08 or newer**.

      Start the LMCache MP server. Size ``--l1-size-gb`` for about
      **314 KB per token** across the four ranks (see Caveats):

      .. code-block:: bash

         lmcache server \
             --l1-size-gb 500 \
             --eviction-policy LRU

      |

      Start vLLM with the LMCache MP connector (4 GPUs):

      .. code-block:: bash

         vllm serve thinkingmachines/Inkling-2-Small \
             --tensor-parallel-size 4 \
             --max-model-len 131072 \
             --max-num-seqs 256 \
             --enable-batch-sharded-sampling \
             --reasoning-parser inkling \
             --speculative-config \
             '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}' \
             --enable-prefix-caching \
             --kv-transfer-config \
             '{"kv_connector":"LMCacheMPConnector","kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.mq_timeout":900}}'

      |

      **Why these settings**: LMCache side:

      - ``kv_connector_module_path`` loads the connector shipped with LMCache.
        It is **required** with the validated nightly: vLLM's bundled
        ``LMCacheMPConnector`` there fails to import with
        ``ModuleNotFoundError`` on ``lmcache.banner``. Setting the module path
        is the recommended configuration anyway (see
        :doc:`../getting_started/compatibility`).
      - ``--enable-prefix-caching`` must stay on: LMCache stores and loads
        through vLLM's prefix-cache blocks.
      - ``lmcache.mp.mq_timeout`` of 900 seconds gives a large pinned L1 time
        to come up before vLLM registers its KV caches. The default is 300
        seconds. Alternatively, start the server first and wait until its
        ``/status`` endpoint reports the full L1 size.
      - The server's default ``--chunk-size 256`` works. No hybrid-specific
        server flag is needed: object-group separation is on by default, and
        the short-convolution groups (block size 4, window 4) and the
        sliding-window groups (block size 128, window 1,024) register as
        windowed groups.

      Model side (Inkling 2 serving requirements):

      - ``--speculative-config`` turns on the DSpark drafter. LMCache restores
        the drafter's layers with the rest of the cache, and the draft
        acceptance rate with LMCache hits matches plain vLLM.
      - ``--reasoning-parser inkling`` and ``--enable-batch-sharded-sampling``
        follow the model's serving recipe.
      - Leave ``--gpu-memory-utilization`` unset, so vLLM sizes the KV cache
        from the memory left after warmup. With ``0.9`` on 4× H200 the KV cache
        (25.1 GiB) is smaller than one 131,072-token request needs (28.9 GiB),
        and the engine refuses to start.

      For the generic LMCache + vLLM wiring (ports, remote hosts), see
      :doc:`../getting_started/quickstart`.

      **Verification.** Needle-retrieval prompts of 10 k, 47 k and 108 k tokens
      return the same answers after vLLM is restarted with only the LMCache
      server kept (99.7 % of prompt tokens served from LMCache). The logprob
      differences against a cold run equal those of a vLLM GPU prefix-cache hit.

   .. tab-item:: SGLang

      **Status:** Not validated with LMCache.

   .. tab-item:: TRT-LLM

      **Status:** Not validated with LMCache.

CacheBlend support
------------------

Not validated.

Compression support
-------------------

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Method
     - Status
     - Notes
   * - :doc:`CacheGen <../mp/cachegen>`
     - Not validated
     -

Caveats
-------

- **Storage per token.** With ``--chunk-size 256``, LMCache stores every layer
  group for every chunk: about 314 KB per token across 4 ranks. By group, that
  is 12 % full attention, 57 % sliding window and 31 % short convolution. A
  resume hit only needs the full-attention chunks of the whole prefix plus the
  last window of the other groups, so most of the stored bytes are never read.
  Size L1 for the working set. With 16 concurrent agentic sessions and a 500 GB
  L1, the cache filled and the LRU evicted sessions that were idle for several
  minutes.
- **Only TP 4 is validated.** The short-convolution block size comes from vLLM's
  page-size matching, which depends on the heads per rank, so check the server
  log for a successful KV cache registration before relying on other
  tensor-parallel sizes.
- **Pre-release engine support.** Until a stable vLLM release with Inkling 2
  support is validated, pin both sides to the nightly image above.
