.. _recipe_glm5_4:

GLM-5.4
=======

A large Mixture-of-Experts model using the **Loop Transformer** architecture
(``GlmLoopForConditionalGeneration``) with **Dynamic Sparse Attention (DSA)**,
continuing the :doc:`GLM-5.3 <glm5_3>` line. vLLM unrolls the loop into
ordinary attention layers, so LMCache needs no loop-specific configuration.

Validated models
----------------

- `zai-org/GLM-5.4 <https://huggingface.co/zai-org/GLM-5.4>`_ (8 GPUs)

.. tab-set::
   :sync-group: engine

   .. tab-item:: vLLM

      **Engine documentation:**
      `GLM-5.4 vLLM recipe <https://recipes.vllm.ai/zai-org/GLM-5.4>`_
      (architecture ``GlmLoopForConditionalGeneration``).

      **Status:** Validated with LMCache.

      Start the LMCache MP server:

      .. code-block:: bash

         lmcache server \
             --max-workers 8 \
             --l1-size-gb 100 \
             --eviction-policy LRU

      |

      Start vLLM with the LMCache MP connector (8 GPUs):

      .. code-block:: bash

         vllm serve zai-org/GLM-5.4 \
             --tensor-parallel-size 8 \
             --attention-backend FLASHINFER_MLA_SPARSE \
             --kv-cache-dtype nvfp4_ds_mla \
             --kernel-config '{"sparse_indexer_topk_backend":"flashinfer_gvr2"}' \
             --no-enable-prefix-caching \
             --kv-transfer-config \
             '{"kv_connector":"LMCacheMPConnector", "kv_role":"kv_both", "kv_connector_extra_config":{"lmcache.mp.mq_timeout":900}}'

      |

      **KV cache groups.** The connector registers three groups: sparse
      indexer layers, full-history MLA layers, and MLA layers with a
      128-token sliding window. All report ``tokens_per_block = 64``, so the
      default 256-token chunk needs no adjustment; see
      :doc:`/mp/chunk_size_negotiation`.

      Adjust ``--tensor-parallel-size`` and ``--max-workers`` to match your
      hardware. For the generic LMCache + vLLM wiring (ports, remote hosts),
      see :doc:`../getting_started/quickstart`. The attention backend, KV
      cache dtype and kernel config are GLM-5.4's own serving requirements;
      see the vLLM GLM-5.4 recipe for those and for its other serving extras.

   .. tab-item:: SGLang

      **Engine documentation:**
      `GLM-5.4 SGLang cookbook
      <https://docs.sglang.io/cookbook/autoregressive/GLM/GLM-5.4>`_.

      **Status:** Validated with LMCache.

      Use the ``lmsysorg/sglang:glm-5.4`` image for GLM Loop support.
      Install LMCache from source in the container following
      :doc:`../getting_started/installation`. Run both processes in the
      same container.

      Start the LMCache MP server.

      .. code-block:: bash

         lmcache server \
             --host 127.0.0.1 \
             --grpc-server-mode aio \
             --http-port 8081 \
             --chunk-size 256 \
             --l1-size-gb 16 \
             --eviction-policy LRU \
             --separate-object-groups

      |

      Set the MP server endpoint in ``lmcache_config.yaml``.

      .. code-block:: yaml

         mp_host: 127.0.0.1
         mp_port: 5555

      |

      Start SGLang with LMCache Unified Radix Cache (4 GPUs).

      .. code-block:: bash

         SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
           sglang serve --model-path zai-org/GLM-5.4 \
             --host 127.0.0.1 \
             --tp-size 4 \
             --trust-remote-code \
             --max-total-tokens 32768 \
             --context-length 16384 \
             --max-running-requests 4 \
             --mem-fraction-static 0.94 \
             --disable-decode-cuda-graph \
             --disable-prefill-cuda-graph \
             --disable-flashinfer-autotune \
             --enable-cache-report \
             --enable-lmcache \
             --lmcache-config-file "$PWD/lmcache_config.yaml"

      |

      **KV cache groups.** SGLang groups the sparse indexer with the
      full-history MLA layers and stores the 128-token sliding-window
      layers separately. Both groups use 64-token pages, so the default
      256-token chunk needs no adjustment.

      The validated configuration used ``fp8_e4m3`` KV and the ``trtllm`` DSA
      backend for both prefill and decode. The host KV pool does not
      support the packed ``fp4_mx_block16`` layout.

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

MTP (speculative decoding) support
----------------------------------

GLM-5.4 ships a native multi-token-prediction head, usable via vLLM's
``--speculative-config '{"method":"mtp","num_speculative_tokens":1}'``.
**Status:** Not yet validated with LMCache.

Caveats
-------

- Cached pages are byte-opaque views, so cache entries must not be shared
  across engines with different attention backends or KV cache dtypes.
- The LMCache validation covers **text** generation with greedy decoding.
  Cold and cache-served answers can differ in wording; vLLM's own prefix
  cache shows the same behavior on this model without LMCache.
