.. _recipe_qwen4_35b_a3b:

Qwen4-35B-A3B
=============

Qwen4 combines Gated DeltaNet (GDN) recurrent state with Qwen Sparse Attention
(QSA), which uses compressed indexer keys. LMCache stores the prefix-cacheable
KV and recurrent state through the engines' hybrid cache groups.

Validated models
----------------

- `Qwen/Qwen4-35B-A3B-FP8 <https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8>`_ (4 GPUs)

Install LMCache from source in the engine container using the
**From Source** instructions in :doc:`../getting_started/installation`.
Run the MP server and the engine in the same container.

.. tab-set::
   :sync-group: engine

   .. tab-item:: vLLM

      **Engine documentation:**
      `Qwen4-35B-A3B vLLM recipe <https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B>`_.

      **Status:** Validated with LMCache.

      Use the standard ``vllm/vllm-openai`` image (tested with 0.36.0). Keep the
      hybrid KV cache manager and object-group separation enabled so
      LMCache can store QSA pages and GDN state independently.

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

      Start vLLM with the LMCache MP connector (4 GPUs).

      .. code-block:: bash

         VLLM_USE_RUST_FRONTEND=0 \
           vllm serve Qwen/Qwen4-35B-A3B-FP8 \
             --host 127.0.0.1 \
             --tensor-parallel-size 4 \
             --trust-remote-code \
             --dtype bfloat16 \
             --kv-cache-dtype auto \
             --attention-config.indexer_kv_dtype fp8 \
             --language-model-only \
             --enable-prefix-caching \
             --max-model-len 16384 \
             --max-num-seqs 4 \
             --max-num-batched-tokens 8192 \
             --gpu-memory-utilization 0.45 \
             --disable-flashinfer-autotune \
             --enforce-eager \
             --kv-transfer-config '{
                 "kv_connector": "LMCacheMPConnector",
                 "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
                 "kv_role": "kv_both",
                 "kv_connector_extra_config": {
                     "lmcache.mp.host": "grpc://127.0.0.1",
                     "lmcache.mp.port": 5555
                 }
             }'

      |

      **Chunk size.** vLLM sizes the attention block to fit a GDN state
      page. With the settings above, vLLM selects a 576-token block and
      LMCache rounds the 256-token minimum up to 576. Check the block size
      in the vLLM startup log when changing the KV dtype or backend.
      See :doc:`/mp/chunk_size_negotiation`.

   .. tab-item:: SGLang

      **Engine documentation:**
      `Qwen4-35B-A3B SGLang cookbook
      <https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B>`_.

      **Status:** Validated with LMCache.

      Use the standard ``lmsysorg/sglang`` image (tested with 1.0.1).
      Leave the linear attention backends at their defaults.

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
           sglang serve --model-path Qwen/Qwen4-35B-A3B-FP8 \
             --host 127.0.0.1 \
             --tp-size 4 \
             --trust-remote-code \
             --max-total-tokens 32768 \
             --context-length 16384 \
             --max-running-requests 4 \
             --mem-fraction-static 0.78 \
             --qsa-indexer-dtype fp8_e4m3 \
             --disable-flashinfer-autotune \
             --enable-cache-report \
             --enable-lmcache \
             --lmcache-config-file "$PWD/lmcache_config.yaml"

      |

      **Chunk size.** SGLang uses 64-token pages for compressed QSA.
      The configured 256-token chunk spans four pages and needs no
      adjustment.

   .. tab-item:: TRT-LLM

      **Status:** Not validated with LMCache.

CacheBlend support
------------------

The hybrid cache stores recurrent state and QSA pages as opaque bytes.
CacheBlend is unavailable for this layout. See :doc:`../mp/hybrid_models`.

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
     - Hybrid groups' cached pages are byte-opaque.

MTP (speculative decoding) support
----------------------------------

**Status:** Not yet validated with LMCache.

Caveats
-------

- **QSA scratch state.** vLLM marks the per-request QSA compressor ring
  (``CircularBufferSpec``) as non-prefix-cacheable. LMCache excludes this group,
  which appears as ``0`` in the connector's logged ``group_tokens_per_block``.
- **Cache layout.** LMCache stores the QSA and recurrent-state pages as opaque
  bytes. Share cache entries only between instances with a compatible
  attention backend and cache block layout.
- **Text generation.** Qwen4-35B-A3B-FP8 is a vision-language checkpoint.
  LMCache validation covers text generation.
