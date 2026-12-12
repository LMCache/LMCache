.. _recipe_qwen4_35b_a3b:

Qwen4-35B-A3B
=============

Qwen4 combines Gated DeltaNet (GDN) recurrent state with Qwen Sparse Attention
(QSA), which uses compressed indexer keys. LMCache stores the prefix-cacheable
KV and recurrent state through the engines' hybrid cache groups.

Validated models
----------------

- `Qwen/Qwen4-35B-A3B-FP8 <https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8>`_
  (four NVIDIA H200 GPUs, TP=4)

For this recipe, use the official Qwen4 image listed in the engine tab. Build
and install LMCache from source inside that image using its PyTorch and CUDA
toolchain before starting either process. The tested LMCache revision was
``dev`` commit ``2b3d7c7e``. Follow the **From Source** instructions in
:doc:`../getting_started/installation`. For general setup, see
:doc:`../getting_started/quickstart`.

Run the MP server and the engine in the same container for this example. Keep
object-group separation enabled so the hybrid KV and recurrent state can be
stored independently.

.. code-block:: bash

   lmcache server --host 127.0.0.1 --port 5555 --transport grpc \
     --grpc-server-mode aio --http-port 8081 --l1-size-gb 16 \
     --chunk-size 256 --separate-object-groups

.. tab-set::
   :sync-group: engine

   .. tab-item:: vLLM

      **Engine documentation.**
      `vLLM Qwen4 recipe <https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B>`_.

      **Status.** Validated with the LMCache MP connector.

      .. note::

         `Qwen4 MoE support <https://github.com/vllm-project/vllm/pull/71659>`_
         has merged into vLLM ``main``. As of December 9, 2026, the upstream
         Qwen4 recipe specifies a nightly build ahead of the stable release.
         Use the official ``vllm/vllm-openai:qwen4`` image to reproduce the
         LMCache validation below.

      Set ``VLLM_ENABLE_CUDA_COMPATIBILITY=1`` in the container environment if
      the host driver needs CUDA forward compatibility.

      .. code-block:: bash

         VLLM_SERVER_DEV_MODE=1 VLLM_USE_RUST_FRONTEND=0 \
           vllm serve Qwen/Qwen4-35B-A3B-FP8 \
           --host 127.0.0.1 --tensor-parallel-size 4 \
           --trust-remote-code --dtype bfloat16 --kv-cache-dtype auto \
           --attention-config.indexer_kv_dtype fp8 --language-model-only \
           --enable-prefix-caching --enable-prompt-tokens-details \
           --max-model-len 16384 --max-num-seqs 4 --max-num-batched-tokens 8192 \
           --gpu-memory-utilization 0.45 --disable-flashinfer-autotune --enforce-eager \
           --kv-transfer-config '{
             "kv_connector": "LMCacheMPConnector",
             "kv_connector_module_path": "lmcache.integration.vllm.lmcache_mp_connector",
             "kv_role": "kv_both",
             "kv_connector_extra_config": {
               "lmcache.mp.host": "grpc://127.0.0.1",
               "lmcache.mp.port": 5555
             }
           }'

      The module path selects the connector shipped with LMCache. Leave vLLM's
      hybrid KV cache manager enabled. In the tested configuration vLLM chose a
      **576-token block** to accommodate the GDN state page. LMCache rounded the
      server minimum of 256 up to a **576-token chunk** for this registration.
      Use the engine's startup log to check the block size on other hardware
      or KV configurations. See :doc:`/mp/chunk_size_negotiation`.

      The validation sent an 8,193-token text prompt, waited for LMCache to
      store it, and cleared the local prefix cache with
      ``POST /reset_prefix_cache?reset_external=false``. After the reset
      returned ``"success": true``, replaying the identical prompt reused
      **8,064 tokens** from LMCache (14 complete chunks), as reported by the
      ``external_kv_transfer`` source in ``vllm:prompt_tokens_by_source_total``.

   .. tab-item:: SGLang

      **Engine documentation.**
      `SGLang Qwen4 cookbook <https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B>`_.

      **Status.** Validated with LMCache through Unified Radix Cache.

      .. note::

         The `SGLang Qwen4 day-0 PR <https://github.com/sgl-project/sglang/pull/55182>`_
         was still open on December 9, 2026. Use the official
         ``lmsysorg/sglang:qwen4`` image for the validated Unified Radix setup.

      In ``lmcache_config.yaml``, set the LMCache endpoint:

      .. code-block:: yaml

         mp_host: 127.0.0.1
         mp_port: 5555

      .. code-block:: bash

         SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python \
           sglang serve --model-path Qwen/Qwen4-35B-A3B-FP8 \
           --host 127.0.0.1 --tp-size 4 --trust-remote-code \
           --max-total-tokens 32768 --context-length 16384 \
           --max-running-requests 4 --mem-fraction-static 0.78 \
           --linear-attn-prefill-backend flashinfer \
           --linear-attn-decode-backend flashinfer \
           --qsa-indexer-dtype fp8_e4m3 \
           --enable-cache-report --enable-lmcache \
           --lmcache-config-file "$PWD/lmcache_config.yaml"

      The image selects a **64-token page** for compressed QSA, including when
      a different page size is passed on the command line. The effective
      LMCache chunk remains **256 tokens**. Check the effective page size in
      ``/server_info``.

      After LMCache stored the 8,193-token text prompt, the validation cleared
      the local prefix cache with ``POST /flush_cache`` and replayed the same
      prompt. The response reported **8,192 tokens** from LMCache (32 complete
      chunks) in ``cached_tokens_details.storage``.

   .. tab-item:: TRT-LLM

      **Status.** LMCache validation is pending.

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

LMCache validation used standard decoding. MTP validation is pending.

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
