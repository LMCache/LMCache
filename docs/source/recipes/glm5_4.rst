.. _recipe_glm5_4:

GLM-5.4
=======

A 754B-parameter multimodal Mixture-of-Experts model built on the **Loop
Transformer** architecture (``GlmLoopForConditionalGeneration``, model type
``glm_loop``). Its 78 decoder layers run as 26 prelude layers, 28 loop layers
executed twice, and 24 coda layers. vLLM unrolls the loop into 106 attention
layers, each with its own KV cache, so LMCache sees ordinary layers and needs
no loop-specific handling. Attention is MLA with **Dynamic Sparse Attention
(DSA)**, as in the :doc:`GLM-5.1 / GLM-5.2 <glm5_2>` line, and 28 of the
layers keep only a 128-token sliding window.

Validated models
----------------

- `zai-org/GLM-5.4 <https://huggingface.co/zai-org/GLM-5.4>`_ (MXFP8 weights,
  about 780 GB; 8 B300 GPUs)

.. tab-set::
   :sync-group: engine

   .. tab-item:: vLLM

      **Engine documentation:**
      `GLM-5.4 vLLM recipe <https://recipes.vllm.ai/zai-org/GLM-5.4>`_
      (architecture ``GlmLoopForConditionalGeneration``).

      **Status:** Validated with LMCache (vLLM ``glm54`` image,
      ``0.1.dev26450+g3f71d086c``, + LMCache 0.6.0rc2).

      .. note::
         **Version requirements.** vLLM needs native ``glm_loop`` support:
         0.37.0 or later, a nightly wheel, or the ``vllm/vllm-openai:glm54``
         image. LMCache needs **0.6.0rc2** or later. The ``glm54`` image
         bundles LMCache 0.5.7.post1, which does not work with this vLLM:
         its connector fails to import, vLLM falls back to its built-in
         connector, and KV cache registration is rejected. Upgrade LMCache
         inside the image before serving:

         .. code-block:: bash

            uv pip install --system --no-deps "lmcache>=0.6.0rc2" --prerelease=allow

      Start the LMCache MP server:

      .. code-block:: bash

         lmcache server \
             --max-workers 8 \
             --l1-size-gb 100 \
             --eviction-policy LRU

      |

      Start vLLM with the LMCache MP connector (8 GPUs):

      .. code-block:: bash

         export VLLM_USE_RUST_FRONTEND=1
         export VLLM_ENGINE_READY_TIMEOUT_S=3600
         vllm serve zai-org/GLM-5.4 \
             --tensor-parallel-size 8 \
             --attention-backend FLASHINFER_MLA_SPARSE \
             --kv-cache-dtype nvfp4_ds_mla \
             --kernel-config '{"sparse_indexer_topk_backend":"flashinfer_gvr2"}' \
             --tool-call-parser glm47 \
             --enable-auto-tool-choice \
             --reasoning-parser glm47 \
             --no-enable-prefix-caching \
             --kv-transfer-config \
             '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.mq_timeout":900}}'

      |

      The attention backend, KV cache dtype, kernel config and parsers are
      GLM-5.4's serving requirements on Blackwell GPUs (see the vLLM recipe).
      ``--no-enable-prefix-caching`` routes all KV reuse through LMCache
      rather than vLLM's in-engine prefix cache. ``--max-workers`` is set to
      the tensor-parallel size. Adjust ``--tensor-parallel-size`` to match
      your hardware; the vLLM recipe uses 4 on a GB300 tray. For the generic
      LMCache + vLLM wiring (ports, remote hosts), see
      :doc:`../getting_started/quickstart`.

      **Startup time.** The first launch captures CUDA graphs and compiles
      sparse-attention kernels for several minutes after the weights load
      (about 13 minutes in total on 8 B300 GPUs). This exceeds vLLM's default
      600-second engine startup timeout, so set
      ``VLLM_ENGINE_READY_TIMEOUT_S`` as shown.

      **KV cache groups.** The connector registers 127 KV layers: 21 sparse
      indexer layers, 78 full-history MLA layers, and 28 MLA layers with a
      128-token sliding window. All use ``tokens_per_block = 64``; with the
      default 256-token chunk a 111,511-token prompt caches 111,360 tokens.
      The server logs the resolved layout at registration as
      ``KV layer groups``.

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

MTP (speculative decoding) support
----------------------------------

GLM-5.4 ships a native multi-token-prediction head, usable via vLLM's
``--speculative-config '{"method":"mtp","num_speculative_tokens":1}'``.
**Status:** Not yet validated with LMCache.

Caveats
-------

- **Cold and cached answers can differ in wording.** With greedy decoding, a
  cache-served request sometimes phrases its answer differently from the cold
  request for the same prompt, with the same facts. vLLM's own prefix cache
  shows the same behavior on this model without LMCache, so it is not
  specific to LMCache. Two cache-served requests reproduce each other
  exactly.
- The LMCache validation covers **text** generation with single sequential
  requests on prompts of 2k, 22k and 111k tokens: repeated and shared-prefix
  requests were all served from LMCache and answered correctly. Image and
  video inputs, concurrent load and the TP=4 GB300 layout are not validated.
- Cached pages are byte-opaque views of the ``nvfp4_ds_mla`` layout, so cache
  entries must not be shared across engines with different attention
  backends or KV cache dtypes.
