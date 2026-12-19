.. _recipe_qwen3:

Qwen3 MoE
=========

Validated models
----------------

- `Qwen/Qwen3-235B-A22B <https://huggingface.co/Qwen/Qwen3-235B-A22B>`_
- `Qwen/Qwen3-30B-A3B <https://huggingface.co/Qwen/Qwen3-30B-A3B>`_
- `Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8 <https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8>`_
- `Qwen/Qwen3-Coder-30B-A3B-Instruct <https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct>`_
- `Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 <https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8>`_

.. tab-set::
   :sync-group: engine

   .. tab-item:: vLLM

      **Engine documentation:**
      `Qwen3 MoE in vLLM supported models
      <https://docs.vllm.ai/en/latest/models/supported_models.html#text-generation>`_
      (architecture ``Qwen3MoeForCausalLM``).

      **Status:** Validated with LMCache.

      Start the LMCache MP server:

      .. code-block:: bash

         lmcache server --l1-size-gb 100 --eviction-policy LRU

      |

      **Qwen3-235B-A22B** (4 GPUs, expert parallel):

      .. code-block:: bash

         vllm serve Qwen/Qwen3-235B-A22B \
             --tensor-parallel-size 4 \
             --enable-expert-parallel \
             --enable-auto-tool-choice \
             --tool-call-parser hermes \
             --reasoning-parser qwen3 \
             --kv-transfer-config \
             '{"kv_connector":"LMCacheMPConnector", "kv_role":"kv_both"}'

      |

      **Qwen3-30B-A3B** (1 GPU):

      .. code-block:: bash

         vllm serve Qwen/Qwen3-30B-A3B \
             --enable-auto-tool-choice \
             --tool-call-parser hermes \
             --reasoning-parser qwen3 \
             --kv-transfer-config \
             '{"kv_connector":"LMCacheMPConnector", "kv_role":"kv_both"}'

      |

      **Qwen3-Coder-480B-A35B-Instruct-FP8** (8 GPUs, expert parallel):

      .. code-block:: bash

         vllm serve Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8 \
             --tensor-parallel-size 8 \
             --enable-expert-parallel \
             --enable-auto-tool-choice \
             --tool-call-parser qwen3_coder \
             --kv-transfer-config \
             '{"kv_connector":"LMCacheMPConnector", "kv_role":"kv_both"}'

      |

      **Qwen3-Coder-30B-A3B-Instruct** (1 GPU):

      .. code-block:: bash

         vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct \
             --enable-auto-tool-choice \
             --tool-call-parser qwen3_coder \
             --kv-transfer-config \
             '{"kv_connector":"LMCacheMPConnector", "kv_role":"kv_both"}'

      |

      **Qwen3-Coder-30B-A3B-Instruct-FP8** (1x H200 SXM5, high-concurrency multi-turn agents with ARC L1 tuning):

      .. code-block:: bash

         lmcache server \
             --host 127.0.0.1 --port 5566 --http-port 8080 \
             --l1-size-gb 64 --no-l1-use-lazy --chunk-size 256 \
             --eviction-policy ARC \
             --eviction-trigger-watermark 0.95 \
             --eviction-ratio 0.05

         vllm serve Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8 \
             --block-size 64 \
             --enable-prefix-caching \
             --enable-auto-tool-choice \
             --tool-call-parser qwen3_coder \
             --kv-transfer-config \
             '{"kv_connector":"LMCacheMPConnector","kv_role":"kv_both","kv_connector_extra_config":{"lmcache.mp.host":"127.0.0.1","lmcache.mp.port":5566}}'

      .. note::
         In a 9,408-request multi-turn coding-agent benchmark on 1x NVIDIA H200 SXM5
         (PCIe Gen5 x16, ``vllm==0.35.0``, ``lmcache==0.5.9``, ``--gpu-memory-utilization 0.45``,
         64 GiB L1 DRAM), switching from default ``LRU`` (watermark ``0.80``, eviction ratio ``0.20``)
         to ``--eviction-policy ARC --eviction-trigger-watermark 0.95 --eviction-ratio 0.05``
         raised active L1 usage from 50.7 GiB to 59.5 GiB, cut L1 chunk re-writes by 48%,
         and increased output throughput +18.6% at C=32 (610.0 to 723.7 tok/s; 2.67x GPU-only)
         and +35.7% at C=48 (431.0 to 584.8 tok/s; p95 TTFT 12.22 s to 8.66 s).
         See `Spheron Research Study 9 <https://www.spheron.network/research/host-ram-kv-offload-lmcache-vllm-sglang/>`_
         for full CSV telemetry and paired bootstrap CIs.

      |

      Adjust ``--tensor-parallel-size`` to match your hardware. For the
      generic LMCache + vLLM wiring (ports, remote hosts),
      see :doc:`../getting_started/quickstart`.

      If there are any issues with vLLM setup, please refer to the
      `vLLM Recipes <https://docs.vllm.ai/projects/recipes/en/latest/index.html>`_
      for more details.

   .. tab-item:: SGLang

      **Status:** Not validated with LMCache.

   .. tab-item:: TRT-LLM

      **Status:** Supported. See :doc:`../getting_started/quickstart` for TRT-LLM + LMCache setup.

CacheBlend support
------------------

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

- On cloud GPU nodes running NVIDIA DCGM (``nv-hostengine``), port ``5555`` is
  bound by default on ``127.0.0.1``, colliding with ``lmcache server``'s default
  gRPC port. Pass ``--host 127.0.0.1 --port 5566`` (or another free port) and
  set ``"lmcache.mp.port": 5566`` in ``kv_connector_extra_config``.
- For high-concurrency multi-turn workloads whose active KV approaches the L1
  pool size, pre-allocate pinned DRAM with ``--no-l1-use-lazy`` and raise
  ``--eviction-trigger-watermark`` above the ``0.80`` default (for example
  ``0.95`` with ``--eviction-ratio 0.05`` and ``--eviction-policy ARC``) to avoid
  leaving 15-20% of L1 DRAM idle under eviction churn.
