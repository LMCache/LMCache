.. SPDX-License-Identifier: Apache-2.0

Engine-Driven Mode
==================

In ``engine_driven`` mode the vLLM workers gather and scatter the KV copies
themselves: the server hands over the requested chunks through a named
shared-memory pool, and the workers copy them into the paged KV on the device.
On NPU the default transfer mode (``auto``) resolves to ``lmcache_driven``, so
this mode must be selected explicitly via
``lmcache.mp.mp_transfer_mode: engine_driven``. It supports models with a
single KV-cache format only (standard GQA/MHA layouts, for example Qwen3);
multi-plane MLA/DSA models such as DeepSeek-V4 must use
:doc:`lmcache_driven`. **Mamba / GDN hybrids (Qwen3.5 / Qwen3.6 / Qwen3.8)
are not supported in this mode.** Use :doc:`lmcache_driven` and
:doc:`hybrid_mamba`.

.. warning::

   ``--shm-name`` and ``--no-l1-use-lazy`` are mandatory for this mode.
   Without a named shared-memory pool the worker falls back to the inline
   engine-driven transport, which serialises every KV chunk into the request
   message and copies it through the ZMQ/gRPC request channel; warm hits then
   take seconds instead of milliseconds. The server accepts ``--shm-name``
   with the default lazy L1 allocation but ignores it and logs a warning, so
   pass both flags together. The pool is a ``--l1-size-gb`` segment named
   ``lmcache_l1_pool_<name>`` under ``/dev/shm``, so the container must be
   started with a matching ``--shm-size``. See :ref:`mp-transfer-mode` for
   the server-side transport details.

1. Setup
--------

Start the Ascend container as described in :doc:`mp_mode` and install
LMCache and LMCache-Ascend inside it as described in :doc:`index`. This
guide continues from a shell inside the container with both packages
installed. Start the container with a ``--shm-size`` that covers the
server's ``--l1-size-gb``, because this mode attaches a named shared-memory
pool.

2. Service Startup
------------------

2.1 Start the LMCache Server
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: bash

   lmcache server \
       --chunk-size 128 \
       --supported-transfer-mode engine_driven \
       --l1-size-gb 20 \
       --shm-name lmcache-mp-e2e --no-l1-use-lazy \
       --eviction-policy LRU &

Wait for readiness before starting vLLM:

.. code-block:: text

   LMCache INFO: Checking if shm capacity is larger than L1 request
   LMCache INFO: LMCache grpc cache server is running on localhost:5555
   INFO:     Uvicorn running on http://127.0.0.1:8080

Notes:

* ``--chunk-size 128`` matches the vLLM block size on Ascend and is a good
  default for single-KV-format models; unlike DeepSeek-V4 (see
  :doc:`lmcache_driven`), there is no fixed chunk-size requirement here.
* ``--l1-size-gb`` sizes the shared-memory pool; size it for the expected
  working set (number of distinct prefixes x prefix tokens x KV bytes per
  token) so that it fits comfortably.

2.2 Start vLLM
~~~~~~~~~~~~~~

Example: Qwen3-32B, TP8 on 8 NPUs.

.. code-block:: bash

   #!/bin/bash
   export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
   export OMP_PROC_BIND=false
   export OMP_NUM_THREADS=10
   export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
   export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD
   export HCCL_BUFFSIZE=1024
   export TASK_QUEUE_ENABLE=1
   export HCCL_OP_EXPANSION_MODE="AIV"

   vllm serve /workspace/models/Qwen3-32B \
       --served-model-name qwen3 \
       --max-model-len 40960 \
       --max-num-batched-tokens 8192 \
       --gpu-memory-utilization 0.8 \
       --max-num-seqs 32 \
       --tensor-parallel-size 8 \
       --no-enable-prefix-caching \
       --port 8900 \
       --kv-transfer-config '{
         "kv_connector": "LMCacheMPConnector",
         "kv_role": "kv_both",
         "kv_connector_extra_config": {
           "lmcache.mp.mp_transfer_mode": "engine_driven"
         }
       }'

The connector reaches the server at ``localhost:5555`` by default; only the
transfer mode needs to be set explicitly. A successful start shows these
lines across the server and worker logs:

.. code-block:: text

   LMCache INFO: Creating transfer context (device_type=npu, mode=engine_driven)
   LMCache INFO: Engine KV Format: EngineKVFormat.NL_X_TWO_X_NB_BS_NH_HS ...
   LMCache INFO: Registered non-GPU context for instance ... (model=..., world_size=8)
   LMCache INFO: Using shm engine-driven transfer strategy
   LMCache INFO: Creating EngineDrivenContextShm (shm_name=lmcache_l1_pool_lmcache-mp-e2e, pool_size=...)
   LMCache INFO: Worker engine-driven context registered (instance_id=..., mode=SHM, groups=1)

``Creating EngineDrivenContextShm`` confirms the workers attached the
shared-memory pool. If the worker instead logs
``Creating EngineDrivenContextInline`` (possibly preceded by
``Failed to initialize SHM context ...``), it fell back to the inline
transport: re-check the server's ``--shm-name`` / ``--no-l1-use-lazy`` flags
and the ``/dev/shm`` capacity. The later
``Worker engine-driven context registered (...)`` line reports the mode the
server advertised (``SHM`` or ``inline``), not whether attachment succeeded.

.. note::

   Leave NPU memory headroom for transient transfer buffers inside the worker:
   keep ``--gpu-memory-utilization`` at or below ``0.8`` instead of the usual
   ``0.9``, because the retrieve path allocates temporary device buffers on top
   of vLLM's profiled budget.

3. Verification
---------------

Send the same long prompt twice with ``temperature: 0``:

.. code-block:: bash

   curl -s http://localhost:8900/v1/chat/completions \
       -H 'Content-Type: application/json' \
       -d '{"model":"qwen3","messages":[{"role":"user","content":"<long prompt>"}],"max_tokens":100,"temperature":0}'

* The server log shows ``Stored ... tokens`` for the first request and
  ``Retrieved ... tokens`` for the second.
* The vLLM request log shows ``External prefix cache hit rate`` growing above
  zero.
* The two responses are identical, which confirms the KV round-trip is correct
  for this single-format model.
