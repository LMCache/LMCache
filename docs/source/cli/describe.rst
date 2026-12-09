lmcache describe
================

The ``lmcache describe`` command shows the detailed status of a running
service. Two targets are supported:

- ``kvcache`` — the LMCache KV cache service (health, L1 storage, registered
  models, L2 adapters).
- ``engine`` — the inference engine (vLLM) LMCache is paired with (model,
  context window, health, in-flight requests).

KV Cache Service (``kvcache``)
------------------------------

.. code-block:: bash

   lmcache describe kvcache --url http://localhost:8000

.. code-block:: text

   ============ LMCache KV Cache Service ============
   Health:                                         OK
   URL:                         http://localhost:8000
   Engine type:                           BlendEngine
   Chunk size:                                    256
   L1 capacity (GB):                            60.00
   L1 used (GB):                        42.30 (70.5%)
   Eviction policy:                               LRU
   Cached objects:                               1024
   Active sessions:                                 3
   -------- Cache hits (since server start) ---------
   Lookup requested (tokens):                    1024
   Lookup hits (tokens):                          768
   Lookup hit rate (%):                         75.00
   L1 hits (tokens):                              512
   L2 hits (tokens):                              256
   Request hit rate (%):                        77.70
   ---- Model: meta-llama/Llama-3.1-70B-Instruct ----
   Model:           meta-llama/Llama-3.1-70B-Instruct
   World size:                                      4
   GPU IDs:                                0, 1, 2, 3
   Num layers:                                     80
   Num blocks:                                   2048
   Cache size per token (bytes):               327680
   --- Kernel group 0 (meta-llama/Llama-3.1-70B-Instruct) ---
   Kernel group index:                              0
   Engine group index:                              0
   Object group index:                              0
   Num layers:                                     80
   Slots per block:                               128
   Dtype:                               torch.float16
   MLA:                                         False
   Attention backend:    vLLM non-MLA flash attention
   Engine KV shape:          NL x [2, NB, BS, NH, HS]
   Engine KV tensor shape: 80 x [2, 2048, 128, 8, 128]
   ------------- L2: NixlStoreL2Adapter -------------
   Type:                           NixlStoreL2Adapter
   Health:                                         OK
   Backend:                                 nixl_rdma
   Stored objects:                                512
   Pool used:                       480 / 512 (93.8%)
   ==================================================

The output shows:

- **Overview** — health status, engine type, chunk size.
- **L1 storage** — capacity, usage, eviction policy, cached object count.
  On a server with several L1s (repeated ``--l1-manager``), these lines are
  totals across all L1s, the eviction line lists each distinct policy, and
  each L1 gets its own section:

  .. code-block:: text

     L1 capacity (GB):                             3.00
     L1 used (GB):                          0.00 (0.0%)
     Eviction policy:                          LRU, ARC
     Cached objects:                                  0
     Active sessions:                                 0
     -------------------- L1: hot ---------------------
     Tag:                                           hot
     Backend:                                      dram
     Capacity (GB):                                1.00
     Used (GB):                             0.00 (0.0%)
     Cached objects:                                  0
     Eviction policy:                               LRU
     -------------------- L1: warm --------------------
     Tag:                                          warm
     Backend:                                      dram
     Capacity (GB):                                2.00
     Used (GB):                             0.00 (0.0%)
     Cached objects:                                  0
     Eviction policy:                               ARC

  In ``--format json`` output, these sections form the ``l1_managers`` list.
- **Cache hits** — lookup hit counts and rates since the server started, read
  from the server's ``/metrics`` and summed over all models and cache salts.
  *Lookup hit rate* counts the chunk-aligned tokens LMCache can serve, and
  *L1 hits* + *L2 hits* = *Lookup hits*. *Request hit rate* divides by the
  whole prompt and includes the engine's own prefix-cache hits. Rows show
  ``N/A`` if ``/metrics`` is unavailable, and a rate shows ``N/A`` before the
  first lookup. In ``--format json`` output, this is the ``cache_hits`` object.
- **Registered models** — per-model KV cache layout: a context-wide summary
  followed by one kernel group section per kernel group, each with the engine
  KV tensor shape (symbolic and concrete), attention backend, and group geometry.
- **L2 adapters** — type, health, backend, stored objects, and utilization.

Inference Engine (``engine``)
-----------------------------

``describe engine`` inspects the vLLM inference engine instead of the LMCache
service, reading only the engine's own HTTP endpoints (``/v1/models``,
``/health``, ``/metrics``).

.. code-block:: bash

   lmcache describe engine --url http://localhost:8000

.. code-block:: text

   ================ Inference Engine ================
   Model:                  meta-llama/Llama-3.1-8B-Instruct
   Max context (tokens):   131072
   Status:                 OK
   Running requests:       3
   -------- Cache hits (since engine start) ---------
   Prefix cache queries (tokens):                1088
   Prefix cache hits (tokens):                    512
   Prefix cache hit rate (%):                   47.10
   External cache queries (tokens):               576
   External cache hits (tokens):                  544
   External cache hit rate (%):                 94.40
   ==================================================

The output shows:

- **Model** and **Max context** — the served model id and its maximum context
  length, from ``/v1/models``.
- **Status** — ``OK`` / ``UNHEALTHY`` from the engine's ``/health`` probe.
- **Running requests** — in-flight requests, summed from the
  ``vllm:num_requests_running`` metric. Shows ``N/A`` if metrics are disabled
  or unreachable.
- **Cache hits** — token counts and hit rates since the engine started, read
  from the engine's ``/metrics`` and summed over all series. *Prefix cache* is
  vLLM's own GPU prefix cache. *External cache* is the KV connector (LMCache);
  vLLM asks it only about the tokens its prefix cache missed. Without a KV
  connector the external counts stay at ``0``. A rate shows ``N/A`` until its
  cache has been queried, and every row shows ``N/A`` if ``/metrics`` is
  unavailable. In ``--format json`` output, this is the ``cache_hits`` object.

Only the ``/v1/models`` fetch is required: if ``/health`` or ``/metrics`` is
unavailable the command still reports what it can rather than failing.
``/metrics`` is optional for both targets, so it gets a 2-second timeout. The
timeout bounds inactivity (connecting and each read): a ``/metrics`` that hangs
delays the report by about 2 seconds, but one that keeps sending data slowly
can take longer.

.. code-block:: bash

   lmcache describe engine --url http://localhost:8000 --format json

.. code-block:: json

   {
     "title": "Inference Engine",
     "metrics": {
       "model": "meta-llama/Llama-3.1-8B-Instruct",
       "max_context": 131072,
       "status": "OK",
       "running_requests": 3,
       "cache_hits": {
         "prefix_cache_query_tokens": 1088,
         "prefix_cache_hit_tokens": 512,
         "prefix_cache_hit_rate": 47.1,
         "external_cache_query_tokens": 576,
         "external_cache_hit_tokens": 544,
         "external_cache_hit_rate": 94.4
       }
     }
   }

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Flag
     - Description
   * - ``target``
     - What to describe (positional, required): ``kvcache`` or ``engine``.
   * - ``--url``
     - Server URL. Defaults per target: ``http://localhost:8080`` for
       ``kvcache``, ``http://localhost:8000`` for ``engine``.
   * - ``--api-key-file PATH``
     - API key file for a server that requires one (``kvcache`` only). See
       :ref:`cli-authentication`.
   * - ``--format``
     - Output format: ``terminal`` (default) or ``json``.
   * - ``--output PATH``
     - Save metrics to a file (format follows ``--format``).
   * - ``-q`` / ``--quiet``
     - Suppress stdout output. Exit code only.

JSON Output
-----------

Use ``--format json`` for machine-readable output. Models, kernel groups, and
L2 adapters are collected into lists for easy programmatic access:

.. code-block:: bash

   lmcache describe kvcache --url http://localhost:8000 --format json

.. code-block:: json

   {
     "title": "LMCache KV Cache Service",
     "metrics": {
       "health": "OK",
       "url": "http://localhost:8000",
       "engine_type": "BlendEngine",
       "chunk_size": 256,
       "l1_capacity_gb": 60.0,
       "l1_used_gb": "42.30 (70.5%)",
       "eviction_policy": "LRU",
       "cached_objects": 1024,
       "active_sessions": 3,
       "cache_hits": {
         "lookup_requested_tokens": 1024,
         "lookup_hit_tokens": 768,
         "lookup_hit_rate": 75.0,
         "l1_hit_tokens": 512,
         "l2_hit_tokens": 256,
         "request_hit_rate": 77.7
       },
       "models": [
         {
           "model": "meta-llama/Llama-3.1-70B-Instruct",
           "world_size": 4,
           "gpu_ids": "0, 1, 2, 3",
           "num_layers": 80,
           "num_blocks": 2048,
           "cache_size_per_token": 327680
         }
       ],
       "kernel_groups": [
         {
           "model": "meta-llama/Llama-3.1-70B-Instruct",
           "kernel_group_idx": 0,
           "engine_group_idx": 0,
           "object_group_idx": 0,
           "num_layers": 80,
           "slots_per_block": 128,
           "dtype": "torch.float16",
           "is_mla": false,
           "attention_backend": "vLLM non-MLA flash attention",
           "engine_kv_shape": "NL x [2, NB, BS, NH, HS]",
           "engine_kv_concrete_shape": "80 x [2, 2048, 128, 8, 128]"
         }
       ],
       "l2_adapters": [
         {
           "type": "NixlStoreL2Adapter",
           "health": "OK",
           "backend": "nixl_rdma",
           "stored_object_count": 512,
           "pool_used": "480 / 512 (93.8%)"
         }
       ]
     }
   }

Shared DRAM
-----------

When all KV registrations use the same CUDA device and that device shares host
DRAM with a local DRAM L1, the terminal shows the device, the serving node's
``MemAvailable`` estimate and source, and the local DRAM L1 configured size.
On these systems the GPU and the local L1 draw from the same physical memory.
As in the overview, the terminal divides bytes by 1024³ and labels the result GB.
When other L1 tiers are present the section also shows capacity and usage
for the local DRAM L1 managers. In an all-local-DRAM deployment those totals
are already visible in the overview.

The daemon samples ``MemAvailable`` even for a remote client. A container may
have a lower allocation limit. An unavailable sample displays as ``N/A``.
JSON output includes exact byte counts for availability, configured size,
allocator capacity and usage.

Engine KV Shape Abbreviations
-----------------------------

The ``engine_kv_shape`` field uses short names from the ``EngineKVFormat`` enum:

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Abbrev
     - Meaning
   * - NB
     - num_blocks
   * - NL
     - num_layers
   * - BS
     - block_size
   * - NH
     - num_heads
   * - HS
     - head_size
   * - PBS
     - page_buffer_size (NB × BS)
