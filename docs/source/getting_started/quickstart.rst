.. _quickstart:

Quickstart
==========

This guide helps you get LMCache running end-to-end in a couple of minutes. Use the tabs below to switch the engine. Steps are the same; only the libraries and launch commands change.

.. tab-set::
   :sync-group: engine

   .. tab-item:: vLLM

      **Install LMCache**

      .. code-block:: bash

         uv venv --python 3.12
         source .venv/bin/activate
         uv pip install lmcache vllm

      .. note::
         The legacy InProcess implementation and its documentation now live in
         `LMCache_inprocess <https://github.com/LMCache/LMCache_inprocess>`_.

      LMCache runs as a standalone multiprocess (MP) service and vLLM attaches
      through ``LMCacheMPConnector``. This deployment exposes management and
      observability endpoints and lets multiple engine instances share a cache.

      .. tab-set::
         :sync-group: vllm-mode

         .. tab-item:: MP mode (recommended)
            :sync: mp

            Start the LMCache server. ``--host`` / ``--port`` set the request
            address vLLM connects to; ``--transport`` selects gRPC (the default)
            or the deprecated ZMQ. The defaults are spelled out here so the two
            commands line up:

            .. code-block:: bash

               # chunk-size 16 is an illustrative demo value so a short
               # prompt produces visible cache traffic; use the default
               # (256) in production.
               lmcache server \
                   --host localhost --port 5555 \
                   --l1-size-gb 20 --eviction-policy LRU --chunk-size 16

            The request port (``--port``, default **5555**) accepts connections
            from vLLM; the HTTP frontend (default **8080**) serves the
            management and metrics endpoints. See :doc:`../mp/configuration`
            for the full list of ``lmcache server`` and connector options.

            Start vLLM with the MP connector in a separate terminal. Point the
            connector at the server above via ``lmcache.mp.host`` /
            ``lmcache.mp.port`` in ``kv_connector_extra_config``. The host may
            include a transport prefix: ``tcp://`` for ZMQ or ``grpc://`` for
            gRPC. A bare ``host``/``host:port`` is also accepted and is
            normalized to ``grpc://`` automatically. ZMQ endpoints still work
            but are deprecated. See :doc:`/mp/request_transport` for supported
            endpoint schemes and transport-selection behavior:

            .. code-block:: bash

               vllm serve Qwen/Qwen3-8B \
                   --port 8000 --kv-transfer-config \
                   '{"kv_connector":"LMCacheMPConnector", "kv_role":"kv_both", "kv_connector_extra_config": {"lmcache.mp.host": "localhost", "lmcache.mp.port": 5555}}'

            .. note::
               **Where does** ``LMCacheMPConnector`` **resolve to?** This depends on your vLLM version:

               - **vLLM < 0.20.0** -- ``"kv_connector":"LMCacheMPConnector"`` always
                 resolves to vLLM's built-in
                 ``vllm.distributed.kv_transfer.kv_connector.v1.LMCacheMPConnector``;
                 there is no way to redirect it to the LMCache-shipped implementation.

               - **vLLM 0.20.x and 0.21.x** -- vLLM can load an external
                 connector module, but the LMCache-shipped implementation does
                 not import on these releases (it needs
                 ``vllm.v1.kv_cache_interface.KVCacheSpecKind``, added in vLLM
                 0.22.0). Keep ``"kv_connector":"LMCacheMPConnector"`` without
                 ``kv_connector_module_path`` so vLLM's built-in connector is used.

               - **vLLM >= 0.22.0** -- ``"kv_connector":"LMCacheMPConnector"`` still
                 defaults to vLLM's built-in connector, but you can opt in to the
                 LMCache-shipped implementation
                 (:mod:`lmcache.integration.vllm.lmcache_mp_connector`) by adding
                 ``kv_connector_module_path``:

                 .. code-block:: bash

                    vllm serve Qwen/Qwen3-8B \
                        --port 8000 --kv-transfer-config \
                        '{"kv_connector":"LMCacheMPConnector", "kv_connector_module_path":"lmcache.integration.vllm.lmcache_mp_connector", "kv_role":"kv_both"}'

                 The LMCache-shipped connector tracks the latest LMCache server
                 protocol and ships fixes/features ahead of the version vendored
                 into vLLM, so prefer it whenever you are on vLLM 0.22.0 or newer.

            To set a client minimum in ``kv_connector_extra_config``, see the
            vLLM example in :doc:`/mp/chunk_size_negotiation`.

            **Test** -- open a new terminal and send two requests whose
            prompts share a prefix:

            **First request**

            .. code-block:: bash

               curl http://localhost:8000/v1/completions \
                 -H "Content-Type: application/json" \
                 -d '{
                   "model": "Qwen/Qwen3-8B",
                   "prompt": "Qwen3 is the latest generation of large language models in Qwen series, offering a comprehensive suite of dense and mixture-of-experts",
                   "max_tokens": 100,
                   "temperature": 0.7
                 }'

            **Second request**

            .. code-block:: bash

               curl http://localhost:8000/v1/completions \
                 -H "Content-Type: application/json" \
                 -d '{
                   "model": "Qwen/Qwen3-8B",
                   "prompt": "Qwen3 is the latest generation of large language models in Qwen series, offering a comprehensive suite of dense and mixture-of-experts (MoE) models",
                   "max_tokens": 100,
                   "temperature": 0.7
                 }'

            **You should see LMCache logs like this** -- in MP mode the
            store/retrieve logs come from the standalone ``lmcache server``
            process, one entry per chunk.

            **First request** -- cache is empty, so every aligned chunk is
            offloaded:

            .. code-block:: text

               [2026-04-22 19:49:56,316] LMCache INFO: Stored 16 tokens in 0.023 seconds (server.py:390:lmcache.v1.multiprocess.server)
               [2026-04-22 19:49:56,555] LMCache INFO: Stored 16 tokens in 0.005 seconds (server.py:390:lmcache.v1.multiprocess.server)
               [2026-04-22 19:49:56,691] LMCache INFO: Stored 16 tokens in 0.005 seconds (server.py:390:lmcache.v1.multiprocess.server)
               ...

            **Second request** -- the shared prefix is retrieved from CPU
            RAM; only the new tail is stored:

            .. code-block:: text

               [2026-04-22 19:50:04,686] LMCache INFO: Retrieved 16 tokens in 0.003 seconds (server.py:573:lmcache.v1.multiprocess.server)
               [2026-04-22 19:50:04,832] LMCache INFO: Stored 16 tokens in 0.005 seconds (server.py:390:lmcache.v1.multiprocess.server)
               [2026-04-22 19:50:04,968] LMCache INFO: Stored 16 tokens in 0.005 seconds (server.py:390:lmcache.v1.multiprocess.server)
               ...

            For request-level statistics (hit ratio, bytes transferred) see
            :doc:`../mp/observability/index`.

   .. tab-item:: SGLang

      .. important::
         The SGLang integration currently supports only MP (multi-process)
         mode. LMCache must run as a standalone server; in-process mode is not
         supported. Use an SGLang version that contains `SGLang PR #38652
         <https://github.com/sgl-project/sglang/pull/38652>`_ and an LMCache
         version that contains `LMCache PR #4828
         <https://github.com/LMCache/LMCache/pull/4828>`_.

      **Install SGLang**

      .. code-block:: bash

         uv venv --python 3.12
         source .venv/bin/activate
         uv pip install --prerelease=allow lmcache "sglang"

      To run SGLang in a container instead, use ``lmcache/sglang``: the
      official SGLang release image with the matching LMCache wheel
      installed. The ``sglang.launch_server`` command below is the same.

      **Configure the LMCache connection**

      .. code-block:: bash

         cat > lmcache_config.yaml <<'EOF'
         mp_host: 127.0.0.1
         mp_port: 5555
         EOF

      ``mp_host`` and ``mp_port`` identify the standalone LMCache request
      server. A bare host uses the default gRPC transport.

      To set a client minimum under ``extra_config``, see the SGLang example
      in :doc:`/mp/chunk_size_negotiation`.

      Engine-driven transfer can be selected under ``extra_config`` with the
      same name as the vLLM connector:

      .. code-block:: yaml

         mp_host: 127.0.0.1
         mp_port: 5555
         extra_config:
           lmcache.mp.mp_transfer_mode: engine_driven

      **Start the LMCache server**

      .. code-block:: bash

         # A small chunk size makes cache reuse visible with the short demo
         # prompts below. Use the default (256) for production workloads.
         lmcache server \
           --host 127.0.0.1 --port 5555 \
           --l1-size-gb 10 --eviction-policy LRU --chunk-size 16 \
           --supported-transfer-mode auto

      The server command above enables both transfer protocols. The client and
      server transfer modes must be compatible; a server dedicated to one mode
      can instead use ``lmcache_driven`` or ``engine_driven``.

      If workers use the engine-driven path, also pass
      ``--shm-name lmcache_pool --no-l1-use-lazy`` so KV chunks move through a
      shared-memory pool.  Without these flags the server falls back to the
      typed inline transport, which serialises every chunk through the request
      channel and is much slower; see :ref:`mp-transfer-mode`.

      gRPC is the default; the ``grpc://`` scheme is explicit for clarity and
      for the case where a deployment still names ZMQ elsewhere:

      .. code-block:: bash

         cat > lmcache_config.yaml <<'EOF'
         mp_host: grpc://127.0.0.1
         mp_port: 5555
         EOF

      Then start the LMCache server with the matching transport:

      .. code-block:: bash

         lmcache server \
           --host 127.0.0.1 --port 5555 --transport grpc \
           --l1-size-gb 10 --eviction-policy LRU --chunk-size 16

      .. note::
         Object-group separation is enabled by default. Keep it enabled when
         serving a hybrid model so full-attention, sliding-window, and
         recurrent-state cache groups retain their distinct storage semantics.

      **Start SGLang in a separate terminal**

      .. code-block:: bash

         python -m sglang.launch_server \
           --model-path Qwen/Qwen3-8B \
           --host 0.0.0.0 \
           --port 30000 \
           --enable-lmcache \
           --lmcache-config-file "$PWD/lmcache_config.yaml"

      The SGLang process owns the GPU-resident radix cache and connects to the
      LMCache server for external lookup, retrieve, and store operations. The
      server independently manages its CPU and remote cache tiers.

      **Test** -- open a new terminal and send two requests whose prompts
      share a prefix. Clear SGLang's local radix cache between them so the
      second request must retrieve the shared prefix from LMCache.

      **First request**

      .. code-block:: bash

         curl http://localhost:30000/v1/chat/completions \
           -H "Content-Type: application/json" \
           -d '{
             "model": "Qwen/Qwen3-8B",
             "messages": [{"role": "user", "content": "Qwen3 is the latest generation of large language models in Qwen series, offering a comprehensive suite of dense and mixture-of-experts"}],
             "max_tokens": 100,
             "temperature": 0.7
           }'

      **Clear the local SGLang radix cache**

      .. code-block:: bash

         sleep 2  # allow the asynchronous LMCache store to finish
         curl -X POST "http://localhost:30000/flush_cache?timeout=60"

      **Second request**

      .. code-block:: bash

         curl http://localhost:30000/v1/chat/completions \
           -H "Content-Type: application/json" \
           -d '{
             "model": "Qwen/Qwen3-8B",
             "messages": [{"role": "user", "content": "Qwen3 is the latest generation of large language models in Qwen series, offering a comprehensive suite of dense and mixture-of-experts (MoE) models"}],
             "max_tokens": 100,
             "temperature": 0.7
           }'

      The first request populates LMCache. After the local radix cache is
      cleared, the second request retrieves its shared, chunk-aligned prefix
      from the standalone LMCache server. You can confirm the retrieve through
      the server metrics endpoint:

      .. code-block:: bash

         curl -s http://localhost:8080/metrics \
           | grep lmcache_mp_num_chunks_loaded_total

   .. tab-item:: TensorRT-LLM

      .. note::
         This integration depends on the connector preset registry from
         `NVIDIA/TensorRT-LLM PR #12626
         <https://github.com/NVIDIA/TensorRT-LLM/pull/12626>`_ and the
         matching LMCache adapter, neither of which has shipped in a
         stable release yet. Until they do, install both from source:

         .. code-block:: bash

            uv venv --python 3.12
            source .venv/bin/activate

            # LMCache from source (dev branch)
            uv pip install git+https://github.com/LMCache/LMCache.git@dev

            # TensorRT-LLM from source — see NVIDIA's build guide:
            # https://nvidia.github.io/TensorRT-LLM/installation/build-from-source-linux.html

         Once both ship in a stable release, the install command will be:

         .. code-block:: bash

            uv pip install lmcache "tensorrt_llm>=<version>" \
                --extra-index-url https://pypi.nvidia.com

      LMCache integrates with TensorRT-LLM via TRT-LLM's
      **KV Cache Connector** API. In MP mode (``connector: lmcache-mp``),
      LMCache runs as a standalone server. Multiple TRT-LLM workers on the
      same node can share the cache, and the cache survives a TRT-LLM crash.

      .. tab-set::
         :sync-group: trtllm-mode

         .. tab-item:: MP mode
            :sync: mp

            ``PYTHONHASHSEED=0`` must be set in **both** terminals --
            chunk hashing depends on a stable ``hash()``, and the
            server and client must agree on the seed.

            Start the LMCache server:

            .. code-block:: bash

               export PYTHONHASHSEED=0
               lmcache server \
                   --l1-size-gb 10 --eviction-policy LRU --chunk-size 256

            The TensorRT-LLM adapter rounds the server minimum up to a multiple
            of ``KvCacheConfig.tokens_per_block``. See
            :doc:`/mp/chunk_size_negotiation`.

            In a separate terminal, point TRT-LLM at the server via
            ``server_url``:

            .. code-block:: bash

               export PYTHONHASHSEED=0
               python run_trtllm.py

            where ``run_trtllm.py`` contains:

            .. code-block:: python

               from tensorrt_llm import LLM, SamplingParams
               from tensorrt_llm.llmapi.llm_args import (
                   KvCacheConfig, KvCacheConnectorConfig,
               )

               llm = LLM(
                   model="Qwen/Qwen2-1.5B-Instruct",
                   backend="pytorch",
                   kv_cache_config=KvCacheConfig(enable_block_reuse=True),
                   kv_connector_config=KvCacheConnectorConfig(
                       connector="lmcache-mp",
                       server_url="grpc://localhost:5555",
                   ),
               )

               out = llm.generate(["Your prompt here"], SamplingParams(max_tokens=64))
               print(out[0].outputs[0].text)

🎉 **You now have LMCache caching and reusing KV caches across all three engines.**

More MP server options
----------------------

The vLLM MP example above runs ``lmcache server`` locally on the default
ports. Common variations:

**Custom port or remote host** -- by default the connector talks to
``localhost:5555`` over gRPC. To use a different port or a server on another
host, pass ``lmcache.mp.host`` / ``lmcache.mp.port`` in
``kv_connector_extra_config``:

.. code-block:: bash

   vllm serve Qwen/Qwen3-8B --kv-transfer-config \
     '{"kv_connector":"LMCacheMPConnector", "kv_role":"kv_both", "kv_connector_extra_config": {"lmcache.mp.host": "grpc://10.0.0.1", "lmcache.mp.port": 6555}}'

A server started with the deprecated ``--transport zmq`` needs a
``tcp://10.0.0.1`` connector host instead.

**CPU-only (no GPU)** -- the server runs with a ``StubCPUDevice`` and shares
KV tensors with vLLM over POSIX shared memory. Start ``lmcache server``
normally, then set ``lmcache.mp.mp_transfer_mode=lmcache_driven`` on the vLLM
side to enable the zero-copy SHM handle path (the default ``auto`` routing
maps non-CUDA devices to ``engine_driven``, a worker-side gather/scatter
copy path that the server only loads when started with
``--supported-transfer-mode engine_driven`` or ``auto``).  If you keep the
engine-driven path, start the server with ``--shm-name lmcache_pool
--no-l1-use-lazy``; otherwise it falls back to the slow typed inline
transport (see :ref:`mp-transfer-mode`).

**Docker** -- see :doc:`../production/docker_deployment`.

**HTTP management endpoints** (health, clear-cache, status) -- see
:doc:`../mp/http_api`.

Next Steps
----------

- **Performance Testing**: Try the :doc:`benchmarking` section to experience LMCache's performance benefits with more comprehensive examples
- **Production**: Deploy LMCache with Docker or Kubernetes, plus observability and tuning -- see :doc:`../mp/deployment`
