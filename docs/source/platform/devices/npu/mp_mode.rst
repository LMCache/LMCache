.. SPDX-License-Identifier: Apache-2.0

MP Mode on Ascend NPU
=====================

MP mode is the multiprocess deployment architecture of LMCache: the KV cache
is owned by a standalone ``lmcache server`` process, and vLLM attaches to it
through the ``LMCacheMPConnector``. The server owns L1/L2 storage, eviction,
and lookup; the engine talks to it over the MP protocol (gRPC control plane +
shared-memory / device-handle data plane). Compared with running LMCache inside
the vLLM process, this keeps cache work out of the engine loop and allows one
cache to be shared by several engines.

The data plane has two transfer modes, selected with the
``lmcache.mp.mp_transfer_mode`` key in ``kv_connector_extra_config``:

.. list-table::
   :header-rows: 1
   :widths: 18 41 41

   * -
     - ``lmcache_driven``
     - ``engine_driven``
   * - Data path
     - The LMCache server pulls/pushes KV through device IPC handles.
     - The vLLM workers gather/scatter the KV copies themselves, zero-copy
       from a named shared-memory pool.
   * - KV cache formats
     - Standard GQA/MHA; MLA/DSA multi-plane layouts (``latent`` and ``rope``
       plus optional ``dsa`` and ``scale`` planes, for example DeepSeek-V4);
       and hybrid Mamba models (for example Qwen3.5, Qwen3.6, and Qwen3.8; see
       :doc:`hybrid_mamba`).
     - Single KV-cache format models only (standard GQA/MHA, for example
       Qwen3); not Mamba/GDN or MLA/DSA.
   * - Server requirements
     - ``--chunk-size 4096`` for DeepSeek-V4 (see :doc:`lmcache_driven`).
     - ``--shm-name <name> --no-l1-use-lazy`` are mandatory (see
       :doc:`engine_driven`).
   * - Deployment guide
     - :doc:`lmcache_driven`
     - :doc:`engine_driven`

On NPU, leaving ``lmcache.mp.mp_transfer_mode`` unset (or ``auto``) resolves
to ``lmcache_driven``, so DeepSeek-V4 needs no extra setting; to use
``engine_driven`` you must set it explicitly.

Supported models and limitations
--------------------------------

**Supported in MP mode (both transfer modes, where the format applies):**

* Standard dense GQA/MHA models (for example Qwen3).
* Multi-plane MLA/DSA packed KV layouts (for example DeepSeek-V4) when using
  **``lmcache_driven``**.
* Hybrid Mamba models (for example Qwen3.5, Qwen3.6, and Qwen3.8, architecture
  ``Qwen3_5ForConditionalGeneration``) when using **``lmcache_driven``**. The
  flags that match the LMCache recipe, and the Ascend differences, are in
  :doc:`hybrid_mamba`.

In the table above, "MLA/DSA multi-plane layouts" refers to attention KV
layouts, not SSM/Mamba hybrids.

**Not supported in MP mode (current release):**

* Hybrid Mamba models (for example Qwen3.5, Qwen3.6, and Qwen3.8) in
  **``engine_driven``**. Use ``lmcache_driven``.
* ``--mamba-cache-mode all``. These models require ``align``.
* CacheBlend and CacheGen.

**L2 storage and P2P on NPU:**

* L2 adapters (``--l2-adapter``) and peer-to-peer KV sharing (``--p2p-*``;
  see :doc:`/mp/p2p`) move host memory inside the server process and need no
  device support. P2P additionally needs the ``nixl`` package, whose aarch64
  wheel runs without CUDA.
* ``mooncake_store`` runs on NPU with ``"protocol": "ascend"``; with
  ``tcp`` the Mooncake client cannot register its host buffer. The adapter
  needs the extension built with ``BUILD_MOONCAKE=1``, see
  :doc:`/mp/l2_storage/mooncake_store`.
* CUDA-only, hence unavailable on NPU: the cuFile-based GDS backends and
  NIXL device-memory (``VRAM``) regions.

Container setup
---------------

Both deployment guides run the LMCache server and vLLM inside one Ascend
container. Start it with the ``docker run`` command from the `vLLM-Ascend
installation guide
<https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html>`_
for your Atlas product, with two changes for LMCache:

* Bind-mount a persistent directory at ``/workspace`` (create it on the host
  with ``mkdir -p /workspace``, then add ``-v /workspace:/workspace``). The
  guides clone the source trees there, and their ``vllm serve`` examples read
  model weights from ``/workspace/models``.
* For ``engine_driven``, raise ``--shm-size`` to at least the server's
  ``--l1-size-gb``: the named shared-memory pool that ``--shm-name`` creates
  lives under ``/dev/shm``. ``lmcache_driven`` does not use the pool, so the
  value from the installation guide is enough.

Then, inside the container, install LMCache and LMCache-Ascend from source as
described in :doc:`index` and continue with the guide for your transfer mode.

Further reading
---------------

* :doc:`lmcache_driven` -- start the server and vLLM in ``lmcache_driven``
  mode and verify a hit (DeepSeek-V4 example).
* :doc:`engine_driven` -- the same in ``engine_driven`` mode (Qwen3 example).
* :doc:`hybrid_mamba` -- hybrid Mamba models on Ascend: the flags that match
  the :doc:`../../../recipes/qwen3_5` recipe, plus the Ascend differences.
