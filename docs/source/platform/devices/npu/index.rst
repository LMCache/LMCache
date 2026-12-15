.. SPDX-License-Identifier: Apache-2.0

Ascend NPU
==========

The ``npu`` backend runs LMCache on Ascend NPUs with
`vLLM-Ascend <https://github.com/vllm-project/vllm-ascend>`_ as the serving
engine. The in-tree device package
(``lmcache/v1/platform/devices/npu``) implements the community ``DeviceSpec``
and ``DeviceOps`` interfaces, the per-layer IPC wrapper, event IPC, cache
context, and host-memory pinning, and the multiprocess (MP) block-transfer
kernel is built in-tree as ``lmcache.npu_ops``.

NPU supports both multiprocess (MP) transfer modes and, unlike the
engine-driven backends, defaults to **LMCache-driven** transfer. That default
is required for multi-plane MLA/DSA models such as DeepSeek-V4.

.. note::

   This page and its subpages document MP mode only. The legacy in-process
   connector is out of scope.

Prerequisites
-------------

Validated on Atlas A2/A3 (Ascend 910B/910C). Atlas A5 is planned but not yet
supported, and Atlas 300I Duo is not supported.

- CANN Toolkit >= 9.1.0 and Ascend driver >= 26.1.
- CMake >= 3.17, which builds ``lmcache.npu_ops`` from source.
- Python >= 3.10.
- PyTorch >= 2.10.0 with the ``torch_npu`` package.
- vLLM and vLLM-Ascend >= 0.23.0.
- An Ascend container as described in the official `vLLM-Ascend installation
  guide <https://docs.vllm.ai/projects/ascend/en/latest/getting_started/installation.html>`_;
  :doc:`mp_mode` lists the changes the deployment guides make to its
  ``docker run`` command.

Installation
------------

Install LMCache and the LMCache-Ascend plugin from source in the same Python
environment (the same commands as the *Ascend NPU* tab of
:ref:`installation_guide`):

.. code-block:: bash

   git clone https://github.com/LMCache/LMCache.git
   cd LMCache

   pip install -r requirements/build.txt
   TORCH_DEVICE_BACKEND_AUTOLOAD=0 pip install -v --no-build-isolation -e .
   cd ..

   git clone --recurse-submodules https://github.com/LMCache/LMCache-Ascend.git
   cd LMCache-Ascend
   pip install -v --no-build-isolation -e .

Two things in the LMCache step are specific to the NPU build.
``--no-build-isolation`` builds inside the current environment, so
``requirements/build.txt`` must be installed first: its ``grpcio-tools``
generates the gRPC bindings that ``lmcache server`` needs, and an editable
build only warns when it has to skip them, leaving ``lmcache server`` unable
to load its runtime. ``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` keeps ``torch_npu``
out of the build: ``setup.py`` imports torch to detect the device, and with
the CANN runtime loaded the protoc embedded in ``grpcio-tools`` crashes
inside ``build_py``.

The ``third_party/hcomm`` submodule must match the container's CANN version.
Check the installed CANN version, switch the submodule to the matching tag
from `the hcomm repository <https://gitcode.com/cann/hcomm>`_, then build:

.. code-block:: bash

   ls /usr/local/Ascend        # e.g. 8.5.0 means CANN 8.5
   cd third_party/hcomm
   git fetch --tags
   git checkout v8.5.0         # tag matching the CANN version
   cd ../..
   pip install -v --no-build-isolation -e .

Use matching revisions of the two repositories: the same version number for
both releases, or ``main`` with ``dev``.

Verify the installation:

.. code-block:: bash

   pip show lmcache lmcache-ascend     # both installed editable
   python -c "import lmcache.npu_ops"   # MP kernel, built in-tree
   python -c "import lmcache_ascend"
   lmcache server --help | grep supported-transfer-mode

``lmcache.npu_ops`` is built when the LMCache install finds the CANN toolkit
and ``torch_npu`` and an NPU is visible (``npu-smi``). On a build host without
the NPU driver, set ``SOC_VERSION`` (for example ``Ascend910B3``) before
installing LMCache; ``BUILD_WITH_ASCEND=1`` selects the build unconditionally.
Build profiles are tried by name, so ``ascend`` is checked before ``cuda``:
on a host with both an NPU and CUDA GPUs only the Ascend extension is built;
set ``BUILD_WITH_CUDA=1`` to build the CUDA extension there instead.

LMCache selects ``npu`` automatically when ``torch.npu`` reports an
available device. To pin the backend, set:

.. code-block:: bash

   export LMCACHE_DEVICE_BACKEND=npu

With the backend pinned, startup fails when the environment has no
``torch.npu`` module instead of falling back to the CPU stub.

Running vLLM-Ascend with LMCache
--------------------------------

Start the LMCache server:

.. code-block:: bash

   lmcache server --chunk-size 128 --l1-size-gb 50 \
       --eviction-policy LRU --no-l1-use-lazy

On NPU, using ``--no-l1-use-lazy`` is recommended. It keeps L1 as one
contiguous pinned arena and avoids per-context host-registration overhead.

Wait for ``LMCache INFO: LMCache gRPC cache server is running on
localhost:5555`` before starting vLLM. The server defaults to
``--supported-transfer-mode lmcache_driven``, which is also the NPU worker
default, so no transfer-mode flag is needed. ``--chunk-size`` is a minimum:
the connector rounds it up to a multiple of the vLLM cache-group alignment.
128 matches the Ascend block size for single-KV-format models, while
DeepSeek-V4 requires 4096 because its packed MLA/DSA layout is designed for
4096-token chunks. Size ``--l1-size-gb`` so that the whole working set fits;
otherwise LRU eviction turns hits back into misses.

Then start vLLM-Ascend with ``LMCacheMPConnector``. The model flags and the
Ascend environment are the same as for a run without LMCache; see the
`vLLM-Ascend tutorials
<https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/index.html>`_
for them:

.. code-block:: bash

   vllm serve <model> \
       ... \
       --kv-transfer-config '{
         "kv_connector": "LMCacheMPConnector",
         "kv_role": "kv_both"
       }'

Leave ``lmcache.mp.mp_transfer_mode`` unset (or set it to ``auto``): on NPU
it resolves to ``lmcache_driven``. The connector reaches the server at
``localhost:5555`` by default, and each worker logs the resolved mode:

.. code-block:: text

   LMCache INFO: Creating transfer context (device_type=npu, mode=lmcache_driven)

While measuring cache hits, add ``--no-enable-prefix-caching`` so that they
are attributable to LMCache rather than to vLLM's internal prefix cache (see
the Tips in :doc:`lmcache_driven`). For the container setup shared by the
deployment guides, and for complete walkthroughs (DeepSeek-V4, Qwen3-32B),
see :doc:`mp_mode`, :doc:`lmcache_driven`, and :doc:`engine_driven`.

Multiprocess event IPC
----------------------

The ``lmcache_driven`` transfer mode requires NPU interprocess events. The
presence of ``torch.npu.Event`` and ``Event.from_ipc_handle`` alone does not
guarantee that the installed torch_npu, CANN and driver support them.

During KV-cache registration, LMCache checks the event API and attempts to
construct ``Event(interprocess=True)`` on the target device. If construction
fails, registration raises ``RuntimeError`` with the target device and the
original runtime error. No ordinary-event fallback is used.

This capability check does not record or export the temporary event, or verify
cross-process handle import and synchronization.

Engine-driven mode
------------------

To use engine-driven transfer instead, select it on both sides. On the
server, also create a named shared-memory pool:

.. code-block:: bash

   lmcache server --chunk-size 128 --l1-size-gb 20 \
       --supported-transfer-mode engine_driven \
       --shm-name lmcache-mp-e2e --no-l1-use-lazy

On the worker, override the transfer mode in the connector configuration:

.. code-block:: json

   "kv_connector_extra_config": {
     "lmcache.mp.mp_transfer_mode": "engine_driven"
   }

``--shm-name`` and ``--no-l1-use-lazy`` must be passed together: with the
default lazy L1 allocation the server ignores the name and logs a warning,
and the workers fall back to the slow inline transport. The pool is created
under ``/dev/shm`` as ``lmcache_l1_pool_<name>``, so the container's
``--shm-size`` must be at least ``--l1-size-gb``. Keep
``--gpu-memory-utilization`` at or below 0.8 because the retrieve path
allocates transient device buffers on top of vLLM's profiled budget.

This is the short version; see :doc:`engine_driven` for the full guide.

Supported KV cache formats
--------------------------

* **LMCache-driven:** standard GQA/MHA layouts, MLA/DSA multi-plane layouts
  (``latent`` and ``rope`` plus optional ``dsa`` and ``scale`` planes, for
  example DeepSeek-V4), and hybrid Mamba models (for example Qwen3.5) with
  ``--mamba-cache-mode align``. The IPC wrapper
  moves each per-layer K/V pair or multi-plane tuple through ``torch_npu``
  storage IPC.
* **Engine-driven:** single KV-cache format models with standard GQA/MHA
  layouts only.

See :doc:`mp_mode` for the full transfer-mode matrix, supported model
families, and limitations.

Validation
----------

Run the backend tests on a host with an Ascend NPU:

.. code-block:: bash

   python -m pytest -q -rs tests/v1/platform/devices/npu

Tests that need an NPU skip when no device can be opened; skipped cases are
not hardware validation.

For an end-to-end check, send the same long prompt twice with
``temperature: 0``. The first request stores KV chunks and the second
retrieves them: the server log shows ``Stored ... tokens`` and
``Retrieved ... tokens``, and vLLM's ``External prefix cache hit rate`` rises
above zero.

.. _npu-troubleshooting:

Troubleshooting
---------------

``lmcache server`` exits with ``This installation is missing LMCache's generated gRPC bindings``
   The editable build skipped the generator because ``grpcio-tools`` was not
   installed. From the repository root, run:

   .. code-block:: bash

      pip install -r requirements/proto.txt
      python lmcache/v1/transport/grpc/_proto_gen/_generate.py

   Alternatively, install ``requirements/build.txt`` before reinstalling
   LMCache.

``ImportError: NPU MP ops require the in-tree lmcache.npu_ops extension``
   ``lmcache.npu_ops`` was not built: the install saw neither ``npu-smi`` nor
   ``SOC_VERSION``. Set ``SOC_VERSION`` (or ``BUILD_WITH_ASCEND=1``) and
   reinstall LMCache.

``pip install -e .`` is killed by a segfault (exit -11) inside ``build_py``
   ``setup.py`` imported torch with ``torch_npu`` auto-loaded and the CANN
   runtime took over the embedded protoc. Reinstall with
   ``TORCH_DEVICE_BACKEND_AUTOLOAD=0``.

KV-cache registration raises ``RuntimeError`` on ``Event(interprocess=True)``
   The installed torch_npu, CANN, or driver cannot create NPU interprocess
   events, and there is no fallback. Check them against the versions in
   `Prerequisites`_.

Workers log ``Creating EngineDrivenContextInline`` (``engine_driven`` only)
   The named shared-memory pool was not attached. Pass ``--shm-name`` and
   ``--no-l1-use-lazy`` together and check the ``/dev/shm`` capacity; see
   :doc:`engine_driven` for the full log sequence.

``third_party/hcomm`` fails to build, or HCCL fails at runtime
   The submodule tag does not match the container's CANN version. Check out
   the matching tag and rebuild LMCache-Ascend (see `Installation`_).

Lazy L1 falls back on some Ascend drivers
   Some Ascend drivers expose a host registration only to the ACL context
   that created it, so other devices cannot reuse the mapping. LMCache
   probes the driver at startup and falls back to the eager allocator
   instead of degrading every transfer (observed on HDK 26.1.1).

   Always use ``--no-l1-use-lazy`` on NPU. The eager allocator uses pinned
   host memory that is DMA-ready on every device, keeps L1 contiguous, and is
   the safer choice when L2 adapters, P2P, or O_DIRECT are used.

``--l1-init-size-gb`` has no effect with ``--no-l1-use-lazy``
   The eager allocator pins the full ``--l1-size-gb`` at startup and keeps it
   resident. Size it against host memory; a very large L1 increases startup
   time and RSS.

MP mode documentation
---------------------

* :doc:`mp_mode` -- transfer-mode matrix, supported models and limitations,
  and the container setup shared by the deployment guides.
* :doc:`lmcache_driven` -- full LMCache-driven deployment guide.
* :doc:`engine_driven` -- full engine-driven deployment guide.
* :doc:`hybrid_mamba` -- hybrid Mamba models (Qwen3.5 / Qwen3.6 / Qwen3.8).

.. toctree::
   :hidden:
   :maxdepth: 2

   mp_mode
   lmcache_driven
   engine_driven
   hybrid_mamba
