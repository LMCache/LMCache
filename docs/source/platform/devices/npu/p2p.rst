.. SPDX-License-Identifier: Apache-2.0

P2P KV Cache Sharing on Ascend
==============================

This guide covers Ascend-specific configuration for Host-to-Host P2P KV cache
transfers between MP servers over Ascend device RoCE, using native **HIXL**
(``--p2p-transfer-engine hixl``) or **Mooncake TE**
(``--p2p-transfer-engine mooncake_te``).

Shared P2P concepts, flags, and verification steps are covered in
:doc:`/mp/p2p`. See :doc:`index` for installation, :doc:`mp_mode` for container
setup, and :doc:`lmcache_driven` for vLLM startup. This page provides
Ascend-specific requirements and commands for configuring and verifying
device RoCE transfers with HIXL and Mooncake TE. The NIXL/UCX path is
described in :doc:`mp_mode`.

Prerequisites
-------------

On every participating node, first satisfy the common NPU prerequisites in
:doc:`index`, then apply these transport-specific requirements:

* **LMCache with Ascend native ops:** Build LMCache with
  ``BUILD_WITH_ASCEND=1`` for the MP transfer kernels. The NPU backend allocates
  the non-lazy L1 pool with ACL Host memory when using the L1 settings below.
* **CANN & HDK:** For native HIXL, install CANN 9.2.0 or later (with the
  official ``hixl`` and ``acl`` Python packages loaded via the CANN
  environment script). Use a matching CANN/driver combination that satisfies
  the common NPU prerequisites and supports ``LocalCommRes`` version ``1.3``
  on A2/A3.
* **Devices & networking:** Expose the required NPU devices, driver libraries,
  and ``/etc/hccn.conf`` inside the container. Ensure reachability across both
  host listener networks and NPU device RoCE networks.

L1 allocation requirements
--------------------------

The HIXL and Mooncake TE device RoCE configurations below register a single,
fixed, contiguous ACL Host L1 buffer in ``lmcache_driven`` mode:

.. code-block:: text

   --no-l1-use-lazy --shm-name "" --l1-align-bytes 65536

When using ``--l1-manager`` JSON, set ``"use_lazy": false``, ``"shm_name": ""``
and ``"use_hugepages": false`` on the DRAM entry. With HIXL P2P enabled,
the MP server rejects lazy allocation, named SHM and hugepages before
allocating L1. Selecting ``hixl`` does not override these settings.

* Do not enable hugepages, NUMA-specific allocators, GDS, Device-DAX, or named
  SHM (``engine_driven`` is not supported by this recipe).
* Stop inference traffic and remote accesses before shutting down an MP server;
  closing the channel does not drain in-flight remote accesses.

.. note::

   In Ascend A2/A3 tests with CANN 9.2.x, a single 1024 GiB
   ``aclrtMallocHost`` allocation failed with ACL error ``207001``. Keep the
   L1 allocation below 1 TiB and leave headroom for the OS and inference workers.

Native HIXL configuration
-------------------------

Configure the native HIXL backend through environment variables:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Variable
     - Description
   * - ``LMCACHE_HIXL_ENGINE_ID``
     - Required. Unique, reachable ``IP:port`` (or ``[IPv6]:port``) for the
       native HIXL engine, distinct from ``--p2p-advertise-url``.
   * - ``LMCACHE_HIXL_DEVICE_ID``
     - Logical NPU index within ``ASCEND_RT_VISIBLE_DEVICES`` (default: ``0``).
   * - ``LMCACHE_HIXL_CONNECT_TIMEOUT_MS``
     - Peer connection timeout in milliseconds (default: ``10000``).
   * - ``LMCACHE_HIXL_COMM_LISTEN_PORT``
     - Optional override for HIXL's internal communication listen port
       (1--65535), distinct from the Engine ID and metadata ports.

``LMCACHE_HIXL_DEVICE_ID`` is a **logical** index within
``ASCEND_RT_VISIBLE_DEVICES`` (for example, ``ASCEND_RT_VISIBLE_DEVICES=6``
with ``LMCACHE_HIXL_DEVICE_ID=0`` selects physical device 6). Each MP server
uses one logical NPU for HIXL communication; keep local inference devices
visible to the MP server as well so IPC transfers can reach them.

Verify with the transfer-channel benchmark
------------------------------------------

Validate HIXL Host-to-Host transfers before deploying vLLM. Pass
``--shm-name ""`` on both sides to select the ACL Host allocation path (the
benchmark defaults to non-lazy allocation; see :doc:`/cli/tool` for all flags).

**Node A (server):**

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_HIXL_ENGINE_ID=10.0.0.1:6100 \
       python -u -m lmcache.tools.transfer_channel_benchmark \
       --shm-name "" \
       --role server \
       --transfer-channel-type hixl \
       --url 10.0.0.1:7600 \
       --control-url 10.0.0.1:7610 \
       --buffer-size 512MB \
       --page-size 64KB \
       --object-size 16MB \
       --num-objects 4 \
       --num-source-objects 16

Wait for ``[server] ready``, then run **Node B (client READ):**

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_HIXL_ENGINE_ID=10.0.0.2:6101 \
       python -u -m lmcache.tools.transfer_channel_benchmark \
       --shm-name "" \
       --role client \
       --op read \
       --transfer-channel-type hixl \
       --url 10.0.0.1:7600 \
       --listen-url 10.0.0.2:7601 \
       --control-url 10.0.0.1:7610 \
       --buffer-size 512MB \
       --page-size 64KB \
       --object-size 16MB \
       --num-objects 4 \
       --num-source-objects 16 \
       --warmup 5 \
       --iters 30 \
       --verify

Expect ``verify OK``. To test WRITE, restart the server on Node A (so it does
not retain the previous client's registration metadata) and re-run the client
with ``--op write``. Stop the benchmark before starting MP servers so its
ports are released.

Multi-node MP deployment
------------------------

**Step 1 — Start the coordinator** on a reachable host (for example,
``10.0.0.1``). Use the same chunk size on the coordinator and both MP servers
(``4096`` in this example):

.. code-block:: bash

   lmcache coordinator --host 10.0.0.1 --port 9300 --chunk-size 4096

**Step 2 — Start one LMCache MP server per node.** The example shows Node A.
Set ``NODE_IP=10.0.0.2`` and ``INSTANCE_ID=ascend-b`` for Node B. Adjust
``ASCEND_RT_VISIBLE_DEVICES``, ``--chunk-size``, and ``--l1-size-gb`` to match
your model recipe in :doc:`lmcache_driven`.

.. code-block:: bash

   NODE_IP=10.0.0.1
   INSTANCE_ID=ascend-a
   env \
       ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_HIXL_ENGINE_ID="$NODE_IP:6100" \
       lmcache server \
       --host 0.0.0.0 --port 5555 --http-host 0.0.0.0 --http-port 8080 \
       --instance-id "$INSTANCE_ID" \
       --chunk-size 4096 \
       --l1-size-gb 50 \
       --l1-align-bytes 65536 \
       --no-l1-use-lazy \
       --shm-name "" \
       --eviction-policy LRU \
       --coordinator-url http://10.0.0.1:9300 \
       --coordinator-advertise-ip "$NODE_IP" \
       --p2p-rpc-port 9555 \
       --p2p-advertise-url "$NODE_IP:8500" \
       --p2p-transfer-engine hixl

For single-host testing, assign distinct devices and ports to each server. To
repeatedly verify remote P2P hits on Node B without retaining remote chunks in
B's L1, add ``--l2-prefetch-policy skip_l1`` on Node B during validation.
Add ``--no-separate-object-groups`` on both MP servers when reproducing the
validated DeepSeek-V4 or DeepSeek-V4.1 configurations.

**Step 3 — Start vLLM and verify.** Follow :doc:`lmcache_driven` to attach
vLLM on each node and :doc:`/mp/p2p` to check ``/instances`` and ``/status``
(expect ``p2p_state: "registered"`` and ``p2p_peer_count: 1``). With vLLM
prefix caching disabled (``--no-enable-prefix-caching``), send a long prompt
(> 1 full chunk) to Node A and then the same prefix to Node B; confirm nonzero
L2 hits in Node B's MP server logs.

Using Mooncake TE on Ascend
---------------------------

To use Mooncake Transfer Engine over Ascend device RoCE instead of native HIXL,
install ``mooncake-transfer-engine-npu`` with Ascend Direct Transport support
in an environment meeting the common NPU prerequisites in :doc:`index`.
Keep the same L1 allocation flags above and export the Mooncake Ascend settings
on each node (replacing ``eth0`` with your host interface):

.. code-block:: bash

   export HCCL_SOCKET_IFNAME=eth0
   export HCCL_INTRA_ROCE_ENABLE=1
   export MC_TE_PROTOCOL=ascend
   export MC_TE_DEVICE=''
   export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
   export ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":"roce:device","comm_resource_config.listen_port":26666}'
   export ASCEND_BUFFER_POOL=0:0
   export ASCEND_USE_ASYNC_TRANSFER=1
   export ASCEND_AUTO_CONNECT=0
   export ASCEND_USE_SHORT_CONNECTION=0
   export ASCEND_CONNECT_TIMEOUT=10000
   export ASCEND_TRANSFER_TIMEOUT=60000
   export ASCEND_THREAD_POOL_SIZE=1
   export ASCEND_BASE_PORT=16000

Then replace ``hixl`` with ``mooncake_te`` in ``--transfer-channel-type``
(benchmark) or ``--p2p-transfer-engine`` (MP server), and omit
``LMCACHE_HIXL_*``.
