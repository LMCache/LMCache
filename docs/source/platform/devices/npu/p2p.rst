.. SPDX-License-Identifier: Apache-2.0

P2P KV Cache Sharing on Ascend
==============================

This guide configures Host-to-Host P2P transfers between Ascend MP servers
using either native HIXL or Mooncake Transfer Engine (TE). It covers the
``lmcache_driven`` transfer mode and ordinary DRAM L1. For installation,
container setup and model-specific vLLM arguments, start with
:doc:`lmcache_driven`. For peer discovery and the shared P2P options, see
:doc:`/mp/p2p`.

The inference engine and the P2P transport have different jobs:

.. code-block:: text

   Node A: inference NPU -> local Host L1
                                  |
                       Node B issues a P2P READ
                                  |
   Node B: inference NPU <- local Host L1

Both backends use NPU communication resources even though the P2P payload
is Host memory. The native HIXL backend uses the HIXL Engine directly.
The Mooncake recipe below uses Ascend Direct Transport with HIXL
client/server (CS) communication, device RoCE and asynchronous transfers.

Prerequisites
-------------

On both nodes:

* Build LMCache with Ascend support (``BUILD_WITH_ASCEND=1``)
  so that ``lmcache.npu_ops.alloc_pinned_ptr`` provides pure
  ``aclrtMallocHost`` allocation, without an additional Host registration.
  Rebuild LMCache after changing its native sources; changing Python source
  paths alone does not update ``npu_ops``. Follow :doc:`lmcache_driven` for
  any LMCache-Ascend plugin patches needed by the inference deployment.
* For native HIXL, use CANN 9.2.0 or later stable releases with the official
  ``hixl`` and ``acl`` Python packages supplied by that installation. The
  direct ``hixl.Hixl`` binding first appeared in ``9.2.0-beta.2``; see the
  `upstream Python binding addition
  <https://github.com/hicann/hixl/commit/a5dd1de0a30a0ebbe7e90b84fa9a9bb6c8929477>`_
  and the `9.2.0-beta.2 Python build configuration
  <https://github.com/hicann/hixl/blob/v9.2.0-beta.2/src/python/CMakeLists.txt>`_.
  Load the CANN environment script and ensure both packages and their
  matching shared libraries are visible to the Python interpreter running
  LMCache. Package availability was confirmed in CANN 9.2.1 with ``hixl``
  package version ``0.0.1``. This Python package version is independent of
  the CANN version; package availability alone does not validate transfers.
* Both the native HIXL backend and the Mooncake CS recipe select
  ``LocalCommRes`` version ``1.3``. On A2/A3, this requires CANN Toolkit
  9.1 or later and HDK 25.5 or later. These are communication-runtime
  requirements: CANN 9.1 alone does not supply the direct ``hixl.Hixl``
  Python binding required by the native backend. The Python package
  requirement above does not apply to the Mooncake TE recipe.
* Make the selected NPU devices, driver libraries and the host's
  ``/etc/hccn.conf`` available in the container. Check the selected devices'
  RoCE addresses and link health. The host IP used for listeners is distinct
  from the device RoCE IP in ``hccn.conf``.
* Allow traffic between both nodes' host listeners and device RoCE networks.
  The examples assume host networking. Mooncake also opens dynamic TE and
  communication listeners, so allowing only the ports in LMCache's CLI is
  insufficient on a restricted network.

Check the official packages and LMCache allocator in each target environment:

.. code-block:: bash

   env LMCACHE_DEVICE_BACKEND=npu python -c 'import lmcache; import hixl; import acl; import lmcache.npu_ops as npu_ops; print("HIXL:", hixl.__file__); print("ACL:", acl.__file__); print("Allocator:", npu_ops.__file__); assert all(hasattr(hixl, name) for name in ("Hixl", "MemDesc", "TransferOp", "TransferOpDesc", "TransferStatus")); assert all(hasattr(acl.rt, name) for name in ("get_device", "get_context", "set_context")); assert hasattr(npu_ops, "alloc_pinned_ptr")'
   python -m lmcache.tools.transfer_channel_benchmark --help

An import or ``--help`` check does not initialize a transport or prove that
memory registration succeeds. Run the verified transfer benchmark below
before adding an inference engine.

L1 allocation requirements
--------------------------

For the recipes on this page, use one ordinary, non-lazy DRAM L1 allocation
on each MP server:

.. code-block:: text

   --no-l1-use-lazy --shm-name "" --l1-align-bytes 65536

Keep hugepages disabled and do not select a NUMA-specific allocator, GDS or
Device-DAX L1. Named SHM and lazy pinning use different allocation paths;
they are not substitutes for this ACL Host allocation. In particular,
:doc:`engine_driven` requires named SHM and is outside this recipe.

For a DRAM entry supplied through ``--l1-manager`` JSON, set
``"use_lazy": false``, ``"shm_name": ""`` and ``"use_hugepages": false``
on that entry. Selecting a transfer backend does not override these
settings.

The ordinary Mixed allocator owns the allocation and eventually calls
``aclrtFreeHost``. LMCache initializes the NPU runtime on demand before Host
allocation. HIXL or Mooncake TE registers that allocation for communication
and deregisters it during channel cleanup. Keep L1 and the ACL runtime alive
until cleanup finishes. Stop inference requests, local transfers and peer
access before stopping the servers: closing a channel does not drain
outstanding remote access.

Non-lazy L1 reserves the full configured capacity at startup. Leave room
for the model-serving processes and the operating system. Large allocation,
registration and release operations can take substantial time; choose a
small L1 first, then measure startup and shutdown at the intended capacity.

**Tested capacity boundary:** On A2 (CANN 9.2.1) and A3 (CANN 9.2.0),
a single ``aclrtMallocHost`` allocation of 1023 GiB succeeded, while
1024 GiB (1 TiB) failed with error code ``207001``. Keep the single ACL Host
L1 allocation used by this guide below 1 TiB and reserve memory for the
operating system and other processes. Native HIXL API probes on A2 also
verified registration, READ/WRITE at the beginning, middle and end of the
1023 GiB region, and full cleanup. These are observed boundaries in the
tested environments, not a universal limit across CANN versions; the maximum
HIXL registration size was not independently established.

Devices and endpoints
---------------------

Replace ``10.0.0.1`` (node A), ``10.0.0.2`` (node B) and ``eth0`` with your
host addresses and host network interface. Run each service in a separate
terminal using the installed environment. Use the same backend on both
nodes. The commands set their backend configuration explicitly; they assume
no conflicting transport experiment settings are inherited from the shell.

.. list-table:: Example listeners
   :header-rows: 1
   :widths: 40 30 30

   * - Purpose
     - Node A
     - Node B
   * - Native HIXL Engine
     - ``10.0.0.1:6100``
     - ``10.0.0.2:6101``
   * - Benchmark transfer-channel metadata
     - ``10.0.0.1:7600``
     - ``10.0.0.2:7601``
   * - Benchmark catalog / verification
     - ``10.0.0.1:7610``
     - Connects to A
   * - MP coordinator
     - ``10.0.0.1:9300``
     - Connects to A
   * - MP transfer-channel metadata
     - ``10.0.0.1:8500``
     - ``10.0.0.2:8500``
   * - MP peer gRPC / worker gRPC / HTTP
     - ``9555`` / ``5555`` / ``8080``
     - ``9555`` / ``5555`` / ``8080``

The benchmark needs no coordinator. Stop it before starting the MP servers
so that its native Engine listener is no longer in use. Distinct IPs allow
the two hosts to reuse port numbers. For single-host testing, use different
devices and different ports for every service on the two sides.

``ASCEND_RT_VISIBLE_DEVICES`` selects the process's visible physical devices.
``LMCACHE_HIXL_DEVICE_ID`` is a **logical** index within that list: for
example, ``ASCEND_RT_VISIBLE_DEVICES=6`` with
``LMCACHE_HIXL_DEVICE_ID=0`` selects physical device 6. Native HIXL uses one
logical NPU per MP server. Exposing several devices does not aggregate their
communication bandwidth.

A benchmark process needs only its communication device. An MP server must
also be able to access the devices used by its local inference workers for
IPC transfers. The MP examples expose devices 0 through 7; adjust the mask
to the local model deployment on both the server and vLLM processes.

Native HIXL configuration
-------------------------

.. list-table:: Native backend environment
   :header-rows: 1
   :widths: 43 57

   * - Variable
     - Meaning
   * - ``LMCACHE_HIXL_ENGINE_ID``
     - Required unique, reachable ``IP:port`` for the native Engine.
       It is separate from the transfer-channel metadata endpoint.
   * - ``LMCACHE_HIXL_DEVICE_ID``
     - Logical NPU index; defaults to ``0``.
   * - ``LMCACHE_HIXL_CONNECT_TIMEOUT_MS``
     - Positive connection timeout in milliseconds; defaults to ``10000``.
   * - ``LMCACHE_HIXL_COMM_LISTEN_PORT``
     - Optional HIXL communication listen port (1--65535). Leave unset
       unless the deployment needs an explicit value; it is not the Engine
       or LMCache metadata port.

Mooncake TE configuration
-------------------------

Install a Mooncake package with Ascend Direct Transport support. The
reference configuration below uses the traditional TE Python API from
``mooncake-transfer-engine-npu==0.3.11.post1``. It does not select TENT or
TEV1; do not enable ``MC_USE_TENT`` or ``MC_USE_TEV1`` for this recipe.
Check the module origin if another Mooncake distribution is installed:

.. code-block:: bash

   python -m pip show mooncake-transfer-engine-npu
   python -c 'import mooncake.engine as m; from mooncake.engine import TransferEngine; print(m.__file__)'

For an environment without a conflicting Mooncake installation:

.. code-block:: bash

   python -m pip install 'mooncake-transfer-engine-npu==0.3.11.post1'

The commands below include these transport settings:

.. list-table:: Mooncake Ascend settings
   :header-rows: 1
   :widths: 43 57

   * - Setting
     - Purpose
   * - ``MC_TE_PROTOCOL=ascend``, ``MC_TE_DEVICE=''``
     - Select Ascend Direct Transport. This is different from the generic
       ``rdma`` protocol and its host RDMA device name. ``MC_TE_DEVICE``
       does not select the logical NPU for this recipe.
   * - ``HCCL_SOCKET_IFNAME=eth0``, ``HCCL_INTRA_ROCE_ENABLE=1``
     - Use the selected host interface for sockets and request RoCE,
       including for an intra-host test.
   * - ``ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'``
     - Request HIXL CS communication through the compatible ADXL API.
   * - ``ASCEND_GLOBAL_RESOURCE_CONFIG``
     - Set ``comm_resource_config.protocol_desc`` to ``roce:device`` and
       ``comm_resource_config.listen_port`` to ``26666``.
   * - ``ASCEND_BUFFER_POOL=0:0``
     - Disable the intermediate buffer pool. These numbers describe the
       pool, not NPU indices; a nonzero pool is incompatible with this
       asynchronous recipe.
   * - ``ASCEND_USE_ASYNC_TRANSFER=1``
     - Enable asynchronous native transfers. In the reference TE version,
       the variable's presence enables this mode, even if its value is 0.
   * - ``ASCEND_AUTO_CONNECT=0``, ``ASCEND_USE_SHORT_CONNECTION=0``
     - Use explicit connection management and retain connections.
   * - ``ASCEND_CONNECT_TIMEOUT=10000``, ``ASCEND_TRANSFER_TIMEOUT=60000``
     - Native connect and transfer timeouts, in milliseconds.
   * - ``ASCEND_THREAD_POOL_SIZE=1``, ``ASCEND_BASE_PORT=16000``
     - Fix one dispatch worker and the base for native listener selection.

These are Mooncake-specific settings, not aliases for ``LMCACHE_HIXL_*``.
The traditional transport uses the current NPU device when initializing its
engine; check the selected device in the native logs when comparing it with
HIXL. The benchmark examples expose only physical device 0 on each node.

Transfer-channel benchmark
--------------------------

Use ``lmcache.tools.transfer_channel_benchmark`` with ``--shm-name ""``
on **both** sides to select the ordinary ACL Host allocation path.
Omitting ``--shm-name`` retains the benchmark's default named SHM allocation.
The benchmark defaults to non-lazy allocation: omit ``--use-lazy``. Its CLI
does not accept the MP server's ``--no-l1-use-lazy`` flag.

Each example transfers four 16 MiB objects per iteration (64 MiB total),
with five warmup iterations and 30 measured iterations. The server
registers a 512 MiB buffer containing 16 source objects; the client
registers a 128 MiB buffer (64 MiB payload plus 64 MiB slack).
``--num-source-objects`` must be at least ``--num-objects`` on both sides.
Page size and object size must match.

Use a fresh server process for each client invocation. A server can retain
the previous client's registration metadata; a new client process reusing
the same endpoint may have a different memory address. After a client
finishes, stop the server with Ctrl-C, wait for cleanup, and start it again
before the next run.

HIXL benchmark
~~~~~~~~~~~~~~

**Node A, server terminal:**

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_HIXL_DEVICE_ID=0 \
       LMCACHE_HIXL_ENGINE_ID=10.0.0.1:6100 \
       LMCACHE_HIXL_CONNECT_TIMEOUT_MS=10000 \
       LMCACHE_LOG_LEVEL=INFO \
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
       --num-source-objects 16 \
       --server-timeout 1800

Wait for ``[server] ready``, then run **node B, client terminal**:

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_HIXL_DEVICE_ID=0 \
       LMCACHE_HIXL_ENGINE_ID=10.0.0.2:6101 \
       LMCACHE_HIXL_CONNECT_TIMEOUT_MS=10000 \
       LMCACHE_LOG_LEVEL=INFO \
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

After READ finishes, restart A with its server command above. Wait for
``[server] ready``, then run WRITE on **node B**:

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_HIXL_DEVICE_ID=0 \
       LMCACHE_HIXL_ENGINE_ID=10.0.0.2:6101 \
       LMCACHE_HIXL_CONNECT_TIMEOUT_MS=10000 \
       LMCACHE_LOG_LEVEL=INFO \
       python -u -m lmcache.tools.transfer_channel_benchmark \
       --shm-name "" \
       --role client \
       --op write \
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

Mooncake TE benchmark
~~~~~~~~~~~~~~~~~~~~~

Stop the HIXL benchmark before running this comparison. Use the same devices,
object sizes, iteration counts and memory allocation on both nodes.

**Node A, server terminal:**

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_LOG_LEVEL=INFO \
       HCCL_SOCKET_IFNAME=eth0 \
       HCCL_INTRA_ROCE_ENABLE=1 \
       MC_TE_PROTOCOL=ascend \
       MC_TE_DEVICE='' \
       ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
       ASCEND_BUFFER_POOL=0:0 \
       ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":"roce:device","comm_resource_config.listen_port":26666}' \
       ASCEND_AUTO_CONNECT=0 \
       ASCEND_USE_SHORT_CONNECTION=0 \
       ASCEND_CONNECT_TIMEOUT=10000 \
       ASCEND_TRANSFER_TIMEOUT=60000 \
       ASCEND_THREAD_POOL_SIZE=1 \
       ASCEND_BASE_PORT=16000 \
       ASCEND_USE_ASYNC_TRANSFER=1 \
       python -u -m lmcache.tools.transfer_channel_benchmark \
       --shm-name "" \
       --role server \
       --transfer-channel-type mooncake_te \
       --url 10.0.0.1:7600 \
       --control-url 10.0.0.1:7610 \
       --buffer-size 512MB \
       --page-size 64KB \
       --object-size 16MB \
       --num-objects 4 \
       --num-source-objects 16 \
       --server-timeout 1800

Wait for ``[server] ready``, then run **node B, client terminal**:

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_LOG_LEVEL=INFO \
       HCCL_SOCKET_IFNAME=eth0 \
       HCCL_INTRA_ROCE_ENABLE=1 \
       MC_TE_PROTOCOL=ascend \
       MC_TE_DEVICE='' \
       ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
       ASCEND_BUFFER_POOL=0:0 \
       ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":"roce:device","comm_resource_config.listen_port":26666}' \
       ASCEND_AUTO_CONNECT=0 \
       ASCEND_USE_SHORT_CONNECTION=0 \
       ASCEND_CONNECT_TIMEOUT=10000 \
       ASCEND_TRANSFER_TIMEOUT=60000 \
       ASCEND_THREAD_POOL_SIZE=1 \
       ASCEND_BASE_PORT=16000 \
       ASCEND_USE_ASYNC_TRANSFER=1 \
       python -u -m lmcache.tools.transfer_channel_benchmark \
       --shm-name "" \
       --role client \
       --op read \
       --transfer-channel-type mooncake_te \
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

After READ finishes, restart A with its Mooncake server command above. Wait for
``[server] ready``, then run WRITE on **node B**:

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_LOG_LEVEL=INFO \
       HCCL_SOCKET_IFNAME=eth0 \
       HCCL_INTRA_ROCE_ENABLE=1 \
       MC_TE_PROTOCOL=ascend \
       MC_TE_DEVICE='' \
       ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
       ASCEND_BUFFER_POOL=0:0 \
       ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":"roce:device","comm_resource_config.listen_port":26666}' \
       ASCEND_AUTO_CONNECT=0 \
       ASCEND_USE_SHORT_CONNECTION=0 \
       ASCEND_CONNECT_TIMEOUT=10000 \
       ASCEND_TRANSFER_TIMEOUT=60000 \
       ASCEND_THREAD_POOL_SIZE=1 \
       ASCEND_BASE_PORT=16000 \
       ASCEND_USE_ASYNC_TRANSFER=1 \
       python -u -m lmcache.tools.transfer_channel_benchmark \
       --shm-name "" \
       --role client \
       --op write \
       --transfer-channel-type mooncake_te \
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

Check for ``install AscendDirectTransport``, ``Roce mode is enabled``,
``Set LocalCommRes to:{"version":"1.3"}`` and ``Use async transfer`` in the
reference TE logs. Module import alone does not confirm this transport.

Both READ and WRITE must report ``verify OK``. After stopping the server,
confirm that both processes exit successfully without cleanup errors.

MP server deployment
--------------------

Stop the benchmark, then start one coordinator and one MP server per node.
The examples use 50 GiB L1 and a 4096-token chunk, matching the DeepSeek-V4
recipe in :doc:`lmcache_driven`; choose a capacity that fits the host and
use matching chunk/layout settings on both nodes. For other models, follow
their deployment guide. The MP server and its local vLLM should use the same
compatible packages, model and KV layout as the peer deployment.

The validated ``DeepSeek-V4-Flash-w8a8-mtp`` configuration used
``--no-separate-object-groups`` on both MP servers. Add it when reproducing
that configuration; follow the model-specific object-group requirements for
other models.

Size L1 using the actual Host KV footprint across all TP ranks. Keep the
working set and concurrent prefetch buffers comfortably below the default
80% eviction watermark so that prefixes remain available for remote reuse.

**Node A, coordinator terminal** (shared by either backend):

.. code-block:: bash

   lmcache coordinator --host 10.0.0.1 --port 9300

Choose **one** of the following backend pairs. B uses
``--l2-prefetch-policy skip_l1`` for validation: remotely loaded chunks are
temporary, so later loads can exercise P2P again. The normal ``default``
policy retains them in local L1. This flag does not disable vLLM's own prefix
cache or prevent KV computed locally on B from entering L1.

HIXL MP servers
~~~~~~~~~~~~~~~

**Node A, MP terminal:**

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_LOG_LEVEL=DEBUG \
       LMCACHE_HIXL_DEVICE_ID=0 \
       LMCACHE_HIXL_ENGINE_ID=10.0.0.1:6100 \
       LMCACHE_HIXL_CONNECT_TIMEOUT_MS=10000 \
       lmcache server \
       --transport grpc \
       --host 0.0.0.0 \
       --port 5555 \
       --http-host 0.0.0.0 \
       --http-port 8080 \
       --instance-id ascend-a \
       --supported-transfer-mode lmcache_driven \
       --chunk-size 4096 \
       --l1-size-gb 50 \
       --l1-align-bytes 65536 \
       --no-l1-use-lazy \
       --shm-name "" \
       --eviction-policy LRU \
       --coordinator-url http://10.0.0.1:9300 \
       --coordinator-advertise-ip 10.0.0.1 \
       --p2p-rpc-port 9555 \
       --p2p-advertise-url 10.0.0.1:8500 \
       --p2p-transfer-engine hixl

**Node B, MP terminal:**

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_LOG_LEVEL=DEBUG \
       LMCACHE_HIXL_DEVICE_ID=0 \
       LMCACHE_HIXL_ENGINE_ID=10.0.0.2:6101 \
       LMCACHE_HIXL_CONNECT_TIMEOUT_MS=10000 \
       lmcache server \
       --transport grpc \
       --host 0.0.0.0 \
       --port 5555 \
       --http-host 0.0.0.0 \
       --http-port 8080 \
       --instance-id ascend-b \
       --supported-transfer-mode lmcache_driven \
       --chunk-size 4096 \
       --l1-size-gb 50 \
       --l1-align-bytes 65536 \
       --no-l1-use-lazy \
       --shm-name "" \
       --eviction-policy LRU \
       --l2-prefetch-policy skip_l1 \
       --coordinator-url http://10.0.0.1:9300 \
       --coordinator-advertise-ip 10.0.0.2 \
       --p2p-rpc-port 9555 \
       --p2p-advertise-url 10.0.0.2:8500 \
       --p2p-transfer-engine hixl

Mooncake TE MP servers
~~~~~~~~~~~~~~~~~~~~~~

**Node A, MP terminal:**

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_LOG_LEVEL=DEBUG \
       HCCL_SOCKET_IFNAME=eth0 \
       HCCL_INTRA_ROCE_ENABLE=1 \
       MC_TE_PROTOCOL=ascend \
       MC_TE_DEVICE='' \
       ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
       ASCEND_BUFFER_POOL=0:0 \
       ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":"roce:device","comm_resource_config.listen_port":26666}' \
       ASCEND_AUTO_CONNECT=0 \
       ASCEND_USE_SHORT_CONNECTION=0 \
       ASCEND_CONNECT_TIMEOUT=10000 \
       ASCEND_TRANSFER_TIMEOUT=60000 \
       ASCEND_THREAD_POOL_SIZE=1 \
       ASCEND_BASE_PORT=16000 \
       ASCEND_USE_ASYNC_TRANSFER=1 \
       lmcache server \
       --transport grpc \
       --host 0.0.0.0 \
       --port 5555 \
       --http-host 0.0.0.0 \
       --http-port 8080 \
       --instance-id ascend-a \
       --supported-transfer-mode lmcache_driven \
       --chunk-size 4096 \
       --l1-size-gb 50 \
       --l1-align-bytes 65536 \
       --no-l1-use-lazy \
       --shm-name "" \
       --eviction-policy LRU \
       --coordinator-url http://10.0.0.1:9300 \
       --coordinator-advertise-ip 10.0.0.1 \
       --p2p-rpc-port 9555 \
       --p2p-advertise-url 10.0.0.1:8500 \
       --p2p-transfer-engine mooncake_te

**Node B, MP terminal:**

.. code-block:: bash

   env \
       ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
       LMCACHE_DEVICE_BACKEND=npu \
       LMCACHE_LOG_LEVEL=DEBUG \
       HCCL_SOCKET_IFNAME=eth0 \
       HCCL_INTRA_ROCE_ENABLE=1 \
       MC_TE_PROTOCOL=ascend \
       MC_TE_DEVICE='' \
       ASCEND_LOCAL_COMM_RES='{"version":"1.3"}' \
       ASCEND_BUFFER_POOL=0:0 \
       ASCEND_GLOBAL_RESOURCE_CONFIG='{"comm_resource_config.protocol_desc":"roce:device","comm_resource_config.listen_port":26666}' \
       ASCEND_AUTO_CONNECT=0 \
       ASCEND_USE_SHORT_CONNECTION=0 \
       ASCEND_CONNECT_TIMEOUT=10000 \
       ASCEND_TRANSFER_TIMEOUT=60000 \
       ASCEND_THREAD_POOL_SIZE=1 \
       ASCEND_BASE_PORT=16000 \
       ASCEND_USE_ASYNC_TRANSFER=1 \
       lmcache server \
       --transport grpc \
       --host 0.0.0.0 \
       --port 5555 \
       --http-host 0.0.0.0 \
       --http-port 8080 \
       --instance-id ascend-b \
       --supported-transfer-mode lmcache_driven \
       --chunk-size 4096 \
       --l1-size-gb 50 \
       --l1-align-bytes 65536 \
       --no-l1-use-lazy \
       --shm-name "" \
       --eviction-policy LRU \
       --l2-prefetch-policy skip_l1 \
       --coordinator-url http://10.0.0.1:9300 \
       --coordinator-advertise-ip 10.0.0.2 \
       --p2p-rpc-port 9555 \
       --p2p-advertise-url 10.0.0.2:8500 \
       --p2p-transfer-engine mooncake_te

Verify peer discovery and remote hits
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

From a terminal with access to both hosts:

.. code-block:: bash

   curl --noproxy '*' -fsS http://10.0.0.1:9300/instances | python -m json.tool
   curl --noproxy '*' -fsS http://10.0.0.1:8080/status | python -m json.tool
   curl --noproxy '*' -fsS http://10.0.0.2:8080/status | python -m json.tool

Expect ``p2p_state`` to be ``registered`` and ``p2p_peer_count`` to be ``1``
on each server. Then start vLLM on each node using :doc:`lmcache_driven`,
connecting to that node's MP port 5555 through ``LMCacheMPConnector``.
Keep vLLM prefix caching disabled for this check
(``--no-enable-prefix-caching``).

1. Use the same model, tokenizer, chat template, dtype and KV layout on both
   nodes. Send a long, deterministic prompt to A and wait for its request
   and LMCache store to finish. Before sending requests to B, confirm that
   A has not evicted the prefixes intended for reuse.
2. Send the identical token prefix to B, whose local cache has not seen it.
   Use a tokenized prefix longer than one full chunk; for the commands
   above this means more than 4096 tokens, not 4096 characters. Incomplete
   trailing chunks need not produce remote hits.
3. Check the expected answer and B's MP logs together. With only P2P L2
   configured as above, nonzero L2 hit cells establish remote reuse.
   ``Retrieved ... tokens`` or a correct model answer alone is insufficient:
   the request may have hit L1 or recomputed the prompt.
4. For concurrent validation, prefill each distinct prefix on A first,
   then send them concurrently to B. Give each request a different expected
   answer and check every result, alongside nonzero L2 hits and error logs.
   Size L1 for the working set and concurrent prefetch buffers.

Check the MP server output on A for completed stores and on B for L2 hits
and completed retrievals. Check both terminals for errors.

For example, ``60 hit cells (0 from L1, 60 from L2)`` on B is evidence of
remote loading in this configuration. The number of cells is not necessarily
the token count: it also depends on the model's object groups and layout.
After validation, restore the default prefetch policy if retaining remote
data in B's L1 is desired, and lower log verbosity before measuring throughput.
