Request Transport
=================

LMCache MP clients send requests over gRPC.
This transport carries control and cache-operation requests; it is separate
from ``--supported-transfer-mode``, which controls how KV data moves between
the engine worker and the LMCache server.

.. note::

   ``lmcache server`` serves gRPC by default. Both ``tcp://host:port`` and a
   bare ``host:port`` connect to that gRPC listener.

Transport schemes
-----------------

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Endpoint
     - Transport
     - Status
   * - ``host:port``, ``grpc://host:port`` or ``grpc+unix:///path``
     - gRPC
     - **Default.** A URL without a scheme is read as gRPC.
   * - ``tcp://host:port``
     - gRPC
     - Compatibility alias; automatically mapped to ``grpc://host:port``.

Worker-set cleanup
------------------

vLLM, SGLang and ATOM workers can share a ``LMCACHE_WORKER_SET_ID`` value
to be cleaned up together. They send the ID on primary KV registration.
TensorRT-LLM currently uses per-instance registration without a set ID. In vLLM, you can also set the ID in ``kv_transfer_config``:

.. code-block:: json

   {
     "kv_connector_extra_config": {
       "lmcache.mp.worker_set_id": "worker-set-1"
     }
   }

The connector value takes precedence over the environment variable. An explicit
empty string leaves the worker outside any set.

For example, set the following on the vLLM container to use its Pod UID:

.. code-block:: yaml

   env:
     - name: LMCACHE_WORKER_SET_ID
       valueFrom:
         fieldRef:
           fieldPath: metadata.uid

Query ``ManagementService.ListWorkerSets`` to discover the IDs currently
registered on the server. After confirming all workers in a set have stopped,
call the unregister RPC for the transfer mode with ``worker_set_id``:

- LMCache-driven: ``LMCacheDrivenService.UnregisterKvCache``
- Engine-driven: ``EngineDrivenService.UnregisterKvCacheEngineDrivenContext``

Supply either ``instance_id`` or a non-empty ``worker_set_id``. Set cleanup acts
on current primary KV registrations, and retrying an absent set is safe.
Set cleanup releases primary KV registrations and their mirrored state.
QStore rings have their own registrations and remain mapped until their own
unregister or heartbeat reap. Container restarts within a surviving Pod
continue to use the heartbeat reaper.

The server trusts the caller to confirm worker exit. Unregistering a live set
can interrupt in-flight transfers. On a shared server, enable request API key
authentication and restrict access to the request port. Clients with access
can list and unregister sets.

gRPC implementation and schema development
------------------------------------------

The gRPC client is ``lmcache/v1/transport/grpc/client.py`` and the gRPC
servers live under ``lmcache/v1/multiprocess/transport/grpc_impl``. Both take
endpoint parsing, the client-ID metadata key and the protobuf schemas from
``lmcache/v1/transport/grpc``. ``GrpcMultiprocessClient`` binds one method per
RPC of a generated service package and takes the generated request messages.
The servers expose the named ``RequestClient`` operations through annotated
engine-module handlers, with protobuf defining the gRPC wire format. Schemas
live in ``lmcache/v1/transport/grpc/protos``, grouped by server and then by
caller: ``cache_server/client/`` for the engine and SDK APIs,
``cache_server/p2p/`` for traffic between cache servers, and ``common.proto``
for shared messages.
Package builds generate their Python bindings under
``lmcache/v1/transport/grpc/_proto_gen`` with the same layout.

After changing a schema, regenerate and validate all bindings with:

.. code-block:: bash

   pip install -r requirements/proto.txt
   python lmcache/v1/transport/grpc/_proto_gen/_generate.py

For a single vLLM connector, set the scheme in ``lmcache.mp.host`` and keep the
port in ``lmcache.mp.port``. A gRPC configuration is:

.. code-block:: json

   {
     "lmcache.mp.host": "grpc://localhost",
     "lmcache.mp.port": 5555
   }

Start the server on the same host and port:

.. code-block:: bash

   lmcache server --transport grpc --host localhost --port 5555

Request API-key authentication
------------------------------

Request authentication is optional.
Accepted server keys come from repeated ``--api-key-file``,
``LMCACHE_API_KEY_FILE``, and ``LMCACHE_API_KEY``; the sources are cumulative
for rotation. Clients send one explicit key or use one of the environment
sources. Authentication stays disabled when the server has no keys, preserving
existing deployments. The same key sources also protect the HTTP API.

On gRPC, a server interceptor checks Bearer metadata before protobuf request
deserialization and handler dispatch, and a client interceptor injects it for
unary and server-streaming calls. Missing or incorrect credentials return
``UNAUTHENTICATED``. The ``sync``, ``aio``, and ``native`` gRPC server modes all
enforce this policy.

.. code-block:: bash

   # Server: repeat --api-key-file to overlap old and new keys.
   lmcache server --transport grpc --host 0.0.0.0 --port 5555 \
       --api-key-file /run/secrets/lmcache-request-key

   # Client process, including vLLM or another engine integration.
   export LMCACHE_API_KEY_FILE=/run/secrets/lmcache-request-key

The environment can alternatively carry the value directly in
``LMCACHE_API_KEY``.

API keys do not encrypt request traffic: the default gRPC channel is insecure,
leaving both the token and payload unencrypted. Use a trusted network or an
encrypted tunnel when the request transport crosses an untrusted network.
Mutual TLS can add encryption and certificate-based peer identity to gRPC
without replacing the API-key verifier.

For multiple servers, set ``lmcache.mp.server_urls`` to a list such as
``grpc://host1:5555,grpc://host2:5555``. Each entry may also use the
``tcp://`` alias. Every listed server must have a gRPC listener.


IPC descriptor compatibility
----------------------------

Device IPC wrappers use versioned, data-only MessagePack descriptors.
Legacy pickle descriptors are rejected; upgrade workers and servers
together. MUSA handles must use MessagePack scalars, lists and string-keyed maps;
opaque SDK objects require an explicit codec and are rejected.

This closes the device-wrapper deserialization path in CVE-2026-105192. The
engine-driven tensor-data path uses a separate typed inline codec that shares
the descriptor dtype allowlist. API-key authentication is optional and does
not replace transport encryption; keep unauthenticated or insecure endpoints
restricted to trusted networks.
