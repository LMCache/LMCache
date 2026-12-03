Request Transport
=================

LMCache MP clients send requests over gRPC.
This transport carries control and cache-operation requests; it is separate
from ``--supported-transfer-mode``, which controls how KV data moves between
the engine worker and the LMCache server.

.. note::

   ``lmcache server`` serves gRPC only. Both ``tcp://host:port`` and a bare
   ``host:port`` connect to that gRPC listener. To upgrade a deployment that
   still runs ``--transport zmq``, follow :ref:`mp-migrating-from-zmq`.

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
     - gRPC over TCP
     - Alias for ``grpc://host:port``.
   * - ``ipc://path`` or ``inproc://name``
     - Removed
     - Use ``grpc://host:port`` with the standard LMCache server.

gRPC implementation and schema development
------------------------------------------

The gRPC client lives under ``lmcache/v1/client/transport/grpc_impl`` and the
gRPC servers under ``lmcache/v1/multiprocess/transport/grpc_impl``. Both take
endpoint parsing, the client-ID metadata key and the protobuf schemas from
``lmcache/v1/transport/grpc``. They expose the named ``RequestClient``
operations and annotated engine-module handlers, and protobuf defines the wire
format. Schemas live in
``lmcache/v1/transport/grpc/protos``, and package builds generate their Python
bindings under ``lmcache/v1/transport/grpc/_proto_gen``.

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

Request authentication is optional and enforced by the gRPC server.
Accepted server keys come from repeated ``--api-key-file``,
``LMCACHE_API_KEY_FILE``, and ``LMCACHE_API_KEY``; the sources are cumulative
for rotation. Clients send one explicit key or use one of the environment
sources. Authentication stays disabled when the server has no keys, preserving
existing deployments. The same key sources also protect the HTTP API.

A server interceptor checks Bearer metadata before protobuf request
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
legacy ``tcp://`` alias. Every listed server must have a gRPC listener.


IPC descriptor compatibility
----------------------------

Device IPC wrappers travel as versioned, data-only MessagePack descriptors.
Legacy pickle descriptors are rejected; upgrade workers and servers together.
MUSA handles must use MessagePack scalars, lists and string-keyed maps; opaque
SDK objects require an explicit codec and are rejected.

This closes the device-wrapper deserialization path in CVE-2026-105192. The
engine-driven tensor-data path uses a separate typed inline codec that shares
the descriptor dtype allowlist. API-key authentication is optional and does
not replace transport encryption; keep unauthenticated or insecure endpoints
restricted to trusted networks.

.. _mp-migrating-from-zmq:

Migrating from ZMQ
------------------

The release that switched the default to gRPC still supported ZMQ on both
sides. Later releases removed it: ``tcp://host:port`` now connects to gRPC, and
the server rejects ``--transport zmq`` at startup.

1. Move the server and its engines to gRPC together while using a release
   that supports both transports. Start the server with:

   .. code-block:: bash

      lmcache server --transport grpc --host 0.0.0.0 --port 5555

   Set the endpoint explicitly on clients from the transition release, since
   ``tcp://`` still selects ZMQ there:

   .. code-block:: json

      {"lmcache.mp.host": "grpc://lmcache-server", "lmcache.mp.port": 5555}

2. Upgrade the clients. Existing ``grpc://`` endpoints continue to work.
   Configurations using ``tcp://`` can keep their address when connecting to
   a gRPC server. Replace ``ipc://`` and ``inproc://`` with ``grpc://host:port``.
   The same rules apply to ``bench server --rpc-url`` and SGLang's ``mp_host``.
   Restart engine pods after changing their configuration.

Clients from LMCache 0.5.7 and earlier can wait for their full
``lmcache.mp.mq_timeout`` (300 seconds by default) when pointed at the
wrong transport. Upgrade these clients to a release that supports an explicit
gRPC endpoint before switching their server.

The request transport is independent of KV data transfer. The NIXL and
Mooncake handshakes continue to use ``pyzmq``.
