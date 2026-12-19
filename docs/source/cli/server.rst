lmcache server
==============

The ``lmcache server`` command launches the standalone LMCache Multi-Process
(MP) server, which exposes a gRPC request endpoint and an HTTP frontend (status,
healthcheck, cache-clear, checksum APIs). It is the server that
``lmcache describe``, ``lmcache ping kvcache``, ``lmcache kvcache``, and
``lmcache bench server`` talk to.

.. note::

   This command requires the full ``lmcache`` installation with CUDA
   extensions. It is **not** available in the lightweight ``lmcache-cli``
   package.

.. code-block:: bash

   lmcache server [options]

Quick start
-----------

.. code-block:: bash

   lmcache server \
       --host 0.0.0.0 --port 5555 \
       --l1-size-gb 100 \
       --eviction-policy LRU

.. _mp-server-external-l2-policies:

Use external L2 policies
------------------------

Install your policy package in the Python environment that runs the MP server.
Use ``package.module:Class`` with either or both policy flags.

* ``--l2-store-policy`` takes a concrete ``StorePolicy`` subclass. It chooses
  which L2 adapters receive each key and whether to drop its L1 copy after a
  successful store.
* ``--l2-prefetch-policy`` takes a concrete ``PrefetchPolicy`` subclass. It
  plans which keys to serve from L1 or load from L2 and which loaded keys to
  retain in L1. The class must implement or inherit ``plan_load`` and
  ``plan_l1_retention``.

LMCache constructs an external class with no arguments. Registered names still
work and take precedence. An invalid selection stops server startup and the
error appears in the startup log.

With LMCache installed, run the bundled example from the checkout root.
Add only the examples directory to the import path.

.. code-block:: bash

   PYTHONPATH="$PWD/examples${PYTHONPATH:+:$PYTHONPATH}" lmcache server \
       --l1-size-gb 1 \
       --eviction-policy LRU \
       --l2-store-policy external_policies.policies:KeepL1Only \
       --l2-prefetch-policy external_policies.policies:RetainLoaded

``KeepL1Only`` leaves newly stored keys in L1 and submits no copies to L2.
``RetainLoaded`` retains prefetched keys in L1 when an L2 source is configured
and has the requested data. See :doc:`/mp/configuration` for adapter setup and
the built-in policy defaults.

Options
-------

The server composes its arguments from several configuration modules — the
multiprocess server, the storage manager (L1 / L2 adapters / eviction), the
HTTP frontend, and the Prometheus / telemetry observability layer. The full,
authoritative list is large and evolves with the runtime, so consult:

.. code-block:: bash

   lmcache server --help

Commonly used flags include:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Flag
     - Description
   * - ``--transport``
     - Request transport exposed by the server (default: ``grpc``).
       See :doc:`/mp/request_transport`.
   * - ``--host HOST``
     - Bind address for the server.
   * - ``--port PORT``
     - Request-transport port.
   * - ``--chunk-size N``
     - Minimum KV cache chunk size in tokens. MP integrations can resolve a
       larger effective size per model and world size. CacheBlend and
       Coordinator require the configured size to match every model's
       effective size. See :doc:`/mp/chunk_size_negotiation`.
   * - ``--l1-size-gb GB``
     - L1 (CPU/DRAM) cache capacity in GB.
   * - ``--eviction-policy POLICY``
     - L1 eviction policy (``LRU``, ``ARC``, ``IsolatedLRU``, or ``noop``).
   * - ``--eviction-trigger-watermark RATIO``
     - L1 fill ratio at which eviction begins.
   * - ``--eviction-ratio RATIO``
     - Fraction of L1 cleared per eviction cycle.
   * - ``--max-workers N``
     - Base number of request worker threads.
   * - ``--grpc-server-workers N``
     - gRPC dispatch threads (used only with ``--transport grpc``).
   * - ``--grpc-server-mode {auto,sync,aio,native}``
     - gRPC server implementation (used with ``--transport grpc`` and by
       the P2P listener).
       Default is ``auto``, which picks ``native`` when the
       ``pygrpc-native`` package is installed and ``aio`` otherwise.
   * - ``--api-key-file PATH``
     - Read a key accepted by the HTTP API and the request transport. Repeat
       during key rotation. The gRPC server enforces it; see
       :doc:`/mp/request_transport`.
   * - ``--coordinator-url URL``
     - Register with an MP coordinator at this base URL (e.g.
       ``http://coordinator:9300``). Opt-in; enables fleet registration. See
       :doc:`/mp/coordinator`.
   * - ``--coordinator-advertise-ip IP``
     - IP the coordinator should reach this server at (defaults to the
       outbound IP).
   * - ``--coordinator-heartbeat-interval SECONDS``
     - Seconds between heartbeats (``> 0``, default ``5``). Keep well below the
       coordinator's instance timeout.
   * - ``--coordinator-event-reporting``
     - Stream cache store/access/delete events to the coordinator, feeding the
       key directory (fleet-wide placement tracking), L2 usage/quota tracking
       and eviction, and the blend index behind fleet CacheBlend matching.
   * - ``--coordinator-event-flush-interval SECONDS``
     - Seconds between cache-event batch flushes (``> 0``, default ``1``).
   * - ``--coordinator-event-transport {http,kafka}``
     - Cache-event transport (default ``http``). ``kafka`` publishes each
       batch to a Kafka topic instead of ``POST /events``; it needs the
       optional ``lmcache[kafka]`` extra. See :doc:`/mp/coordinator`.
   * - ``--coordinator-kafka-bootstrap-servers SERVERS``
     - Comma-separated Kafka bootstrap servers. Required with
       ``--coordinator-event-transport kafka``.
   * - ``--coordinator-kafka-topic TOPIC``
     - Kafka topic receiving cache events (default ``lmcache-cache-events``).
   * - ``--coordinator-kafka-delivery-timeout SECONDS``
     - Seconds the producer retries a record before dropping it (``> 0``,
       default ``300``).
   * - ``--p2p-advertise-url HOST:PORT``
     - Enable P2P KV cache sharing and advertise this server's
       transfer-channel endpoint to peers (e.g. ``10.0.0.1:8500``). Setting it
       turns P2P on; it additionally requires ``--coordinator-url`` for peer
       discovery. See :doc:`/mp/p2p`.
   * - ``--p2p-listen-url HOST:PORT``
     - Address the transfer-channel server binds to. Defaults to
       ``--p2p-advertise-url``. Set it when the advertised address differs from
       the bind address (e.g. bind ``0.0.0.0`` while advertising a routable IP).
   * - ``--p2p-rpc-port PORT``
     - Independent P2P gRPC control port, bound on ``--host`` (default ``0``:
       OS-assigned). Pin and allow this port when a firewall, Docker port
       mapping, or NetworkPolicy restricts reachable ports; allowing only
       the worker ``--port`` is insufficient.
   * - ``--p2p-lookup-timeout SECONDS``
     - Deadline for a peer lookup before it counts as a miss (default ``30``).
   * - ``--p2p-load-timeout SECONDS``
     - Deadline for a peer KV read before it counts as a failure
       (default ``30``).
   * - ``--p2p-transfer-engine ENGINE``
     - Transfer-channel implementation for P2P reads (default ``nixl``).
   * - ``--p2p-load-mode MODE``
     - How a peer's KV is loaded (default ``l1``). ``l1`` copies it into the
       local DRAM L1 at lookup. ``gdr`` borrows it and reads it straight into
       GPU memory at retrieve; requires ``--p2p-transfer-engine nixl``,
       excludes ``--enable-p2p-write`` and ``--grpc-server-mode sync``. See
       :ref:`p2p-gpu-direct-borrowing`.
   * - ``--server-module JSON``
     - Import out-of-tree ``DiscoverableModule`` classes. Repeatable.
       See :doc:`/developer_guide/extending_lmcache/server_modules`.
   * - ``--trace-level {storage,events}``
     - Enable trace recording: ``storage`` records StorageManager calls for
       replay, ``events`` records the cache-event stream emitted for the
       coordinator, with or without one configured (see :doc:`trace`).
   * - ``--trace-output PATH``
     - Destination for recorded ``.lct`` trace files.

L2 adapters, observability, and Prometheus exporters are configured through
their own flag groups; see ``lmcache server --help`` for the complete set.
