lmcache coordinator
===================

The ``lmcache coordinator`` command launches the LMCache MP **coordinator**, a
standalone HTTP service that tracks the MP server instances in a deployment. MP
servers register with it and send periodic heartbeats; the coordinator evicts
any instance whose heartbeat lapses past ``--instance-timeout``.

It is the preferred form of ``python -m lmcache.v1.mp_coordinator``, which still
works and accepts the same flags. The process runs in the foreground; stop it
with ``Ctrl-C``.

.. code-block:: bash

   lmcache coordinator [options]

Quick start
-----------

.. code-block:: bash

   lmcache coordinator \
       --host 127.0.0.1 --port 9300 \
       --instance-timeout 30 \
       --health-check-interval 10

Options
-------

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Flag
     - Description
   * - ``--host HOST``
     - Bind address for the coordinator's HTTP server (default: ``127.0.0.1``).
   * - ``--port PORT``
     - HTTP port (default: ``9300``).
   * - ``--instance-timeout SECS``
     - Seconds without a heartbeat after which an instance is evicted
       (default: ``30``).
   * - ``--health-check-interval SECS``
     - Seconds between health-check sweeps; ``0`` disables the loop
       (default: ``10``).
   * - ``--eviction-check-interval SECS``
     - Seconds between L2 eviction sweeps; ``0`` disables the loop
       (default: ``5``).
   * - ``--eviction-ratio RATIO``
     - Fraction of tracked keys (by count) to evict per cycle, ``0.0`` to
       ``1.0`` (default: ``0.2``).
   * - ``--trigger-watermark RATIO``
     - Eviction fires when usage reaches this fraction of the quota, ``0.0``
       (exclusive) to ``1.0`` (default: ``1.0``).
   * - ``--chunk-size N``
     - Fleet-wide tokens per KV chunk (default: ``256``). Every MP server's
       configured size and every model's effective size must equal this value.
       See :ref:`mp-global-chunk-size`.
   * - ``--hash-algorithm NAME``
     - Token hash algorithm for pin key resolution; must equal the MP servers'
       ``--hash-algorithm``. ``blake3`` (default) is self-contained; other
       algorithms require vLLM importable in the coordinator.
   * - ``--enable-blend-lookup``
     - Index stored chunk content so ``POST /directory/blend-lookup`` can serve
       fleet CacheBlend reuse. Off by default: hashing content costs CPU on
       every store and is useless without CacheBlend. Also requires the MP
       servers' ``--coordinator-event-reporting``, which feeds the index.
   * - ``--blend-probe-stride N``
     - Positions between CacheBlend match probes; ``1`` probes every offset
       for full recall (default: ``1``). Ignored unless blend lookup is on.
   * - ``--checkpoint-path FILE``
     - Checkpoint the coordinator's directory, usage view and stream cursors
       to this file, so a restart resumes instead of starting cold. Unset
       disables checkpointing.
   * - ``--checkpoint-interval SECS``
     - Seconds between checkpoint writes; ``0`` writes only on a clean stop
       (default: ``60``). Ignored unless ``--checkpoint-path`` is set.
   * - ``--metadata-path FILE``
     - Store operator-set state -- L2 pins and per-``cache_salt`` quotas -- in
       this file, written whenever it changes. Unset means that state is lost
       on restart.
   * - ``--extra-config JSON``
     - JSON object of settings the core flags do not name, read by whichever
       view or controller looks for them. Lets a new one ship with its own
       settings without a flag here. The coordinator reads one key itself,
       ``controller_packages``: a list of importable paths to load
       out-of-tree controllers from, e.g.
       ``--extra-config '{"controller_packages": ["acme.controllers"]}'``.
       Controllers only; views are in-tree.
   * - ``--timeout-keep-alive SECS``
     - Seconds the HTTP server keeps idle connections open before closing
       them. Must be greater than the MP servers' heartbeat interval
       (default ``5``), otherwise heartbeat requests may hit a closing
       connection and fail with ``Server disconnected without sending a
       response`` (default: ``10``).
   * - ``--http-log-level LEVEL``
     - Log level of the HTTP server (uvicorn), including its access log:
       ``critical``, ``error``, ``warning``, ``info``, ``debug`` or ``trace``
       (default: ``info``). ``LMCACHE_LOG_LEVEL`` does not affect these
       loggers.
   * - ``--http-access-log`` / ``--no-http-access-log``
     - Log one line per HTTP request (default: on). Heartbeats, ``/metrics``
       scrapes and ``/directory/keys`` paging each produce a line, so
       ``--no-http-access-log`` is the way to quiet a polled coordinator;
       failed requests are then not logged either.
   * - ``--disable-metrics``
     - Disable OpenTelemetry metrics. Metrics are enabled by default.
   * - ``--otlp-endpoint URL``
     - Push metrics to the specified OTLP gRPC endpoint. When unset, Prometheus
       pull mode exposes ``/metrics`` on the coordinator HTTP port.
   * - ``--event-transport {http,kafka}``
     - Transport the fleet's cache events arrive on, exactly one. ``http``
       (default) serves ``POST /events``; ``kafka`` consumes ``--kafka-topic``
       instead and ``POST /events`` answers 404 (needs the ``lmcache[kafka]``
       extra).
   * - ``--kafka-bootstrap-servers SERVERS``
     - Comma-separated Kafka bootstrap servers. Required with
       ``--event-transport kafka``.
   * - ``--kafka-topic TOPIC``
     - Topic to consume cache events from; must match the MP servers'
       ``--coordinator-kafka-topic`` (default: ``lmcache-cache-events``).
       Ignored unless ``--event-transport kafka``.
   * - ``--kafka-group-id GROUP``
     - Consumer group whose committed offsets a restart resumes from
       (default: ``lmcache-coordinator``). Ignored unless
       ``--event-transport kafka``.
   * - ``--api-key-file PATH``
     - Read an accepted bearer API key from ``PATH``. Repeat the option to
       accept multiple keys during rotation. ``LMCACHE_API_KEY_FILE`` and
       ``LMCACHE_API_KEY`` provide environment alternatives. All sources are
       cumulative. When none are set, authentication is disabled and every
       route is open. When at least one source is set, every route except
       ``GET /healthz`` and ``GET /metrics`` requires a matching
       ``Authorization: Bearer <key>`` header; the first configured key is
       also used by the coordinator for its own outbound calls to MP servers.
       ``--http-api-key-file`` is a compatibility alias.

Configuration
-------------

Every flag is optional; an unset flag keeps the built-in default listed above.

Prometheus pull mode reuses the coordinator's existing HTTP server; it does not
start a second server or reserve a separate Prometheus port. Metrics-disabled
and OTLP push modes both return HTTP 404 from the local ``/metrics`` route.

See :doc:`/mp/coordinator` for the active eviction loop.

The coordinator drives fleet-wide L2 eviction by calling each MP
server's ``DELETE /l2`` endpoint, documented at
:ref:`mp-http-l2-keys-api`.

See :doc:`/mp/coordinator` for the coordinator's architecture, registration
protocol, and HTTP API.
