Multi-Server Coordination
=========================

When you run more than one LMCache multiprocess (MP) server, the **MP
Coordinator** is a standalone service they register with, giving you a single,
fleet-wide view of every running server. Each MP server caches independently;
the coordinator ties them together into one coordinated fleet.

.. contents::
   :local:
   :depth: 2

Running the coordinator
-----------------------

The coordinator is a FastAPI service. Start it with:

.. code-block:: bash

    lmcache coordinator

Expected log output:

.. code-block:: text

    LMCache INFO: MP coordinator listening on http://127.0.0.1:9300

By default, the coordinator is reachable only from the local machine. For MP
servers on other hosts, bind it to a reachable interface explicitly, for
example ``lmcache coordinator --host <COORDINATOR_IP>``, and configure
API-key authentication before exposing it to an untrusted network.

See :doc:`/cli/coordinator` for the full flag list. Equivalently, the
coordinator can be launched as a module with
``python3 -m lmcache.v1.mp_coordinator``, which accepts the same flags.

Configuration
-------------

The coordinator is configured through CLI flags only; every flag left unset
keeps the default below.

.. list-table::
   :header-rows: 1
   :widths: 38 14 48

   * - Flag
     - Default
     - Description
   * - ``--host``
     - ``127.0.0.1``
     - Host the HTTP server binds to.
   * - ``--port``
     - ``9300``
     - Port the HTTP server binds to.
   * - ``--instance-timeout``
     - ``30``
     - Seconds without a heartbeat after which a server is dropped from the
       fleet.
   * - ``--health-check-interval``
     - ``10``
     - Seconds between health-check sweeps that expire stale MP-server
       registrations. ``0`` disables the stale-instance eviction loop; it does
       **not** affect the ``/quota`` L2 eviction loop (see
       ``--eviction-check-interval`` below).
   * - ``--eviction-check-interval``
     - ``5``
     - Seconds between L2 eviction sweeps. ``0`` disables the loop.
   * - ``--eviction-ratio``
     - ``0.2``
     - Fraction of tracked keys (by count) to evict per cycle (0.0 to 1.0).
   * - ``--trigger-watermark``
     - ``1.0``
     - Eviction fires when usage reaches this fraction of the quota
       (0.0 exclusive to 1.0).
   * - ``--chunk-size``
     - ``256``
     - Fleet-wide size in tokens for KV chunks, CacheBlend matching, and
       resolving pin ``token_ids`` to keys. Set the same ``--chunk-size`` on
       every MP server. See :ref:`mp-global-chunk-size`.
   * - ``--hash-algorithm``
     - ``blake3``
     - Token hash algorithm for pin key resolution. Must equal the MP servers'
       ``--hash-algorithm``. ``blake3`` is self-contained; other algorithms
       require vLLM importable in the coordinator process.
   * - ``--enable-blend-lookup``
     - off
     - Index stored chunk content so ``POST /directory/blend-lookup`` can serve
       fleet CacheBlend reuse. Off by default: hashing content costs CPU on
       every store. Also requires the MP servers'
       ``--coordinator-event-reporting``.
   * - ``--blend-probe-stride``
     - ``1``
     - Positions between CacheBlend match probes. ``1`` probes every offset
       for full recall. Ignored unless blend lookup is on.
   * - ``--checkpoint-path``
     - (empty)
     - File the coordinator's derived state is checkpointed to. Empty
       disables it and the coordinator starts cold after every restart.
   * - ``--checkpoint-interval``
     - ``60``
     - Seconds between checkpoint writes; ``0`` writes only on a clean stop.
       Ignored without a path. Does not affect the metadata file, which is
       written whenever pins or quotas change.
   * - ``--metadata-path``
     - (empty)
     - File the operator-set state (L2 pins and per-``cache_salt`` quotas)
       is stored in. Empty means that state is lost on restart.
   * - ``--public-endpoint PATH``
     - ``/healthz``
     - Serve ``PATH`` without credentials when API-key authentication is on.
       Repeat the flag for several paths. The value **replaces** the default
       list, which is ``/healthz`` alone, rather than extending it. Matching is
       exact: no prefix or wildcard rules.
   * - ``--no-public-endpoints``
     - off
     - Require a valid API key for every HTTP path, including ``/healthz``.
       Cannot be combined with ``--public-endpoint``.
   * - ``--extra-config``
     - (empty)
     - JSON object of settings the core flags do not name, read by whichever
       view or controller looks for them. Two keys are read by the
       coordinator itself: ``controller_packages``, a list of importable
       paths to load out-of-tree controllers from, and
       ``disabled_controllers``, a list of class names to leave unbuilt --
       which is how one of those takes a built-in controller's place
       instead of running beside it.
   * - ``--timeout-keep-alive``
     - ``10``
     - Seconds the HTTP server keeps idle connections open before closing
       them. Must be greater than the MP servers' heartbeat interval
       (default ``5``), otherwise heartbeat requests may hit a closing
       connection and fail with ``Server disconnected without sending a
       response``.
   * - ``--http-log-level``
     - ``info``
     - Log level of the HTTP server (uvicorn), including its access log:
       ``critical``, ``error``, ``warning``, ``info``, ``debug`` or
       ``trace``. ``LMCACHE_LOG_LEVEL`` does not affect these loggers.
   * - ``--http-access-log`` / ``--no-http-access-log``
     - on
     - Log one line per HTTP request. Heartbeats, ``/metrics`` scrapes and
       ``/directory/keys`` paging each produce a line; turning this off
       also drops the lines for failed requests.
   * - ``--disable-metrics``
     - off
     - Skip OpenTelemetry metrics initialization. Metrics are on by default;
       pass this flag and the local ``/metrics`` endpoint returns 404.
   * - ``--otlp-endpoint``
     - unset
     - OTLP gRPC endpoint for metrics push mode. When unset, Prometheus pull
       mode exposes ``/metrics`` on the coordinator HTTP port. When set, the
       local ``/metrics`` endpoint returns 404.
   * - ``--event-transport``
     - ``http``
     - Transport the fleet's cache events arrive on, exactly one. ``http``
       serves ``POST /events``; ``kafka`` consumes ``--kafka-topic`` instead
       (one ``CacheEventsRequest`` JSON envelope per record, the same body
       ``POST /events`` accepts) and ``POST /events`` answers 404. ``kafka``
       needs the ``lmcache[kafka]`` extra (``pip install 'lmcache[kafka]'``).
   * - ``--kafka-bootstrap-servers``
     - (empty)
     - Comma-separated Kafka bootstrap servers. Required with
       ``--event-transport kafka``.
   * - ``--kafka-topic``
     - ``lmcache-cache-events``
     - Topic to consume; must match the MP servers'
       ``--coordinator-kafka-topic``. Ignored unless
       ``--event-transport kafka``.
   * - ``--kafka-group-id``
     - ``lmcache-coordinator``
     - Consumer group the coordinator joins, which decides how partitions
       are shared between members. Where a restart *resumes* comes from
       the checkpoint, not the group; with no checkpoint it reads the
       whole retained stream. Ignored unless ``--event-transport kafka``.

Loading your own controllers
----------------------------

A **controller** gives the coordinator behaviour of its own — fleet-wide L2
eviction is one, warm-prefetch dispatch is another. Add yours by putting it in
any importable package and naming that package in ``--extra-config``. The
package imports from lmcache; nothing in lmcache imports it.

.. code-block:: python

    # acme_controllers/reaper.py
    import asyncio
    from contextlib import asynccontextmanager

    from fastapi import APIRouter
    from lmcache.v1.mp_coordinator.controllers.base import Controller
    from lmcache.v1.mp_coordinator.views.instance_registry import InstanceRegistry


    class ReaperController(Controller):
        @classmethod
        def from_config(cls, config, views):
            obj = cls()
            obj.registry = views.get(InstanceRegistry)                  # a shared view
            obj.interval = config.extra_config.get("acme.interval", 30.0)
            obj.last_seen = 0
            return obj

        @asynccontextmanager
        async def run(self, runtime):                    # background work
            task = asyncio.create_task(self._sweep())    # 1. start
            try:
                yield                                    # 2. serve
            finally:
                task.cancel()                            # 3. stop

        def get_routers(self):                           # your endpoints
            router = APIRouter()

            @router.get("/acme/reaper")
            async def status():
                return {"last_seen": self.last_seen}

            return (router,)

        async def _sweep(self):
            while True:
                await asyncio.sleep(self.interval)
                self.last_seen = len(self.registry.all_instances())

``run`` is an async context manager and must do three things, in order:

1. **Start** the background work.
2. ``yield`` **exactly once** — the coordinator serves for the duration of
   that yield.
3. **Stop** the work in a ``finally``, so teardown runs whether shutdown was
   clean or an exception unwound the stack.

The same JSON names the package and carries the controller's own settings:

.. code-block:: bash

    lmcache coordinator --extra-config '{
      "controller_packages": ["acme_controllers"],
      "acme.interval": 10
    }'

    curl -s http://localhost:9300/acme/reaper
    # -> {"last_seen": 2}

Every hook is optional: write only ``run``, only ``get_routers``, or add
``consume`` to receive the cache-event stream and ``get_durable_components`` to
have your state checkpointed. Name a package — scanned entire, so a controller
that outgrows one file can be a directory — or a single module. A name that
does not import raises at startup; a controller that raises while starting is
logged and skipped. Views cannot be added this way: they are the coordinator's
own shared state, which your controller reads.

**Disabling a built-in controller.** Name its class in
``disabled_controllers`` and it is not built, taking its endpoints with it —
which is how a controller of your own replaces one rather than running beside
it:

.. code-block:: bash

    lmcache coordinator --extra-config '{
      "controller_packages": ["acme_controllers"],
      "disabled_controllers": ["FleetEvictionController"]
    }'

A name matching no discovered controller raises at startup.

Coordinator metrics export
--------------------------

Metrics are enabled by default. Without an OTLP endpoint, Prometheus scrapes
the coordinator's existing FastAPI port; no separate metrics server or port is
created:

.. code-block:: bash

   curl -H "Authorization: Bearer $FLEET_KEY" http://localhost:9300/metrics

``/metrics`` requires the fleet key: the gauges describe placement and
reported-byte counts, so the coordinator does not publish them to an
unauthenticated caller. The only path served without credentials is
``/healthz``, the liveness probe.

``--public-endpoint`` **replaces** that default rather than extending it, so a
deployment that wants public metrics has to name the probe as well:

.. code-block:: bash

   lmcache coordinator --api-key-file /run/secrets/fleet-key \
       --public-endpoint /healthz --public-endpoint /metrics

Passing only ``--public-endpoint /metrics`` makes ``/healthz`` require the key,
and an orchestrator's probe would then get 401 and restart the pod. If that is
what you want, Kubernetes ``httpGet`` probes can send a credential:

.. code-block:: yaml

   livenessProbe:
     httpGet:
       path: /healthz
       port: 9300
       httpHeaders:
         - name: Authorization
           value: Bearer <fleet-key>

``--no-public-endpoints`` goes one step further and requires a key for every
path, including the probe.

A scraper sends the credential through Prometheus' ``credentials_file``:

.. code-block:: yaml

   scrape_configs:
     - job_name: lmcache-coordinator
       authorization:
         credentials_file: /etc/prometheus/lmcache-fleet-key
       static_configs:
         - targets: ["coordinator:9300"]

The file must contain the raw key, which is the same value the coordinator
accepts through ``--api-key-file``.

Set ``--otlp-endpoint http://collector:4317`` to push metrics to an
OpenTelemetry Collector instead. In OTLP push mode, and when
``--disable-metrics`` is set, ``GET /metrics`` returns 404. The Coordinator
exports Key Directory placement and reported-logical-byte gauges for the
``l1`` and ``l2`` tiers, under the ``lmcache_coordinator.`` prefix. See
:doc:`observability/metrics` for their exact names and semantics.

Connecting MP servers
---------------------

An MP server (``lmcache server``) joins the coordinator when you point it at one
with ``--coordinator-url``. It registers on startup, heartbeats while running,
and deregisters on shutdown -- all on the server's own event loop. This is
opt-in: with no URL set, the server runs exactly as before. Each flag falls back
to a matching ``LMCACHE_COORDINATOR_*`` environment variable (handy for the
Kubernetes downward API); an explicit flag wins over the env var.

.. list-table::
   :header-rows: 1
   :widths: 38 24 38

   * - Flag (on the MP server)
     - Env fallback
     - Description
   * - ``--coordinator-url``
     - ``LMCACHE_COORDINATOR_URL``
     - Coordinator base URL, e.g. ``http://coordinator:9300``. Enables
       registration when set.
   * - ``--coordinator-advertise-ip``
     - ``LMCACHE_COORDINATOR_ADVERTISE_IP``
     - IP the coordinator should reach this server at (defaults to the server's
       outbound IP).
   * - ``--coordinator-heartbeat-interval``
     - ``LMCACHE_COORDINATOR_HEARTBEAT_INTERVAL``
     - Seconds between heartbeats (must be ``> 0``, default ``5``). Keep it well
       below the coordinator's ``INSTANCE_TIMEOUT``.
   * - ``--coordinator-event-reporting``
     - ``LMCACHE_COORDINATOR_EVENT_REPORTING``
     - Stream cache store/access/delete events to the coordinator,
       feeding the key directory (fleet-wide placement tracking) and,
       for L2 events, usage/quota tracking and eviction.
   * - ``--coordinator-event-flush-interval``
     - ``LMCACHE_COORDINATOR_EVENT_FLUSH_INTERVAL``
     - Seconds between cache-event batch flushes (must be ``> 0``, default
       ``1``).
   * - ``--coordinator-event-transport``
     - (none)
     - Event delivery transport: ``http`` (default) or ``kafka``.
   * - ``--coordinator-kafka-bootstrap-servers``
     - (none)
     - Comma-separated Kafka bootstrap servers. Required for the ``kafka``
       event transport.
   * - ``--coordinator-kafka-topic``
     - (none)
     - Kafka event topic (default ``lmcache-cache-events``).
   * - ``--coordinator-kafka-delivery-timeout``
     - (none)
     - Seconds the Kafka producer retries a record before dropping it
       (default ``300``).

With the Kafka transport, start the coordinator with
``--event-transport kafka`` and the same topic so it consumes the stream
instead of serving ``POST /events``; without that, the broker retains the
records but nothing reads them. Both sides need the optional
``lmcache[kafka]`` extra (``pip install 'lmcache[kafka]'``), imported only
when Kafka is selected. The ``lmcache/vllm-openai`` and
``lmcache/standalone`` images include it. A restarted coordinator resumes
from its consumer group's committed offsets; coordinator-driven replay of a
detected gap is a follow-up.

The server registers under its stable identity (``--instance-id`` / OTel
``service.instance.id``); if the flag is not passed, the server mints a
random UUID v4 at startup and registers under that.

Coordinator requires a single chunk size across the fleet. It rejects a
server registration with HTTP 409 if the server's configured ``--chunk-size``
differs from its own. Each connected MP server also requires every model's
effective size to equal its configured value. See :ref:`mp-global-chunk-size`.

Registration is best-effort: if the coordinator is unreachable, the MP server
logs a warning, keeps retrying, and continues serving. A malformed
heartbeat-interval value is rejected at startup.

HTTP endpoints
--------------

The coordinator's HTTP surface (base URL ``http://localhost:9300``) groups into:

- **Fleet membership and health** -- registration, liveness, and a debugging
  snapshot (``/instances``, ``/healthz``, ``/status``).
- **Quota, usage, and eviction** -- the ``/quota`` group: per-tenant byte
  budgets, usage accounting, and the usage-event ingest that drives fleet-wide
  eviction.
- **Cache control** -- the ``/cache`` group: cache operations dispatched to a
  named server (warm prefetch, pin/unpin, and delete, with more to come).
- **Fleet memory** -- the ``/instances/usage`` endpoints: how full each
  server's memory compartments are, joining event-derived usage against the
  capacity each server declares on the same event stream. Read-only.
- **CacheBlend fragment lookup** -- ``POST /directory/blend-lookup``: finds
  cached chunk content anywhere inside a query sequence, using the blend index
  derived from the key directory's token bindings. Server-to-coordinator only;
  not usually called by hand.

Each endpoint is documented below. Success is ``200`` unless noted, and
``{cache_salt}`` uses the ``_default`` sentinel for the empty salt. The wire
types live in ``lmcache/v1/mp_coordinator/schemas.py``.

.. tip::

   The read-only endpoints below can be read without ``curl`` and ``jq``.
   ``lmcache query coordinator --api NAME`` fetches one of them — ``usage``,
   ``instances``, ``health``, ``directory``, ``keys``, ``quota``,
   ``quota-config``, ``prefetch``, or ``metrics`` — and prints it as an
   aligned table with byte counts and ratios already formatted. See
   :doc:`/cli/query`.

Fleet membership and health
---------------------------

MP servers register, heartbeat, and deregister automatically (see
`Connecting MP servers`_); ``GET /instances``, ``GET /healthz`` and
``GET /status`` are read-only operator views.

``POST /instances``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Register (or re-register) an MP server. Called automatically by each server on
startup.

**Request body:**

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Field
     - Type
     - Description
   * - ``ip``
     - string
     - Bare IPv4 address, IPv6 address, or resolver host name of the server's
       HTTP API. Do not include a scheme, port, path, query, fragment, or
       userinfo; ``http_port`` supplies the port separately. Resolver-specific
       names such as Docker service names containing underscores are accepted.
   * - ``http_port``
     - int
     - Port of the server's HTTP API.
   * - ``instance_id``
     - string
     - Optional. Server identifier; if omitted (or blank) the coordinator
       generates one and returns it.
   * - ``metadata``
     - object
     - Optional. Free-form ``string -> string`` registration hints.
   * - ``p2p_advertised_url``
     - string
     - Optional. URL the server advertises for peer-to-peer transfers; empty
       when it is not in P2P.
   * - ``mq_port``
     - int
     - Optional (default ``0``). Port of the P2P gRPC listener
       (``--p2p-rpc-port``) that P2P peers send lookup/unlock RPCs to. The
       field name is retained for compatibility. ``0`` when P2P is disabled.

**Response** (``200 OK``):

.. code-block:: json

    {"instance_id": "server-1", "re_registered": false}

``instance_id`` is the registered id (the generated one when the request omitted
it); ``re_registered`` is ``true`` when this replaced an existing registration.

**HTTP status codes:**

- ``200``: registered.
- ``422``: request body fails field-level validation (e.g. blank or URL-shaped
  ``ip``, or out-of-range ``http_port``).

**Example:**

.. code-block:: bash

    curl -s -X POST http://localhost:9300/instances \
        -H 'Content-Type: application/json' \
        -d '{"ip": "10.0.0.5", "http_port": 8080}'
    # -> {"instance_id": "mp-3f2c9d...", "re_registered": false}

``PUT /instances/{instance_id}/heartbeat``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Record a liveness heartbeat. Called automatically while the server runs.

**Path parameters:** ``instance_id`` — the instance recording the heartbeat.

**Response** (``200 OK``):

.. code-block:: json

    {"instance_id": "server-1"}

**HTTP status codes:**

- ``200``: heartbeat recorded.
- ``404``: unknown instance — the caller should re-register via
  ``POST /instances``.

**Example:**

.. code-block:: bash

    curl -s -X PUT http://localhost:9300/instances/server-1/heartbeat
    # -> {"instance_id": "server-1"}

``DELETE /instances/{instance_id}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Deregister an MP server. Called automatically on shutdown.

**Path parameters:** ``instance_id`` — the server to deregister.

**Response:** ``204 No Content`` with an empty body, returned whether or not the
instance was registered (idempotent).

**HTTP status codes:**

- ``204``: deregistered (also returned for an unknown instance).

**Example:**

.. code-block:: bash

    curl -s -X DELETE http://localhost:9300/instances/server-1 -o /dev/null -w '%{http_code}\n'
    # -> 204

``GET /instances``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

List every registered MP server.

**Response** (``200 OK``):

.. code-block:: json

    {
      "instances": [
        {
          "instance_id": "server-1",
          "ip": "10.0.0.5",
          "http_port": 8080,
          "registration_time": 1719000000.0,
          "metadata": {},
          "p2p_advertised_url": "",
          "mq_port": 0
        }
      ]
    }

Each entry reports the server's ``instance_id``, the ``ip`` / ``http_port`` the
coordinator reaches it at, the wall-clock ``registration_time`` (epoch seconds),
any ``metadata`` supplied at registration, and the ``p2p_advertised_url`` /
``mq_port`` used for peer-to-peer transfers (empty / ``0`` when P2P is disabled).

**HTTP status codes:**

- ``200``: fleet listed (an empty fleet returns ``{"instances": []}``).

**Example:**

.. code-block:: bash

    curl -s http://localhost:9300/instances

``GET /healthz``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Coordinator liveness probe (for Kubernetes).

**Response** (``200 OK``):

.. code-block:: json

    {"status": "healthy"}

**HTTP status codes:**

- ``200``: the coordinator is up.

**Example:**

.. code-block:: bash

    curl -s http://localhost:9300/healthz
    # -> {"status": "healthy"}

``GET /status``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One JSON snapshot of the coordinator's state, for a person debugging it. Each
section reads the same snapshot the corresponding metrics read, so the page and
the dashboards never disagree. Use ``/healthz`` for probes; this endpoint is
for people.

**Response** (``200 OK``, trimmed to one consumer):

.. code-block:: json

    {
      "event_source": {"source_name": "http", "replay_capability": "none"},
      "ingest": {
        "batches_applied": 1,
        "batches_duplicate": 0,
        "batches_stale": 0,
        "batches_missing": 0,
        "events_dropped": 0,
        "streams": {
          "mp-0": {
            "incarnation": 1,
            "last_seq": 1,
            "gap_detected": false,
            "missing_batches": 0,
            "events_dropped": 0,
            "seconds_since_last_event": 1.1,
            "event_delivery_delay_seconds": null
          }
        }
      },
      "consumers": {
        "KeyDirectory": {
          "batches_delivered": 1,
          "apply_seconds": 0.00001,
          "consume_failures": 0,
          "fence_failures": 0
        }
      },
      "registry": {"seconds_since_heartbeat": {"mp-0": 1.1}},
      "controllers": {"FleetEvictionController": true, "PrefetchManager": true},
      "background_loops": {
        "health": {
          "interval_seconds": 10.0,
          "last_success_timestamp": 1792441340.6,
          "passes_ok": 2,
          "passes_failed": 0,
          "last_error": null,
          "last_error_timestamp": null,
          "seconds_since_last_success": 0.1
        }
      },
      "event_loop": {"blocked_seconds": 0.003}
    }

- ``event_source``: the source feeding the coordinator. With Kafka it also
  carries ``reads``: records read by outcome, ``partitions_assigned``, and per
  partition ``unread_records`` and ``next_offsets`` (the position the next
  checkpoint records).
- ``ingest``: fleet-wide batch counts, and each server's stream under
  ``streams``. ``gap_detected: true`` means the coordinator knows it is missing
  part of that server's cache.
- ``consumers``: each view or controller fed by the event stream. A non-zero
  ``consume_failures`` or ``fence_failures`` means that consumer now disagrees
  with the others.
- ``registry``: seconds since each registered server's last heartbeat.
- ``controllers``: ``false`` means the controller failed to start (see the
  startup logs) and its work is not happening.
- ``background_loops``: each periodic loop (``health``, ``checkpoint``,
  ``eviction``). ``last_error`` is the latest failed pass; it stays after later
  successes, so compare ``last_error_timestamp`` with
  ``last_success_timestamp``. The ``checkpoint`` loop is absent when periodic
  checkpoints are off.
- ``event_loop``: total seconds the coordinator's event loop was blocked.

**HTTP status codes:**

- ``200``: always, so the page is available exactly when something is wrong.

**Example:**

.. code-block:: bash

    curl -s http://localhost:9300/status

Quota, usage, and eviction
--------------------------

The ``/quota`` group owns per-``cache_salt`` byte budgets, the live usage
accounting behind them, and the usage-event stream that drives fleet-wide
eviction. (The MP server exposes a node-local ``/quota`` with the same shape;
this is its fleet-wide counterpart.) Use ``_default`` as the path parameter to
target the empty-string salt.

.. warning::

   Do **not** use the MP server's node-local ``/quota`` API together with the
   coordinator's. The two are independent, unsynchronized quota registries
   enforcing eviction on the **same shared L2**: the server-side enforcer
   (active when the server runs a per-salt eviction policy) uses strict
   allowlist semantics — any salt missing from *its own* table is fully
   evicted — and it never sees quotas registered on the coordinator, and vice
   versa. Mixing the two produces competing eviction decisions: the server can
   wipe data the coordinator considers within quota (or still exempt before
   the default limit is armed). Pick one owner per deployment — in
   coordinator-managed deployments, register quotas **only** through the
   coordinator's ``/quota`` API and leave the servers' node-local quota tables
   untouched.

Salts without an explicit quota are governed by the registry's **default
limit** (``PUT /quota/config``). On boot the default is unset, and unquota'd
salts are **exempt** from eviction — quotas live in memory, so a freshly
(re)started coordinator has an empty quota table until the external quota
controller re-syncs it, and the exempt default keeps that window from
mass-evicting unknown tenants. After re-registering every per-salt quota, the
controller sets the default to ``0`` — the signal that arms strict allowlist
enforcement (all bytes under unquota'd salts become evictable on the next
cycle):

.. code-block:: bash

    # 1. re-register every tenant quota
    curl -s -X PUT http://localhost:9300/quota/user-a \
        -H 'Content-Type: application/json' -d '{"limit_gb": 10.0}'
    # ... one PUT per tenant ...

    # 2. arm eviction of everything else
    curl -s -X PUT http://localhost:9300/quota/config \
        -H 'Content-Type: application/json' -d '{"default_limit_gb": 0}'
    # -> {"default_limit_gb": 0.0}

When MP servers enable ``--coordinator-event-reporting``, they stream cache
``store``, ``access``, and ``delete`` events to the coordinator's
``POST /events``. Applied ``l2`` batches also feed the quota side:
the coordinator aggregates per-``cache_salt`` usage, enforces quotas, and
selects LRU keys to evict. Each batch carries the server's ``instance_id``,
``incarnation``, and a monotonically increasing sequence number (``seq``)
scoped to that instance, so replays are deduplicated and lost batches are
detected.

**Active eviction loop.** Every ``--eviction-check-interval`` seconds, the
coordinator inspects per-salt usage against the registered quotas and,
for any salt over the trigger watermark, picks LRU victims and
dispatches a single ``DELETE /cache/objects`` to a uniformly random registered MP
server. Because all MP servers share the same backing L2 (e.g. one S3
bucket), one dispatch evicts the keys for the whole fleet. The MP
server's L2 adapter fires ``on_l2_keys_deleted`` listeners after the
delete completes; those listeners ship ``delete`` events back through
``POST /events``, which is what updates the coordinator's LRU +
per-salt totals. Dispatch failures or no-instances-registered fall
through to the next cycle — at-least-once semantics, safe because the
S3 delete is idempotent.

**Cold start.** The coordinator's trackers are in-memory and are built
only from the cache-event stream, so after a restart per-salt usage
starts at zero even though the bytes are still resident in L2. Quotas
under-report until enough events accumulate. Unquota'd salts are exempt
from eviction until the quota controller sets a default limit, so a cold
coordinator cannot mass-evict — but it can under-evict, and an operator
re-arming quotas right after a restart should expect the usage numbers
to climb toward the true value rather than start at it.

``PUT /quota/config`` / ``GET /quota/config``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set / read the default limit applied to salts with no explicit quota entry.

**Request body** (``PUT``):

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Field
     - Type
     - Description
   * - ``default_limit_gb``
     - float or null
     - ``null`` (the boot default) exempts unquota'd salts from eviction;
       ``0`` arms strict allowlist enforcement (all unquota'd bytes become
       evictable next cycle); a positive value grants every unquota'd salt
       that byte budget.
   * - ``tier``
     - string
     - Optional (default ``l2``). Only ``l2`` is supported today.

**Response** (``200 OK``):

.. code-block:: json

    {"default_limit_gb": 0.0}

**HTTP status codes:**

- ``200``: applied.
- ``503``: the metadata file (``--metadata-path``) could not be written; the
  change was undone, so retry once the storage is fixed.

**Example:**

.. code-block:: bash

    curl -s http://localhost:9300/quota/config
    # -> {"default_limit_gb": null}          (boot state: unquota'd exempt)

    curl -s -X PUT http://localhost:9300/quota/config \
        -H 'Content-Type: application/json' -d '{"default_limit_gb": 0}'
    # -> {"default_limit_gb": 0.0}           (allowlist enforcement armed)

``PUT /quota/{cache_salt}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Create or update a tenant's byte budget.

**Path parameters:** ``cache_salt`` — tenant identifier (``_default`` for the
empty salt).

**Request body:**

.. list-table::
   :header-rows: 1
   :widths: 18 14 68

   * - Field
     - Type
     - Description
   * - ``limit_gb``
     - float
     - Byte budget in GiB; must be ``>= 0`` (``0`` clears the tenant's data on
       the next eviction cycle).
   * - ``tier``
     - string
     - Optional (default ``l2``). Cache tier the quota applies to; only ``l2`` is
       supported today.

**Response** (``200 OK``):

.. code-block:: json

    {"cache_salt": "user-a", "limit_gb": 10.0, "status": "ok"}

**HTTP status codes:**

- ``200``: quota applied.
- ``400``: invalid limit (negative or non-finite).
- ``422``: request body fails field-level validation.
- ``503``: the metadata file (``--metadata-path``) could not be written; the
  change was undone, so retry once the storage is fixed.

**Example:**

.. code-block:: bash

    curl -s -X PUT http://localhost:9300/quota/user-a \
        -H 'Content-Type: application/json' \
        -d '{"limit_gb": 10.0}'
    # -> {"cache_salt": "user-a", "limit_gb": 10.0, "status": "ok"}

``DELETE /quota/{cache_salt}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Remove a salt's quota entry. Any bytes still cached under it become over-budget
on the next eviction cycle (effective limit drops to ``0``).

**Path parameters:** ``cache_salt`` — tenant identifier (``_default`` for the
empty salt).

**Query parameters:** ``tier`` — optional (default ``l2``); cache tier the quota
applies to.

**Response** (``200 OK``):

.. code-block:: json

    {"cache_salt": "user-a", "limit_gb": 0.0, "status": "removed"}

When no quota was registered for the salt, ``status`` is ``"not_found"`` (still
``200 OK``).

**HTTP status codes:**

- ``200``: removed, or ``not_found`` if no quota existed.
- ``503``: the metadata file (``--metadata-path``) could not be written; the
  change was undone, so retry once the storage is fixed.

**Example:**

.. code-block:: bash

    curl -s -X DELETE http://localhost:9300/quota/user-a
    # -> {"cache_salt": "user-a", "limit_gb": 0.0, "status": "removed"}

``GET /quota/{cache_salt}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Read the quota and live usage for a single salt.

**Path parameters:** ``cache_salt`` — tenant identifier (``_default`` for the
empty salt).

**Query parameters:** ``tier`` — ``l1`` or ``l2`` (default ``l2``). Every field
describes the requested tier. Quotas are enforced on L2 only, so an ``l1`` read
reports L1 usage with ``quota_exists: false`` and ``quota_limit_gb: 0.0`` --
never the L2 budget, which governs different bytes.

**Response** (``200 OK``):

.. code-block:: json

    {"cache_salt": "user-a", "quota_limit_gb": 10.0, "quota_exists": true, "usage_gb": 0.001}

``quota_limit_gb`` is the configured limit in GiB (``0.0`` when no quota is set),
``quota_exists`` whether an explicit quota is registered, and ``usage_gb`` the
current aggregate usage. This endpoint never returns ``404`` for an unknown salt.

**HTTP status codes:**

- ``200``: quota and usage reported.

**Example:**

.. code-block:: bash

    curl -s http://localhost:9300/quota/user-a
    # -> {"cache_salt": "user-a", "quota_limit_gb": 10.0, "quota_exists": true, "usage_gb": 0.001}

``GET /quota``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

List total usage and a per-salt breakdown.

**Query parameters:** ``tier`` — ``l1`` or ``l2`` (default ``l2``). Every field
describes the requested tier, and rows come from that tier's usage plus the
quotas that apply to it -- so an ``l1`` listing holds only salts with L1 bytes,
each with ``quota_exists: false``. ``all`` is rejected with ``400``, because a
key resident in both tiers holds bytes in both and a cross-tier total would
count it twice.

**Response** (``200 OK``):

.. code-block:: json

    {
      "total_gb": 0.005,
      "by_cache_salt": [
        {"cache_salt": "user-a", "quota_limit_gb": 10.0, "quota_exists": true, "usage_gb": 0.001}
      ]
    }

``total_gb`` is aggregate usage across all salts in GiB; each ``by_cache_salt``
entry has the same fields as the ``GET /quota/{cache_salt}`` response.

**HTTP status codes:**

- ``200``: usage reported.

**Example:**

.. code-block:: bash

    curl -s http://localhost:9300/quota
    # -> {"total_gb": 0.005, "by_cache_salt": [...]}

Usage events arrive on the fleet cache-event stream
(``POST /events``); there is no separate quota ingestion
endpoint. See ``docs/design/v1/mp_coordinator/cache_events.md`` for the
batch format and routing semantics.

Key directory
-------------

The ``/directory`` group is a read-only operator view of the fleet-wide key
directory: which keys are cached, where (instance / tier / backend), and what
token ids each chunk holds. The directory is **eventually consistent soft
state** built from the servers' cache-event stream -- every answer is a hint to
be validated at the owning server, never a guarantee.

``GET /directory/keys``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

List cached keys and their placements, one page at a time.

**Query parameters:**

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Description
   * - ``tier``
     - ``all``
     - Keep placements on this tier (``l1`` / ``l2``; ``all`` keeps every
       tier).
   * - ``instance_id``
     - *(empty)*
     - Keep placements reported by this MP server (empty keeps every
       instance).
   * - ``backend``
     - *(empty)*
     - Keep placements on this backend, e.g. ``dram`` / ``fs`` (empty keeps
       every backend).
   * - ``offset``
     - ``0``
     - Matching keys to skip (pagination).
   * - ``limit``
     - ``1000``
     - Maximum keys to return (1 to 10000).
   * - ``chunk_hash``
     - *(empty)*
     - Keep keys of this hex chunk hash, as ``GET /directory/chunks`` lists
       it, on any rank, object group, world size or tenant (empty keeps
       every key).

**Response** (``200 OK``):

.. code-block:: json

    {
      "total": 2,
      "keys": [
        {
          "key": {
            "chunk_hash_hex": "aa12...",
            "model_name": "meta-llama/Llama-3.1-8B-Instruct",
            "kv_rank": 16777472,
            "object_group_id": 0,
            "cache_salt": ""
          },
          "placements": [
            {
              "instance_id": "server-1",
              "incarnation": 1719000000,
              "tier": "l1",
              "backend": "dram",
              "size_bytes": 1048576,
              "shared": false
            }
          ],
          "world_size": 1,
          "rank": 0,
          "num_tokens": 256,
          "access_count": 7
        }
      ]
    }

``total`` counts every key with at least one placement matching the filters;
``keys`` is the requested page of them, each with **only its matching
placements**. ``world_size`` and ``rank`` (global rank) are decoded from the
key's ``kv_rank``, so callers need not unpack it; every placement of a key holds
that key's bytes and so shares its world size. ``key`` is left as stored, to
send back in the ``keys`` form. ``num_tokens`` reports how many token ids the directory knows for
the key's chunk (``0`` = unknown) -- fetch the actual tokens via
``POST /directory/lookup``, which exists precisely so listing pages stay
small. ``access_count`` is the number of ``access`` events applied to the key
since the directory first saw it. Pages of a changing directory may skip or
repeat keys (snapshot semantics).

**HTTP status codes:**

- ``200``: page returned (an empty directory returns ``{"total": 0, "keys": []}``).
- ``422``: invalid parameter (negative ``offset``, ``limit`` out of range,
  unknown ``tier``, ``chunk_hash`` not hex).

**Example:**

.. code-block:: bash

    # Everything on server-1's L1:
    curl -s "http://localhost:9300/directory/keys?tier=l1&instance_id=server-1&limit=100"

    # Which key of one chunk is held where:
    curl -s "http://localhost:9300/directory/keys?chunk_hash=aa12..."

``GET /directory/chunks``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

List cached chunks and where they are held, one page at a time. A chunk is
every key sharing its chunk hash, model, ``cache_salt`` and ``tags``, on any
rank, object group or world size, so ``GET /directory/keys`` shows it once per
key while this lists it once. Each row's ``chunk_hash_hex`` goes straight into
the ``chunk_hashes`` form of lookup, pin, delete and prefetch.

**Query parameters:** the same as ``GET /directory/keys`` (``tier``,
``instance_id``, ``backend``, ``offset``, ``limit``), with ``offset`` and
``limit`` counting chunks.

**Response** (``200 OK``):

.. code-block:: json

    {
      "total": 1,
      "chunks": [
        {
          "chunk_hash_hex": "aa12...",
          "model_name": "meta-llama/Llama-3.1-8B-Instruct",
          "cache_salt": "",
          "tags": {},
          "keys": [
            {
              "key": {
                "chunk_hash_hex": "aa12...",
                "model_name": "meta-llama/Llama-3.1-8B-Instruct",
                "kv_rank": 16777472,
                "object_group_id": 0,
                "cache_salt": ""
              },
              "placements": [
                {
                  "instance_id": "server-1",
                  "incarnation": 1719000000,
                  "tier": "l1",
                  "backend": "dram",
                  "size_bytes": 1048576,
                  "shared": false
                }
              ],
              "world_size": 1,
              "rank": 0
            }
          ],
          "num_tokens": 256,
          "access_count": 7
        }
      ]
    }

``total`` counts every chunk with at least one placement matching the filters,
and ``chunks`` is the requested page; a page holds whole chunks, so a chunk's
keys are never split across pages. ``keys`` lists each of the chunk's keys with
a matching placement (one per rank, object group and world size), each with
``world_size``, ``rank`` and its **matching** placements, as
``GET /directory/keys`` reports them. A chunk's keys may be spread over several
places -- with tensor parallelism across nodes, each node holds its own ranks'
shares -- so this says which key is where. A key's ``world_size`` is the setup
the instances holding it stored it for, so it is the ``world_size`` a prefetch
of the chunk on those instances uses (or the one a prefetch without
``world_size`` infers). ``num_tokens`` is as for
``GET /directory/keys``. ``access_count`` is the highest count of any one of the
chunk's keys, a rough measure of how often the chunk was read in its busiest
setup. The keys are counted separately and can differ: other world sizes serve
other requests, a sliding-window group skips chunks outside its window, a load
from L2 adds an access, a key stored again after eviction restarts at ``0``,
and a gap in one node's events undercounts its ranks. Adding the counts would
count one read once per rank.
Pages of a changing directory may skip or repeat chunks.

**HTTP status codes:**

- ``200``: page returned (an empty directory returns
  ``{"total": 0, "chunks": []}``).
- ``422``: invalid parameter (negative ``offset``, ``limit`` out of range,
  unknown ``tier``).

**Example:**

.. code-block:: bash

    # Chunks in server-1's L1, then pin the first one in each world size
    # it is stored at (no world_size):
    curl -s "http://localhost:9300/directory/chunks?tier=l1&instance_id=server-1&limit=100"
    curl -s -X POST http://localhost:9300/cache/pins \
        -H 'Content-Type: application/json' \
        -d '{"chunk_hashes": ["aa12..."], "model_name": "meta-llama/Llama-3.1-8B-Instruct"}'

``POST /directory/lookup``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Resolve cache content to its placements and token ids. One endpoint, three
forms -- supply exactly one:

* **keys form** -- ``{"keys": [...]}``: resolve keys you already have (e.g.
  from ``GET /directory/keys``).
* **tokens form** -- ``{"token_ids": [...], "model_name": ..., "world_size":
  ..., "cache_salt": ..., "tags": ...}``: resolve a request's tokens to the
  keys of its complete chunks (the same fan-out the pin APIs use).
* **chunk-hash form** -- ``{"chunk_hashes": [...], "model_name": ...,
  "world_size": ..., "cache_salt": ..., "tags": ...}``: resolve chunks named by
  hash (the ``chunk_hash_hex`` of a key) exactly as the tokens form resolves
  the chunks it hashes, so a chunk in the middle of a prompt is reached without
  its prefix. ``model_name`` is required. Without a ``world_size`` each hash
  resolves at every world size the directory holds its chunk at; a chunk
  stored nowhere then has no results. At most 10,000 hashes, and a repeated
  hash counts once.

In the tokens form, ``world_size`` defaults to ``1``. A key's ``kv_rank`` packs its world size and ranks
(``world_size << 24 | global_rank << 16 | local_world_size << 8 |
local_rank``): rank 0 of a TP=1 setup is ``16777472``, as in the examples
below.

.. important::

   ``token_ids`` must be the request's **whole** token sequence from position
   0, not one chunk's worth. Chunk hashes are prefix-chained -- each chunk's
   key depends on every token before it -- so a mid-request slice resolves to
   different (nonexistent) keys. Trailing tokens that do not fill a chunk are
   ignored.

**Request body** (tokens form):

.. code-block:: json

    {
      "token_ids": [15496, 11, 995, 314],
      "model_name": "meta-llama/Llama-3.1-8B-Instruct",
      "world_size": 1,
      "cache_salt": "",
      "tags": {"adapter_revision": "abc123"}
    }

**Request body** (keys form):

.. code-block:: json

    {
      "keys": [
        {
          "chunk_hash_hex": "aa12...",
          "model_name": "meta-llama/Llama-3.1-8B-Instruct",
          "kv_rank": 16777472,
          "object_group_id": 0,
          "cache_salt": "",
          "tags": {"adapter_revision": "abc123"}
        }
      ]
    }

**Request body** (chunk-hash form; omit ``world_size`` to resolve at each
world size the chunk is stored at):

.. code-block:: json

    {
      "chunk_hashes": ["aa12..."],
      "model_name": "meta-llama/Llama-3.1-8B-Instruct",
      "world_size": 1,
      "cache_salt": "",
      "tags": {"adapter_revision": "abc123"}
    }

**Response** (``200 OK``):

.. code-block:: json

    {
      "chunks": 1,
      "results": [
        {
          "key": {"chunk_hash_hex": "aa12...", "model_name": "...", "kv_rank": 16777472,
                  "object_group_id": 0, "cache_salt": "",
                  "tags": {"adapter_revision": "abc123"}},
          "placements": [
            {"instance_id": "server-1", "incarnation": 1770000000, "tier": "l1",
             "backend": "dram", "size_bytes": 8388608, "shared": false}
          ],
          "world_size": 1,
          "rank": 0,
          "token_ids": [15496, 11, 995],
          "access_count": 7
        }
      ]
    }

``chunks`` is the number of complete chunks the tokens resolved to (keys form:
the number of keys requested; chunk-hash form: the distinct hashes);
``results`` has one entry per resolved key, in request order (tokens and
chunk-hash forms: ``chunks`` x the per-rank fan-out, in every object group the
directory holds). ``world_size`` and ``rank`` are decoded from the key's
``kv_rank``, as in ``GET /directory/keys``. ``placements``
is empty for keys the directory does not know; ``token_ids`` is empty when the
directory has no tokens for the key's chunk (never stored with token reporting
on, or not yet re-reported after an event gap). ``access_count`` is the number
of ``access`` events applied to the key, ``0`` for unknown keys.

``tags`` is optional (default ``{}``) in both forms. For token-addressed
content, pass the exact ``lmcache.tag.*`` values used at store time with the
prefix removed. Empty tags select only untagged content, not every tag
namespace. Tag names must be nonempty strings and values must be strings.

**HTTP status codes:**

- ``200``: results returned.
- ``400``: the token sequence exceeds the per-request cap, or a resolution
  parameter is invalid (e.g. ``model_name`` contains ``@``).
- ``422``: not exactly one form supplied, ``model_name`` missing with
  ``token_ids`` or ``chunk_hashes``, a ``world_size`` below 1, more than
  10,000 hashes, or a key or hash is malformed (e.g. not hex, or an empty
  hash).

**Examples:**

.. code-block:: bash

    # Tokens form -- where is this prompt cached, and what does each chunk hold?
    curl -s -X POST http://localhost:9300/directory/lookup \
      -H 'Content-Type: application/json' \
      -d '{"token_ids": [15496, 11, 995], "model_name": "m", "world_size": 1}'

    # Keys form -- keys taken from GET /directory/keys:
    curl -s -X POST http://localhost:9300/directory/lookup \
      -H 'Content-Type: application/json' \
      -d '{"keys": [{"chunk_hash_hex": "aa12...", "model_name": "m", "kv_rank": 16777472}]}'

    # Chunk-hash form -- one mid-prompt chunk on every rank of a TP=2 setup:
    curl -s -X POST http://localhost:9300/directory/lookup \
      -H 'Content-Type: application/json' \
      -d '{"chunk_hashes": ["aa12..."], "model_name": "m", "world_size": 2}'

Cache control
-------------

The ``/cache`` group dispatches cache operations to a named MP server. It covers
**warm prefetch**, **pin/unpin**, and **delete**; further cache-control
operations will be documented as endpoints here as they land.

**Warm prefetch (pre-loading L1 from L2).** Pre-warm one MP server's L1 with the
KV for a known prompt **before** the requests arrive, so the first request hits
L1 instead of paying the L2 fetch inline -- useful when you know a workload is
about to be routed to a node (a traffic shift, a hot shared system prompt).

You describe the content by **token ids** -- the unit the cache speaks -- by
**keys** you already hold (from ``GET /directory/keys`` or
``POST /directory/lookup``), or by **chunk hashes** with the model and world
size stated once. Token ids always cover every chunk from position 0, since
chunk hashes are prefix-chained; keys and chunk hashes reach a chunk in the
middle of a prompt without its prefix chunks. The coordinator forwards the
supplied form alone to the named server (chunk hashes go as keys, one per
chunk), which resolves it, expands each chunk across the
node's object groups and ranks, loads the chunks from L2 into L1, and
**retains** them so a later lookup hits.
The submit returns a ``request_id``; poll the status endpoint until
``completed``. The warm acquires no lock -- the poll simply reports progress and
clears the server-side job once the load finishes.

``POST /cache/prefetches``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Submit a warm prefetch of keys, chunk hashes or a token sequence on one named
server. Supply exactly one of ``keys`` / ``token_ids`` / ``chunk_hashes``.

**Request body:**

.. list-table::
   :header-rows: 1
   :widths: 18 16 66

   * - Field
     - Type
     - Description
   * - ``instance_id``
     - string
     - Target MP server; must be registered.
   * - ``keys``
     - list[object]
     - Keys form. Each key, in the wire form ``GET /directory/keys`` returns,
       names its chunk; the server warms that chunk in every object group and
       rank, with no sliding window (see the note below). The keys must agree
       on model, world size, ``cache_salt`` and ``tags``; at most 10,000 keys.
       The fields below are then ignored.
   * - ``chunk_hashes``
     - list[string]
     - Chunk-hash form. Hex chunk hashes (a key's ``chunk_hash_hex``), each
       warmed like a key of the setup the fields below name; at most 10,000,
       and a repeated hash counts once.
   * - ``model_name``
     - string
     - Tokens and chunk-hash forms, required. Model whose layout sizes the
       target's L1 buffers.
   * - ``world_size``
     - int
     - Tokens form, required. World size (``>= 1``) selecting the KV layout
       and the per-rank fan-out (``1`` for a single-GPU, TP=1 deployment).
       Chunk-hash form, optional: when omitted, the coordinator uses the
       world size the target stored these chunks at, and answers ``422`` if
       the target holds them at none or at more than one.
   * - ``token_ids``
     - list[int]
     - Tokens form. Prompt tokens whose complete ``chunk_size`` chunks are
       warmed; must match what was stored (same tokenizer / special tokens). A
       sub-chunk sequence is a ``noop``.
   * - ``cache_salt``
     - string
     - Optional (default ``""``). Per-tenant isolation salt applied to the
       produced keys.
   * - ``tags``
     - map[string, string]
     - Optional (default ``{}``). Matching tags used when the content was
       stored, without the ``lmcache.tag.`` prefix.

**Response** (``200 OK``):

.. code-block:: json

    {"instance_id": "server-1", "request_id": "abc123", "chunks": 12, "status": "submitted"}

When the sequence is shorter than one chunk, nothing is submitted and
``request_id`` is empty:

.. code-block:: json

    {"instance_id": "server-1", "request_id": "", "chunks": 0, "status": "noop"}

``request_id`` is the id to poll; ``chunks`` is the number of whole chunks
submitted to warm (keys and chunk-hash forms: the distinct chunks named).

**HTTP status codes:**

- ``200``: submitted (or a ``noop`` as above).
- ``400``: a chunk-hash form's ``cache_salt`` or ``tags`` violate their
  invariants.
- ``404``: unknown ``instance_id`` (not registered).
- ``502``: the target server was unreachable or rejected the submit.
- ``422``: request body fails field-level validation, supplies not exactly one
  of ``keys`` / ``token_ids`` / ``chunk_hashes``, omits ``model_name`` in the
  tokens or chunk-hash form or ``world_size`` in the tokens form, names chunk
  hashes without a ``world_size`` that the target stored at none or more than
  one world size, carries more than 10,000 keys or hashes, has a hash that is
  empty or not hex, or has keys that disagree on model, world size,
  ``cache_salt`` or ``tags`` (or whose ``kv_rank`` packs no world size).

.. note::

   **Sliding-window models:** the forms load different chunks. The tokens
   form keeps each object group's window, and a warm prefetch loads nothing on
   a model with a sliding-window group. The keys and chunk-hash forms name
   chunks that need not be a contiguous prefix, so they ignore the windows and loads every named
   chunk in every group, and those chunks stay in L1 until evicted. Serving is
   unaffected: a lookup still applies each group's window.

.. note::

   **Single-node scope:** one ``instance_id`` warms only that node's shards. For
   a model sharded across multiple nodes, submit one request per node's instance.

**Example:**

.. code-block:: bash

    curl -s -X POST http://localhost:9300/cache/prefetches \
        -H 'Content-Type: application/json' \
        -d '{
            "instance_id": "server-1",
            "model_name": "Qwen/Qwen3-8B",
            "world_size": 1,
            "token_ids": [101, 102, 103, "..."],
            "cache_salt": "user-a",
            "tags": {"adapter_revision": "abc123"}
        }'
    # -> {"instance_id": "server-1", "request_id": "abc123", "chunks": 12, "status": "submitted"}

    # Keys form: warm one mid-prompt chunk found via /directory/lookup.
    curl -s -X POST http://localhost:9300/cache/prefetches \
        -H 'Content-Type: application/json' \
        -d '{
            "instance_id": "server-1",
            "keys": [{
                "chunk_hash_hex": "aa12...",
                "model_name": "Qwen/Qwen3-8B",
                "kv_rank": 16777472,
                "object_group_id": 0,
                "cache_salt": "user-a",
                "tags": {"adapter_revision": "abc123"}
            }]
        }'
    # -> {"instance_id": "server-1", "request_id": "def456", "chunks": 1, "status": "submitted"}

    # Chunk-hash form: the same chunk, with the setup stated once.
    curl -s -X POST http://localhost:9300/cache/prefetches \
        -H 'Content-Type: application/json' \
        -d '{
            "instance_id": "server-1",
            "chunk_hashes": ["aa12..."],
            "model_name": "Qwen/Qwen3-8B",
            "world_size": 1,
            "cache_salt": "user-a",
            "tags": {"adapter_revision": "abc123"}
        }'
    # -> {"instance_id": "server-1", "request_id": "ghi789", "chunks": 1, "status": "submitted"}

``GET /cache/prefetches/{instance_id}/{request_id}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Poll a submitted warm prefetch; the response relays the owning server's status
verbatim with its code.

**Path parameters:**

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Field
     - Type
     - Description
   * - ``instance_id``
     - string
     - The server the prefetch was submitted to.
   * - ``request_id``
     - string
     - The id returned by ``POST /cache/prefetches``.

**Response** (``200 OK``) while the load runs:

.. code-block:: json

    {"status": "pending"}

…and once complete:

.. code-block:: json

    {"status": "completed", "found_keys": 12, "total_keys": 12}

``found_keys`` of ``total_keys`` requested chunks were resident.

**HTTP status codes:**

- ``200``: status reported (``pending`` or ``completed``).
- ``404``: unknown ``instance_id``, or unknown ``request_id`` relayed from the
  server.
- ``502``: the target server was unreachable.

**Example:**

.. code-block:: bash

    curl -s http://localhost:9300/cache/prefetches/server-1/abc123
    # -> {"status": "completed", "found_keys": 12, "total_keys": 12}

**Pin/unpin (protecting cache from eviction).** Pin cache so it is not evicted
from L2 until unpinned. The coordinator records the keys in its L2 eviction plan
(``POST``) or releases them (``DELETE``), excluding pinned keys from quota-based
eviction, with no MP-server round-trip. L2 pins are fleet-wide (per
``cache_salt``), so no target instance is named. One endpoint, three forms --
supply exactly one:

* **tokens form** -- ``{"token_ids": [...], "model_name": ..., "world_size":
  ..., "cache_salt": ..., "tags": ...}``: the coordinator resolves the token
  sequence to the keys of its complete chunks **locally**. Chunk hashes are
  prefix-chained, so this always covers every chunk from position 0.
* **keys form** -- ``{"keys": [...]}``: pin the chunks these keys name, in the
  same wire form ``GET /directory/keys`` and ``POST /directory/lookup`` return.
  Use it to pin a chunk in the middle of a prompt without its prefix chunks.
  Each key's ``kv_rank`` must pack a world size, as every stored key's does.
* **chunk-hash form** -- ``{"chunk_hashes": [...], "model_name": ...,
  "world_size": ..., "cache_salt": ..., "tags": ...}``: pin the chunks these
  hashes name (a key's ``chunk_hash_hex``), with the setup that stores them
  stated once rather than per key. Each hash acts exactly as a key of that
  setup would. Without a ``world_size`` a hash is pinned in each world size
  its chunk is stored at now, as one request per world size would pin it: a
  world size stored later is not covered, and a chunk stored nowhere pins
  nothing. An unpin without a world size releases one pin in each world size
  stored at that time.

Local resolution requires the coordinator's ``chunk_size`` and
``hash_algorithm`` (see `Configuration`_) to match the MP servers' ``--chunk-size``
/ ``--hash-algorithm``; otherwise the resolved keys will not match what was
stored and the pin protects nothing.

A pin is on a whole chunk. A chunk is stored once per kv rank and, with
object-group separation (the default), once per object group; a pin taken
through any one of its keys covers every group and every rank of that key's
world size, including copies not stored yet. Otherwise eviction or a delete
could remove one rank's share and leave the pinned chunk unusable.
``GET /cache/pins`` therefore lists one entry per chunk, under its rank-0 key
in group 0. One request pins (or unpins) each chunk once, however many of its
keys it names, so a tokens-form pin at TP=2 is released by one unpin in either
form.

``POST /cache/pins``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pin keys in the L2 eviction plan.

**Request body:**

.. list-table::
   :header-rows: 1
   :widths: 18 16 66

   * - Field
     - Type
     - Description
   * - ``keys``
     - list[object]
     - Keys form. Keys naming the chunks to pin, each ``{"chunk_hash_hex",
       "model_name", "kv_rank", "object_group_id", "cache_salt", "tags"}``; at
       most 10,000. The other fields below are ignored.
   * - ``token_ids``
     - list[int]
     - Tokens form. Prompt tokens whose complete chunks are pinned; must match
       what was stored. A sub-chunk sequence pins nothing (``affected`` 0).
   * - ``chunk_hashes``
     - list[string]
     - Chunk-hash form. Hex chunk hashes of the chunks to pin; at most 10,000,
       and a repeated hash counts once.
   * - ``model_name``
     - string
     - Tokens and chunk-hash forms, required. Model whose rank fan-out to use
       when resolving keys.
   * - ``world_size``
     - int
     - Tokens form, required (``>= 1``). World size selecting the per-rank
       fan-out. Chunk-hash form, optional: omitted means each world size the
       chunk is stored at.
   * - ``cache_salt``
     - string
     - Tokens and chunk-hash forms. Optional (default ``""``). Per-tenant
       isolation salt.
   * - ``tags``
     - map[string, string]
     - Tokens and chunk-hash forms. Optional (default ``{}``). Matching tags
       used when the content was stored, without the ``lmcache.tag.`` prefix.

**Response** (``200 OK``):

.. code-block:: json

    {"requested": 12, "affected": 12, "status": "pinned"}

``requested`` is the number of whole chunks resolved (keys form: the distinct
chunks the keys name, so one chunk's keys on several ranks or groups count
once; chunk-hash form: the distinct hashes); ``affected`` is the number of keys
the request resolved to (tokens and chunk-hash forms: chunks times the per-rank
fan-out), each covering its whole chunk. Unlike
``POST /directory/lookup``, which reports one ``chunks`` per key given, pin,
delete and prefetch count chunks.

**HTTP status codes:**

- ``200``: pinned.
- ``400``: ``token_ids`` exceeds the per-request cap, or ``cache_salt`` violates
  its invariants.
- ``422``: request body fails field-level validation, supplies not exactly one
  of ``keys`` / ``token_ids`` / ``chunk_hashes``, omits ``model_name`` in the
  tokens or chunk-hash form or ``world_size`` in the tokens form, carries
  more than 10,000 keys or hashes, has an undecodable key or hash, or has a
  key whose ``kv_rank`` packs no world size (such as ``0``).
- ``503``: the metadata file (``--metadata-path``) could not be written; the
  change was undone, so retry once the storage is fixed.

**Example:**

.. code-block:: bash

    curl -s -X POST http://localhost:9300/cache/pins \
        -H 'Content-Type: application/json' \
        -d '{
            "model_name": "Qwen/Qwen3-8B",
            "world_size": 1,
            "token_ids": [101, 102, 103, "..."],
            "cache_salt": "user-a",
            "tags": {"adapter_revision": "abc123"}
        }'
    # -> {"requested": 12, "affected": 12, "status": "pinned"}

    # Keys form: pin one mid-prompt chunk found via /directory/lookup.
    curl -s -X POST http://localhost:9300/cache/pins \
        -H 'Content-Type: application/json' \
        -d '{
            "keys": [{
                "chunk_hash_hex": "aa12...",
                "model_name": "Qwen/Qwen3-8B",
                "kv_rank": 16777472,
                "object_group_id": 0,
                "cache_salt": "user-a",
                "tags": {"adapter_revision": "abc123"}
            }]
        }'
    # -> {"requested": 1, "affected": 1, "status": "pinned"}

    # Chunk-hash form: the same chunk at TP=2, covering both ranks.
    curl -s -X POST http://localhost:9300/cache/pins \
        -H 'Content-Type: application/json' \
        -d '{
            "chunk_hashes": ["aa12..."],
            "model_name": "Qwen/Qwen3-8B",
            "world_size": 2,
            "cache_salt": "user-a",
            "tags": {"adapter_revision": "abc123"}
        }'
    # -> {"requested": 1, "affected": 2, "status": "pinned"}

.. note::

   **Requires event reporting.** The coordinator can only exclude keys from
   eviction for a salt it is tracking, which requires the MP servers started with
   ``--coordinator-event-reporting`` (see `Connecting MP servers`_).

``DELETE /cache/pins``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Unpin keys from the L2 eviction plan. Same request body (any form) as
``POST /cache/pins``. The response mirrors the pin (``affected`` is the number
of keys unpinned), with ``status`` ``"unpinned"``. Pins are reference-counted: a
chunk pinned *N* times needs *N* unpins before it can be evicted.

**HTTP status codes:** same as ``POST /cache/pins``.

**Example:**

.. code-block:: bash

    curl -s -X DELETE http://localhost:9300/cache/pins \
        -H 'Content-Type: application/json' \
        -d '{
            "model_name": "Qwen/Qwen3-8B",
            "world_size": 1,
            "token_ids": [101, 102, 103, "..."],
            "cache_salt": "user-a",
            "tags": {"adapter_revision": "abc123"}
        }'
    # -> {"requested": 12, "affected": 12, "status": "unpinned"}

``GET /cache/pins``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

List the chunks currently pinned in the L2 eviction plan, one entry per chunk
under its rank-0 key in object group 0.

**Query parameters** (all optional):

.. list-table::
   :header-rows: 1
   :width: 100%
   :widths: 18 16 66

   * - Parameter
     - Type
     - Description
   * - ``cache_salt``
     - string
     - Only keys with this salt. Default: all salts.
   * - ``model_name``
     - string
     - Only keys for this model. Default: all models.
   * - ``offset``
     - int
     - Matching keys to skip (``>= 0``). Default ``0``.
   * - ``limit``
     - int
     - Maximum keys to return (``1``-``10000``). Default ``1000``.

**Response** (``200 OK``):

.. code-block:: json

    {
      "total": 12,
      "pins": [
        {
          "key": {
            "chunk_hash_hex": "aa12...",
            "model_name": "Qwen/Qwen3-8B",
            "kv_rank": 16777472,
            "object_group_id": 0,
            "cache_salt": "user-a",
            "tags": {"adapter_revision": "abc123"}
          },
          "pin_count": 2
        }
      ]
    }

``total`` is the number of pinned keys matching the filters; ``pins`` is the
requested page in first-pinned order, each with its current ``pin_count``.

**HTTP status codes:**

- ``200``: listed.
- ``422``: ``offset`` or ``limit`` out of range.

**Example:**

.. code-block:: bash

    curl -s 'http://localhost:9300/cache/pins?cache_salt=user-a&limit=100'

``POST /cache/delete``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Delete chunks named by key, chunk hash or token sequence on one named server.

**Request body:** ``instance_id``, the content in any form as documented
for ``POST /cache/pins`` (``keys``, or ``model_name``, ``world_size``,
``token_ids`` or ``chunk_hashes``, ``cache_salt`` and optional matching
``tags``), plus ``tier``
(``l1`` / ``l2`` / ``all``) and ``force``
(bool, default ``false``). When ``force`` is ``true``, locked keys are deleted
anyway (L1 read/write locks on the node and the coordinator's L2 pin set).

Tags match exactly unless the coordinator sets a token-delete default.

.. code-block:: bash

    lmcache coordinator --extra-config '{"token_delete_optional_tags":["variant"]}'

A listed tag matches any stored value when omitted from the query's ``tags``.
Token requests can replace the default with ``optional_tags``. Send ``[]`` for
exact matching. Use tag names without ``lmcache.tag.``. The ``keys`` form rejects
``optional_tags``.

**Response** (``200 OK``):

.. code-block:: json

    {"instance_id": "server-1", "requested": 12, "affected": 24, "skipped": 0, "status": "deleted"}

``requested`` is the number of whole chunks resolved (keys and chunk-hash
forms: the distinct chunks named). A key or hash names its chunk: it is expanded to every copy the
coordinator's directory holds of that chunk in the key's parallel setup -- every
object group and every kv rank of the same world size -- so any one of the
chunk's keys removes the whole chunk, not one rank's share. Chunk hashes
without a ``world_size`` are expanded at each world size the chunk is stored
at. When a non-force delete touches L2, a pin protects all ranks and groups
with the same full set of tags. Other tag variants can still be deleted. The
expanded keys are sent to
the server in batches of at most 10,000, the most it accepts per request.
``affected`` counts the keys the server accepted for deletion, and ``skipped``
counts the L2 keys held back for an L2 pin (non-force only). Neither says which
keys were removed: the server does not report that in its reply (a key that is
absent, or kept because it is locked in L1, is still counted in ``affected``),
and removals reach the coordinator as delete events. A chunk expands to one key
per object group and kv rank, so ``affected`` can exceed ``requested``. A
sub-chunk sequence returns ``status`` ``"noop"``.

**HTTP status codes:**

- ``200``: deleted (or a ``noop``).
- ``404``: no server is registered under ``instance_id``.
- ``422``: request body fails field-level validation, supplies not exactly one
  of ``keys`` / ``token_ids`` / ``chunk_hashes``, omits ``model_name`` in the
  tokens or chunk-hash form or ``world_size`` in the tokens form, carries
  more than 10,000 keys or hashes, has a key whose ``kv_rank`` packs no
  world size (such as ``0``), or supplies ``optional_tags`` outside the tokens
  form or with an invalid tag name.
- ``502``: the target server was unreachable or rejected a batch. Earlier
  batches stay accepted, and ``detail`` says how many keys they carried.
- ``503``: a forced delete removed the keys, but dropping their pins could not
  be written to the metadata file; the pins are kept.

**Example:**

.. code-block:: bash

    curl -s -X POST http://localhost:9300/cache/delete \
        -H 'Content-Type: application/json' \
        -d '{
            "instance_id": "server-1",
            "model_name": "Qwen/Qwen3-8B",
            "world_size": 1,
            "token_ids": [101, 102, 103, "..."],
            "cache_salt": "user-a",
            "tags": {"adapter_revision": "abc123"},
            "tier": "all",
            "force": false
        }'
    # -> {"instance_id": "server-1", "requested": 12, "affected": 24, "skipped": 0, "status": "deleted"}

    # Chunk-hash form: one mid-prompt chunk, every rank and group at TP=2.
    curl -s -X POST http://localhost:9300/cache/delete \
        -H 'Content-Type: application/json' \
        -d '{
            "instance_id": "server-1",
            "chunk_hashes": ["aa12..."],
            "model_name": "Qwen/Qwen3-8B",
            "world_size": 2,
            "cache_salt": "user-a",
            "tags": {"adapter_revision": "abc123"},
            "tier": "all"
        }'
    # -> {"instance_id": "server-1", "requested": 1, "affected": 2, "skipped": 0, "status": "deleted"}

Fleet memory
------------

The ``/instances/usage`` endpoints report how full each MP server's memory
compartments are. A **compartment** is one thing that owns bytes: the L1 pool
of a backing medium, or one L2 adapter. It is identified by
``(tier, backend)`` -- the same pair cache events tag placements with.

Two inputs are joined, and both ride the cache-event stream. **Usage** is
derived from the events the servers already publish. **Capacity** arrives as
a capacity report on the same stream -- after registration, when a Device-DAX
L1 arena is added or starts draining, and whenever an L2 adapter is added,
removed, or reconfigured. Both are automatic; there is nothing to configure
beyond pointing servers at a coordinator and leaving event reporting enabled.

.. note::

   Capacity travels on the event stream, so disabling event reporting
   disables both halves together: every ``usage_ratio`` reads ``null``
   (*unknown*) rather than a ratio against a stale declaration.

These endpoints are read-only. The coordinator never evicts or throttles based
on them.

.. note::

   ``usage_ratio`` is ``null`` whenever the server declared no capacity for a
   compartment, and this is common: the ``fs``, ``mooncake``, ``p2p``, and
   ``sagemaker`` adapters expose no capacity setting at all, and ``s3`` /
   ``raw_block`` report one only when you set ``max_capacity_gb`` /
   ``capacity_bytes``. A ``null`` means *unknown*, never *empty* -- do not
   treat it as ``0``.

   Ratios above ``1.0`` are reported as-is rather than capped. They can expose
   an incorrect declaration, and are also expected while a draining Device-DAX
   arena still holds live bytes that no longer count as usable capacity.

``GET /instances/usage``
~~~~~~~~~~~~~~~~~~~~~~~~

The whole fleet: every server's compartments, plus the shared pools.

**Response** (``200 OK``):

.. code-block:: json

    {
      "instances": [
        {
          "instance_id": "server-1",
          "registered": true,
          "declared_capacity": true,
          "modules": [
            {"tier": "l1", "backend": "dram", "shared": false,
             "used_bytes": 10737418240, "capacity_bytes": 42949672960,
             "usage_ratio": 0.25},
            {"tier": "l2", "backend": "fs", "shared": false,
             "used_bytes": 7516192768, "capacity_bytes": 0,
             "usage_ratio": null}
          ]
        }
      ],
      "shared_modules": [
        {"tier": "l2", "backend": "s3", "shared": true,
         "used_bytes": 4398046511104, "capacity_bytes": 17592186044416,
         "usage_ratio": 0.25}
      ]
    }

``shared_modules`` holds storage several servers mount -- one S3 bucket, one
CXL region. These are counted **once for the fleet** and appear in no
instance's ``modules``. Summing them per mounting server would multiply both
the bytes and the capacity by the number of mounts. A declared pool is listed
even while it holds no bytes, with ``used_bytes: 0``.

A server appears when it is registered, when it still holds bytes, or when it
declared capacity. ``registered: false`` therefore means a departed server
whose L2 data outlived it; its L1 bytes are dropped when it goes.

**Example:**

.. code-block:: bash

    # Which servers are most heavily loaded?
    curl -s http://localhost:9300/instances/usage | jq -r '
      .instances[] | .instance_id as $i | .modules[]
      | select(.usage_ratio != null)
      | "\($i) \(.tier)/\(.backend) \((.usage_ratio*100|floor))%"'
    # -> server-1 l1/dram 25%
    # -> server-2 l1/dram 81%

``GET /instances/{instance_id}/usage``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

One server's compartments, in the same shape as an entry of ``instances``
above.

**HTTP status codes:**

- ``200``: found.
- ``404``: the coordinator knows nothing about this id -- it is not
  registered, holds no bytes, and declared no capacity.

**Example:**

.. code-block:: bash

    curl -s http://localhost:9300/instances/server-1/usage

A server whose L1 pool uses the default lazy allocator grows its heap on
demand. Capacity here is the **configured** size, not the grown heap, so a
freshly started server correctly reads near ``0``\% rather than near full.
Device-DAX L1 capacity is the sum of active arenas; draining arenas are
excluded.

CacheBlend fragment lookup
--------------------------

``POST /directory/blend-lookup`` is the fragment counterpart to
``/directory/lookup``: the query need not be a prefix, and each match reports
where the content sits in the query and where it sat when stored, so the caller
can re-RoPE it.

It is served from the blend index, derived from the key directory's token
bindings — the coordinator learns content from the cache-event stream, not from
a separate publish call. Both feeds default to off and both are required: the
coordinator needs ``--enable-blend-lookup``, and every MP server whose chunks
should be discoverable needs ``--coordinator-event-reporting`` (a server with a
coordinator URL but no event reporting warns at startup and matches locally
only). Matching is chunked at the coordinator's ``--chunk-size`` — which must
equal the MP servers' ``--chunk-size`` — probing every
``--blend-probe-stride`` positions.

**Request body** — the query tokens plus the caller's identity, which names
the namespace matches are scoped to. ``model_name`` is not optional: without
it there is no namespace to scope to.

.. list-table::
   :header-rows: 1
   :widths: 22 14 64

   * - Field
     - Type
     - Description
   * - ``tokens_b64``
     - string
     - Query tokens packed as base64 little-endian ``uint32`` (see
       ``encode_tokens`` / ``decode_tokens`` in ``schemas.py``). Required.
   * - ``model_name``
     - string
     - Model the caller retrieves under. Required.
   * - ``world_size``
     - int
     - The caller's world size (TP x PP), selecting its rank fan-out.
       Defaults to ``1``.
   * - ``cache_salt``
     - string
     - The caller's per-tenant isolation salt. Defaults to ``""``.

``model_name`` / ``world_size`` / ``cache_salt`` are the same three fields
``/directory/lookup``'s tokens form carries, but serve a different purpose
here: prefix lookup uses them to *build* the keys it resolves, while a
fragment match already names a stored chunk hash and uses them to stay in
the namespace the caller can retrieve from. The token encodings differ
between the two endpoints for now.

**Response** (``200 OK``):

.. code-block:: json

    {
      "matches": [
        {"chunk_hash": "ab12...", "old_st": 0,   "cur_st": 512},
        {"chunk_hash": "cd34...", "old_st": 256, "cur_st": 768}
      ]
    }

``chunk_hash`` is the chunk's content hash, which the caller expands to
per-rank object keys with its own model, salt, and world size; ``old_st`` is
its position in the stored sequence (re-RoPE source) and ``cur_st`` its
position in the query (re-RoPE target). Matches are sorted ascending by
``cur_st``, at most one per chunk, and may overlap — a caller that scatters
them resolves overlaps itself. A query shorter than one chunk, or a coordinator
without ``--enable-blend-lookup``, returns ``{"matches": []}``.

Only chunks some instance stored under the request's
``model_name`` / ``cache_salt`` / ``world_size`` are returned. A chunk hash
names content and prefix only, so an unscoped match could name KV under
another model or tenant, which the caller's own key expansion could never
retrieve. Content held solely by another namespace therefore returns no
match rather than one that misses at prefetch.

**HTTP status codes:**

- ``200``: lookup completed (an empty match list is not an error).
- ``422``: ``tokens_b64`` is not valid base64 or not a whole number of
  ``uint32`` tokens, or it is supplied without ``model_name``.

Index counts are reported under the ``blend`` key of ``GET /directory/stats``.

``POST /directory/blend-lookup`` accepts an optional ``tags`` map. Supply the
exact ``lmcache.tag.*`` values used when storing the content, without that
prefix:

.. code-block:: json

   {"model_name": "model", "world_size": 1, "token_ids": [1, 2, 3, 4],
    "cache_salt": "", "tags": {"adapter_revision": "abc123"}}

The map defaults to ``{}``, selecting untagged content. Names must be nonempty
strings and values must be strings. Matches are limited to the caller's complete
``model_name`` / ``cache_salt`` / ``world_size`` / ``tags`` namespace.
