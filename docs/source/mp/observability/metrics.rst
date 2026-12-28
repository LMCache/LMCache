Metrics
=======

Metrics are collected via OpenTelemetry and made available to Prometheus in
one of two ways, depending on whether ``--otlp-endpoint`` is set:

- **Pull mode (default, no collector).** When ``--otlp-endpoint`` is *not*
  set, the server publishes a Prometheus ``/metrics`` endpoint that Prometheus
  scrapes directly.

  .. important::

     For ``lmcache server``, ``/metrics`` is served by the **HTTP frontend**
     on ``--http-port`` (default **8080**), e.g.
     ``http://<host>:8080/metrics`` — **not** on ``--prometheus-port``.
     ``--prometheus-port`` is *ignored* by ``lmcache server``: the standalone
     Prometheus HTTP server is disabled because the HTTP frontend already
     serves ``/metrics``. The frontend-less entrypoints
     (``python -m lmcache.v1.multiprocess.server`` and ``lmcache trace
     replay``) have no HTTP frontend, so *they* serve ``/metrics`` on
     ``--prometheus-port`` (default 9090). See
     :ref:`mp-obs-metrics-endpoint` for the full breakdown. Either way,
     ``/metrics`` is empty until the first store/retrieve — drive some
     traffic before you go looking.

     The MP Coordinator follows the same embedded-HTTP pattern. In pull mode,
     ``lmcache coordinator`` exposes ``/metrics`` on ``--port`` (default
     **9300**) and never starts a separate Prometheus server. Use the
     coordinator's ``--disable-metrics`` flag to disable metrics.

- **Push mode (OTLP).** When ``--otlp-endpoint`` is set, metrics are pushed to
  an OpenTelemetry Collector, which re-exposes them for Prometheus to scrape.
  See :doc:`index` for the bundled Collector + Prometheus + Grafana stack.

  The Coordinator also accepts ``--otlp-endpoint``. Its local ``/metrics``
  route returns 404 in push mode, as it does when metrics are disabled.

All metrics use the ``lmcache_mp.`` prefix (multiprocess). On Prometheus,
dots are converted to underscores and counters get a ``_total`` suffix
(e.g. ``lmcache_mp_l1_read_chunks_total``); histograms gain a unit suffix
plus ``_sum`` / ``_count`` / ``_bucket`` (e.g.
``lmcache_mp_l2_store_throughput_GB_per_second_sum``).

.. _mp-observability-resource:

Global Resource Attributes
~~~~~~~~~~~~~~~~~~~~~~~~~~

Every metric and span exported by an MP server carries Resource-level
attributes built at startup. These identify the process producing the
telemetry and are orthogonal to per-metric attributes such as
``cache_salt``.

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Attribute
     - CLI flag / config
     - Default when unset
   * - ``service.instance.id``
     - ``--instance-id`` / ``MPServerConfig.instance_id``
     - Random UUID v4 minted at startup.

Resource attributes attach to the ``MeterProvider`` / ``TracerProvider``
and propagate to every exported datapoint via OTLP. On Prometheus, SDK
resource attributes surface on the ``target_info`` series rather than
on each time-series — this is standard OTel behavior.

L1 Metrics
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.l1_read``
     - Counter (attr: ``cache_salt``)
     - Number of chunks read from L1, grouped by tenant.
   * - ``lmcache_mp.l1_write``
     - Counter (attr: ``cache_salt``)
     - Number of chunks written to L1, grouped by tenant.
   * - ``lmcache_mp.l1_evicted``
     - Counter (attr: ``cache_salt``)
     - Number of chunks evicted by the EvictionController, grouped by
       tenant.
   * - ``lmcache_mp.l1_eviction_loop_ticks``
     - Counter
     - L1 eviction-loop iterations (every cycle, regardless of whether
       the watermark was crossed). Driven by ``L1_EVICTION_LOOP_TICK``.
   * - ``lmcache_mp.l1_eviction_loop_triggered``
     - Counter
     - L1 eviction-loop iterations where ``usage >= watermark`` and the
       eviction policy actually ran. The two counters distinguish "loop
       is alive" from "eviction fired" — important when debugging
       short-lived benchmarks that complete faster than the 1 Hz
       polling cycle.

L1 Chunk Lifecycle Histograms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Sampled (default 1%) chunk-level lifecycle tracking via
``L1LifecycleSubscriber``. Only sampled chunks contribute to histograms;
counters above always count all events. Sampling is deterministic
(hash-based), so the same key always gets the same decision with zero
memory overhead.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.l1_chunk_lifetime``
     - Histogram
     - Time from allocation to eviction per sampled chunk.
   * - ``lmcache_mp.l1_chunk_idle_before_evict``
     - Histogram
     - Time from last access to eviction per sampled chunk.
   * - ``lmcache_mp.l1_chunk_reuse_gap``
     - Histogram
     - Time gap between consecutive touches (read or write) of the same chunk.
   * - ``lmcache_mp.l1_chunk_evict_reuse_gap``
     - Histogram
     - Time from eviction to next reuse (capped at 300 s).

StorageManager Real-Reuse Metrics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Workload-level reuse histograms emitted by ``SMLifecycleSubscriber``,
driven by caller-facing StorageManager events
(``SM_READ_FINISHED``, ``SM_WRITE_FINISHED``).  Internal
read-lock releases by the store/prefetch controllers are excluded so
the signal reflects user-driven access only.

Both histograms are tagged with ``cache_salt`` for per-tenant
isolation.  The per-salt access counter advances on every read and
write of every chunk (regardless of sampling) so the chunks-gap
reflects true storage volume; the histogram itself records gaps only
for chunks that pass the (deterministic, hash-based) sampling gate.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.real_reuse_gap``
     - Histogram (tag: ``cache_salt``)
     - Time gap between a chunk's last access (read or write) and its
       next read.  Captures storage cost — how long a stored chunk sat
       between accesses.  Emitted only on read events.
   * - ``lmcache_mp.real_reuse_gap_objects``
     - Histogram (tag: ``cache_salt``)
     - Per-``cache_salt`` access-counter gap between two reads of the
       same chunk.  Captures storage volume — how many chunk-accesses
       occurred while this chunk waited for its next read.  Emitted on
       read events for sampled chunks.

L2 Metrics
~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.l2_store_submitted``
     - Counter
     - Number of L2 store requests submitted.
   * - ``lmcache_mp.l2_store_submitted_objects``
     - Counter (attr: ``cache_salt``)
     - Number of chunks submitted for L2 store, grouped by tenant.
   * - ``lmcache_mp.l2_store_completed``
     - Counter (attr: ``l2_name``)
     - Number of L2 store requests completed, labeled by adapter type.
   * - ``lmcache_mp.l2_store_completed_objects``
     - Counter (attr: ``cache_salt``)
     - Number of chunks successfully stored to L2, grouped by tenant.
   * - ``lmcache_mp.l2_store_bytes``
     - Counter (attr: ``l2_name``)
     - Bytes written to L2, as reported by the adapter. Keys the adapter
       skips because they are already stored add nothing; a failed task adds
       only the bytes written before it failed.
   * - ``lmcache_mp.l2_prefetch_lookup``
     - Counter
     - Number of L2 prefetch lookup requests.
   * - ``lmcache_mp.l2_prefetch_lookup_objects``
     - Counter (attr: ``cache_salt``)
     - Number of chunks submitted for L2 prefetch lookup, grouped by
       tenant.
   * - ``lmcache_mp.l2_prefetch_load_submitted``
     - Counter
     - Number of L2 prefetch load requests submitted.
   * - ``lmcache_mp.l2_prefetch_load_submitted_objects``
     - Counter (attr: ``cache_salt``)
     - Number of chunks submitted for L2 load, grouped by tenant.
   * - ``lmcache_mp.l2_prefetch_load_completed``
     - Counter (attr: ``cache_salt``)
     - Number of chunks successfully loaded from L2, grouped by tenant.
   * - ``lmcache_mp.l2_load_completed``
     - Counter (attr: ``l2_name``)
     - Number of per-adapter L2 load requests completed, labeled by adapter type.
   * - ``lmcache_mp.l2_evicted_objects``
     - Counter (attr: ``cache_salt``)
     - Number of chunks evicted from L2, grouped by tenant.

The ``l2_name``-labeled counters (``l2_store_completed`` and
``l2_load_completed``) exist so dashboards can compute per-backend IOPS on
demand via ``rate(lmcache_mp_l2_store_completed_requests_total{l2_name="..."}[1m])``
(and the equivalent for loads).  No separate ``*_iops`` metric is exported;
keeping the raw counter lets dashboard users pick their own window.

``lmcache_mp.l2_store_bytes`` gives the write volume per backend. For a
backend on a flash device of ``C`` bytes, drive writes per day (DWPD) is:

.. code-block:: text

   increase(lmcache_mp_l2_store_bytes_total{l2_name="fs"}[1d]) / C

Failure & Health Counters
~~~~~~~~~~~~~~~~~~~~~~~~~

Health-monitoring counters emitted on the dedicated ``lmcache_mp.health``
OTel meter. Driven by the ``L1FailureMetricsSubscriber`` and
``L2FailureMetricsSubscriber``, which are registered automatically when
metrics are enabled. All of these counters carry ``model_name`` (extracted
from each ``ObjectKey``) so operators can slice per-model on the
Prometheus ``/metrics`` endpoint.

.. list-table::
   :header-rows: 1
   :widths: 35 15 50

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.l1_allocation_failure``
     - Counter
     - L1 memory allocation failures (OOM) during ``reserve_write``.
       Tagged by ``during`` ∈ {``l1_store``, ``l2_prefetch``} to
       distinguish user-initiated stores from prefetch-triggered
       allocations, plus ``model_name``.
   * - ``lmcache_mp.l1_read_failure``
     - Counter
     - L1 read failures after a successful lookup. Tagged by ``during``
       ∈ {``l2_store`` (the L2 store path's ``reserve_read``),
       ``l1_retrieve`` (every ``StorageManager.unsafe_read``: the
       engine-driven, LMCache-driven and CacheBlend retrieves, the qstore
       plugin and the P2P owner's address build)}, ``reason`` ∈
       {``not_found``, ``write_locked``}, plus
       ``model_name``. **Post-lookup anomaly counter**, not a cache-miss
       counter — both reads only run on keys a lookup found, so any
       non-zero value indicates a lookup/reserve race or unexpected
       eviction and should stay near zero in healthy operation.
   * - ``lmcache_mp.l2_prefetch_failure``
     - Counter
     - Chunks that L2 reported present at lookup but failed to land in L1.
       Tagged by ``reason`` ∈ {``l1_oom``, ``not_found``} plus
       ``model_name``. ``l1_oom`` means L1 had no room to receive the
       prefetched object; ``not_found`` means the adapter returned no
       data despite a positive lookup (e.g. concurrent delete).
   * - ``lmcache_mp.l2_store_failure``
     - Counter
     - Chunks whose L1→L2 store task failed, so the data never reached
       L2. Tagged by ``l2_name`` plus ``model_name``. Nothing else on the
       endpoint counts a failed store: ``l2_store_completed`` counts
       *finished* store tasks whatever their outcome, and
       ``l2_store_completed_objects`` advances only on the success path,
       so a backend failing every write leaves it absent from
       ``/metrics`` rather than flat at zero — and ``rate(...) == 0``
       never fires on a missing series. ``l2_usage_bytes`` reports
       occupancy, not outcome, so it cannot fill the gap either: it
       reads 0 for a cold cache as well as a broken one, and on a warm
       cache it does not fall when writes start failing. Alert on
       ``rate(lmcache_mp_l2_store_failure_chunks_total[5m]) > 0``.

A ``reason=serde_failure`` value will be added to ``l2_prefetch_failure``
as an additive, non-breaking extension once L2 adapters distinguish
deserialization errors from missing objects — no dashboard migration
needed when that lands.

For the full design rationale (including which event types drive each
counter and why ``lmcache_instance_id`` is deferred), see
``docs/design/v1/mp_observability/METRICS.md`` in the source tree.

Lookup Hit-Rate Metrics
~~~~~~~~~~~~~~~~~~~~~~~

Token-level counters whose ratio gives the fraction of tokens requested by
a lookup that were served from either L1 or L2. L0 (GPU prefix cache) is
intentionally excluded — it is vLLM-owned and not observable from LMCache.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.lookup_requested``
     - Counter (attrs: ``model_name``, ``cache_salt``)
     - Total tokens submitted for lookup (denominator of the L1+L2
       token-level hit rate). Counts the full chunks, plus the sub-chunk
       tail when the lookup probes an unfull chunk.
   * - ``lmcache_mp.lookup_hit``
     - Counter (attrs: ``model_name``, ``cache_salt``)
     - Total tokens found in L1 or L2 during lookup (numerator of the
       L1+L2 token-level hit rate). Counts the contiguous prefix hit only,
       including an unfull-chunk (tail) hit.
   * - ``lmcache_mp.lookup_hit_l1``
     - Counter (attrs: ``model_name``, ``cache_salt``)
     - Of ``lookup_hit``: tokens L1 could serve on its own under each
       object group's attention-window rule. An unfull-chunk hit is
       always counted here, since unfull chunks are served from L1 only.
   * - ``lmcache_mp.lookup_hit_l2``
     - Counter (attrs: ``model_name``, ``cache_salt``)
     - Of ``lookup_hit``: tokens L2 added beyond the L1-servable prefix.
       ``l1 + l2 == lookup_hit`` per event.
   * - ``lmcache_mp.lookup_hit_l1_keys``
     - Counter (attrs: ``model_name``, ``cache_salt``)
     - Hit keys L1 already held. One key per object group, kv rank and
       chunk, so the count is not divided by the TP world size.
   * - ``lmcache_mp.lookup_hit_l2_keys``
     - Counter (attrs: ``model_name``, ``cache_salt``)
     - Hit keys loaded from L2 into L1.
   * - ``lmcache_mp.lookup_prompt``
     - Counter (attrs: ``model_name``, ``cache_salt``)
     - Whole prompt length of each looked-up request, sub-chunk tail
       included (denominator of the request-level hit rate).
   * - ``lmcache_mp.lookup_request_hit``
     - Counter (attrs: ``model_name``, ``cache_salt``)
     - Prefix of the prompt served by the engine's prefix cache or LMCache
       (numerator of the request-level hit rate).
   * - ``lmcache_mp.lookups``
     - Counter (attrs: ``model_name``, ``cache_salt``)
     - Completed lookups (denominator for ``lookup_early_exit``).
   * - ``lmcache_mp.lookup_early_exit``
     - Counter (attrs: ``model_name``, ``cache_salt``, ``reason``)
     - Lookups that exited before a cache probe; ``reason`` is one of
       ``no_gpu_context``, ``empty_chunk_hashes``, ``no_group_layout_descs``.

All lookup counters are driven by the same event (``MP_LOOKUP_PREFETCH_END``),
so they always advance together per completed lookup. Early-exit lookups
contribute ``0`` tokens to the lookup-level token counters, ``0`` keys to
both key counters, and ``+1`` to ``lookups`` / ``lookup_early_exit``; they
still advance the request-level counters (``lookup_prompt`` and
``lookup_request_hit``), which describe the request rather than the
lookup. Abandoned lookups contribute to none of them.

The ``model_name`` and ``cache_salt`` attributes are captured at lookup
time from ``IPCCacheServerKey`` so dashboards can compute per-model or
per-tenant hit rate. ``cache_salt`` can be high-cardinality (one entry
per tenant or isolation domain); drop it at scrape time with
``metric_relabel_configs`` if storage cost matters.

**PromQL for hit rate** (both ratios use the whole prompt as denominator):

.. code-block:: promql

    # LMCache token hit rate, share of prompt tokens (all models, all salts):
    rate(lmcache_mp_lookup_hit_tokens_total[5m])
    / rate(lmcache_mp_lookup_prompt_tokens_total[5m])

    # Request-level: share of prompt tokens served by the engine's prefix
    # cache or LMCache:
    rate(lmcache_mp_lookup_request_hit_tokens_total[5m])
    / rate(lmcache_mp_lookup_prompt_tokens_total[5m])

    # Per-model:
    sum(rate(lmcache_mp_lookup_hit_tokens_total[5m])) by (model_name)
    / sum(rate(lmcache_mp_lookup_prompt_tokens_total[5m])) by (model_name)

    # LMCache hit rate on only the range it was asked to look up (past the
    # prefix the engine already held):
    rate(lmcache_mp_lookup_hit_tokens_total[5m])
    / rate(lmcache_mp_lookup_requested_tokens_total[5m])

    # Share of hit tokens L1 could serve on its own:
    rate(lmcache_mp_lookup_hit_l1_tokens_total[5m])
    / rate(lmcache_mp_lookup_hit_tokens_total[5m])

    # Fraction of lookups that early-exited, by reason:
    sum(rate(lmcache_mp_lookup_early_exit_requests_total[5m])) by (reason)
    / sum(rate(lmcache_mp_lookups_requests_total[5m]))

    # Share of hit keys L1 already held:
    rate(lmcache_mp_lookup_hit_l1_keys_total[5m])
    / (rate(lmcache_mp_lookup_hit_l1_keys_total[5m])
       + rate(lmcache_mp_lookup_hit_l2_keys_total[5m]))

**Tokens vs. keys on hybrid models.** The token split credits L1 only with
the prefix L1 could serve without L2. On a hybrid model (full attention plus
sliding-window or linear-attention layers), L1 may hold every full-attention
key while L2 supplies only the few sliding-window keys that complete the
prefix. The token counters then report the whole hit as L2, while the key
counters show that most of the data came from L1. Use the token counters for
"how much of the hit depends on L2" and the key counters for "how much data
L2 actually moved".

L0 (GPU) Block Lifecycle Histograms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Sampled (default 1%) GPU KV cache block lifecycle tracking via
``L0LifecycleSubscriber``. Eviction is detected at reallocation time
(when a block is assigned different tokens). Sampling uses random
selection with a ``_skipped`` set (bounded by the finite number of
physical GPU blocks).

All L0 histograms are emitted with ``instance_id`` and ``model_name``
OTel attributes, enabling per-instance and per-model metric slicing
in Prometheus (e.g.
``lmcache_mp_l0_block_lifetime_seconds{instance_id="12345",model_name="llama-7b"}``).

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.l0_block_lifetime``
     - Histogram
     - Time from allocation to eviction per sampled GPU block.
   * - ``lmcache_mp.l0_block_idle_before_evict``
     - Histogram
     - Time from last access to eviction per sampled GPU block.
   * - ``lmcache_mp.l0_block_reuse_gap``
     - Histogram
     - Time gaps between consecutive accesses of the same GPU block.

L0 ↔ L1 Throughput Histograms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Per-request throughput of GPU↔CPU copies via
``L0L1ThroughputSubscriber``. Every store/retrieve request contributes
one sample to the appropriate histogram:
``total_bytes / (end_ts - start_ts)`` in GB/s. Timestamps come from
``MP_{STORE,RETRIEVE}_{START,END}`` events published on the GPU cupy
stream, so they reflect true GPU-stream copy time — not Python/lock
overhead.

All throughput histograms are emitted with ``engine_id`` (vLLM worker
instance id), ``device`` (e.g. ``"cuda:3"``), and ``model_name`` OTel
attributes, enabling per-worker, per-device, and per-model slicing in
Prometheus (e.g.
``lmcache_mp_l0_l1_store_throughput_GB_per_second{engine_id="0",device="cuda:3",model_name="meta-llama/Llama-3.1-8B"}``).

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.l0_l1_store_throughput``
     - Histogram
     - GPU→CPU (L0→L1) store throughput in GB/s per request.
   * - ``lmcache_mp.l0_l1_load_throughput``
     - Histogram
     - CPU→GPU (L1→L0) load throughput in GB/s per request.

.. note::

   On the store path the window opens before ``reserve_write`` runs on the
   CPU, so the store histogram also contains that CPU share. It was measured
   at well under 1% of the window, so no separate metric or correction is
   provided.

.. _mp-obs-transfer-phase:

Transfer Phase Metrics (gather kernel vs DMA)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The L0↔L1 histograms above give one number per request. A GPU↔CPU
transfer, however, is two serialized GPU phases per batch step:

- **kernel** — the gather/scatter kernel moving paged KV blocks ↔ GPU
  staging buffers (occupies SMs, bounded by GPU memory bandwidth);
- **staging** — the DMA copies moving GPU staging buffers ↔ pinned host
  memory (occupies copy engines, bounded by PCIe).

The native plan executor brackets each phase of each batch step with a
pair of CUDA events on the transfer stream (no GPU-side synchronization);
when a transfer ends the completed pairs are popped onto the event bus and
``TransferPhaseMetricsSubscriber`` turns them into the metrics below. Recording
is on whenever metrics or tracing consume the samples and costs nothing
otherwise (``--disable-metrics`` without ``--enable-tracing``, or
``--disable-observability``).

There is deliberately **no kernel throughput histogram**: a kernel
section's elapsed is mostly the wait for the co-resident inference
engine's SMs, so ``bytes / elapsed`` there reports contention, not a
transfer rate (full rationale: ``docs/design/v1/mp_observability/METRICS.md``).

All three metrics carry ``device_index`` (e.g. ``"0"``) and ``direction``
(``"d2h"`` for stores, ``"h2d"`` for retrieves); the two counters
additionally carry ``phase`` (``"kernel"`` / ``"staging"``).

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.transfer_staging_throughput``
     - Histogram
     - DMA staging throughput in GB/s, one sample per batch step.
   * - ``lmcache_mp.transfer_phase_bytes``
     - Counter (attr: ``phase``)
     - Cumulative bytes moved per phase. Kernel-phase bytes are derived
       from the launches, so blocks skipped via ``skip_prefix_n_blocks``
       (sliding windows, partial prefix hits) are not counted as moved;
       the staging phase counts the whole staged payload. The difference
       between the two is the payload that crossed PCIe without being
       consumed by the kernel.
   * - ``lmcache_mp.transfer_phase_elapsed``
     - Counter (attr: ``phase``)
     - Cumulative stream interval per phase: for ``staging`` the DMA
       itself, for ``kernel`` mostly the wait for the engine's SMs.

**What it answers:** is the DMA side (PCIe / pinned memory) healthy, and
where does a slow transfer's time go? Use the counters for aggregate
answers, because a mean over per-step histogram samples is not
byte-weighted:

.. code-block:: promql

    # Byte-weighted aggregate DMA rate (bytes/s) -- staging only; the same
    # ratio for phase="kernel" reports SM contention, not a transfer rate:
    rate(lmcache_mp_transfer_phase_bytes_total{phase="staging"}[1m])
    / rate(lmcache_mp_transfer_phase_elapsed_seconds_total{phase="staging"}[1m])

    # Time share of each phase (stream seconds per wall-clock second):
    rate(lmcache_mp_transfer_phase_elapsed_seconds_total[1m])

    # Per-step p95 of the staging phase:
    histogram_quantile(0.95,
      sum by (le) (rate(lmcache_mp_transfer_staging_throughput_GB_per_second_bucket[1m])))

.. note::

   A phase's elapsed time is stream-clocked from section start to end, so
   it includes any stream idle while the CPU enqueues that section's work.
   Samples are popped when the transfer's ``MP_*_END`` event is dispatched,
   i.e. shortly after the copy has actually finished on the GPU.

MP Transfer Counters (in-flight GPU copies)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Submitted / finished counter pairs for the LMCache-driven GPU transfers,
via ``MPTransferCountersSubscriber``. The ``MP_{STORE,RETRIEVE}_SUBMITTED``
events are published CPU-synchronously right before a copy is enqueued;
the ``MP_{STORE,RETRIEVE}_END`` events are published *from* the GPU cupy
stream once the copy has actually run. Subtracting the two gives the
number of transfers currently in flight on each GPU.

All four counters carry exactly one attribute, ``device`` (e.g.
``"cuda:3"``). This is deliberate: the ``SUBMITTED`` events carry no
``engine_id`` or ``model_name``, so labeling the ``END`` side more richly
would force a PromQL aggregation to line the two label sets back up
before subtracting them. To slice GPU transfer activity by worker or
model, use the L0 ↔ L1 throughput histograms or
``lmcache_mp.num_chunks_loaded`` instead.

.. list-table::
   :header-rows: 1
   :widths: 40 25 35

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.num_submitted_stores``
     - Counter (attr: ``device``)
     - GPU→CPU store transfers enqueued on the device stream, +1 per
       ``store()`` call that reaches the copy.
   * - ``lmcache_mp.num_finished_stores``
     - Counter (attr: ``device``)
     - GPU→CPU store transfers completed on the device stream, +1 per
       completion.
   * - ``lmcache_mp.num_submitted_retrieves``
     - Counter (attr: ``device``)
     - CPU→GPU retrieve transfers enqueued on the device stream, +1 per
       ``retrieve()`` call that reaches the copy.
   * - ``lmcache_mp.num_finished_retrieves``
     - Counter (attr: ``device``)
     - CPU→GPU retrieve transfers completed on the device stream, +1 per
       completion.

**PromQL for in-flight GPU copies:**

.. code-block:: promql

    # Stores currently on the device stream, per GPU:
    lmcache_mp_num_submitted_stores_total
    - lmcache_mp_num_finished_stores_total

    # Retrieves currently on the device stream, per GPU:
    lmcache_mp_num_submitted_retrieves_total
    - lmcache_mp_num_finished_retrieves_total

    # Store / retrieve rates per GPU (ops/sec):
    rate(lmcache_mp_num_submitted_stores_total[1m])
    rate(lmcache_mp_num_submitted_retrieves_total[1m])

**What it answers:** how many GPU KV copies is each device carrying right
now? A submitted count that climbs while finished lags means the copy
queue is backing up on that GPU; the two tracking together means the
device is keeping pace.

.. note::

   "Finished" counts a transfer *leaving* the device stream, not its
   success. A store that committed nothing (``stored_count == 0``) and a
   retrieve that missed both increment the finished counter. Counting only
   successes would strand a phantom in-flight transfer in the subtraction
   forever. Use ``lmcache_mp.num_chunks_loaded`` and the L0 ↔ L1
   throughput histograms to measure what actually moved.

.. warning::

   The derived in-flight retrieve count can drift upward on one fail-closed
   path. ``retrieve()`` publishes ``MP_RETRIEVE_SUBMITTED`` *before* its
   block-id underflow check, and that check returns early without
   publishing ``MP_RETRIEVE_END``, so each request hitting it permanently
   adds 1 to the difference. That path should never fire in healthy
   operation and logs at ERROR when it does — an in-flight floor that
   ratchets up alongside those log lines is the signature, not a stuck GPU.
   The store path publishes its sentinel *after* the equivalent check and
   is unaffected.

L1 ↔ L2 Throughput Histograms
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Per-request throughput of L1↔L2 transfers via
``L2ThroughputSubscriber``. The store path correlates
``L2_STORE_SUBMITTED`` → ``L2_STORE_COMPLETED`` by
``(adapter_index, task_id)``. The load path correlates the per-adapter
``L2_LOAD_TASK_SUBMITTED`` → ``L2_LOAD_TASK_COMPLETED`` events by
``(request_id, adapter_index)``; the request-level
``L2_PREFETCH_LOAD_*`` events used by the chunk-count counters aggregate
across adapters and cannot be attributed to a specific ``l2_name``.

Timestamps span **submit → complete**, so the duration includes adapter
queue, network, and disk I/O — the value is *bytes / end-to-end
latency*, not raw transfer rate. Use these histograms to compare
adapter types and catch regressions; use the L0↔L1 histograms when you
need pure copy-time throughput.

All L1↔L2 throughput histograms carry a single ``l2_name`` OTel
attribute — the registered adapter type (e.g. ``"fs"``, ``"nixl_store"``,
``"mooncake_store"``) — enabling per-backend slicing in Prometheus (e.g.
``lmcache_mp_l2_store_throughput_GB_per_second{l2_name="nixl_store"}``).

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.l2_store_throughput``
     - Histogram
     - L1→L2 store throughput in GB/s per request.
   * - ``lmcache_mp.l2_load_throughput``
     - Histogram
     - L2→L1 load throughput in GB/s per (request, adapter) pair.

**PromQL for average throughput (GB/s), per backend:**

.. code-block:: promql

    # L1 -> L2 store throughput, averaged over the last minute, per l2_name:
    sum by (l2_name) (rate(lmcache_mp_l2_store_throughput_GB_per_second_sum[1m]))
    / sum by (l2_name) (rate(lmcache_mp_l2_store_throughput_GB_per_second_count[1m]))

    # L2 -> L1 load throughput (same shape):
    sum by (l2_name) (rate(lmcache_mp_l2_load_throughput_GB_per_second_sum[1m]))
    / sum by (l2_name) (rate(lmcache_mp_l2_load_throughput_GB_per_second_count[1m]))

.. note::

   ``l2_store_throughput`` populates whenever chunks are written to L2.
   ``l2_load_throughput`` only populates when chunks are read **from L2 into
   L1** — i.e. on a prefetch load after the entry has aged out of L1. If your
   working set fits entirely in L1 (common with small models or a large
   ``--l1-size-gb``), lookups are served from L1 and the load histogram stays
   empty even though store throughput is non-zero. Drive enough distinct data
   to force L1 eviction, or restart the server between store and load passes,
   to exercise the L2 load path.

Engine Counters
~~~~~~~~~~~~~~~

Worker-scoped counters tied to what the MP server delivers back to each
vLLM worker via ``retrieve()``.  Labeled by ``worker_id`` (the vLLM
worker instance id) — distinct from any scheduler-scoped id that may
appear on other metrics.

.. list-table::
   :header-rows: 1
   :widths: 40 25 35

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.num_chunks_loaded``
     - Counter (attrs: ``worker_id``, ``model_name``, ``cache_salt``)
     - Total number of LMCache chunks loaded into the engine, summed
       over all ``retrieve()`` completions.  Sliceable per worker, per
       model, and per tenant / isolation domain (``cache_salt``).
       ``cache_salt`` may be high-cardinality; drop it at scrape time
       with ``metric_relabel_configs`` if storage cost matters.

Observable Gauges
~~~~~~~~~~~~~~~~~

Point-in-time state snapshots registered via ``register_gauge``
(pull-based OTel observable gauges).

The three in-flight metrics carry two attributes that distinguish
adapters even when more than one is registered with the same backend
type — same shape as ``lmcache_mp.l2_store_completed``:

- ``l2_name`` — the registered adapter type (e.g. ``"fs"``,
  ``"nixl_store"``, ``"mooncake_store"``).
- ``adapter_index`` — position in the controller's adapter list.

Adapters with no in-flight work emit no datapoint for that scrape.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.active_prefetch_jobs``
     - ObservableGauge
     - Number of prefetch jobs currently in-flight. A sustained high
       value may indicate slow L2 backends or polling delays.
   * - ``lmcache_mp.l1_memory_usage_bytes``
     - ObservableGauge
     - Bytes currently held in L1.  Rising without plateauing typically
       indicates a leak; saturating at the configured ``--l1-size-gb``
       indicates working set exceeds capacity.
   * - ``lmcache_mp.l1_usage_ratio``
     - ObservableGauge
     - L1 used/total ratio (``0.0``–``1.0``), sampled at scrape time
       from ``BaseL1Manager.get_memory_usage()``. Returns ``0.0`` when the
       gauge target is not yet wired up or ``total_bytes`` is zero, so
       the callback never raises during a scrape. Compare against the
       eviction watermark (default ``0.8``) to read whether the
       eviction loop is below or above its trigger threshold.
   * - ``lmcache_mp.l2_usage_bytes``
     - ObservableGauge (attr: ``l2_name``)
     - Bytes currently held in each L2 adapter, sampled at scrape time
       from ``adapter.get_usage()``.  One observation per configured
       adapter, tagged by ``l2_name`` (the adapter type, e.g. ``"fs"``,
       ``"nixl_store"``, ``"mooncake_store"``).  Parallel to
       ``l1_memory_usage_bytes`` for the L2 tier — use it to see how
       much each L2 backend currently holds.  Adapters whose
       ``get_usage()`` raises are skipped silently rather than poisoning
       the observation, so a missing datapoint for one ``l2_name`` can
       mean either "not configured" or "adapter errored on this
       scrape" — cross-check with the L2 store/load counters.
   * - ``lmcache_mp.num_inflight_l2_stores``
     - ObservableGauge (attrs: ``l2_name``, ``adapter_index``)
     - L2 store tasks currently executing, per adapter.  Sustained
       non-zero values indicate the adapter cannot keep up with the
       L1 → L2 write rate.
   * - ``lmcache_mp.num_inflight_l2_loads``
     - ObservableGauge (attrs: ``l2_name``, ``adapter_index``)
     - L2 → L1 prefetch load tasks currently executing, per adapter.
       Pair with ``num_inflight_l2_stores`` to see whether read or write
       traffic dominates a given backend.
   * - ``lmcache_mp.inflight_load_memory_usage_bytes``
     - ObservableGauge (attrs: ``l2_name``, ``adapter_index``)
     - L1 bytes reserved by in-flight L2 → L1 prefetch loads, per
       adapter.  Rising in-flight bytes alongside rising
       ``l1_memory_usage_bytes`` is a signal that prefetch reservations
       are crowding out cacheable data.  Per-adapter byte attribution
       follows each request's ``load_plan`` bitmap, so summing across
       adapters never double-counts.

EventBus Self-Monitoring
~~~~~~~~~~~~~~~~~~~~~~~~

Health metrics for the EventBus itself, registered by
``EventBusSelfMetricsSubscriber`` on the ``lmcache.event_bus`` OTel
meter.  These metrics observe bus state directly via the ``EventBus``
accessors and report on every OTel scrape — they are not driven by
events, so dropping or failing subscribers cannot silence them.

Use them to answer: is the EventBus keeping up with publishers, is
anything being dropped, and are any subscriber callbacks raising?
A non-zero ``dropped_events_total`` or a sustained non-zero
``drain_lag_seconds`` indicates the bus is at ``--event-bus-queue-size``
and tail-dropping; raise that flag or investigate slow subscribers.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_mp.event_bus.queue_depth``
     - ObservableGauge
     - Events currently queued in the EventBus (``len(_queue)`` at
       scrape time).
   * - ``lmcache_mp.event_bus.drain_lag_seconds``
     - ObservableGauge
     - Seconds since the oldest queued event was published; ``0.0``
       when empty.  Rising values mean the drain thread is falling
       behind.
   * - ``lmcache_mp.event_bus.dropped_events_total``
     - ObservableCounter
     - Cumulative events dropped because the EventBus queue was at
       ``--event-bus-queue-size``.
   * - ``lmcache_mp.event_bus.subscriber_exceptions``
     - ObservableCounter (attr: ``subscriber_name``)
     - Cumulative exceptions raised by subscriber callbacks during
       EventBus dispatch, tagged by ``subscriber_name`` (the failing
       callback's owning class for bound methods, or ``__qualname__``
       for free functions).

For the full design rationale and the in-process accessors that back
each metric see ``docs/design/v1/mp_observability/METRICS.md`` and
``docs/design/v1/mp_observability/event-bus.md`` in the source tree.

gRPC Runtime Metrics
~~~~~~~~~~~~~~~~~~~~

When metrics are enabled, LMCache also registers gRPC Python's OpenTelemetry
observability plugin against the same OTel ``MeterProvider``. The plugin is provided by
``grpcio-observability`` and is installed only on Linux, which is the platform
currently supported by that upstream package. On non-Linux developer hosts the
integration is skipped unless the package is available locally. It is also
skipped with a warning when the installed ``grpcio-observability`` version
differs from ``grpcio`` or cannot be read, since a mismatched pair can crash
the server. Use
``--disable-grpc-metrics`` to suppress the integration explicitly while
keeping LMCache's EventBus metrics enabled.

The plugin buffers its stats and flushes them from a Python thread, holding the
GIL for the whole batch. With the upstream default of 0.5 seconds, each flush
can stall requests for several milliseconds under load, so LMCache sets
``GRPC_PYTHON_CENSUS_EXPORT_BATCH_INTERVAL_SECS`` to ``0.05`` unless you have
already set it.

These metrics describe the gRPC transport itself, not cache hit/miss behavior.
They use the upstream ``grpc.*`` namespace. On Prometheus, ``.`` is converted
to ``_`` and counters get a ``_total`` suffix.

.. list-table:: gRPC Runtime Metrics
   :header-rows: 1
   :widths: 34 34 16 16

   * - OTel metric name
     - Prometheus name
     - Type
     - Unit
   * - ``grpc.client.attempt.started``
     - ``grpc_client_attempt_started_total``
     - Counter
     - ``{attempt}``
   * - ``grpc.client.attempt.duration``
     - ``grpc_client_attempt_duration_seconds``
     - Histogram
     - seconds
   * - ``grpc.client.attempt.sent_total_compressed_message_size``
     - ``grpc_client_attempt_sent_total_compressed_message_size_bytes``
     - Histogram
     - bytes
   * - ``grpc.client.attempt.rcvd_total_compressed_message_size``
     - ``grpc_client_attempt_rcvd_total_compressed_message_size_bytes``
     - Histogram
     - bytes
   * - ``grpc.server.call.started``
     - ``grpc_server_call_started_total``
     - Counter
     - ``{call}``
   * - ``grpc.server.call.duration``
     - ``grpc_server_call_duration_seconds``
     - Histogram
     - seconds
   * - ``grpc.server.call.sent_total_compressed_message_size``
     - ``grpc_server_call_sent_total_compressed_message_size_bytes``
     - Histogram
     - bytes
   * - ``grpc.server.call.rcvd_total_compressed_message_size``
     - ``grpc_server_call_rcvd_total_compressed_message_size_bytes``
     - Histogram
     - bytes

Prometheus Scrape Configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In **pull mode** (no ``--otlp-endpoint``), point Prometheus at the server's
HTTP-frontend port — ``--http-port``, default **8080** — not at
``--prometheus-port``:

.. code-block:: yaml

    scrape_configs:
      - job_name: "lmcache-mp"
        static_configs:
          - targets: ["<lmcache-host>:8080"]   # --http-port, NOT --prometheus-port

In **push mode** (``--otlp-endpoint`` set), the server does not expose
``/metrics`` itself; scrape the OpenTelemetry Collector's Prometheus exporter
instead. The bundled stack in ``examples/observability/`` wires this up for
you — see :doc:`index`.

Coordinator Metrics
~~~~~~~~~~~~~~~~~~~

Coordinator metrics use the ``lmcache_coordinator.`` prefix, so a series'
origin is clear from its name even when the coordinator and the MP servers
share one Prometheus.  The coordinator's resource carries
``service.name=lmcache-mp-coordinator`` and ``service.instance.id`` set to
``<host name>:<port>`` (the host name is the pod name under Kubernetes), so
coordinators sharing a host stay apart.

The Key Directory gauges always emit one observation for each ``tier`` value,
``l1`` and ``l2``, including zero-valued observations for an empty tier.  A
placement is one place a key is stored: L1 on one server, or one L2 backend.
Placement bytes are the sum of the logical object sizes reported for those
placements, not unique-object bytes, physical allocation, or storage capacity.
The same object is therefore included once for every placement recorded for
it.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_coordinator.key_directory.placements``
     - ObservableGauge (attr: ``tier``)
     - Placements currently recorded in the Key Directory for each cache
       tier.
   * - ``lmcache_coordinator.key_directory.placement_bytes``
     - ObservableGauge (attr: ``tier``)
     - Reported logical object bytes summed across the placements currently
       recorded in each cache tier.
   * - ``lmcache_coordinator.key_directory.keys_tracked``
     - ObservableGauge
     - Keys with at least one placement.
   * - ``lmcache_coordinator.key_directory.server_l1_keys``
     - ObservableGauge (attr: ``instance_id``)
     - L1 keys each server reported.  A sudden drop to 0 means the
       coordinator fenced that server (it restarted or left).
   * - ``lmcache_coordinator.blend_index.chunks_indexed``
     - ObservableGauge
     - Chunks in the blend (fragment) index.  The three blend index gauges
       are reported only when blend lookup is enabled.
   * - ``lmcache_coordinator.blend_index.unique_chunk_contents``
     - ObservableGauge
     - Distinct chunk contents in the blend index; fewer than
       ``chunks_indexed`` means the same content is stored more than once.
   * - ``lmcache_coordinator.blend_index.namespaces``
     - ObservableGauge
     - Namespaces (model, cache salt, world size) holding indexed content.

The lookup metrics cover prefix lookups (``/directory/lookup``) and
non-prefix lookups (``/directory/blend-lookup``), told apart by
``lookup_type`` (``prefix``, ``non_prefix``).  A chunk is the unit for both;
a lookup by keys counts each key as one chunk.  Only lookups served to
clients are counted, not the coordinator's own.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_coordinator.key_directory.lookups``
     - ObservableCounter (attr: ``lookup_type``)
     - Lookup requests served.
   * - ``lmcache_coordinator.key_directory.lookup_chunks_requested``
     - ObservableCounter (attr: ``lookup_type``)
     - Chunks the lookups asked for.
   * - ``lmcache_coordinator.key_directory.lookup_chunks_found``
     - ObservableCounter (attr: ``lookup_type``)
     - Chunks the lookups found.  ``found / requested`` is the hit rate.
   * - ``lmcache_coordinator.key_directory.lookup_chunks_found_per_request_bucket``,
       ``..._sum``, ``..._count``
     - ObservableCounter (attrs: ``lookup_type``, ``le`` on ``_bucket``)
     - How many chunks each lookup found, as a histogram.  ``_bucket`` is
       cumulative with Prometheus ``le`` bounds, so ``histogram_quantile``
       works on it.

The coordinator keeps histogram buckets itself and exports them as
counters, because OpenTelemetry has no histogram that is read at scrape
time.  In Prometheus the counters carry a ``_total`` suffix, for example:

.. code-block:: text

    histogram_quantile(0.9, sum by (le) (rate(
      lmcache_coordinator_key_directory_lookup_chunks_found_per_request_bucket_total[5m])))

The same two gauges are also emitted under their previous names,
``lmcache_mp.key_directory_placement_count`` and
``lmcache_mp.key_directory_placement_size_bytes``, for one release so
dashboards can migrate.  The previous names will be removed in the next
release.

The ingest metrics say whether the coordinator's view of the fleet is
complete.  Two kinds of loss are counted separately: batches that never
arrived (a skipped ``seq``), and events an MP server reports it dropped
before sending (each batch carries the server's running count in
``dropped_events``).  The first batch of a stream the coordinator was not
already tracking counts no missing batches: earlier batches were sent before
it was listening.  Fleet-wide counters drive alerts; the per-server gauges,
one series per ``instance_id`` the coordinator currently tracks, show which
server, and cover that server's current run.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_coordinator.ingest.event_batches_received``
     - ObservableCounter (attr: ``result``)
     - Cache-event batches received from MP servers: ``applied``,
       ``duplicate`` (seq already seen) or ``stale`` (older incarnation).
   * - ``lmcache_coordinator.ingest.event_batches_missing``
     - ObservableCounter
     - Batches that never arrived: skipped ``seq`` values.
   * - ``lmcache_coordinator.ingest.events_dropped_by_servers``
     - ObservableCounter
     - Cache events the MP servers reported dropping before they reached the
       coordinator.
   * - ``lmcache_coordinator.ingest.server_event_batches_missing``
     - ObservableGauge (attr: ``instance_id``)
     - Missing batches for one server's current run.
   * - ``lmcache_coordinator.ingest.server_events_dropped``
     - ObservableGauge (attr: ``instance_id``)
     - Dropped events for one server's current run.
   * - ``lmcache_coordinator.ingest.server_view_incomplete``
     - ObservableGauge (attr: ``instance_id``)
     - ``1`` while the coordinator knows it is missing part of this server's
       cache.  Clears when the server restarts or leaves.
   * - ``lmcache_coordinator.ingest.batch_apply_failures``
     - ObservableCounter (attrs: ``consumer``, ``op``)
     - A view or controller failed to apply a batch (``op="consume"``) or a
       fence (``op="fence"``); it now disagrees with the others.
   * - ``lmcache_coordinator.ingest.batches_delivered``
     - ObservableCounter (attr: ``consumer``)
     - Admitted batches handed to each view or controller.
   * - ``lmcache_coordinator.ingest.batch_apply_time_seconds``
     - ObservableCounter (attr: ``consumer``)
     - Time each view or controller spent applying those batches.  Divide its
       rate by the rate of ``batches_delivered`` for the average apply time
       per batch.

The freshness metrics say how old the coordinator's view is.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_coordinator.ingest.server_seconds_since_last_event``
     - ObservableGauge (attr: ``instance_id``)
     - Seconds since this server's last batch was applied.  High while the
       server still heartbeats means it has stopped sending events.
   * - ``lmcache_coordinator.ingest.server_event_delivery_delay_seconds``
     - ObservableGauge (attr: ``instance_id``)
     - For this server's last applied batch, time from the server sending it
       to the coordinator applying it.  Measured across the two hosts' clocks,
       so clock skew shows up here.
   * - ``lmcache_coordinator.kafka.records_read``
     - ObservableCounter (attr: ``result``)
     - Records read from the Kafka topic: ``applied``, ``undecodable`` or
       ``failed``.  Only with ``--event-transport kafka``.
   * - ``lmcache_coordinator.kafka.partitions_assigned``
     - ObservableGauge
     - Topic partitions this coordinator holds.  Fewer than the topic has
       means another member of the consumer group holds the rest.
   * - ``lmcache_coordinator.kafka.unread_records``
     - ObservableGauge (attr: ``partition``)
     - Records not yet read per partition.  Kafka's own lag tools cannot report
       this, because the coordinator never commits offsets.

The liveness metrics say whether the coordinator's loops and controllers are
still doing their work.  A failed pass of a background loop is logged and
counted, and the loop keeps running.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_coordinator.background_loop.last_success_timestamp_seconds``
     - ObservableGauge (attr: ``loop``)
     - Wall-clock time each loop (``health``, ``checkpoint``, ``eviction``)
       last finished a pass without an error.  More than three intervals ago
       means the loop has stopped making progress.
   * - ``lmcache_coordinator.background_loop.interval_seconds``
     - ObservableGauge (attr: ``loop``)
     - Configured seconds between the loop's passes.
   * - ``lmcache_coordinator.background_loop.passes``
     - ObservableCounter (attrs: ``loop``, ``result``)
     - Loop passes, ``ok`` or ``failed``.
   * - ``lmcache_coordinator.controller.up``
     - ObservableGauge (attr: ``controller``)
     - ``1`` if the controller is running, ``0`` if it failed to start.
   * - ``lmcache_coordinator.event_loop.blocked_seconds``
     - ObservableCounter
     - Total time the coordinator's event loop was blocked.  Its rate is the
       fraction of time request handlers, heartbeats and loops were stalled.
       Delays of 10 ms or less are timer jitter and are not counted.
   * - ``lmcache_coordinator.registry.server_seconds_since_heartbeat``
     - ObservableGauge (attr: ``instance_id``)
     - Seconds since each registered server's last heartbeat.

The fleet metrics say who is in the fleet and how much it holds.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_coordinator.registry.servers_registered``
     - ObservableGauge
     - MP servers registered with the coordinator.
   * - ``lmcache_coordinator.registry.server_membership_changes``
     - ObservableCounter (attr: ``change``)
     - Membership changes: ``registered``, ``re_registered``,
       ``deregistered``, ``timed_out`` (removed by the health check) and
       ``unknown_heartbeat`` (a heartbeat from a server not registered).  A
       climbing ``re_registered`` or ``timed_out`` means servers are
       flapping.
   * - ``lmcache_coordinator.usage.bytes_stored``
     - ObservableGauge (attr: ``tier``)
     - Reported bytes the fleet holds in each tier.

The persistence metrics say whether the coordinator's state would survive a
restart.  The checkpoint holds derived state and is written on a timer and
on a clean stop; a failed periodic write also counts as a failed pass of the
``checkpoint`` background loop.  The metadata file holds pins and quotas and
is written on every change.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_coordinator.checkpoint_file.last_write_timestamp_seconds``
     - ObservableGauge
     - Wall-clock time the last good checkpoint was written.  Absent until
       the first.
   * - ``lmcache_coordinator.checkpoint_file.writes``
     - ObservableCounter (attr: ``result``)
     - Checkpoint writes: ``ok``, ``quiesce_timeout`` (a batch was still
       being applied), ``error``.
   * - ``lmcache_coordinator.checkpoint_file.write_duration_seconds_bucket``,
       ``..._sum``, ``..._count``
     - ObservableCounter (attrs: ``phase``, ``le`` on ``_bucket``)
     - Time per write phase, as a histogram: ``pause_ingest`` (waiting for
       in-flight batches), ``copy`` (how long ingest was paused), ``write``.
   * - ``lmcache_coordinator.checkpoint_file.size_bytes``
     - ObservableGauge
     - Size of the last good checkpoint.
   * - ``lmcache_coordinator.checkpoint_file.restored_on_start``
     - ObservableGauge (attr: ``outcome``)
     - ``1`` for what startup did: ``cold`` (no checkpoint), ``restored``,
       or ``ignored`` (unreadable).
   * - ``lmcache_coordinator.metadata_file.writes``
     - ObservableCounter (attr: ``result``)
     - Pin and quota saves, ``ok`` or ``error``.  An ``error`` is a change
       that could not be saved.

The prefetch metrics cover warm prefetches relayed through
``POST /cache/prefetches``.  The coordinator remembers each submitted
prefetch until a status poll sees it completed or the server no longer knows
it; one never polled to completion within 10 minutes is counted as abandoned.
In-flight prefetches are not checkpointed.

.. list-table::
   :header-rows: 1
   :widths: 40 15 45

   * - Metric
     - Type
     - Description
   * - ``lmcache_coordinator.prefetch.requests_submitted``
     - ObservableCounter (attr: ``result``)
     - Prefetches asked for: ``submitted``, ``noop`` (shorter than one
       chunk), ``unknown_server``, ``server_error`` (refused or
       unreachable).
   * - ``lmcache_coordinator.prefetch.chunks_requested_per_request_bucket``,
       ``..._sum``, ``..._count``
     - ObservableCounter (attr: ``le`` on ``_bucket``)
     - Chunks each prefetch asked to warm, as a histogram.
   * - ``lmcache_coordinator.prefetch.submit_duration_seconds_bucket``,
       ``..._sum``, ``..._count``
     - ObservableCounter (attr: ``le`` on ``_bucket``)
     - Time for the MP server to accept a prefetch, as a histogram.
   * - ``lmcache_coordinator.prefetch.requests_in_flight``
     - ObservableGauge (attr: ``instance_id``)
     - Prefetches submitted to each server and not yet seen completed.
   * - ``lmcache_coordinator.prefetch.completion_duration_seconds_bucket``,
       ``..._sum``, ``..._count``
     - ObservableCounter (attr: ``le`` on ``_bucket``)
     - Submit to the first poll that saw the prefetch completed, as a
       histogram.  Includes the caller's poll interval, so an upper bound.
   * - ``lmcache_coordinator.prefetch.keys_requested``,
       ``lmcache_coordinator.prefetch.keys_found``
     - ObservableCounter
     - Keys the completed prefetches asked to warm, and keys found in L2
       and loaded into L1.  Found divided by requested is the prefetch hit
       rate.
   * - ``lmcache_coordinator.prefetch.status_polls``
     - ObservableCounter (attr: ``result``)
     - Status polls: ``pending``, ``completed``, ``unknown_request`` (the
       server lost the job, or it was already collected), ``server_error``.
   * - ``lmcache_coordinator.prefetch.requests_abandoned``
     - ObservableCounter
     - Prefetches never polled to completion within 10 minutes: the caller
       gave up, or the server left.
