# LMCache MP Mode Observability Metrics

## Overview

The observability system uses an **EventBus with pub/sub dispatch** and
**OpenTelemetry** for metrics instrumentation.

- **Producers** (`BaseL1Manager`, `StorageManager`, `MPCacheServer`) publish `Event` objects
  to the EventBus.
- **Metrics subscribers** (e.g. `L1MetricsSubscriber`, `L2MetricsSubscriber`) subscribe to
  specific event types and update OTel counters.
- **Logging subscribers** (`MPServerLoggingSubscriber`) log events at debug level.
- **Tracing subscribers** (`MPServerTracingSubscriber`) create OTel spans from START/END pairs.
- **Export** is via OTLP push to an OTel collector (production) or an in-process
  Prometheus `/metrics` endpoint (dev/debug fallback).

The MP Coordinator reuses the same `init_otel_metrics()` pipeline without
starting a standalone Prometheus HTTP server. In pull mode its FastAPI app
serves `GET /metrics` on the coordinator port (default `9300`). In OTLP push
mode, or when coordinator metrics are disabled, that route returns 404. The
coordinator provider carries `service.name=lmcache-mp-coordinator` and
`service.instance.id` (the host name); concrete coordinator instruments are
registered separately from this transport setup and use the
`lmcache_coordinator.` prefix (see
[`../mp_coordinator/observability.md`](../mp_coordinator/observability.md)).

When `ObservabilityConfig.grpc_metrics_enabled` resolves to true,
`init_otel_metrics()` also registers gRPC Python's official OpenTelemetry
observability plugin with the same `MeterProvider`. The MP server resolves the
default (`None`) from the request transport: enabled for gRPC, the default
transport. These metrics come from gRPC Core rather than the LMCache EventBus and
therefore use the upstream `grpc.*` namespace instead of the `lmcache_mp.*`
prefix. The integration depends on `grpcio-observability`, which upstream
currently distributes for Linux.

All MP server metrics use the `lmcache_mp.` prefix (mp = multiprocess), distinct from the main
engine's `lmcache.` namespace. On Prometheus, `.` is converted to `_` and counters get
a `_total` suffix (e.g., `lmcache_mp.l1_read` with `unit="chunks"` is exposed as
`lmcache_mp_l1_read_chunks_total`).

For implementation guidance on adding new events and subscribers, see [README.md](README.md).

## Global Resource Attributes

Every metric (and span) exported by an MP server carries Resource-level
attributes built at startup:

| Attribute | CLI flag | Source | Applies to |
|---|---|---|---|
| `service.instance.id` | `--instance-id` | `MPServerConfig.instance_id` (defaults to a random UUID v4 at startup; projected onto `ObservabilityConfig.service_instance_id` by `run_cache_server` so telemetry and coordinator membership share one id) | All metrics + spans |

Resource attributes are attached to the `MeterProvider` / `TracerProvider`
in `otel_init.py` and therefore appear on every datapoint exported via
OTLP.  On Prometheus, SDK resource attributes are typically surfaced via
the `target_info` series rather than on each time-series.

Per-metric attributes (e.g. `cache_salt`) remain on the individual
datapoints and are orthogonal to these Resource attributes.

---

## gRPC Runtime Metrics

| OTel metric name | Prometheus name | Type | Source | Description |
|---|---|---|---|---|
| `grpc.client.attempt.started` | `grpc_client_attempt_started_total` | Counter | gRPC Python observability plugin | Number of client call attempts started |
| `grpc.client.attempt.duration` | `grpc_client_attempt_duration_seconds` | Histogram | gRPC Python observability plugin | End-to-end time to complete a client call attempt |
| `grpc.client.attempt.sent_total_compressed_message_size` | `grpc_client_attempt_sent_total_compressed_message_size_bytes` | Histogram | gRPC Python observability plugin | Compressed bytes sent per client call attempt |
| `grpc.client.attempt.rcvd_total_compressed_message_size` | `grpc_client_attempt_rcvd_total_compressed_message_size_bytes` | Histogram | gRPC Python observability plugin | Compressed bytes received per client call attempt |
| `grpc.server.call.started` | `grpc_server_call_started_total` | Counter | gRPC Python observability plugin | Number of server calls started |
| `grpc.server.call.duration` | `grpc_server_call_duration_seconds` | Histogram | gRPC Python observability plugin | End-to-end time to complete a server transport call |
| `grpc.server.call.sent_total_compressed_message_size` | `grpc_server_call_sent_total_compressed_message_size_bytes` | Histogram | gRPC Python observability plugin | Compressed bytes sent per server call |
| `grpc.server.call.rcvd_total_compressed_message_size` | `grpc_server_call_rcvd_total_compressed_message_size_bytes` | Histogram | gRPC Python observability plugin | Compressed bytes received per server call |

---

## L1 Read Metrics

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l1_read` | `lmcache_mp_l1_read_chunks_total` | Counter (attr: `cache_salt`) | `L1_READ_FINISHED` | `+len(keys)` per `cache_salt` |

**What it answers:** How many chunks are being read from L1?

> **Note:** `L1_READ_RESERVED` is published but has no metrics subscriber — key counts
> are recorded only when the read actually completes.

---

## L1 Write Metrics

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l1_write` | `lmcache_mp_l1_write_chunks_total` | Counter (attr: `cache_salt`) | `L1_WRITE_FINISHED` | `+len(keys)` per `cache_salt` |
| *(same counter)* | *(same)* | Counter (attr: `cache_salt`) | `L1_WRITE_FINISHED_AND_READ_RESERVED` | `+len(keys)` per `cache_salt` |

**What it answers:** How many chunks are being written to L1?

> **Note:** `L1_WRITE_RESERVED` is published but has no metrics subscriber.
> `L1_WRITE_FINISHED_AND_READ_RESERVED` (atomic write-then-read used by prefetch)
> increments the same write counter.

---

## L1 Eviction Metrics

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l1_evicted` | `lmcache_mp_l1_evicted_chunks_total` | Counter (attr: `cache_salt`) | `L1_KEYS_EVICTED` | `+len(keys)` per `cache_salt` |
| `lmcache_mp.l1_eviction_loop_ticks` | `lmcache_mp_l1_eviction_loop_ticks_total` | Counter | `L1_EVICTION_LOOP_TICK` | +1 per loop iteration |
| `lmcache_mp.l1_eviction_loop_triggered` | `lmcache_mp_l1_eviction_loop_triggered_total` | Counter | `L1_EVICTION_LOOP_TICK` | +1 when `triggered=True` |
| `lmcache_mp.l1_usage_ratio` | `lmcache_mp_l1_usage_ratio` | Observable Gauge | (callback on `BaseL1Manager`) | `used / total` at scrape time |

**What it answers:** How aggressively is the eviction controller clearing L1?  Is the eviction loop alive but staying below the watermark, or actively firing?  What is the current L1 fullness?

The two loop counters distinguish "loop is alive" from "eviction fired" — important when debugging short-lived benchmarks (a workload that completes in <1 s never gives the 1Hz polling loop a chance to fire even when usage exceeds the watermark).  `l1_usage_ratio` is registered via :func:`register_gauge` against `BaseL1Manager`, so its value reflects current state at scrape time, not a per-tick sample.

---

## L1 Failure Metrics (health monitoring)

Tagged counters covering L1 allocation and read failures. The subscriber
groups keys by `ObjectKey.model_name` to emit a `model_name` OTel
attribute on every data point, enabling per-model Prometheus slicing
(e.g. `lmcache_mp_l1_allocation_failure_total{during="l1_store",model_name="llama-7b"}`).

The ticket-specified `lmcache_instance_id` tag is **deferred** to a
follow-up: threading it through `StorageManager`/`StoreController` would
require a cross-cutting API change out of scope for this PR.

| OTel metric name | Prometheus name | Type | Source event | Calculation | Tags |
|---|---|---|---|---|---|
| `lmcache_mp.l1_allocation_failure` | `lmcache_mp_l1_allocation_failure_chunks_total` | Counter | `L1_ALLOCATION_FAILED` | `+count` per `(during, model_name)` bucket | `during` ∈ {`l1_store`, `l2_prefetch`}, `model_name` |
| `lmcache_mp.l1_read_failure` | `lmcache_mp_l1_read_failure_chunks_total` | Counter | `L1_READ_FAILED` (`during=l2_store`), `SM_READ_FAILED` (`during=l1_retrieve`) | `+count` per `(during, reason, model_name)` bucket | `during` ∈ {`l2_store`, `l1_retrieve`}, `reason` ∈ {`not_found`, `write_locked`}, `model_name` |

**What it answers:**
- `l1_allocation_failure` — how often is L1 rejecting writes for lack of memory, split by whether the pressure is user stores or L2 prefetch?
- `l1_read_failure` — a **post-lookup anomaly counter**, not a cache-miss counter. Should stay near zero in healthy operation; any non-zero value indicates a lookup/reserve race or unexpected eviction in MP mode. `during=l1_retrieve` counts every `StorageManager.unsafe_read` caller: the engine-driven inline and SHM retrieves, the LMCache-driven retrieve, the CacheBlend retrieve, the qstore plugin and the P2P controller's owner-side address build (which tolerates the failure, but it is the same race).

---

## Timeout Metrics

Cross-component anomaly counter. Incremented once per `LMCacheTimeoutError`
constructed (see `errors.py` and the `TIMEOUT_RAISED` event in
[EVENTS.md](EVENTS.md)), tagged by `exception_type` so operators can alert on
the timeout rate per class.

| OTel metric name | Prometheus name | Type | Source event | Calculation | Tags |
|---|---|---|---|---|---|
| `lmcache_mp.timeouts` | `lmcache_mp_timeouts_total` | Counter | `TIMEOUT_RAISED` | `+1` per event | `exception_type` |

**What it answers:** how often are operations timing out, and of which kind?
Should stay near zero in healthy operation; a rising rate signals an
overloaded or stuck request/transfer/adapter path.

---

## L1 Chunk Lifecycle Histograms

Sampled (default 1%) chunk-level lifecycle tracking.  Only sampled chunks
contribute to histograms; counters above always count all events.

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l1_chunk_lifetime` | `lmcache_mp_l1_chunk_lifetime_seconds` | Histogram | `L1_KEYS_EVICTED` | `eviction_time - alloc_time` per sampled chunk |
| `lmcache_mp.l1_chunk_idle_before_evict` | `lmcache_mp_l1_chunk_idle_before_evict_seconds` | Histogram | `L1_KEYS_EVICTED` | `eviction_time - last_access_time` per sampled chunk |
| `lmcache_mp.l1_chunk_reuse_gap` | `lmcache_mp_l1_chunk_reuse_gap_seconds` | Histogram | `L1_READ_FINISHED`, `L1_WRITE_FINISHED`, `L1_WRITE_FINISHED_AND_READ_RESERVED` | Time gap between consecutive touches of the same chunk |
| `lmcache_mp.l1_chunk_evict_reuse_gap` | `lmcache_mp_l1_chunk_evict_reuse_gap_seconds` | Histogram | `L1_KEYS_EVICTED` → `L1_WRITE_FINISHED` | Time from eviction to next reuse (capped at 300 s) |
| `lmcache_mp.real_reuse_gap` | `lmcache_mp_real_reuse_gap_seconds` | Histogram (tagged `cache_salt`) | `SM_READ_FINISHED`, `SM_WRITE_FINISHED` | Time gap between a chunk's last access (read or write) and the next read.  Captures **storage cost**.  Emitted only on read events. |
| `lmcache_mp.real_reuse_gap_objects` | `lmcache_mp_real_reuse_gap_objects_chunks` | Histogram (tagged `cache_salt`) | `SM_READ_FINISHED`, `SM_WRITE_FINISHED` | Per-`cache_salt` access-counter gap between two reads of the same chunk.  Counter bumps on every read and write of every chunk; histogram emitted only on read events for sampled chunks.  Captures **storage volume**. |

**What it answers:** How long do L1 chunks live? How idle are they before eviction? How quickly are evicted chunks reused?

---


## L2 Store Metrics

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l2_store_submitted` | `lmcache_mp_l2_store_submitted_requests_total` | Counter | `L2_STORE_SUBMITTED` | +1 per event |
| `lmcache_mp.l2_store_submitted_objects` | `lmcache_mp_l2_store_submitted_objects_chunks_total` | Counter (attr: `cache_salt`) | `L2_STORE_SUBMITTED` | `+count` per `cache_salt` via `key_count_per_salt` |
| `lmcache_mp.l2_store_completed` | `lmcache_mp_l2_store_completed_requests_total` | Counter (attr: `l2_name`) | `L2_STORE_COMPLETED` | +1 per event |
| `lmcache_mp.l2_store_completed_objects` | `lmcache_mp_l2_store_completed_objects_chunks_total` | Counter (attr: `cache_salt`) | `L2_STORE_COMPLETED` | `+count` per `cache_salt` via `key_count_per_salt` |
| `lmcache_mp.l2_store_bytes` | `lmcache_mp_l2_store_bytes_total` | Counter (attr: `l2_name`) | `L2_STORE_COMPLETED` | `+bytes_transferred` per event |

**What it answers:** How many chunks are being pushed to L2? What fraction fail?
How many bytes does each backend actually write?

**Write volume and endurance.**  `l2_store_bytes` counts the bytes the adapter
reports in `L2StoreResult.bytes_transferred`, so keys the adapter skips because
they are already stored add nothing, and a failed task adds only the bytes the
adapter reports writing before it failed.  This is the number that wears flash, unlike `total_bytes` on `L2_STORE_SUBMITTED`, which
is what was offered.  Drive writes per day for a backend that owns a device of
`C` bytes:

```promql
increase(lmcache_mp_l2_store_bytes_total{l2_name="fs"}[1d]) / C
```

Adapters that do not report `bytes_transferred` (it stays `0`) are undercounted.

---

## L2 Prefetch Metrics

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l2_prefetch_lookup` | `lmcache_mp_l2_prefetch_lookup_requests_total` | Counter | `L2_PREFETCH_LOOKUP_SUBMITTED` | +1 per event |
| `lmcache_mp.l2_prefetch_lookup_objects` | `lmcache_mp_l2_prefetch_lookup_objects_chunks_total` | Counter (attr: `cache_salt`) | `L2_PREFETCH_LOOKUP_SUBMITTED` | `+count` per `cache_salt` via `key_count_per_salt` |
| `lmcache_mp.l2_prefetch_load_submitted` | `lmcache_mp_l2_prefetch_load_submitted_requests_total` | Counter | `L2_PREFETCH_LOAD_SUBMITTED` | `+adapter_count` (per-adapter task count) |
| `lmcache_mp.l2_prefetch_load_submitted_objects` | `lmcache_mp_l2_prefetch_load_submitted_objects_chunks_total` | Counter (attr: `cache_salt`) | `L2_PREFETCH_LOAD_SUBMITTED` | `+count` per `cache_salt` via `key_count_per_salt` |
| `lmcache_mp.l2_prefetch_load_completed` | `lmcache_mp_l2_prefetch_load_completed_chunks_total` | Counter (attr: `cache_salt`) | `L2_PREFETCH_LOAD_COMPLETED` | `+count` per `cache_salt` via `key_count_per_salt` |
| `lmcache_mp.l2_load_completed` | `lmcache_mp_l2_load_completed_requests_total` | Counter (attr: `l2_name`) | `L2_LOAD_TASK_COMPLETED` | +1 per event |

**What it answers:** How effective is L2 prefetching? What is the L2 hit rate?

Requests that L1 alone serves submit no L2 lookup, so neither
`l2_prefetch_lookup` counter includes them.

**Per-backend IOPS.**  `lmcache_mp.l2_store_completed` (attr `l2_name`) counts
completed L1→L2 store tasks; `lmcache_mp.l2_load_completed` (attr `l2_name`)
counts completed per-adapter L2→L1 load tasks.  Derive per-backend ops/sec on
the dashboard with
`rate(lmcache_mp_l2_store_completed_requests_total{l2_name="..."}[1m])`
(and the equivalent for loads).  No separate `*_iops` metric is exported — the
raw counter keeps the window choice in the dashboard.

---

## L2 Eviction Metrics

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l2_evicted_objects` | `lmcache_mp_l2_evicted_chunks_total` | Counter (attr: `cache_salt`) | `L2_KEYS_EVICTED` | `+count` per `cache_salt` via `key_count_per_salt` |

**What it answers:** How many chunks are being evicted from L2? Which tenants are losing data?

---

## Lookup Hit-Rate Metrics (L1 + L2 combined)

Token-level counters derived from the `MP_LOOKUP_PREFETCH_END` event.  Their
ratio is the fraction of tokens requested by a lookup that were served from
either L1 or L2.  L0 (GPU prefix cache) is intentionally excluded — it is
vLLM-owned and not observable from LMCache.

All of these counters carry `model_name` and `cache_salt` OTel attributes (captured
at lookup time from `IPCCacheServerKey`), enabling per-model and per-tenant
slicing of the hit rate.  `cache_salt` can be high-cardinality; drop it at
scrape time with `metric_relabel_configs` if storage cost matters.

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.lookup_requested` | `lmcache_mp_lookup_requested_tokens_total` | Counter (attrs: `model_name`, `cache_salt`) | `MP_LOOKUP_PREFETCH_END` | `+requested_tokens` |
| `lmcache_mp.lookup_hit` | `lmcache_mp_lookup_hit_tokens_total` | Counter (attrs: `model_name`, `cache_salt`) | `MP_LOOKUP_PREFETCH_END` | `+hit_tokens` |
| `lmcache_mp.lookup_hit_l1` | `lmcache_mp_lookup_hit_l1_tokens_total` | Counter (attrs: `model_name`, `cache_salt`) | `MP_LOOKUP_PREFETCH_END` | `+l1_hit_tokens` (0 if absent) |
| `lmcache_mp.lookup_hit_l2` | `lmcache_mp_lookup_hit_l2_tokens_total` | Counter (attrs: `model_name`, `cache_salt`) | `MP_LOOKUP_PREFETCH_END` | `+l2_hit_tokens` (0 if absent); `l1 + l2 == lookup_hit` per event |
| `lmcache_mp.lookup_hit_l1_keys` | `lmcache_mp_lookup_hit_l1_keys_total` | Counter (attrs: `model_name`, `cache_salt`) | `MP_LOOKUP_PREFETCH_END` | `+l1_hit_keys` (0 if absent) |
| `lmcache_mp.lookup_hit_l2_keys` | `lmcache_mp_lookup_hit_l2_keys_total` | Counter (attrs: `model_name`, `cache_salt`) | `MP_LOOKUP_PREFETCH_END` | `+l2_hit_keys` (0 if absent) |
| `lmcache_mp.lookup_prompt` | `lmcache_mp_lookup_prompt_tokens_total` | Counter (attrs: `model_name`, `cache_salt`) | `MP_LOOKUP_PREFETCH_END` | `+prompt_tokens` (0 if absent); whole prompt, request-level denominator |
| `lmcache_mp.lookup_request_hit` | `lmcache_mp_lookup_request_hit_tokens_total` | Counter (attrs: `model_name`, `cache_salt`) | `MP_LOOKUP_PREFETCH_END` | `+request_hit_tokens` (0 if absent); prefix served by the engine's prefix cache or LMCache, request-level numerator |
| `lmcache_mp.lookups` | `lmcache_mp_lookups_requests_total` | Counter (attrs: `model_name`, `cache_salt`) | `MP_LOOKUP_PREFETCH_END` | `+1` per completed lookup |
| `lmcache_mp.lookup_early_exit` | `lmcache_mp_lookup_early_exit_requests_total` | Counter (attrs: `model_name`, `cache_salt`, `reason` ∈ {`no_gpu_context`, `empty_chunk_hashes`, `no_group_layout_descs`}) | `MP_LOOKUP_PREFETCH_END` | `+1` when `early_exit_reason != ""` |

**What it answers:** What share of each request's prompt did LMCache serve,
and what share did the engine's prefix cache plus LMCache serve together?
Both use the whole prompt as the denominator (see the
`MP_LOOKUP_PREFETCH_END` notes in [EVENTS.md](EVENTS.md) for what the
request-level view does and does not count):

```promql
# LMCache token hit rate, share of prompt tokens (all models, all salts):
rate(lmcache_mp_lookup_hit_tokens_total[5m])
/ rate(lmcache_mp_lookup_prompt_tokens_total[5m])

# Request-level: share of prompt tokens served by the engine or LMCache:
rate(lmcache_mp_lookup_request_hit_tokens_total[5m])
/ rate(lmcache_mp_lookup_prompt_tokens_total[5m])

# Per-model:
sum(rate(lmcache_mp_lookup_hit_tokens_total[5m])) by (model_name)
/ sum(rate(lmcache_mp_lookup_prompt_tokens_total[5m])) by (model_name)
```

`lookup_hit / lookup_requested` instead gives LMCache's hit rate on only the
range it was asked to look up, i.e. past the prefix the engine already held.

**Per-tier split and early exits:**

```promql
# Share of hit tokens that L1 could serve on its own:
rate(lmcache_mp_lookup_hit_l1_tokens_total[5m])
/ rate(lmcache_mp_lookup_hit_tokens_total[5m])

# Share of hit keys L1 already held (hybrid models: L1 may hold most keys
# while L2 serves the sliding-window keys that complete the prefix):
rate(lmcache_mp_lookup_hit_l1_keys_total[5m])
/ (rate(lmcache_mp_lookup_hit_l1_keys_total[5m])
   + rate(lmcache_mp_lookup_hit_l2_keys_total[5m]))

# Fraction of lookups that early-exited, by reason:
sum(rate(lmcache_mp_lookup_early_exit_requests_total[5m])) by (reason)
/ sum(rate(lmcache_mp_lookups_requests_total[5m]))
```

> **Note:** All lookup counters are driven by the *same* event, so they always
> advance together per completed lookup.  Early-exit lookups (no GPU
> context matches, empty `chunk_hashes`) contribute `0` tokens to all four
> token counters, `0` keys to both key counters, and `+1` to `lookups` and `lookup_early_exit{reason}`, and
> abandoned lookups (client never polls `query_prefetch_status`)
> contribute to neither.

---

## L2 Failure Metrics (health monitoring)

| OTel metric name | Prometheus name | Type | Source event | Calculation | Tags |
|---|---|---|---|---|---|
| `lmcache_mp.l2_prefetch_failure` | `lmcache_mp_l2_prefetch_failure_chunks_total` | Counter | `L2_PREFETCH_FAILED` | `+count` per `(reason, model_name)` bucket | `reason` ∈ {`l1_oom`, `not_found`}, `model_name` |

**What it answers:** For keys L2 reported present at lookup but failed to land in L1: was L1 full (`l1_oom`), or did the adapter fail to produce the data (`not_found`)?

> **Serde failures**: a third `reason=serde_failure` value will be added as an additive, non-breaking extension once the serde PR lands and L2 adapters distinguish deserialization errors from missing objects. No dashboard migration needed when that happens.

> **TTL lock expiration**: `lmcache_mp.l1_ttl_lock_expire` from the ticket is deferred to a follow-up because the current `TTLLock` primitive (native) has no expiration callback; lazy detection requires a C++/Rust-side change.

---

## L0 (GPU) Block Lifecycle Histograms

Sampled (default 1%) GPU KV cache block lifecycle tracking via shadow monitoring
of `MP_VLLM_BLOCK_ALLOCATION` and `MP_VLLM_END_SESSION` events.  Eviction is
detected at reallocation time (when a block is assigned different tokens).

All L0 histograms carry `instance_id` and `model_name` OTel attributes, enabling
per-instance and per-model Prometheus metric slicing (e.g.
`lmcache_mp_l0_block_lifetime_seconds{instance_id="12345",model_name="llama-7b"}`).

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l0_block_lifetime` | `lmcache_mp_l0_block_lifetime_seconds` | Histogram | `MP_VLLM_BLOCK_ALLOCATION` (eviction detected) | `eviction_time - alloc_time` per sampled block |
| `lmcache_mp.l0_block_idle_before_evict` | `lmcache_mp_l0_block_idle_before_evict_seconds` | Histogram | `MP_VLLM_BLOCK_ALLOCATION` (eviction detected) | `eviction_time - last_access_time` per sampled block |
| `lmcache_mp.l0_block_reuse_gap` | `lmcache_mp_l0_block_reuse_gap_seconds` | Histogram | `MP_VLLM_BLOCK_ALLOCATION` (cache hit) | Time gaps between consecutive accesses from access history |

**What it answers:** How long do GPU blocks live before eviction? How idle are they? How frequently are cached blocks reused? Which instance/model is experiencing the most churn?

---

## L0 ↔ L1 Throughput Histograms

Per-request throughput of GPU↔CPU copies via
`L0L1ThroughputSubscriber`. Correlates `MP_{STORE,RETRIEVE}_START` → `MP_{STORE,RETRIEVE}_END`
pairs by `session_id`, computes `total_bytes / (end_ts - start_ts)` in GB/s.
Every request contributes one sample (no sampling).
START/END events fire on the GPU cupy stream (`publish_on_stream`).
Caveat: on the store path, `reserve_write` runs on the CPU after
`MP_STORE_START` is already enqueued, so the store denominator includes
that CPU share. It was measured at well under 1% of the window
(~0.4 ms against a hundreds-of-ms window at CONC=128), so no separate
metric or correction is provided.

All throughput histograms carry `engine_id` (vLLM worker instance id),
`device` (e.g. `"cuda:3"`), and `model_name` OTel attributes, enabling
per-worker, per-device, and per-model slicing in Prometheus (e.g.
`lmcache_mp_l0_l1_store_throughput_gbs{engine_id="0",device="cuda:3",model_name="meta-llama/Llama-3.1-8B"}`).

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l0_l1_store_throughput` | `lmcache_mp_l0_l1_store_throughput_GB_per_second` | Histogram | `MP_STORE_START` → `MP_STORE_END` | `total_bytes / (end_ts - start_ts) / 1e9` per request |
| `lmcache_mp.l0_l1_load_throughput` | `lmcache_mp_l0_l1_load_throughput_GB_per_second` | Histogram | `MP_RETRIEVE_START` → `MP_RETRIEVE_END` | `total_bytes / (end_ts - start_ts) / 1e9` per request |

**What it answers:** What GPU↔CPU throughput is each vLLM worker actually
achieving for KV store/load? Does it match the theoretical PCIe bandwidth?
Are some workers or GPUs underperforming?

---

## Transfer Phase Throughput Histograms (gather vs DMA)

The composite `l0_l1_*` histograms span two serialized GPU phases: the
gather/scatter kernel (paged blocks ↔ GPU staging buffer, occupies SMs)
and the DMA staging copy (GPU staging buffer ↔ pinned host memory,
occupies copy engines).  The native plan executor brackets each phase
with CUDA event pairs when the caller requests it: the transfer module
passes `phase_timing_enabled` per executor call, true only when the bus
is enabled and something subscribes to `MP_TRANSFER_PHASE_SAMPLES` (this
metrics subscriber and/or the tracing consumer described in `EVENTS.md` /
`docs/design/observability/request-event-span.md`), so recording is off
with `--disable-observability` and costs nothing in processes that never
initialize observability.  `TransferPhaseSampler`
pops finished pairs on `MP_STORE_END` / `MP_RETRIEVE_END` and publishes them
as `MP_TRANSFER_PHASE_SAMPLES`.

Labels: `device_index` (e.g. `"0"`), `direction` (`"h2d"` / `"d2h"`);
the counters additionally carry `phase` (`"kernel"` / `"staging"`).
The label keeps the bare `"kernel"`, mirroring the `TransferPhase` enum
shared with the C++ side, while the corresponding trace span is named
`transfer.kernel_interval`: a label is read next to its metric's
documentation, a span name is read alone on a waterfall bar and has to
carry the caveat itself.

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.transfer_staging_throughput` | `lmcache_mp_transfer_staging_throughput_GB_per_second` | Histogram | `MP_TRANSFER_PHASE_SAMPLES` | `nbytes / elapsed_ms * 1e3 / 1e9` per batch step |
| `lmcache_mp.transfer_phase_bytes` | `lmcache_mp_transfer_phase_bytes_total` | Counter | `MP_TRANSFER_PHASE_SAMPLES` | `+nbytes` per batch step, per `phase` |
| `lmcache_mp.transfer_phase_elapsed` | `lmcache_mp_transfer_phase_elapsed_seconds_total` | Counter | `MP_TRANSFER_PHASE_SAMPLES` | `+elapsed_ms / 1e3` per batch step, per `phase`. The section's stream interval: for `phase="staging"` that is the transfer, for `phase="kernel"` it is mostly the wait for the engine to release the SMs |

**What it answers:** Is the host<->device path healthy, and how much KV is
actually moving?  `transfer_staging_throughput` is the DMA rate: compare it
against a measured pinned-copy baseline on this host (never the PCIe spec
figure) -- it drops when host buffers stop being pinned, when the link
renegotiates to fewer lanes or an older generation, or when the buffers land
on a remote NUMA node, and it caps the whole cache's throughput.
`transfer_phase_bytes` gives volume for capacity planning.  For a byte-weighted
aggregate DMA rate use
`rate(lmcache_mp_transfer_phase_bytes_total{phase="staging"}[1m]) /
rate(lmcache_mp_transfer_phase_elapsed_seconds_total{phase="staging"}[1m])`
(a mean over the per-step histogram samples is not byte-weighted).

Do **not** form the same ratio for `phase="kernel"`.  Its elapsed is dominated
by waiting for the co-resident inference engine to release the SMs, not by the
kernel, so the ratio reports contention -- see the caveats below.  The kernel
phase's counters are kept because the samples carry both phases, not because
that ratio is meaningful.  When a transfer looks slow, open a trace: the
`transfer.kernel_interval` / `transfer.staging` span pair shows the split for that one
transfer, and a long kernel bar there reads as "this transfer met a busy
engine", which is the useful statement.

**Caveats:** each section's `nbytes` is exact — staged payload for the
staging phase, skip-aware launch bytes for the kernel phase — so the two
phases' byte counters can legitimately differ, and the difference is the
payload skipped by `skip_prefix_n_blocks` (e.g. sliding windows).

A section's elapsed is the interval between two CUDA events on the transfer
stream, which is **not** the same as the time that section's work spent
running.  A stream's ordering guarantee says op N+1 starts after op N, not
that the device is serving this stream in between.  The gather/scatter kernel
needs SMs, and LMCache runs beside an inference engine that holds them, so a
kernel section's interval is mostly the wait for the engine's kernels to
retire.  Profiled on one box with both processes traced: the kernel executes
in ~21 us while its section reads ~1280 us, and the 1104 us gap ahead of it is
100 % engine kernels (4-5 of them).  That is why there is no
`transfer_kernel_throughput`: a bytes/elapsed ratio there reads ~50x low, and
differs 7x between directions for reasons that have nothing to do with the
kernel.  The wait is also not a cost worth charging to the transfer — for
stores it overlaps the prefill the request is waiting on anyway, and for
retrieves it measured 119 us against a ~186 ms TTFT.

Staging is exempt: DMA rides the copy engine, which a compute-bound engine
never touches, so its sections wait 0.4-6 us and `transfer_staging_throughput`
is the real link rate.  Compare it against a measured pinned-copy baseline on
the host, never the PCIe spec figure.  The kernel's section time is still
carried by the `transfer.kernel_interval` span under tracing (off by default), where it
is read as "this transfer met a busy engine" rather than as a rate.

---

## MP Transfer Counters (in-flight GPU copies)

Submitted/finished counter pairs for the LMCache-driven GPU transfers, via
`MPTransferCountersSubscriber`.  The SUBMITTED events are published
CPU-synchronously right before the copy is enqueued; the END events are
published *from* the device stream once the copy has run.  Subtracting the
two gives the number of transfers currently in flight on each GPU:

```promql
lmcache_mp_num_submitted_stores_total - lmcache_mp_num_finished_stores_total
```

All four counters carry exactly one attribute, `device` (e.g. `"cuda:3"`).
This is deliberate: `MP_STORE_SUBMITTED` / `MP_RETRIEVE_SUBMITTED` carry no
`engine_id` or `model_name` (see [EVENTS.md](EVENTS.md)), so labeling the END
side more richly would force a PromQL aggregation to line the two label sets
back up before subtracting them.  Slice by `engine_id` / `model_name` using
the L0↔L1 throughput histograms or `lmcache_mp.num_chunks_loaded` instead.

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.num_submitted_stores` | `lmcache_mp_num_submitted_stores_total` | Counter (attr: `device`) | `MP_STORE_SUBMITTED` | +1 per event |
| `lmcache_mp.num_finished_stores` | `lmcache_mp_num_finished_stores_total` | Counter (attr: `device`) | `MP_STORE_END` | +1 per event |
| `lmcache_mp.num_submitted_retrieves` | `lmcache_mp_num_submitted_retrieves_total` | Counter (attr: `device`) | `MP_RETRIEVE_SUBMITTED` | +1 per event |
| `lmcache_mp.num_finished_retrieves` | `lmcache_mp_num_finished_retrieves_total` | Counter (attr: `device`) | `MP_RETRIEVE_END` | +1 per event |

**What it answers:** How many GPU KV copies is each device carrying right
now?  Is a worker's copy queue backing up (submitted climbing while finished
lags), or is the device keeping pace?  The counters also give store/retrieve
*rates* per device via `rate(...[1m])`.

"Finished" counts a transfer leaving the device stream, not its success: a
store that committed nothing (`stored_count == 0`) and a retrieve that
missed both increment.  Counting only successes would strand a phantom
in-flight transfer in the subtraction forever.

> **Caveat — RETRIEVE block-id underflow.** `retrieve()` publishes
> `MP_RETRIEVE_SUBMITTED` *before* its fail-closed block-id underflow check,
> and that check returns early without publishing `MP_RETRIEVE_END`.  A
> request hitting that path (logged at ERROR by the transfer module, and
> also leaving the tracing subscriber's span open) permanently adds 1 to the
> derived in-flight retrieve count.  It should never fire in healthy
> operation; a steadily rising in-flight floor alongside those ERROR logs is
> the signature.  The store path publishes its SUBMITTED sentinel *after*
> the equivalent check, so it is unaffected.

---

## L1 ↔ L2 Throughput Histograms

Per-task throughput of L1↔L2 transfers via
`L2ThroughputSubscriber`. The store path correlates `L2_STORE_SUBMITTED` →
`L2_STORE_COMPLETED` by `(adapter_index, task_id)`. The load path
correlates the new per-adapter `L2_LOAD_TASK_SUBMITTED` →
`L2_LOAD_TASK_COMPLETED` events by `(request_id, adapter_index)`; the
pre-existing request-level `L2_PREFETCH_LOAD_*` events aggregate across
adapters and cannot attribute throughput to a specific `l2_name`.
Every task contributes one sample (no sampling).

Unlike the L0↔L1 histograms, these timestamps span **submit → complete**,
so `(end_ts - start_ts)` includes adapter queue, network, and disk I/O
time. Treat the value as *bytes / end-to-end latency*, not raw transfer
rate — useful for comparing adapter types and tracking regressions, not
for validating peak fabric bandwidth.

All throughput histograms carry a single `l2_name` OTel attribute — the
registered adapter type (e.g. `"fs"`, `"nixl_store"`, `"mooncake_store"`)
— enabling per-adapter-type slicing in Prometheus (e.g.
`lmcache_mp_l2_store_throughput_gbs{l2_name="nixl_store"}`).

**Store-path fast-path accounting.** Some adapters skip the write when
a key is already present in the backend, collapsing
`(completed_ts - submitted_ts)` to near-zero while the submitted
`total_bytes` count stays unchanged. To avoid inflated throughput
samples, the `L2StoreResult` returned by `pop_completed_store_tasks()`
carries `bytes_transferred()` covering only the bytes actually written.
The `L2_STORE_COMPLETED` event propagates this value, and the store
throughput subscriber records `bytes_transferred / dt`; when
`bytes_transferred <= 0` (every key fast-pathed) the sample is dropped
entirely. The load path continues to use the submitted `total_bytes`.

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l2_store_throughput` | `lmcache_mp_l2_store_throughput_GBs` | Histogram | `L2_STORE_SUBMITTED` → `L2_STORE_COMPLETED` | `bytes_transferred / (completed_ts - submitted_ts) / 1e9` per task. `bytes_transferred` is read from the `L2_STORE_COMPLETED` event (populated from the `L2StoreResult` returned by `pop_completed_store_tasks()`); samples where `bytes_transferred <= 0` (e.g. duplicate-key fast paths that skip the write) are dropped, so the histogram reflects real work, not submitted-but-skipped bytes. |
| `lmcache_mp.l2_load_throughput` | `lmcache_mp_l2_load_throughput_GBs` | Histogram | `L2_LOAD_TASK_SUBMITTED` → `L2_LOAD_TASK_COMPLETED` | `total_bytes / (completed_ts - submitted_ts) / 1e9` per (request, adapter) pair. The load path still uses submitted `total_bytes`; per-task real-bytes accounting only applies to the store path. |

**What it answers:** What end-to-end throughput is each L2 adapter
delivering? Which backends are keeping up with demand, and which are
queue-bound or I/O-bound?

---

## Engine Counters

Worker-scoped counters tied to what the MP server delivers back to each
vLLM worker.  Labeled by `worker_id` — the vLLM worker instance id,
distinct from any scheduler-scoped id used elsewhere.

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_mp.num_chunks_loaded` | `lmcache_mp_num_chunks_loaded_total` | Counter (attrs: `worker_id`, `model_name`, `cache_salt`) | `MP_RETRIEVE_END` | `+retrieved_count` per event |

**What it answers:** How many LMCache chunks is each vLLM worker loading
from LMCache into its engine?  Compare across workers to spot uneven
demand or underserved ranks.  Slice by `model_name` to see per-model
load volume in multi-model deployments, or by `cache_salt` for per-tenant
attribution (note: `cache_salt` can be high-cardinality — drop it at
scrape time with `metric_relabel_configs` if storage cost matters).

---

## EventBus Self-Monitoring

Health metrics for the EventBus itself. The two gauges are registered
inside `EventBus.__init__` via `register_gauge`; the two observable
counters are registered by `EventBusSelfMetricsSubscriber`. Unlike the
other metrics subscribers, these are not driven by events — they observe
bus state directly via the `EventBus` accessors and report on every OTel
scrape.

| OTel metric name | Prometheus name | Type | Source | Calculation |
|---|---|---|---|---|
| `lmcache_mp.event_bus.queue_depth` | `lmcache_mp_event_bus_queue_depth` | ObservableGauge | `EventBus.queue_depth()` | `len(_queue)` at scrape time |
| `lmcache_mp.event_bus.drain_lag_seconds` | `lmcache_mp_event_bus_drain_lag_seconds` | ObservableGauge | `EventBus.oldest_event_lag_seconds()` | `time.time() - oldest.timestamp`, or `0.0` when empty |
| `lmcache_mp.event_bus.dropped_events_total` | `lmcache_mp_event_bus_dropped_events_total` | ObservableCounter | `EventBus.dropped_events_count()` | cumulative `_discard_count` |
| `lmcache_mp.event_bus.subscriber_exceptions` | `lmcache_mp_event_bus_subscriber_exceptions_total` | ObservableCounter (attr: `subscriber_name`) | `EventBus.subscriber_exception_counts()` | cumulative count per subscriber, incremented when `_drain_all` catches a callback exception |

**What it answers:** Is the EventBus keeping up with publishers? Is anything being dropped? Are any subscriber callbacks raising?

`subscriber_name` is derived from the failing callback: bound methods report their owning class (e.g. `L1MetricsSubscriber`); free functions report `__qualname__`.

---

## MPCacheServer Observable Gauges

These metrics are registered directly via `register_gauge` (pull-based OTel
observable gauges) rather than through the EventBus, because they represent
point-in-time state snapshots that do not correspond to discrete events.

| OTel metric name | Prometheus name | Type | Source | Calculation |
|---|---|---|---|---|
| `lmcache_mp.active_prefetch_jobs` | `lmcache_mp_active_prefetch_jobs` | ObservableGauge | `MPCacheServer._prefetch_jobs` | `len(_prefetch_jobs)` at scrape time |

**What it answers:** How many prefetch jobs are currently in-flight? A sustained high value may indicate slow L2 backends or client-side polling delays.

---

## L1 / L2 State Metrics

Live state of the L1 memory pool, the per-adapter L2 byte usage, and the
in-flight L2 store / prefetch-load queues.  These metrics are useful for
capacity planning, sizing L1, watching L2 fullness, and spotting
backpressure on individual L2 adapters.

All five metrics are OTel `ObservableGauge` instruments registered via the
shared `register_gauge` helper.  At scrape time, OTel invokes the
registered callback, which iterates the controller's live state and
returns one observation per adapter (for `l2_usage_bytes`, one per
configured adapter; for the in-flight gauges, only adapters with work).
Adapters with no in-flight work emit no datapoint for the three
in-flight gauges.

`lmcache_mp.l2_usage_bytes` carries a single `l2_name` attribute — the
adapter's registered type name (e.g. `"fs"`, `"mock"`,
`"nixl_store"`).  The three in-flight metrics carry two attributes
that disambiguate adapters even when more than one is registered with
the same backend type — same shape as the existing
`lmcache_mp.l2_store_completed` counter:

- `l2_name` — the registered adapter type (e.g. `"fs"`, `"mock"`,
  `"nixl_store"`).
- `adapter_index` — position in the `StoreController`/`PrefetchController`
  adapter list.  Distinguishes two adapters of the same type (e.g.
  `fs[0]` and `fs[1]`).

| OTel metric name | Prometheus name | Type | Source of truth | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l1_memory_usage_bytes` | `lmcache_mp_l1_memory_usage_bytes` | ObservableGauge | `BaseL1Manager.get_memory_usage()` | Bytes currently held in L1 at scrape time |
| `lmcache_mp.l1_staging_bytes` | `lmcache_mp_l1_staging_bytes` | ObservableGauge | `BaseL1Manager.get_staging_memory_usage()` | Bytes held by L1 staging objects (write-reserved, not yet admitted: in-flight stores and L2 prefetch loads) at scrape time; a subset of `l1_memory_usage_bytes` |
| `lmcache_mp.l2_usage_bytes` | `lmcache_mp_l2_usage_bytes` | ObservableGauge (attr: `l2_name`) | `StorageManager._get_l2_usages()` (calls `L2AdapterInterface.get_usage().total_bytes_used`) | Per-adapter bytes currently held in L2 at scrape time; one observation per configured adapter.  Adapters whose `get_usage()` raises are skipped silently. |
| `lmcache_mp.num_inflight_l2_stores` | `lmcache_mp_num_inflight_l2_stores` | ObservableGauge (attrs: `l2_name`, `adapter_index`) | `StoreController.get_inflight_count_by_adapter()` | Snapshot of in-flight L2 store tasks grouped by adapter |
| `lmcache_mp.num_inflight_l2_loads` | `lmcache_mp_num_inflight_l2_loads` | ObservableGauge (attrs: `l2_name`, `adapter_index`) | `PrefetchController.get_inflight_load_state_by_adapter()` | Per-adapter count from the same snapshot |
| `lmcache_mp.inflight_load_memory_usage_bytes` | `lmcache_mp_inflight_load_memory_usage_bytes` | ObservableGauge (attrs: `l2_name`, `adapter_index`) | `PrefetchController.get_inflight_load_state_by_adapter()` | Per-adapter reserved bytes from the same snapshot |

**What `l1_memory_usage_bytes` answers:** How full is the L1 cache? Helps
size L1 against working set and detect leaks (steadily climbing without
plateauing).

**What `l1_staging_bytes` answers:** How much of L1 is committed to writes
that have not landed yet? A high or climbing value means many concurrent
stores / prefetch loads (input for in-flight prefetch planning); a value
that never returns to zero means abandoned reservations waiting for their
write TTL to expire. See `../distributed/l1_manager/staging-and-write-tags.md`.

**What `l2_usage_bytes` answers:** How full is each L2 backend? Lets
operators query how much each L2 tier currently holds, decide whether
an adapter needs eviction or purge, and spot per-backend asymmetries
when more than one L2 is configured.  Parallel to `l1_memory_usage_bytes`
on the L2 tier.

**What `num_inflight_l2_stores` answers:** Are L2 stores piling up on a
particular adapter? Sustained non-zero values indicate the adapter cannot
keep up with the L1 → L2 write rate.

**What `num_inflight_l2_loads` answers:** Are L2 → L1 prefetch loads
backing up? Pair with `num_inflight_l2_stores` to see whether read or
write traffic dominates a given backend.

**What `inflight_load_memory_usage_bytes` answers:** How much L1 capacity
is currently *reserved but not yet filled* by in-flight prefetches? Rising
in-flight bytes alongside rising `l1_memory_usage_bytes` is a signal that
prefetch reservations are crowding out cacheable data.

> **Bytes attribution.** A single prefetch request may load from multiple
> adapters.  The byte count is split per-adapter via the request's
> `load_plan` bitmap × per-key `MemoryObj.size` (precomputed at submit
> time and stored on `InFlightPrefetchRequest.load_bytes_by_adapter`) so
> each in-flight byte is attributed to exactly one `(l2_name,
> adapter_index)` pair — sums across adapters are not double-counted.

> **Singleton dispatch.** BaseL1Manager / StoreController / PrefetchController
> are singletons in MP mode.  Each controller registers its gauge once
> (guarded by a class-level `_gauge_registered` flag) and the callback
> dispatches via a class-level `_gauge_target` so the most recently
> constructed instance owns the reported values.  This is invisible in
> production (one instance per process); it matters in tests that create
> multiple controllers.

> **Thread safety.** Callbacks run on the OTel reader thread and read
> state mutated by the controller's background loop thread.  Snapshots
> use `dict.copy()`, which is implemented in C and atomic under the
> CPython GIL — concurrent mutation cannot crash the snapshot, though it
> may briefly see a state that is one mutation stale.  Acceptable for a
> 10-second scrape cadence.

---

## L2 Adapter Pending-Entry Gauge

Leak watchdog for `NativeConnectorL2Adapter`.  The adapter tracks every
in-flight native submission in three dicts (`_pending_ops`,
`_pending_store_sizes`, `_pending_delete_events`) that are popped when the
native connector delivers a completion.  If a completion never arrives, or
the adapter's demux thread dies, those entries stay forever, along with the
L1 read locks held by the in-flight store.  This gauge makes that state
visible.

| OTel metric name | Prometheus name | Type | Source of truth | Calculation |
|---|---|---|---|---|
| `lmcache_mp.l2_adapter_pending_entries` | `lmcache_mp_l2_adapter_pending_entries` | ObservableGauge (attrs: `l2_name`, `map`) | `NativeConnectorL2Adapter._collect_pending_entries_observations()` | `len()` of each pending dict per live adapter at scrape time |

Attributes:

- `l2_name`: the adapter's type name, matching the label used by the other
  `l2_name` metrics (e.g. `"resp"`, `"mooncake_store"`, `"native_plugin"`,
  `"fs_native"`, `"hf3fs"`, `"nixl_native"`, `"aerospike"`).  Counts from
  adapters that share a type name are summed into one series.
- `map`: the dict the count belongs to (`pending_ops`,
  `pending_store_sizes`, or `pending_delete_events`).

Zero counts are reported (unlike the in-flight gauges above), so a
backlog draining back to zero is observable.  Adapters removed by
`close()` stop reporting.

**What it answers:** Did every native store/lookup/load submission get its
completion back?  Under load the values move with traffic; a series that
grows and never returns to zero after traffic stops means a native
future was lost (worker died, connection never came up) and the paired
entries plus their L1 read locks leaked.

---

## Cache Blending (CB) Metrics

Metrics for Cache Blending operations use the `lmcache_blend.` prefix (distinct from the
MP mode `lmcache_mp.` namespace).  On Prometheus, `.` becomes `_` and counters get
`_total` suffix (e.g., `lmcache_blend_lookup_requests_total`).

### CB Lookup Metrics

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_blend.lookup_requests` | `lmcache_blend_lookup_requests_total` | Counter | `CB_LOOKUP_START` | +1 per event |
| `lmcache_blend.lookup_requested_tokens` | `lmcache_blend_lookup_requested_tokens_total` | Counter | `CB_LOOKUP_END` | `+requested_tokens` |
| `lmcache_blend.lookup_hit_tokens` | `lmcache_blend_lookup_hit_tokens_total` | Counter | `CB_LOOKUP_END` | `+hit_tokens` |
| `lmcache_blend.lookup_prefix_hit_tokens` | `lmcache_blend_lookup_prefix_hit_tokens_total` | Counter | `CB_LOOKUP_END` | `+prefix_hit_tokens` |
| `lmcache_blend.lookup_segmented_prefix_hit_tokens` | `lmcache_blend_lookup_segmented_prefix_hit_tokens_total` | Counter | `CB_LOOKUP_END` | `+segmented_prefix_hit_tokens` |
| `lmcache_blend.lookup_non_prefix_hit_tokens` | `lmcache_blend_lookup_non_prefix_hit_tokens_total` | Counter | `CB_LOOKUP_END` | `+non_prefix_hit_tokens` |
| `lmcache_blend.lookup_fingerprint_hits` | `lmcache_blend_lookup_fingerprint_hits_total` | Counter | `CB_LOOKUP_END` | `+fingerprint_hits` |
| `lmcache_blend.lookup_storage_hits` | `lmcache_blend_lookup_storage_hits_total` | Counter | `CB_LOOKUP_END` | `+storage_hits` |
| `lmcache_blend.lookup_stale_chunks` | `lmcache_blend_lookup_stale_chunks_total` | Counter | `CB_LOOKUP_END` | `+stale_chunks` |
| `lmcache_blend.lookup_no_gpu_context_errors` | `lmcache_blend_lookup_no_gpu_context_errors_total` | Counter | `CB_LOOKUP_END` | +1 when `no_gpu_context=True` |

**What it answers:** How often does the CB server receive lookup requests? What fraction of requested tokens are served by blend (token-level hit rate)? What fraction hit the fingerprint table? What fraction are confirmed in storage? How many stale evictions occur?

**Blend token-level hit rate** (numerator and denominator co-emit on the same `CB_LOOKUP_END` event so the ratio is meaningful even under partial-failure paths):

```
rate(lmcache_blend_lookup_hit_tokens_total[5m])
/ rate(lmcache_blend_lookup_requested_tokens_total[5m])
```

The numerator splits into three disjoint paths that sum to
`hit_tokens`: `prefix_hit_tokens` (contiguous prefix, pure load),
`segmented_prefix_hit_tokens` (post-gap, original positions), and
`non_prefix_hit_tokens` (cross-context, re-RoPE'd).

**Note on `no_gpu_context`:** V2 zeroes the token counts here, V3 reports the
real `requested_tokens` — so a server with no registered CB KV cache shows a
growing denominator against a flat numerator, and
`lookup_no_gpu_context_errors` says why.

### CB Retrieve Metrics

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_blend.retrieve_requests` | `lmcache_blend_retrieve_requests_total` | Counter | `CB_RETRIEVE_START` | +1 per event |
| `lmcache_blend.retrieve_chunks` | `lmcache_blend_retrieve_chunks_total` | Counter | `CB_RETRIEVE_START` | `+num_chunks` |
| `lmcache_blend.retrieve_failures` | `lmcache_blend_retrieve_failures_total` | Counter | `CB_RETRIEVE_END` | +1 when `success=False` |
| `lmcache_blend.retrieve_noops` | `lmcache_blend_retrieve_noops_total` | Counter | `CB_RETRIEVE_NOOP` | +1 per event, labeled `reason` |

**What it answers:** How often is CB retrieval invoked? How many chunks are retrieved per call? What is the failure rate?

**No-op retrieves are the "CB engaged but was not faster" signal.** A no-op
returns *success* without scattering anything, so the request silently falls
back to a full recompute and no failure counter moves.  Only counted when reuse
was actually lost, under a fixed `reason` — `beyond_slot_bound` (matches lay
past the allocated slots; expect a second retrieve after full block allocation)
or `no_object_keys` (nothing resolved; never benign).

A no-op returns before the GPU work, so it does **not** increment
`retrieve_requests`; the two are disjoint and the attempt total is their sum:

```
rate(lmcache_blend_retrieve_noops_total[5m])
/ (rate(lmcache_blend_retrieve_noops_total[5m])
   + rate(lmcache_blend_retrieve_requests_total[5m]))
```

The blend server has no store RPCs of its own: stores ride the standard `STORE`
path (counted under the `lmcache_mp.` metrics) and the blend module only
registers the stored chunks as fingerprints (below).

### CB Fingerprint Table Metrics

| OTel metric name | Prometheus name | Type | Source event | Calculation |
|---|---|---|---|---|
| `lmcache_blend.fingerprints_registered` | `lmcache_blend_fingerprints_registered_total` | Counter | `CB_FINGERPRINTS_REGISTERED` | `+num_chunks` (chunks newly indexed; re-stores of known content add 0) |
| `lmcache_blend.chunks_evicted` | `lmcache_blend_chunks_evicted_total` | Counter | `CB_CHUNKS_EVICTED` | `+num_chunks` (stale chunks of a lookup, or fingerprints removed on a storage key event) |

**What it answers:** How many chunks are indexed into the fingerprint table? How many stale entries are evicted?

### CB Phase Metrics

Each `*_duration` histogram pairs its leg's START/END events by
`(session, worker_id)` and measures the interval the same-named trace span
covers (see [blend_observability.md](blend_observability.md)) — but is
always on, where traces are sampled.  The lookup legs run once per request
(`worker_id=None`); at TP>1 each rank's retrieve/scatter is its own sample, so
`retrieve_duration` and `scatter_duration` record one observation per rank.
(The tracing subscriber still pairs those two spans by session only, so at
TP>1 its `cb.retrieve` / `cb.scatter` spans do not yet match these histograms —
known follow-up.)

| OTel metric name | Prometheus name | Type | Source events | Calculation |
|---|---|---|---|---|
| `lmcache_blend.lookup_duration` | `lmcache_blend_lookup_duration_milliseconds` | Histogram | `CB_LOOKUP_START/END` | end − start, ms |
| `lmcache_blend.fingerprint_match_duration` | `lmcache_blend_fingerprint_match_duration_milliseconds` | Histogram | `CB_FINGERPRINT_MATCH_START/END` | end − start, ms |
| `lmcache_blend.prefix_lookup_duration` | `lmcache_blend_prefix_lookup_duration_milliseconds` | Histogram | `CB_PREFIX_LOOKUP_START/END` | end − start, ms |
| `lmcache_blend.coordinator_match_duration` | `lmcache_blend_coordinator_match_duration_milliseconds` | Histogram | `CB_COORDINATOR_MATCH_START/END` | end − start, ms |
| `lmcache_blend.sparse_prefetch_duration` | `lmcache_blend_sparse_prefetch_duration_milliseconds` | Histogram | `CB_SPARSE_PREFETCH_START/END` | end − start, ms |
| `lmcache_blend.retrieve_duration` | `lmcache_blend_retrieve_duration_milliseconds` | Histogram | `CB_RETRIEVE_START/END` | end − start, ms |
| `lmcache_blend.scatter_duration` | `lmcache_blend_scatter_duration_milliseconds` | Histogram | `CB_SCATTER_START/END` | end − start, ms |
| `lmcache_blend.fingerprint_matches` | `lmcache_blend_fingerprint_matches_total` | Counter | `CB_FINGERPRINT_MATCH_END` | `+matches` |
| `lmcache_blend.coordinator_matches` | `lmcache_blend_coordinator_matches_total` | Counter | `CB_COORDINATOR_MATCH_END` | `+matches` |
| `lmcache_blend.coordinator_match_timeouts` | `lmcache_blend_coordinator_match_timeouts_total` | Counter | `CB_COORDINATOR_MATCH_END` | +1 when `timed_out=True` |
| `lmcache_blend.sparse_prefetch_l2_keys` | `lmcache_blend_sparse_prefetch_l2_keys_total` | Counter | `CB_SPARSE_PREFETCH_START` | `+l2_keys` |
| `lmcache_blend.sparse_prefetch_found_keys` | `lmcache_blend_sparse_prefetch_found_keys_total` | Counter | `CB_SPARSE_PREFETCH_END` | `+found_keys` |
| `lmcache_blend.scatter_tokens` | `lmcache_blend_scatter_tokens_total` | Counter | `CB_SCATTER_START` | `+scattered_tokens` |
| `lmcache_blend.scatter_prefix_chunks` | `lmcache_blend_scatter_prefix_chunks_total` | Counter | `CB_SCATTER_START` | `+n_prefix` |
| `lmcache_blend.scatter_shifted_chunks` | `lmcache_blend_scatter_shifted_chunks_total` | Counter | `CB_SCATTER_START` | `+n_shifted` |
| `lmcache_blend.scatter_dropped_chunks` | `lmcache_blend_scatter_dropped_chunks_total` | Counter | `CB_SCATTER_START` | `+dropped` |

**What it answers:** Where CB lookup latency goes (prefix leg, sparse L2
prefetch, fingerprint match, or poll-wait), how much of the retrieve is the GPU
scatter, and how much reuse is re-RoPE'd vs loaded as-is.

Caveats:

- `lookup_duration` covers the poll waits between re-issues, so it far exceeds
  the sum of its legs.  That gap is the L2-load wait.
- `sparse_prefetch_*` only covers lookups that actually read L2 (the event pair
  is skipped when every match is L1-resident), so its denominator is smaller
  than `lookup_requests`.
- `found_keys` counts every resident key, `l2_keys` only those needing a read —
  not a subset, so don't divide them.
- `retrieve_duration` and `scatter_duration` come from stream callbacks; a pair
  that inverts against a CPU timestamp is dropped, never recorded negative.
- Unmatched STARTs (abandoned lookups) are evicted from a bounded LRU; the
  first eviction logs one warning per subscriber.  A steady stream of evictions
  means some phase is not publishing its END.

---

For derivations of L1-only / L2-only / blend hit rates from these
counters, and a "what to send when reporting" checklist, see
[DEBUG.md](DEBUG.md).

For event metadata contracts (what keys each `EventType` carries), see
[EVENTS.md](EVENTS.md).
