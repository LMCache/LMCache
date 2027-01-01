# Cache-event emission (MP server → key directory)

Module: `lmcache/v1/mp_coordinator/cache_events.py`
Contract vocabulary: `lmcache/v1/mp_coordinator/api.py`
Consumer: `lmcache/v1/mp_coordinator/views/key_directory.py` (see
[key_directory.md](views/key_directory.md))

This is the emission half of the key directory (M1 of the control-plane
RFC, [issue #4226](https://github.com/LMCache/LMCache/issues/4226)): MP
servers turn storage-listener callbacks into `CacheEventBatch` streams
and deliver them to the coordinator's directory.

## The transport seam

Production deployments may replace direct HTTP push with Kafka or
another message queue. The design isolates that choice behind one
interface so nothing else changes:

```
storage layer ──► EventBus ──► CacheEventSubscriber ──► CacheEventSink ──► directory
 (publishes)      (drain      (event → vocabulary,        (transport)
                  thread)      seq, batching)
```

- **`CacheEventSink`** — `publish(batches)`, preserving list order within
  and across successful calls. Redelivery is safe: the per-instance `seq`
  cursor deduplicates it, and restarts are fenced by `incarnation`.
  Delivery loss surfaces as a `seq` gap. A durable source can replay
  retained events; HTTP cannot repair an event dropped before the
  coordinator accepted it. A sink never needs exactly-once or global
  ordering.
- **`HttpCacheEventSink`** — the first sink: one
  `POST /events` per flush, batches in list order, delivered from a
  single daemon sender thread reading a bounded FIFO queue. `publish` does
  not wait for the coordinator, so a slow or unresponsive coordinator never
  stalls the event bus's drain thread.
  A flush that gets no answer or a 5xx is re-sent one second after each
  failure, before any later flush, for up to 30 seconds; the gate discards
  the `seq` numbers an earlier attempt already applied. Any other error
  answer is final. The entries of a flush given up on are logged and
  counted in `dropped_events`, and its `seq` numbers leave a gap that marks
  the coordinator view stale. Its capacity declaration is still re-sent
  until it gets through, because nothing else repeats it. The queue holds
  16,384 entries (filled in about 40 seconds at 400 per second); a full queue
  or closed sink drops the new flush, counts its entries, and raises
  `CacheEventPublishError`. `close` tries each queued flush a last time
  and returns within `2 * timeout + 1.0` seconds, dropping flushes not
  started within `timeout`.
- **`TraceCacheEventSink`** appends each batch, in wire form, to an
  `events`-level trace file (`lmcache server --trace-level events`); it
  needs no coordinator. **`MultiCacheEventSink`** fans one flush out to
  several sinks and raises only after every sink was tried. See
  `docs/design/v1/mp_observability/trace.md` §12.
- **`KafkaCacheEventSink`** produces one JSON record per batch with the
  message key set to `instance_id`, so Kafka assigns one instance's
  records to one partition. The producer enables idempotence and
  requires `acks=all`. The JSON value uses the existing
  `CacheEventsRequest` envelope with exactly one batch, keeping the HTTP
  and Kafka wire vocabulary identical.

  `publish` does not wait for the broker. It hands records to the
  producer's buffer and serves earlier delivery reports. The producer
  retries in order for up to the delivery timeout (5 minutes by
  default), so a broker restart delays events instead of losing them.
  The buffer is capped at 64 MB. A record that does not fit, or that the
  producer gives up on, is dropped and counted. Its `seq` is already
  spent, so the coordinator sees a gap. `close` waits up to 10 seconds
  for what is still queued.

A coordinator started with `--event-transport kafka` consumes the topic
through `KafkaCacheEventSource` (see [ingest.md](ingest.md)) instead of
serving `POST /events`; direct HTTP remains the default end-to-end
transport.

On the coordinator side, transport adapters converge at
`EventGate.ingest_batches`. `HttpCacheEventSource` is non-durable and
advertises no replay capability; `KafkaCacheEventSource` (selected by
`--event-transport kafka` in place of the HTTP source, see
[ingest.md](ingest.md)) polls the topic and advertises `seekable`. Gate cursors (`instance_id` / `incarnation` /
`seq`) remain separate from Kafka's partition offsets, which the consumer
group commits.

## Batching and sequencing (inside the subscriber)

One `CacheEventSubscriber` per MP-server process owns the buffer, the
`seq` counter, and the sink:

- **Order-preserving batching.** The buffer is a list of *pending
  batches*: consecutive records with the same `(event_type, tier,
  backend, shared)` identity append to the last pending batch; an identity
  change starts a new one (never merged backwards). Flushing emits one
  `CacheEventBatch` per pending batch, so the batch sequence preserves
  the total order of recorded events — a store followed by a delete of
  the same key can never be reordered into "delete, then store".
  Alternating identities therefore produce multiple pending batches of
  the same identity; that is intentional (extra batch headers, never
  reordering).
- **`seq` is consumed even when delivery fails.** A flush that `publish`
  refuses, or that the sink gives up on after its retries, loses its
  placements (bounding memory while the coordinator is down) but
  keeps the `seq` numbers it assigned. The directory sees a gap and
  sets `gap_detected` for the instance when a later batch arrives — the
  honest signal that events were lost. Replay can reconcile the gap only
  if a durable transport retained the failed batch; HTTP did not.
  An HTTP retry re-sends the same batches under the same seqs. Giving
  those seqs to different batches instead would hide partial-delivery ambiguity (an
  HTTP timeout after the coordinator applied the batch).
- **`dropped_events` says how much was lost.** A `seq` numbers a batch,
  so a gap shows that something was lost, not how much. Every batch also
  carries `dropped_events`: the cumulative number of entries this
  incarnation's sink failed to deliver (a refused or undelivered Kafka
  record, an HTTP flush given up on), read from `CacheEventSink.dropped_events`
  when the batch is built. A loss is therefore reported by the first batch
  built after it; flushes already queued carry the older count, and the
  `seq` gap flags the loss before then. An HTTP flush given up on after a timeout may
  have been applied and is counted too, so the number is an upper bound. The field is
  optional on the wire (default `0`), so older emitters and trace files
  still parse.
- **`incarnation` = server start time** (`int(time.time())` at
  lifespan startup). A restarted server's first batch fences out the
  **L1** placements its previous incarnation reported, matching the
  fact that its memory restarted empty; L2 placements survive because
  the bytes persist on disk (see `key_directory.md`).

## Event flow (the observability bus)

The storage layer already publishes key-level events to the
observability `EventBus` (`mp_observability/event_bus.py`);
cache-event emission rides the same bus instead of adding parallel
listener plumbing or a dedicated flush task:

- **Producers.** `BaseL1Manager` publishes `l1.write.finished`,
  `l1.write_finished_and_read_reserved`, `l1.keys.evicted` (all delete
  paths), and the new `l1.keys.accessed` (`touch_keys` — the MP request
  end's unified touch of a request's retrieved and stored keys; the
  subscriber deliberately does **not** consume `l1.read.finished`,
  which would duplicate those accesses). The placement-bearing events
  (stores and evictions) carry `meta: list[L1ObjectMeta]` — each
  object's `size_bytes` (`MemoryObj.get_size()`) and the `L1BackendType`
  of the L1 manager that holds it (its `backend_type`; every manager has
  exactly one medium) — so deletes target the same placement identity
  `(instance, tier, backend)` their store reported. The L2 base adapter's
  listener-notify funnel publishes the new `l2.keys.stored`
  (`keys`+`sizes`+`backend`), `l2.keys.accessed`, and `l2.keys.deleted`
  events; the backend name is the registered adapter type and the
  optional `shared` flag comes from the adapter config, both stamped by
  the storage manager via `set_backend_identity` at build time — so
  **runtime-added adapters emit automatically**. Batches carry the
  `shared` flag; for shared batches the backend type name identifies
  the pool fleet-wide (one pool per backend type), so the directory
  deduplicates shared-storage placements across emitters (see
  `key_directory.md` — Shared pools).
  The LMCache-driven store path additionally publishes
  `mp.tokens` (parallel `chunk_hashes` + `token_chunks` +
  `token_offsets`) at
  store submission — ordered ahead of the store's write-finished
  events, built only when the event has a subscriber, so the cost is
  zero with event reporting off (and no hashing anywhere: the directory
  indexes tokens by the chunk hash already in every key). Only
  worker 0 reports: bindings depend on token content alone, so one
  report covers every rank's keys. A LOOKUP on a server with an L2
  adapter publishes the same event for the chunks it may load, so L1
  `STORE` entries of loaded chunks carry tokens too. Other store paths (engine-driven
  transfer, blend pre-computed docs, the qstore plugin module) do not emit
  bindings yet — the engine-driven path can publish the same event from
  its ``commit_store`` when it needs directory tokens.
- **`CacheEventSubscriber`** maps those events onto the directory
  vocabulary (writes → `STORE`, evictions/deletes → `DELETE`, split per
  actual L1 medium from the event metadata; touches → `ACCESS`). The
  token-binding events produce no batches of their own: the subscriber
  remembers their chunk-hash → (token ids, offset) pairs (LRU cache
  bounded at
  65536; passing the bound evicts the oldest half in one batch, so
  eviction — and its warning — stays rare) and stamps `token_ids` and
  `token_offset` onto
  every L1/L2 `STORE` entry,
  so token bindings ride the store events themselves. Tokens are
  therefore repeated per rank/group/tier placement — an accepted wire
  trade for a self-contained protocol (see
  [key_directory.md](views/key_directory.md) — Token index).
  `ACCESS` batches carry an **empty backend**: the directory only
  refreshes key-level recency and access count on access, so there is
  no placement identity to name. The vocabulary requires a non-empty
  backend for `store`/`delete` only. The subscriber is single-threaded
  by design - everything runs on the bus's drain thread, so it needs no
  locking.
- **Threading.** The bus dispatches on one drain thread, which is
  exactly the per-instance FIFO the directory needs. The subscriber
  self-paces delivery: recording flushes when `flush_interval` has
  elapsed since the last flush, bounding the sink-publish rate under
  load. There is no timer of its own — the subscriber additionally
  subscribes to `l1.eviction.loop_tick` (published continuously by the
  L1 eviction loop) as a flush pump, so a burst-ending tail (e.g. L2
  store completions) is delivered within one tick of the interval
  elapsing instead of waiting for the next request. Neither built-in
  sink waits for the network inside `publish` (HTTP uses a bounded
  background sender thread; Kafka hands records to the producer buffer),
  so a slow coordinator does not stall other subscribers on the drain
  thread. Overflow beyond the bus's
  bounded queue happens before the subscriber assigns `seq`, so it is
  logged by the bus but is not detectable as a gate sequence gap.
- **Coupling.** The stream requires the bus: enabling
  `--coordinator-event-reporting` together with
  `--disable-observability` is rejected at startup. Bus-level drops under
  overload remain possible; the directory is eventually consistent soft
  state, but the loss is not currently self-healing.

## L1 media

L1 media are a closed set, hence the `L1BackendType` enum
(`distributed/api.py`: `DRAM`, `DEVDAX`, `GDS`, one per `BaseL1Manager`
subclass that owns memory, and `STORAGE` for a shadow of files, the same
vocabulary as the capacity declarations); L2 backends
stay strings because adapter types are an open registry (plugins register
new type names).

The `shared` flag is tier-agnostic, and L1 already contains the
shared-capable medium: `DEVDAX` (e.g. CXL-attached memory exposed as a
`/dev/dax` device) can be mapped by several instances, while `DRAM` and
`GDS` are inherently instance-private. Today each instance uses its
DevDAX region privately (its own allocator, its own lifetime), so L1
events emit `shared=False`. When pooled DevDAX lands (allocation
governed by the pool's own controller, reporting still per instance),
only the producer side changes: the subscriber already splits L1
records per medium, so it stamps `shared` on the pooled
backend's runs — the vocabulary, batching identity, and directory
semantics need no change.

## Wiring and configuration

Enabled in the MP HTTP server lifespan when a coordinator URL is set
and `--coordinator-event-reporting` (or
`LMCACHE_COORDINATOR_EVENT_REPORTING`) is on;
`--coordinator-event-flush-interval` paces the subscriber's
event-driven flushes (default 1s).

`--coordinator-event-transport kafka` selects Kafka instead of HTTP and
requires `--coordinator-kafka-bootstrap-servers`. The topic defaults to
`lmcache-cache-events`. `--coordinator-kafka-delivery-timeout` (default
300 s) is how long the producer retries a record before dropping it.
These flags have no
environment-variable fallback. `confluent-kafka` ships as the optional
`lmcache[kafka]` extra and is imported only when the Kafka sink is built,
so HTTP-only deployments never load it.

## Known limitations (follow-ups)

- **Bus overflow drops events before sequencing** (bounded queue,
  rate-limited warning), so the gate cannot detect the loss. A durable
  transport also cannot replay an event that never reached its producer;
  a local spool is separate future work.
- **A capacity declaration the Kafka producer drops later is not re-sent.**
  The subscriber restores a declaration only when `publish` raises, and the
  Kafka sink does not repeat one it queued. The coordinator then lacks that
  instance's capacity until the next declaration.
- **The flush pump is coupled to the eviction loop's tick** — decouple
  it (e.g. a bus-owned periodic hook) so tail freshness does not depend
  on that loop's cadence.
