# Cache-event ingest

Modules: `lmcache/v1/mp_coordinator/ingest/`
 - `event_source.py` — source lifecycle/status contract
 - `http_event_source.py` — non-durable `POST /events` push source
 - `kafka_event_source.py` — durable Kafka pull source (poll thread)
 - `stream_position.py` — `StreamPosition`: the checkpoint's own cursor into
   the Kafka stream, and the only one
 - `event_gate.py` — `EventGate`: admission (fencing, dedup, gap detection)
 - `event_broadcaster.py` — `CacheEventBroadcaster` + the `CacheEventConsumer` protocol
Contract vocabulary: `lmcache/v1/mp_coordinator/api.py`
HTTP surface: `http_apis/events_api.py` (`POST /events`)

Everything the coordinator knows about the fleet's cache contents is
built from one event stream. This layer is where that stream enters:
it decides **what** is admitted (the gate) and **who** sees it (the
broadcaster). Neither holds cache state — the consumers do.

```
source adapters                     ingest layer                  consumers
────────────────────────────────────────────────────────────────────────────────
POST /events ──▶ HttpCacheEventSource ──┐
 (HTTP push)      .ingest(batches)       ├─▶ EventGate ──▶ CacheEventBroadcaster
Kafka topic  ──▶ KafkaCacheEventSource ──┘    fence /      .broadcast(batch) ────▶ KeyDirectory
 (durable pull)   poll thread                  dedup /       .fence_instance(id) ──▶ FleetEvictionController
                                               gap detect
```

## Why a gate separate from the directory

The two jobs have different lifetimes and different owners. Stream
admission is a property of the **emitter** — one cursor per emitter,
valid whether or not any state is kept. Placements, usage, and the LRU
are properties of the **cache**. Folding admission into the key
directory made the directory the mandatory first consumer of every
event: adding a second consumer meant routing through it, and asking
"was this batch a replay?" meant asking the placement store. With the
gate separate, the directory is just another `CacheEventConsumer`
(registered first, by convention, as the source of truth), and a new
consumer is a `register_consumer` call in `create_app`.

## Admission (`EventGate.ingest`)

One batch = `(instance_id, incarnation, seq, event_type, tier, backend,
entries[], ts, dropped_events)`. The gate enforces, in order:

| mechanism | rule | why |
| --- | --- | --- |
| Incarnation fencing | `incarnation <` current → drop batch (`STALE_INCARNATION`). `incarnation >` current → `fence_instance(id)` on every consumer, then start a fresh cursor. | A restart empties the reporter's *memory* — its L1 placements must not survive. L2 bytes persist on disk across restarts, so L2 is deliberately not fenced (consumers that track L2 only no-op the hook). |
| Seq dedup | `seq <=` last admitted (same incarnation) → drop batch (`DUPLICATE`). | Replays (retry, event-bus redelivery) must be idempotent. |
| Gap detection | `seq >` last admitted `+ 1`, or `dropped_events` grew → set the emitter's `gap_detected` flag, admit anyway. | Events may be lost; the flag marks the emitter's slice as stale until the stream is replayed (durable-transport retention). Consumer application is idempotent, so admitting past a gap is safe. |
| Loss accounting | Per admitted batch: add the skipped `seq` count to `missing_batches` (not for the first batch of a stream the gate was not tracking), and the increase of `dropped_events` to `events_dropped`. | The flag says *that* the slice is incomplete; the counts say *how much*, and their rate says whether loss is ongoing. A skipped `seq` is loss in transit; `dropped_events` is what the emitter itself threw away. |

Per-instance FIFO by `seq` is the **only** ordering the design needs:
each instance is the sole writer of its own facts, so there is no
global order and no cross-instance arbitration. `instance_id` is really
the *emitter stream id* — a shared medium's controller sends under its
own stable id and gets an ordinary deduplicated, fenced stream with no
special-casing (see [key_directory.md](views/key_directory.md), Shared pools).

The gate's lock is held across the fan-out, so an emitter's batches
reach the consumers in admission order. Consumers must therefore not
call back into the gate.

`drop_instance(id)` is the same fence without a batch — for
deregistration, heartbeat-timeout eviction, and instances restored from a
checkpoint that do not re-register within `instance_timeout`. It forgets
the cursor but remembers the dropped incarnation: a late L1 batch from it
is dropped as `STALE_INCARNATION`, while a higher incarnation or a
re-registration (`readmit_instance`) starts a fresh cursor at any
incarnation. L2 batches are still admitted, since L2 bytes outlive the
process.

### A fence takes seconds

For an instance with 100,000 L1 placements the consumers need seconds to
remove them. Three rules keep that from stopping the coordinator.

**The gate's lock is released during a fence.** `stats()` (a metrics
scrape) and `readmit_instance` (a registration) take that lock on the
event loop, and so does `POST /events`. The gate lists the instance in
`_fencing`, releases the lock, runs `fence_instance` on every consumer,
and takes the lock again:

| While instance A is fenced | Result |
| --- | --- |
| a batch of another instance | admitted and broadcast as usual |
| a batch of A, at any incarnation and tier | waits until the fence has ended on every consumer |
| a second fence of A | waits for the first |
| a fence of another instance | runs at the same time |
| `stats()`, `readmit_instance` | answer at once |
| a checkpoint (`quiesced()`) | waits for the fence, which holds `applying()` for all of it |

So the ordering the consumers rely on is per instance: a consumer never
gets a batch of an instance while it fences that instance, and a fence
never removes what a later batch of the instance stored. An instance
that restarts and stores new L1 keys while its old placements are still
being removed is held at the gate until the removal is complete. What is
new for a consumer: `fence_instance(A)` and `consume` of a batch of
*another* instance can now run on two threads at the same time.

**A fence never runs on the event loop when a thread can run it.**

| Fence caused by | Runs on |
| --- | --- |
| heartbeat timeout (health loop) | a worker thread, through `InstanceDepartures.drop` |
| `DELETE /instances/{id}` | a worker thread, through `InstanceDepartures.drop` |
| first batch of a new incarnation, Kafka source | the Kafka poll thread, inside `ingest` |
| first batch of a new incarnation, HTTP source | the event loop, inside `POST /events` (see below) |

The fence of a new incarnation stays inside `ingest`: the batch that
causes it is broadcast right after it, on the same thread, which is what
orders the two.

**Departures keep their order off the event loop.**
`InstanceDepartures` (`instance_departures.py`) wraps
`drop_instance` for the health loop and `DELETE /instances`:

- `drop(id)` runs `EventGate.drop_instance` on a worker thread, then
  forgets the instance's capacity declaration. The wait for a
  checkpoint's quiesce (`applying()`) is on that thread too. Drops run
  one at a time, in the order they were asked for.
- `POST /instances` awaits `wait_until_departed(id)` first. A slow
  instance is dropped by the health loop and registers again at once. If
  that registration ran before the drop reached the gate, the drop would
  then mark the instance as departed, and its L1 batches would be
  refused as stale until its next restart.
- The health loop can drop several instances in one pass. It calls
  `start_drop(id)` for each of them before it awaits the first, so an
  instance that registers again during the fence of another one waits
  for its own drop.
- A drop is not tied to its caller. Shutdown cancels the health loop;
  the lifespan then awaits `wait_until_idle()` before the last
  checkpoint, which could not be taken during a fence.

**Not covered: `POST /events`.** The HTTP source still calls
`EventGate.ingest_batches` on the event loop. So with the HTTP source
the event loop still waits (a) for the whole copy of a checkpoint, in
`applying()`, (b) for the fence that the first batch of a new incarnation
causes, and (c) for a fence in progress of the instance whose batch it
carries. Moving that ingest to a worker thread is listed in
[observability.md](observability.md) (P1). The Kafka source has its own
thread and none of the three.

## Sources

`ingest` is the only door, and every source must carry a stream:
`(instance_id, incarnation, seq)`. Source adapters feed ordered batch
lists to `EventGate.ingest_batches`, which reports the aggregate admitted /
duplicate / stale counts.

Two adapters exist, and a coordinator runs exactly one of them, selected by
`--event-transport` (default `http`). One path per emitter stream is what
the gate's per-emitter `seq` cursor assumes: two paths carrying the same
stream could interleave, and a late lower `seq` would then be dropped as a
duplicate it never was.

- **`HttpCacheEventSource`**, fed by `POST /events` from the MP-server
  `CacheEventSubscriber` (see [cache_events.md](cache_events.md)). A
  non-durable push source: FastAPI owns its request lifecycle, and it cannot
  seek or replay events that failed before the coordinator accepted them. It
  reports `replay_capability=none` and implements no silent no-op `seek`.
- **`KafkaCacheEventSource`**, selected by `--event-transport kafka` (with
  `--kafka-bootstrap-servers`, `--kafka-topic`, `--kafka-group-id`);
  `POST /events` then answers 404. One
  poll thread reads the topic the MP servers' `KafkaCacheEventSink`
  produces to -- one `CacheEventsRequest` envelope per record (the
  `POST /events` body), keyed by `instance_id` so a partition is one
  instance's stream in order -- and
  offers each
  record's batches to `ingest_batches`. A record's offset is recorded
  into `StreamPosition` (see below) only after the gate has seen it, so
  delivery is at-least-once; the gate's dedup absorbs any redelivery. A
  record that does not decode is logged and skipped -- and still
  recorded, so it cannot stall its partition. It
  reports `replay_capability=seekable` because the topic retains the
  stream: rewinding `StreamPosition` replays it.

## Resuming correctly (`StreamPosition`)

The read position is checkpointed state like any other. `StreamPosition`
records each partition's offset as records are admitted, and is
registered in `app.py`'s `checkpoint_components`, so `save_checkpoint`
captures it under the *same* quiesce as the gate and the views. A
checkpoint therefore holds a view and the exact offset that produced it;
`on_assign` seeks each partition to `StreamPosition.next_offset(...)`,
which is by construction the right place for the state just restored.

The consumer group never commits (`enable.auto.commit: False`, no
`store_offsets`). A committed offset would be a second cursor on its own
timer, and after an ungraceful crash it could sit ahead of the last
checkpoint -- resuming from it would skip the records in between
permanently, since the broker considers them delivered and the restored
state does not contain them. One cursor, moved only by a checkpoint, has
no such gap. The cost: `kafka-consumer-groups --describe` shows this
group no progress, so the source reports its own lag instead:
`lmcache_coordinator.kafka.unread_records` per partition (the high
watermark from the consumer's fetch cache, minus the next offset to read,
computed when metrics are read so it can never stall ingest), plus `kafka.partitions_assigned` and
`kafka.records_read`.

Because the restored view and the resume point cannot disagree, nothing
gates startup on catching up. A partition
`StreamPosition` has never seen -- a first start, one added since, or
any start with no checkpoint path configured -- is read from its
beginning (`OFFSET_BEGINNING`), not left to the consumer's default: a
group that an older coordinator committed offsets for would otherwise
resume from that commit and skip what the restored state lacks.

Kafka partition offsets are a separate coordinate system from the gate's
per-emitter seq cursors; both ride in the checkpoint, independently.

A source that is a *scan* of current contents rather than a stream —
the startup L2 resync that used to paginate `GET /cache/objects` — has
no stream position, and admitting it needs a second, cursor-free door.
That door is deliberately absent: one entry point means there is
exactly one place where ordering and fencing are decided. Reintroducing
a scan source means reintroducing `reconcile` (and answering what its
batches do to the cursor), so weigh that against event replay from a
durable transport, which needs no new door at all.

## Fan-out (`CacheEventBroadcaster`)

Consumers implement two hooks:

- `consume(batch)` — apply one admitted batch. Called in admission
  order; each event arrives at most once per delivery attempt. Skipping
  irrelevant tiers and event types is the consumer's own job.
- `fence_instance(instance_id)` — discard what that instance held in
  its own memory. **L1 only**: `KeyDirectory` drops the L1 placements
  the instance reported (its per-instance reverse index makes this
  proportional to that instance's keys, not a full scan);
  `FleetEvictionController` no-ops, because the L2 bytes it accounts
  outlive the process and leave only via `DELETE`. It may take seconds
  and may run while batches of *other* instances are consumed on another
  thread; no batch of the same instance is consumed until it returns
  (see [A fence takes seconds](#a-fence-takes-seconds)). A consumer
  whose removal is long releases its lock between parts, as
  `KeyDirectory` and `CacheUsageManager` do.

A consumer that raises is logged with the batch's instance, incarnation
and `seq`; the consumers after it still run. Only the one that raised misses the batch, and it is not retried:
consumers are in-memory, so the same batch would fail the same way, and
re-sending it to all of them would apply it twice to the rest.

Registration order is invocation order. Today: the key directory
(placements and token bindings, the source of truth), then the eviction
controller (per-salt usage and the LRU). The two are independent — the
controller's own read-after-write ordering is internal to it (see
[usage_and_eviction.md](usage_and_eviction.md)), not a property of
registration order.

## Where the state is

| question | asked of |
| --- | --- |
| Is this batch a replay? What incarnation is this emitter on? Did we lose events? | `EventGate.stats()` |
| Where does this key live? What tokens does this chunk hold? | `KeyDirectory` |
| How many bytes is this salt using? What should be evicted? | `FleetEvictionController` |

`EventGate.stats()` has **no HTTP endpoint yet** — `GET /directory/stats`
deliberately reports directory contents only. Its loss state is exported
as metrics instead: fleet counters
`lmcache_coordinator.ingest.event_batches_missing` and
`...events_dropped_by_servers`, and per-`instance_id` gauges
`...server_event_batches_missing`, `...server_events_dropped` and
`...server_view_incomplete` (the `gap_detected` flag). The per-instance
counts cover the emitter's current incarnation and are not
checkpointed; the last `dropped_events` seen is, so a restarted
coordinator keeps measuring against the last report. See
[observability.md](observability.md).

## Deliberately out of scope (follow-ups)

- **Gap visibility over HTTP**: `gap_detected` is a metric but still has
  no HTTP endpoint (the planned `GET /status`, see
  [observability.md](observability.md)).
- **Operator-driven replay from an arbitrary point**: a restart already
  resumes correctly on its own. Replaying from further back --
  reprocessing retained history the checkpoint has already moved past --
  is still manual: an operator clears the `kafka_stream_position`
  section from the checkpoint, and the source replays each partition
  from its beginning.
- **Allocation generations** for shared pools (deterministic
  cross-reporter conflict resolution).
