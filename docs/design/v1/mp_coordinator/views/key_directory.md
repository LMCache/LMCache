# Key directory

Module: `lmcache/v1/mp_coordinator/views/key_directory.py`
Contract vocabulary: `lmcache/v1/mp_coordinator/api.py`
HTTP surface: `lmcache/v1/mp_coordinator/http_apis/directory_api.py` (`/directory/*`)

This is the first milestone (M1) of the control-plane RFC
([issue #4226](https://github.com/LMCache/LMCache/issues/4226)): a fleet-wide
directory mapping each `ObjectKey` to its known placements — which instance
holds it, on which tier (`l1`/`l2`) and backend (`dram`, `cxl`, `fs`, ...), at
what size.

## Contract

The directory is **eventually consistent, soft state, and never on the
serving hot path**:

- It is built purely from `CacheEvent` batches emitted by MP servers. It
never mutates memory and never grants access to bytes.
- Every answer is a **hint**. Consumers (P2P discovery, cache control, prefetch planning) must validate at the owning MP server before touching bytes (validate-on-use). Stale state costs a wasted probe or a missed reuse.
- All state is reconstructible by replaying the event stream (with a
durable transport such as a message queue, replay from retention also
covers coordinator restarts and detected gaps); nothing is persisted
at the moment.

## Event application semantics

The directory is a `CacheEventConsumer`: batches reach `consume()` only
after the ingest layer's gate has ordered, deduped, and fenced them, so
nothing here depends on `seq` or `incarnation` — see
[ingest.md](../ingest.md) for that half of the contract. What the
directory owns is what a batch *means*.

Application is idempotent, which is what lets the gate admit past a
detected gap: re-storing upserts, deleting an absent placement is a
no-op.

Entry semantics by event type:

- `STORE` — upsert the placement at its identity: fleet-scoped
`(tier, backend)` when the batch is `shared`, else
`(instance, tier, backend)`; re-store replaces the size. A new record
joins its chunk's token binding; an entry carrying `token_ids` fills
the binding's tokens (see below).
- `DELETE` — remove that placement identity (owners report evictions as
deletes too). Removing an absent placement/key is a no-op. A key with no
remaining placements is dropped from the directory (leaving its chunk's
token binding).
- `ACCESS` — refresh the key's `last_access` recency (max of batch `ts`)
and increment its `access_count`; never creates records, and carries no
placement identity — its `backend` may be empty (`tier`/`backend` are
ignored on apply). `ts` is emitter wall-clock and is never compared
across instances.

Plus one non-batch hook, `fence_instance(instance_id)`: the gate calls
it when an emitter restarts (a higher incarnation) or leaves the fleet,
and the directory drops every **L1** placement that instance reported.
L2 placements survive — their bytes persist on disk across the
reporter's restarts and leave only via `DELETE`.

### A fence removes in parts

A fence reads every placement of every key the instance held. With 64
instances holding each key, an instance with 100,000 L1 keys costs
6.4 million placement reads: seconds. Lookups take the same lock, on the
HTTP event loop, so a fence that held the lock for all of it stopped
every request for that long. `fence_instance` therefore works in three
steps:

```text
lock:    take the instance's L1 key set out of the reverse index,
         list the instance in _fencing                 <- the mark
per part of FENCE_PART_SIZE (1000) placements read:
  lock:    delete the instance's L1 placements from the next keys
  no lock: HandoffLock.yield_to_waiters()               <- waiting threads run here
last part, same hold: take the instance out of _fencing
```

- **The mark comes first.** From the first hold on, `lookup` and
  `list_keys` leave out every L1 placement of an instance listed in
  `_fencing`, removed or not. Without it, a lookup between two parts
  could return a placement of the dead instance. The test is one set
  lookup for each placement, and only while a fence is in progress.
- **A part is counted in placements read**, not in keys: a key costs as
  many reads as it has placements, and that is what the lock is held for.
  One part holds the lock for about a millisecond.
- **The lock is handed over between parts.** `threading.Lock` is not
  fair: a thread that releases it and takes it again at once wins against
  a thread that already waited, part after part. The directory lock is a
  `HandoffLock` (`utils/handoff_lock.py`), which counts the threads that
  wait; between two parts the fence stands aside until each of them has
  had the lock. A lookup waits for one part (two, if it arrives while
  the fence is between parts).
- **Placements are deleted in place.** A new list for each key would be
  a short-lived container for each of the instance's keys, and enough of
  those make a full garbage collection, which stops every thread.
- **Each key leaves the instance's key set as it is visited.** A key
  whose last placement was removed is then freed in its own part. Freed
  together when the set is dropped, a million keys hold the interpreter
  lock for most of a second, and no thread runs.

What the other readers see until the last part:

| Read | During a fence |
| --- | --- |
| `lookup`, `list_keys` | no L1 placement of the instance, from the mark on |
| `get_keys_across_object_groups`, `get_stored_keys_of_chunks` | may still name a key whose only placement is one not yet removed; `lookup` of that key returns no placement |
| `blend_match` | may still match a chunk whose key is not yet removed (the claim leaves with the key) |
| `stats` | the instance is out of `l1_keys_by_instance` from the mark on; the counts and bytes fall part by part |
| `capture` | raises `CaptureConflictError`: a half-fenced directory is never saved |

Batches of *other* instances are applied between parts. A batch of the
*same* instance must not be: the fence would remove what it stored. The
gate keeps the two apart ([ingest.md](../ingest.md)). `fence_instance`
blocks its caller for the whole removal, so the gate's callers run it on
a worker thread, not on the event loop.

Measured on a laptop, with the fence started from an event loop as the
health loop starts it, a second thread in `lookup`, and the event loop in
`lookup` once each millisecond:

| Directory | | Fence | Longest `lookup` | Longest stop of the event loop |
| --- | --- | --- | --- | --- |
| 100,000 keys, 64 L1 placements each; fence of one instance | before | 2.9 s | 2.6 s | 2.9 s |
| | after | 3.0 to 8.4 s | 11 to 19 ms | 18 to 28 ms |
| 1,000,000 keys; fence of the instance that holds each in L1 | before | 5.0 to 5.1 s | 1.9 to 2.0 s | 5.0 to 5.1 s |
| | after | 4.5 to 4.7 s | 6 to 38 ms | 39 to 43 ms |

The fence does the same work as before. What is left of the stop is the
interpreter lock: the fence thread holds it for up to 5 ms at a time.
With the parts but without the handoff, the longest `lookup` was 305 to
325 ms: the fence took the lock again before the waiting thread ran.

## Token index (chunk hash → token ids + keys)

The directory can answer "what token ids does this chunk hold?",
"where in its sequence did it sit?" and "which keys share this chunk?"
from the `STORE` entries themselves.
Every store entry carries its chunk's `token_ids` plus its
`token_offset` — a deliberate wire trade: both ride once per
rank/group/tier placement in exchange for a
self-contained protocol (no per-chunk canonical entry, no cross-entry
ordering to reason about). Bindings are keyed by `ObjectKey.chunk_hash`
— the identity every entry and every lookup already carries — so the
coordinator does no hashing at all.

`token_offset` is the position of the chunk's first token in the
sequence it was stored under, or `UNKNOWN_TOKEN_OFFSET` when no emitter
reported one — distinct from 0, which is a real position. It cannot be derived: chunk hashes are
prefix-chained, so the hash *implies* a unique position but does not
reveal it, and position-dependent reuse (blend re-RoPE, which shifts KV
from its stored position to the query's) needs the value. It is a
property of the chunk hash, not of a placement, so it lives on the
binding; two entries disagreeing about it would mean a hash collision.

**Representation.** Tokens are held as a read-only `uint32` numpy array
(`TokenBinding.token_ids`), ~1 KB per 256-token chunk against the ~10 KB
a `tuple[int, ...]` of boxed ints costs — a live-chunk footprint the
directory pays per chunk, not per placement, since every rank shares one
binding. It also keeps content comparison against a query window
vectorized. Token ids outside `uint32` leave the binding unfilled (a
lookup miss) instead of failing the batch.

The lookups this serves:

- **key → tokens**: `key.chunk_hash` → binding
  (`get_token_ids(chunk_hashes)`, served by `POST /directory/lookup`'s
  keys form). Content only — the stored position reaches the blend path
  as a match's `old_st`, never as a standalone lookup.
- **prefix tokens → keys**: stateless — `POST /directory/lookup`'s
  tokens form recomputes keys from the sequence; no index involved.
- **fragment tokens → keys** (blend-style): rolling
  fingerprints over the query discover candidate bindings, the query
  window is verified against `binding.token_ids` (exact), and the
  binding's keys give the placements. Discovery uses blend's cheap
  polynomial hash family; the index itself never needs a
  content-addressed key because every hit is token-verified. The query
  carries the caller's `model_name`/`cache_salt`/`world_size`/`tags` as the
  namespace to scope matches to, so a match names a chunk the caller's
  own key expansion can reach. Implemented as a derived view over these
  bindings — see
  [blend_index.md](../blend_index.md), served by `POST
  /directory/blend-lookup`.

Lifecycle is record lifecycle — bounded structurally, not configured:
every record joins its chunk's binding at creation and leaves when it
is dropped (delete or `fence_instance`); the binding dies with the
chunk's last key. If only some of a chunk's keys are dropped, blend lookup
skips the chunk until they are stored again
([blend_index.md](../blend_index.md)). A binding's tokens stay empty until one
of its entries was stamped (the emitter's token cache is bounded) — an
empty binding is a lookup miss, never an error, repaired by the chunk's
next stamped entry. Eventually consistent soft state, like the rest of
the directory.

Non-goal (deliberate): identical content stored under different
prefixes has different chunk hashes and binds per chunk — a
position-independent content-hash index (cross-prefix dedup, lookup by
content identity) is not required by the lookups above and can be
layered on later coordinator-side, since the tokens already arrive.

Emission is the emitter's side of the contract — see
[cache_events.md](../cache_events.md).

## Shared pools

Storage media shared by several instances — one S3 bucket, a shared
filesystem, and soon shared L1 (e.g. a CXL pool) — carry the
operator-configured `shared` flag, and the **backend type name
identifies the pool** fleet-wide — deployments must keep one pool per
backend type (mounting two distinct pools under one type name would
merge them in the directory). Reporting is per **emitter stream**: in a
controllerless pool the mounting instances report the operations they
perform; a pool with its own allocation controller has the controller
report all pool placements on its stream (stores at reservation,
deletes at reclaim — the writing instance's id can ride the event as
payload the directory does not act on), making it the pool's sole
reporter:

- **Identity**: placement identity is `(tier, backend)` fleet-scoped
  when shared (vs `(instance, tier, backend)` private) — stores of one
  key into one shared pool by N instances upsert a single placement (no
  double counting), and any mounting instance's reported delete removes
  it.
- **Lifecycle**: uniform with private placements — fencing is by the
  *stream that reported it*, scoped to **L1**. A shared-L1 pool (e.g.
  CXL) whose controller is its sole reporter is therefore cleared by
  the controller's restart, exactly matching a pool reset; shared-L2
  pools (S3, NFS) survive any reporter's restart because the bytes do.
  A shared placement re-reported by a later emitter survives the
  original reporter's restart (the fence matches each placement's
  recorded reporter).
- **Ordering caveat**: shared pools have multiple writers with no
  cross-stream order, so a late-arriving report can briefly resurrect or
  miss a placement — within the validate-on-use contract, and repaired
  by event replay. When shared-medium controllers hand out a monotone
  allocation generation with each reservation, attaching it to entries
  would make cross-reporter conflicts deterministic (future work).
- `Placement.instance_id` is the **last reporter** for shared
  placements, not an owner; any instance mounting the pool can serve
  the bytes.
- **Controller-emitted batches**: the pool's own controller (which
  drives its allocations and evictions) reports to the coordinator
  directly. `instance_id` is really the *emitter stream id* — the
  controller sends under its own stable id and gets an ordinary
  seq-deduplicated, incarnation-fenced stream, with no special-casing
  anywhere in the directory.

## Structures

```
ObjectKey → _KeyRecord {
    placements: list[Placement],   # ≤1 per placement identity (see STORE)
    content_hash_hex, last_access, access_count
}
chunk_hash → _TokenBinding { token_ids: uint32[], token_offset, keys }
instance_id → set[ObjectKey]       # L1 reverse index
```

The L1 reverse index (`_l1_keys_by_instance`) is what makes
`fence_instance` proportional to the instance's own keys instead of a
full directory scan. The emitter's stream cursor is **not** here — it
belongs to the gate ([ingest.md](../ingest.md)).

`capture()` copies these maps a part at a time and releases the directory
lock between parts, so lookups are served during a checkpoint. A version
counter, incremented by `consume`, by every hold of `fence_instance` and
by `restore`, tells the capture whether the parts are one state; see
[persistence](../persistence/README.md#the-directory-is-copied-in-parts).

Placement counts and reported logical bytes are maintained per tier alongside
these mutations. They are derived state rather than checkpoint payload:
`restore()` rebuilds them from the restored placements. `stats()` includes the
four scalar tier totals from these incrementally maintained counters, so
placement aggregation does not scan the fleet-wide directory while holding its
lock.

The Python-phase directory is keyed by `ObjectKey` directly (hashable
frozen dataclass). The RFC's 16-byte
`key_hash` with interned `model_id`/`salt_id` is a memory/native-port
optimization (M6), not a semantic change.

## Object groups

With object-group separation (enabled by default), a model's KV is split into
object groups -- full attention, each sliding window, each recurrent layer --
and a chunk is stored once per group. Token-addressed operations resolve group
`0`, then
reach the rest without the coordinator knowing how many groups there are:

- **Lookup and delete** act only on what is stored, so they expand through
  the chunk-hash index above. Lookup uses `get_keys_across_object_groups`,
  which adds each resolved key's stored copies in other groups. Delete uses
  `get_stored_keys_of_chunks`, which adds the stored copies in any group and
  on any rank of the key's world size, because a key names its whole chunk
  and a chunk missing one rank's share is unusable. A chunk in two groups is
  looked up and deleted in two.
- **Pins** match regardless of group and rank: the pin table stores each
  chunk under its rank-0 key in group `0` and maps every entry and check to
  that key. One pin covers the chunk in every group and on every rank of its
  world size, including copies not stored yet, so neither eviction nor a
  delete can take part of a pinned chunk.

Blend matching also omits `object_group_id` from its fleet namespace. After a
content match, the serving Blend instance expands the chunk into the object
groups selected by its per-leg read set (see
[blend_index.md](../blend_index.md)).

## HTTP surface

- `POST /events` — offer `CacheEventBatch` batches to the
ingest gate (list order; per-instance emission order required).
Duplicates and stale batches are counted in the response, not errors.
See [ingest.md](../ingest.md).
- `POST /directory/lookup` — resolve content to placements **and** token
ids, in either direction (POST because the payload rides in the body).
Supply exactly one of: `keys` (resolve keys directly) or `token_ids`
(prefix-exact resolution via the fleet `TokenHasher` + per-rank fan-out,
expanded to every stored object group -- see *Object groups* above;
requires `model_name` / `world_size` / `cache_salt`
since key identity includes them — and the sequence must be the
request's whole prefix, since chunk hashes are prefix-chained). One
result per resolved key, request order, with placements, token ids,
and `access_count`. Unknown keys get empty lists and `0`.
Position-independent token matching arrives with the content index
(M2).
- `GET /directory/keys` — paginated listing (`offset`/`limit`) with
`tier`/`instance_id`/`backend` filters; each row carries the key, its
matching placements, recency, `access_count`, and `num_tokens` — a
cheap indicator of whether the chunk's tokens are known. Full token ids
are deliberately not inlined (a page repeats each chunk across its
ranks/groups; fetch content via `/directory/lookup` for exactly the keys
that need it).
- `GET /directory/stats` — key/placement counts, per-tier placement counts and
reported logical bytes, per-instance L1 key counts (the fencing index), and the
blend-index counts; per-key L2 detail lives on the keys listing endpoint.
Directory contents only —
per-emitter stream state lives on the ingest gate and has no endpoint
yet (see [ingest.md](../ingest.md)).

Type placement:

- **`api.py`** — the cache-event vocabulary (`CacheEventType`,
`CacheEventEntry`, `CacheEventBatch`) plus the blend vocabulary
(`BlendMatch`, `BlendNamespace`): the contract between the
MP-server emitter and the directory. Plain dataclasses with intrinsic
invariants in `__post_init__` (the `ObjectKey` pattern: `seq >= 1`,
concrete tier, non-empty ids are unconstructible anywhere).
- **`key_directory.py`** — the engine plus everything the directory
itself produces (`Placement`, `DirectoryStats`) and its private
records. Admission outcomes (`IngestResult`) and stream cursors
(`InstanceStreamStats`) belong to `ingest/event_gate.py`.
- **`schemas.py`** — HTTP models only. 

MP-server emission of the `CacheEvent` stream (L1 + L2, `incarnation` =
server start time) is implemented — see
[cache_events.md](../cache_events.md). It is the fleet's single event
stream: `/events` offers it to the gate, which fans admitted
batches out to every consumer ([ingest.md](../ingest.md)) — this
directory, and the eviction manager's per-salt usage view and LRU (see
[usage_and_eviction.md](../usage_and_eviction.md)).

## Deliberately out of scope (follow-ups)
- **Stream-level follow-ups** (replay on `gap_detected`, registry-driven
`drop_instance`, shared-pool allocation generations) now live with the
gate — see [ingest.md](../ingest.md).
- **Blend rewiring**: pointing the mp-server blend lookup at
`/directory/blend-lookup` and retiring `blend_directory.py` plus the
per-store fingerprint publish. The coordinator side is done — see
[blend_index.md](../blend_index.md).
- Checkpointing and the
`DELETE_PENDING`/pin placement states used by tier-aware cache-control
directives (M3–M4 of the RFC).
- **Token store (I3)**: the opt-in `content_hash → token_ids` store for
`key → tokens` introspection, fed by `TOKENS` events and refcounted from
key records via the `content_hash` back-pointer. Nothing
correctness-bearing reads it, so it ships with its first real consumer.
