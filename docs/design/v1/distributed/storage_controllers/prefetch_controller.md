# PrefetchController

Design of `lmcache/v1/distributed/storage_controllers/prefetch_controller.py`:
how a prefetch request is planned across L1 and every L2 adapter, how its
locks are tracked, and what the result means.

## Request model

A prefetch request is a **grid**: one row per key group (an object group on
one kv rank) and one column per chunk. `PrefetchTaskSpec.key_groups` supplies
the rows; every row has the same number of keys. Every lookup result, plan and
lock set is a `Bitmap2D` over that grid, and every per-tier map is a
`MapState` (tier index -> `Bitmap2D`). Both live in `storage_controllers/utils.py`.

The request's lock state is exactly three maps, all on `PrefetchKeyState`:

| Map | Index | Meaning |
|---|---|---|
| `l1_locked_keys` | L1 manager | Cells read-locked in that manager (resident, or admitted from L2). |
| `l2_locked_keys` | L2 adapter | Cells that adapter holds locked for this request. |
| `l1_reserved_keys` | L1 manager | Cells with a staging buffer reserved for an L2 load. |

The maps are consistent after every step of the flow. Abort and shutdown
release exactly what the maps record, so any step can fail and the request
leaves nothing behind.

## Invariants

- **Observation is acquisition.** L1 is probed by read-locking it
  (`reserve_read`); L2 is probed by `lookup_and_lock`. A key required for the
  reported hit is lock-held from the moment it is discovered until the request
  finishes, so a concurrent eviction can shrink what gets discovered but never
  invalidate a reported hit.
- **One planning step, one fold.** The policy plans once on the union of the
  L1 locked map and every L2 locked map. The prefix fold runs once, at finish,
  over the final L1 locked map. L1 is never folded on its own and then handed
  to L2 as a remainder. The lookup step may fold L1 alone, but only to skip
  L2 when L1 serves every chunk.
- **Every planned cell is locked in the tier it is planned from, and no cell
  is planned twice.** This is the policy contract (`PrefetchPolicy.plan_load`).
  The controller releases every lock outside the plan and then sets the locked
  maps equal to the plan.
- **Admission is per adapter.** Each adapter's load result is admitted into L1
  as it arrives; the request does not wait for the slowest adapter before
  making the fast ones' objects resident and read-locked.
- **An adapter stays attached while any request references it**: an in-flight
  lookup or load task, or an entry in `l2_locked_keys`. Draining adapters are
  never planned or looked up; they detach once no request references them.
- **Memory-tag filters bound the sources.** Only L1 managers allowed by
  `allowed_l1_memory_tags` are read-locked, and only L2 adapters allowed by
  `allowed_l2_memory_tags` are looked up or planned. Loads still land in each
  adapter's affinity L1 manager (see `../memory_tags.md`).
- **LRU is decoupled from locking.** Taking and releasing read locks never
  refreshes eviction recency. Finish touches the hit keys explicitly
  (`BaseL1Manager.touch_keys`), so locks held while the request decides do not
  pin recency. Within each L1, the touch selects the cells retained by the
  final plan in chunk-major order, retaining the original row order within each chunk.
  LRU reverses that list to protect earlier chunks across all groups and
  ranks. Sparse and sliding-window rows retain their original chunk positions;
  L2 submission and result mapping keep their row-major order. This orders
  recency only: eviction still operates on individual objects, and `NO_LOCK`
  still releases the locks before the touch.

## Interface

```python
PrefetchController(l1_managers, l1_manager_descriptors,
                   l2_adapters, adapter_descriptors, policy, inflight_watermark=0.5)

submit_prefetch_request(spec: PrefetchTaskSpec) -> PrefetchRequestId
query_prefetch_result(request_id) -> PrefetchResult | None   # consume-once
abandon_prefetch_request(request_id) -> dict[ObjectKey, L1ManagerId]  # read locks to release
add_adapter(adapter_id, adapter, descriptor) / request_remove_adapter(adapter_id)
start() / stop()
```

`submit_prefetch_request` is thread-safe. When the spec allows no L2 adapter
(an empty `allowed_l2_memory_tags`), or no L2 adapter is attached, the request
is served from L1 on the calling thread and
its result is queryable when the call returns. Otherwise it is queued for the
background loop and admitted in arrival order under the in-flight watermark
(see [Admission](#admission)).

A caller that wants to be told when a request progresses, instead of polling
`query_prefetch_result`, sets the spec's completion callbacks:

| Callback | Called | Arguments |
|---|---|---|
| `on_lookup_finished` | once every L1 lock pass and L2 lookup of the request has reported | `request.found_cells`: one bitmap per key group, a set bit meaning the key was found in an allowed L1 or L2 |
| `on_prefetch_finished` | right after the result is stored | the result's `hit_cells` and `l1_owners` |

- **Thread.** The callbacks run on the loop thread, or on the calling thread
  for a request served inline (then before `submit_prefetch_request`
  returns). They must not block: the loop serves nothing else meanwhile.
- **Abandon.** The callbacks run under the results lock, which
  `abandon_prefetch_request` also takes, so no callback starts after an
  abandon has returned. The lock is reentrant, so a callback may query or
  abandon its own request.
- **Failure.** A request aborted after an internal error reports a miss: a
  callback not called yet is called with all-zero bitmaps and no owners, so a
  caller waiting on it is still woken. A request still in flight at `stop()`
  calls nothing.
- **Exceptions** raised by a callback are logged and dropped; they do not
  abort the request or the loop.

`PrefetchResult` carries `hit_cells` (one bitmap per key group, in
`key_groups` order), split into the disjoint `l1_hit_cells` (L1 already held
them) and `l2_hit_cells` (loaded by this request). Under `LOCK` every hit cell
is read-locked its row's `num_kv_readers` times for the caller.

`abandon_prefetch_request` is thread-safe and gives up a request whose result
nobody will query. A finished request loses its result, and the call returns
the read locks it retained (key to L1 manager id) for the caller to release. A
request still in progress publishes no result when it finishes and releases
its own locks then; the call returns an empty map. A request whose result was
already queried is left unchanged, and the call returns an empty map.

## Admission

Pending requests start while L1 has room for their loads, not up to a fixed
count. `_can_admit_new_prefetch(spec)` admits the request at the head of the
queue when, for every L1 manager that receives loads from a non-draining L2
adapter, both conditions hold:

```
(1) staging_bytes + lookup_bytes + prefetch_locked_bytes + request_bytes
        <= inflight_watermark * total_bytes
(2) total_bytes - used_bytes - lookup_bytes >= request_bytes
```

- `staging_bytes` is `BaseL1Manager.get_staging_memory_usage()`: buffers reserved
  but not yet admitted, i.e. loads in flight (plus in-flight stores).
- `lookup_bytes` sums `InFlightPrefetchRequest.get_max_load_bytes()` (every
  cell loaded from L2) over admitted requests still in `LOOKUP`. A request
  reserves staging only after its lookups finish; without this charge a burst
  of submissions would all be admitted while staging still reads 0.
- `request_bytes` is the same worst case for the head request.
- `used_bytes, total_bytes` come from `get_memory_usage()`, the same numbers
  eviction uses (the total is the grown heap on the lazy tier).
- `prefetch_locked_bytes` is `get_prefetch_locked_bytes()`: objects this
  controller read-locked for a request that has not consumed them yet, both L1
  hits and loads from L2 (`track_prefetch_locked`). An object leaves the count
  when its last reader finishes or it leaves L1; a read lock that expires (read
  TTL) is dropped at the next check. Read locks the store path takes while
  writing to L2 are not counted: they are short-lived and belong to no waiting
  request.
- With no request in flight and no prefetch-locked bytes, the head request is
  admitted regardless, so a request that can never fit does not block the
  queue; its reservations then fail per cell as before (`l1_oom`). A `PEER`
  request (below) does not get this exception: it can fall back to L1 alone.

Condition (1) bounds everything prefetch holds for requests that have not run
yet. Prefetch-locked bytes must count: an engine looks up its whole waiting
queue at once, so without them a burst fills L1 with locked data for requests
minutes from running, and later prefetches fail. Condition (2) keeps a request from
starting when L1, full of resident data, could not hold its loads.

**Priority.** `PrefetchPriority.HIGH` (the CacheBlend sparse leg after its
prefix leg) waits in its own queue, and no `NORMAL` request starts while one
waits. It passes the same checks, except that `spec.held_bytes` are left out of
`prefetch_locked_bytes`: the bytes its lookup's earlier legs hold read-locked.
The lookup releases them only after this leg has run, so counting them would
make the leg wait for its own locks until the read TTL expires, and the
retrieve would then miss the expired objects. Locks of other lookups still
count, so a burst stays inside the budget.

Its prefix leg was charged at the worst case of the whole prompt, so it fits
once in-flight lookups settle, provided the caller submits only what it will
use: CacheBlend resolves overlapping matches before it submits.

`PrefetchPriority.PEER` (a P2P lookup that may load from local L2,
`--p2p-serve-local-l2`) never waits for admission budget. Each loop pass takes
the PEER requests first: one starts like any request when no local request
waits, no other PEER request is in flight, and the checks above admit it now
without the idle exception; otherwise it is answered from its L1 hits alone,
as a P2P lookup without `--p2p-serve-local-l2` is. A local request in its
lookup phase holds budget (its lookup bytes and its L1 hits' read locks) while
it may wait for a peer's P2P answer. If the served lookup waited for that
budget, two instances serving each other would both stall until the
requesters' lookup timeout. Answering from L1 at once keeps the watermark and
leaves waiting local requests ahead of peer loads; the cost is that a busy
instance serves fewer peer keys from L2. Under `LOCK`, what a PEER request
loads from L2 is temporary, whatever the policy: the peer keeps its own copy,
and retaining the objects would keep L1 above the eviction trigger, so the
next peer load would not fit until the eviction thread ran. A requester
unlocks its keys as soon as it reports a read failed, so the holder may free a
temporary source while that read still runs; a one-sided read never writes the
source, and the requester discards what it read. A lookup the requester gave
up on is abandoned by the holder's P2P controller once it is older than the
lookup timeout, which releases its locks and so frees the temporary objects.
If the answer itself is lost after the holder sent it, the read TTL returns
the lock; such an object stays in L1 as an evictable one until eviction
reclaims it or a local read of the key finishes and frees it.

The check runs at the end of every loop iteration, so a completed load (which
wakes the loop) admits the next requests immediately. Staging held only by
stores is re-checked at the poll timeout (500 ms) at the latest.

Example: a 16 GiB L1 with the default 0.5 watermark (an 8 GiB budget) and
requests of 288 MiB (2048 tokens of Qwen3-8B KV). 28 requests hold 7.9 GiB, so
a 29th waits: 28 are loading or loaded-but-unconsumed at once, where the old
fixed limit was 8.

## Flow

The background thread polls one submission eventfd, one adapter-control
eventfd, and every adapter's lookup and load eventfd. Requests advance through
two phases, `LOOKUP` while any lookup task is outstanding and `PLAN_AND_LOAD`
afterwards.

1. **Lock pass** (`_lock_l1_keys`). `reserve_read` every key of the request in
   every L1 manager; the hits become `l1_locked_keys` and are recorded in the
   request's `found_cells`. Locks are taken regardless of `lock_mode`.
2. **Lookup** (`_start_lookup_phase`). If no adapter is live, or the L1 hits
   alone serve the request (under `"prefix"` they fold to a hit over every
   chunk, under `"full"` and `"whole_chunk"` L1 holds every cell), plan from
   L1 alone and finish (steps 3 and 7 with an empty L2 map).
   Otherwise, submit one `lookup_and_lock` task per
   non-draining adapter, over the full key list. The controller uses the
   adapter's 2D pair (`submit_lookup_and_lock_2d_task(key_groups)` with no
   skip mask, `query_lookup_and_lock_2d_result(task_id, key_groups)`), so the
   rows reach the adapter as they are. As each result arrives
   (`_poll_lookup_results`) it becomes that adapter's row in `l2_locked_keys`:
   every set bit is a lock the adapter holds.
3. **Plan** (`_plan_load`). Call `policy.plan_load` on the two maps. Release
   every L1 lock and every L2 lock outside the plan, then set both locked maps
   to the plan.
4. **Reserve** (`_transition_to_load_phase`). For each L2 adapter in the plan,
   `reserve_write` staging buffers in the L1 manager it loads into under a
   per-request write tag, with retention decided per key by
   `policy.plan_l1_retention` (every key is retained under `NO_LOCK`; under
   `LOCK`, nothing a `PEER` request loads is retained). For an
   L1 the request may read, it passes `allow_resident=True`, so a key another
   request landed since the lookup is staged anyway and admission read-locks
   the resident copy.
   Reservation failure is **per cell**: `L2_PREFETCH_FAILED` is published with
   reason `l1_oom` or `l1_contended`, the affected L2 locks are returned, and
   the request is re-planned on what was reserved. Staging buffers the replan
   drops are deleted (`finish_write_and_delete`).
5. **Load** (`_submit_load_tasks`). One load task per adapter in the plan,
   carrying the reserved buffers.
6. **Admit** (`_poll_load_results`), per adapter as its result arrives. Loaded
   keys go through `finish_write_and_reserve_read` and join `l1_locked_keys`
   and the request's `l2_loaded_cells`; failed keys are deleted
   (`finish_write_and_delete`, `L2_PREFETCH_FAILED` reason `not_found`); the
   adapter's L2 locks are returned and its entries leave `l2_locked_keys` and
   `l1_reserved_keys`.
7. **Finish** (`_finish_request`), once no load task is outstanding. Plan once
   more on `l1_locked_keys` alone (`policy.plan_load` with no L2): the cells
   the plan keeps are the hit, and every L1 lock outside it is released, so a
   load that fell short cannot leave an unusable cell locked. Under `NO_LOCK`
   the hit's locks are released too. Touch the hit keys. Publish the
   `PrefetchResult` with the L1/L2 split taken from `l2_loaded_cells` and
   `found_cells` as recorded during the lock pass and the lookups.

Per-segment view of the locks for one key group under `prefix` fetching and
`LOCK` mode. "L1 hit" is what the lock pass found, "planned" is what the
policy assigned to an L2 adapter, "hit" is the final folded prefix:

| Step | in L1 hit | planned from L2 | outside the plan | past the hit |
|---|---|---|---|---|
| lock pass | L1 read lock | - | L1 read lock if resident | L1 read lock if resident |
| lookup | L1 read lock | L2 lock | L2 lock if found | L2 lock if found |
| plan | L1 read lock | L2 lock | released | released |
| reserve | L1 read lock | L2 lock + staging buffer (`l1_oom` / `l1_contended` cells: L2 lock returned, replanned) | - | - |
| admit | L1 read lock | loaded: L1 read lock, L2 lock returned; failed: buffer deleted | - | - |
| finish | L1 read lock if in hit, else released | L1 read lock if in hit, else released | - | - |

Under `NO_LOCK` the finish row releases every L1 lock; loaded objects stay
resident and evictable. Which locked cells are in the hit is the policy's
decision: under `prefix` the fold, under `full` every locked cell, under
`whole_chunk` the columns locked in every row.

**Errors.** Any exception while advancing a request aborts it
(`_abort_request`): the three maps are walked to return L2 locks, delete
staging buffers and release L1 read locks, an all-zero result is published,
and the request is retired. An adapter may write a load's staging buffers
until it reports the load or fails the query, so while other loads of the
request are in flight all of this waits, and their results are discarded as
they arrive. `stop()` releases every in-flight request without waiting.
Outstanding lookup tasks are left to complete on their own.

## Policy

`PrefetchPolicy` (`prefetch_policy.py`) is **pure**: `plan_load` sees the two
locked maps plus the L1 manager and L2 adapter descriptors and returns a
`PrefetchPlan` (`l1_planned_keys`, `l2_planned_keys`); `plan_l1_retention`
returns one flag per key loaded from a given L2 adapter into a given L1
manager. Neither raises; invalid input yields an empty plan.
A policy plans every L1 hit from L1; the controller relies on this to skip
L2 for a request the L1 hits alone serve.

- `"default"`: serve each needed cell from the lowest-indexed tier that holds
  it (L1 managers before L2 adapters); everything loaded from L2 stays in L1,
  except what a `PEER` request loads (see Admission).
- `"skip_l1"`: same plan; nothing loaded from L2 is retained. Temporary
  objects are deleted once the retrieve that requested them finishes.
- `"retain"`: deprecated alias of `"default"`; logs a warning.

`"prefix"` fetching plans the longest prefix every row can serve under its
window (`fold_unfold_grouped`). `"full"` fetching plans every found cell;
`"whole_chunk"` plans only the columns found in every row (`all_grouped`).
Both refuse sliding-window rows (empty plan, error log).

Which cells a fetching policy needs is decided only here. The controller
calls `plan_load` at three points and treats every fetching policy the same
way; its one fetching-policy check is the L2-lookup skip in step 2:

| Call | Input | What `"whole_chunk"` gets from it |
|---|---|---|
| after the lookups | L1 and L2 locks | a chunk some row misses in every tier is never reserved or read |
| after a reservation shortfall | L1 locks and the L2 locks that reserved | a chunk that lost a row is dropped, its staging buffers deleted before any L2 read |
| at finish | L1 locks only | a chunk whose load failed for one row is not a hit, and its other rows are unlocked |

Policies self-register with `register_prefetch_policy(name, cls)` and are
selected with `--l2-prefetch-policy`.

## Events

| Event | When |
|---|---|
| `L2_PREFETCH_LOOKUP_SUBMITTED` | Lookup tasks submitted (once per request that looks up L2). |
| `L2_PREFETCH_LOAD_SUBMITTED` | Load tasks submitted (once per request). |
| `L2_LOAD_TASK_SUBMITTED` / `L2_LOAD_TASK_COMPLETED` | Per adapter, per request. |
| `L2_PREFETCH_LOAD_COMPLETED` | Per adapter, as its load is admitted. |
| `L2_PREFETCH_FAILED` | `l1_oom` / `l1_contended` from the reserve step, `not_found` from admission. |

Gauges: `lmcache_mp.num_inflight_l2_loads`,
`lmcache_mp.inflight_load_memory_usage_bytes` (per adapter) and
`lmcache_mp.l2_prefetch_adapters` (by `state`: active or draining).

## Known limitations

- **The policy does not see L1 managers.** `_get_load_l1` picks the L1 a request
  loads into; `L1ManagerDescriptor` is the hook for describing managers to the
  policy.
- **Conservative multi-L1 admission.** A lookup-phase request's worst-case
  bytes are charged in full to every L1 manager with an active L2 adapter,
  because which adapter (and so which L1) serves each cell is known only after
  planning. Exact for one L1; it under-admits with several.
- **Full key list to L2.** Lookups are submitted with every key, not only the
  L1 misses, because the adapter interface carries a flat key list.
- **L2 recency skips L1-only requests.** Adapters that refresh LRU recency on
  lookup (S3, Valkey, Bigtable, HF bucket, SageMaker HyperPod) do not see a
  request L1 alone serves, so a chunk hot in L1 can age out of L2 first.
- **Write conflicts cost a redundant load.** A key that becomes resident in a
  readable L1 between the lookup and the reserve step is staged and loaded
  anyway, and admission keeps the resident copy. `l1_contended` reports a key
  resident in an affinity L1 the request may not read.
- **`NO_LOCK` can be served a temporary object.** `NO_LOCK` retains every
  key it loads, but admission of a key that landed meanwhile keeps the
  resident object as it is. If another request loaded that object as
  temporary, the cell is reported as a hit, but the object is freed when its
  last reader releases it, so a warm prefetch can leave the key out of L1. A
  `PEER` load is such a request under every policy.
- **Uniform rows.** Every key group has the same number of keys.

## Contract-anchoring tests

`tests/v1/distributed/storage_controllers/test_prefetch_controller.py`
drives the public interface with a real `DramL1Manager` and `MockL2Adapter`:

- `TestL1AndL2` — an L1 suffix extends an L2 prefix into one hit; resident
  keys are not reloaded; L1 hits outside the prefix are released.
- `TestReservationFailures` — an out-of-memory cell drops its L2 lock and the
  request replans (`"prefix"` shortens the hit, `"full"` keeps the other
  cells, `"whole_chunk"` keeps only the columns every row reserved); a key
  another writer admits after the lock pass is still served under both
  `"prefix"` and `"full"`; an L1 hit survives a racing evictor.
- `TestAbortDuringLoads` — an error on one adapter's load keeps every buffer
  reserved until the other adapters' loads end, and never waits for a load
  that already ended.
- `TestAbandonPrefetchRequest` — abandoning a finished request hands its
  read locks to the caller and drops its result; abandoning one still loading
  hands over nothing, and the request releases its locks and publishes no
  result when it finishes.
- `TestLockModeAndRetention` — `NO_LOCK` releases every L1 lock at finish and
  leaves loaded objects permanent; `"skip_l1"` deletes loaded keys after the
  retrieve, `"default"` keeps them.
- `TestSlidingWindowRows` — a windowed row keeps and loads only its trailing
  chunks; `"full"` and `"whole_chunk"` refuse windowed rows.
- `TestL1ServesWholeRequest` — a request L1 fully serves (a windowed row
  needs only its window) finishes with no L2 lookup; one where L1 misses a
  chunk, under `"prefix"` or `"full"`, still looks up L2.
- `TestRuntimeAdapters`, `TestShutdown` — draining adapters are not planned
  and detach once unreferenced; `stop()` releases what the maps record.

`tests/v1/distributed/storage_controllers/test_prefetch_prefix_retention.py`
runs on CPU with native bitmaps, a real L1 manager and LRU, and a mock L2. It
checks reusable prefixes after eviction, sparse/windowed chunk positions, and
per-L1 touch ownership, including an unselected duplicate in another L1.

`tests/v1/distributed/storage_controllers/test_prefetch_policy.py`
tests the policies black-box against their docstrings.
