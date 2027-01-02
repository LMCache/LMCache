# StorageManager prefetch interface

Design notes for the prefetch entry points of
`lmcache/v1/distributed/storage_manager.py`: `submit_prefetch_task`,
`query_prefetch_status` and `abandon_prefetch_task`.
The storage manager owns the request handle and the logging; planning, locking
and loading live in the prefetch controller (see
[`storage_controllers/prefetch_controller.md`](storage_controllers/prefetch_controller.md)).

## Why grouped keys

A hybrid model stores each chunk of a request as several objects: one per
*object group* (full attention, sliding window, recurrent state, ...) and one
per *kv rank* (tensor-parallel shard). An earlier interface flattened all of
those objects into a single `list[ObjectKey]` with an implicit layout
(`chunk -> object group -> kv rank`), and every consumer of the result bitmap
re-derived that layout to fold it.

The interface makes the grouping explicit. Every `(object group, kv rank)`
is a **row**, and the prefetch result is one bitmap per row.

```
              chunk 0   chunk 1   chunk 2  ...
row 0  g0 r0  [ key ]   [ key ]   [ key ]        <- GroupedObjectKeys(object_group_id=0)
row 1  g0 r1  [ key ]   [ key ]   [ key ]
row 2  g1 r0  [ key ]   [ key ]   [ key ]        <- GroupedObjectKeys(object_group_id=1,
row 3  g1 r1  [ key ]   [ key ]   [ key ]                       sliding_window_size=w)
```

## Public types (`lmcache/v1/distributed/api.py`)

| Type | Purpose |
|---|---|
| `GroupedObjectKeys` | One row: `keys` (chunk-ordered, `keys[i]` covers tokens `[i*chunk, (i+1)*chunk)`), `object_group_id`, `layout_desc` (L1 write-buffer layout for L2 loads), `sliding_window_size` (`-1` full attention, `w >= 1` window), `num_kv_readers` (read locks per object of the row). |
| `PrefetchTaskSpec` | `key_groups` (one `GroupedObjectKeys` per `(object group, kv rank)`, in any order; all of the same `group_size`), `fetching_policy`, `lock_mode`, and the optional completion callbacks `on_lookup_finished` and `on_prefetch_finished`. |
| `FetchingPolicy` | `"prefix"`: only the longest prefix every row can serve under its window. `"full"`: every found cell of every row; rows are independent, so gaps within a row and columns some rows miss are both allowed. `"whole_chunk"`: like `"full"`, but only columns complete across all rows, with gaps between columns allowed. `"full"` and `"whole_chunk"` refuse sliding-window rows. |
| `PrefetchLockMode` | `LOCK`: the caller reads the objects and releases them with `finish_read`. `NO_LOCK`: warm-up, nothing stays locked; loaded objects are permanent. |
| `PrefetchHandle` | Opaque; carries `prefetch_request_id` (`-1` for an already-complete empty request), `external_request_id`, `total_requested_keys`, `submit_time` and the per-row `sliding_windows`. |
| `PrefetchResult` | `hit_cells`, `l1_hit_cells`, `l2_hit_cells`: one bitmap per row, in `key_groups` order; `l1_hit_count` / `l2_hit_count` properties. `found_cells` reports availability before staging, under every fetching policy; `l1_owners` identifies the managers holding retained locks. |
| `ipc_key_to_grouped_object_keys` | Builds the rows of a request from an `IPCCacheServerKey`, the chunk hashes, the object groups to read, the per-group layouts and the registration's `AttnWindowDesc`. |

### Contract

- `submit_prefetch_task(spec, external_request_id) -> PrefetchHandle`
  makes the objects the policy retains resident in L1: L1 hits are
  read-locked (under `LOCK`) and the rest is loaded from every attached L2
  adapter, planned in one step over the union of what L1 and L2 hold. The
  spec's `allowed_l1_memory_tags` / `allowed_l2_memory_tags` restrict which
  L1 managers count as hit sources and which L2 adapters are used (see
  `memory_tags.md`). A spec that allows no L2 adapter, or one submitted with
  no L2 adapter attached, is served on the calling thread and its result is
  available when the call returns.
- `query_prefetch_status(handle) -> PrefetchResult | None` returns `None`
  while loading, otherwise the result: bit `i` of `hit_cells[k]` is set iff
  `key_groups[k].keys[i]` is resident (and read-locked under `LOCK`), split
  into `l1_hit_cells` (already in L1) and `l2_hit_cells` (loaded by this
  request; disjoint, union equals `hit_cells`). Each result is returned once.
  Callers fold `hit_cells` with `bitmap_ops.fold_unfold_grouped(rows,
  windows)`, passing each row's own `sliding_window_size`, to get the chunk
  hit count.
- There is no blocking wait. A caller that must not poll sets the spec's
  completion callbacks, each called once:
  `on_lookup_finished(found: list[Bitmap])` when the lookup phase is
  finished (one bitmap per key group, a set bit meaning the key was found),
  and `on_prefetch_finished(hits: list[Bitmap], l1_owners: dict[ObjectKey, L1ManagerId])`
  when the result can be queried (the result's `hit_cells` and `l1_owners`).
  For example, to wait with a timeout:

  ```python
  finished = threading.Event()
  handle = sm.submit_prefetch_task(
      PrefetchTaskSpec(
          key_groups=rows,
          on_prefetch_finished=lambda hits, l1_owners: finished.set(),
      )
  )
  if finished.wait(timeout):
      result = sm.query_prefetch_status(handle)
  ```

  The callbacks must not block and must not call back into the
  StorageManager in a way that waits on the prefetch controller (adding or
  removing an L2 adapter, closing). A caller should not assume which thread
  runs a callback. No callback is called once `abandon_prefetch_task` has
  returned. An exception a callback raises is logged and does not affect the
  request. The callbacks are not recorded in traces, since callables cannot
  be serialized: a replayed request has none.
- `abandon_prefetch_task(handle) -> None` gives up a task whose status nobody
  will query. The caller owes nothing for it afterwards: every L1 read lock
  and L2 lock the task holds, or still takes while it settles, is released,
  its result is never returned, and no read is reported (no `SM_READ_FINISHED`,
  since nothing was read). Why the StorageManager releases instead of the
  caller: the caller would need each row's `num_kv_readers` to release the
  right count, and a release through `finish_read` would count as a read in
  the reuse metrics.

  | Task state when abandoned | Who releases, and when |
  |---|---|
  | lookup or load in flight | the prefetch controller, when the task finishes: no result is stored and every lock it took is returned |
  | finished, result not queried | the StorageManager, in the call: each hit key gives back its row's `num_kv_readers` read locks on the L1 manager that holds it |
  | result already queried | nobody: the locks belong to the caller, who releases them with `finish_read` |
  | unknown handle, or abandoned before | nothing happens |

  A finished task older than its L1 manager's read-lock TTL releases nothing:
  that lock has expired or been extended by other readers, and releasing it
  could take a later reader's lock. The controller's owner map carries no
  lock count, so the handle of a `LOCK` task carries the task's key rows in a
  private field, which only the StorageManager reads. The rows live as long
  as the caller's handle, and the StorageManager keeps no per-task state.
- Validation happens in `PrefetchTaskSpec.__post_init__` and raises
  `ValueError`: empty `key_groups`, key groups of different sizes, and an
  unknown `fetching_policy`. `GroupedObjectKeys.__post_init__` rejects an
  invalid `sliding_window_size` and `num_kv_readers < 1`.

### Callers

| Caller | Rows | Policy / lock |
|---|---|---|
| `multiprocess/modules/lookup.py` (engine lookup) | every registered object group x every kv rank, via `ipc_key_to_grouped_object_keys` | `"prefix"`, `LOCK` |
| blend prefix leg (`modules/blend/lookup.py`) | the leg's read groups (attention + recurrent) x ranks | `"prefix"`, `LOCK` |
| blend sparse leg | the blend read groups (attention + aux) x ranks over the de-duplicated matched chunk hashes | `"whole_chunk"`, `LOCK` |
| P2P receiver (`modules/p2p_controller.py`) | **one row per (object group, kv rank)**, rebuilt from the peer's keys in request order, matching the requester's rows whether a group is TP-replicated (one kv rank) or stored per rank. The peer only asks "are these resident"; it carries no chunk layout. If the rows receive different numbers of keys, or a group has no layout, the lookup logs an error and reports every key as a miss. | `"full"`, `LOCK`, `allowed_l1_memory_tags={(DRAM, LOCAL)}`, `allowed_l2_memory_tags=frozenset()` |
| warm prefetch (`warm_prefetch.py`, `cache_control/prefetch_service.py`) | every registered object group x every kv rank, via `ipc_key_to_grouped_object_keys` -- the same rows as engine lookup; chunks named by key get the same rows with no sliding window, since they need not be a contiguous prefix | `"full"`, `NO_LOCK` |

### Fold

`bitmap_ops.fold_grouped`, `unfold_grouped` and `fold_unfold_grouped`
(`csrc/lmcache_native/fold.cpp`) take a list of row bitmaps paired 1:1 with a
list of window sizes and return the model-wide hit length and the per-row
retain masks; no ordering of the rows is assumed. The controller folds the
same way at finish, so a caller's fold of `hit_cells` reproduces the
controller's decision.

## Tests

- `tests/v1/distributed/test_distributed_storage_manager.py`: single-row and
  two-group (full attention + sliding window) prefetches through the public
  interface, `"full"` gap retention, `"full"` versus `"whole_chunk"` on groups
  holding different chunks, `NO_LOCK`, and `abandon_prefetch_task` in
  every task state (lookup, load, finished, queried, unknown, twice),
  releasing each row's reader count, leaving locks past the read-lock TTL,
  and publishing no `SM_READ_FINISHED`.
- `tests/v1/distributed/test_object_key_parallel.py`: one row per kv rank,
  folded with `fold_unfold_grouped`.
- `tests/v1/distributed/bitmap_ops/test_bitmap_ops.py`: grouped kernels
  against the flat kernels on random presence.
- `tests/v1/multiprocess/modules/test_query_lookup_hits.py`,
  `test_p2p_controller.py`, `tests/v1/multiprocess/test_warm_prefetch.py`,
  blend tests: the rows each caller submits.
- `tests/v1/mp_observability/trace/test_codecs.py`: trace round-trips of the
  request types and of `PrefetchHandle.sliding_windows`.

## Write placement and object ownership

The CLI configures one or more L1 managers; `StorageManager.__init__` builds
them with `create_l1_managers(config.l1_manager_configs)` and owns their
lifetime. The manager objects do not leave `lmcache/v1/distributed/`: the
controllers and policies of this package receive them at construction, and
code outside the package reads one read-only description instead,
`describe_l1_memory()`:

```python
described = storage_manager.describe_l1_memory()
# {L1ManagerId(0): L1MemoryInfo(memory_tags=MemoryTags(DRAM, LOCAL),
#                               memory_desc=L1MemoryDesc(ptr=..., size=...),
#                               read_ttl_seconds=300),
#  L1ManagerId(1): L1MemoryInfo(memory_tags=MemoryTags(GDS, LOCAL),
#                               memory_desc=None, read_ttl_seconds=300)}
```

It answers the one question callers outside the package have about L1:
which L1 memories exist, under which owner id, with which memory tags,
registerable buffer and read-lock lifetime. That covers the DMA contexts
(tags by owner id), the P2P controller (the buffer and read TTL of the one
`(DRAM, LOCAL)` L1) and the cache-control delete (the set of L1 tags). The
read TTL is per L1 because an `--l1-manager` entry can override
`--l1-read-ttl-seconds`. Entries are in placement order and
keyed by the owner id that `reserve_write`, `PrefetchResult.l1_owners` and
`MemoryObj.get_l1_manager()` report. L1s are never added or removed at
runtime (`add_l1_devdax_device` grows the existing Device-DAX L1), so the
ids, tags and read TTLs do not change and callers may keep them; `memory_desc` is read
at call time, and the `stable_registration_size` of a lazily growing L1 can
be larger on a later call. Reporting and memory checks include every
configured manager, a shadow L1 of borrowed views among them
(`l1_manager/l1-manager-types.md`, "Shadow L1").

`reserve_write(keys, layout)` asks the configured `WritePolicy`
(`StorageManagerConfig.write_policy`, default `"default"`; there is no CLI
flag yet) for a mapping `l1_manager_id -> keys`, validates it (registered
ids, every key placed exactly once) before touching any L1, and reserves each
group in its selected manager. It returns two dicts with the same keys: the
reserved objects and the L1 manager that holds each reservation. A key its L1
cannot allocate is omitted from both: there is no overflow to another L1.
`reserve_write(keys, layout, allowed_l1_memory_tags={...})` offers the policy only
the L1 managers whose memory tags are in the set, still in placement order, and
rejects an answer that names another one. A caller uses it when the objects
must live in a particular kind of memory: the P2P controller restricts peer
writes to the local DRAM L1 that is registered with the transfer channel,
because that is the memory peers write into. With no allowed L1 the keys are
not reserved, like keys an L1 cannot allocate. `None` (the default) offers
every L1 manager.

`reserve_write`, `finish_write` and `abort_write` take a `writer_tag`, and a
reservation is completed with the tag it was made with. Writers with one tag
exclude each other from a key. Writers with different tags can reserve the same
key at once, each with its own buffer, and completing one never touches the
other's: the first commit admits the key and the later one drops its copy.
Engine stores use the default tag. The P2P controller passes `"p2p"`, because a
peer's commit can arrive after its reservation expired and must not act on a
local store that reserved the key since.

The default policy sends every
key to the first L1 in placement order, except unfull-chunk keys
(`is_unfull_chunk`), which go to the unfull-chunk L1 (tag `_unfull_chunks`).
`StorageManagerConfig` appends that L1 to `l1_manager_configs` when
`--unfull-chunk-l1-size-gb` is above 0; see
[../multiprocess/unfull_chunk.md](../multiprocess/unfull_chunk.md). See
`l1_manager/l1-manager-types.md` for the policy registry.

`BaseL1Manager.reserve_write` stamps each new object with its process-local
`l1_manager_id`, including direct and prefetch reservations. The id has the
type `L1ManagerId` (a `NewType` over `int`, imported from
`lmcache/v1/distributed/api.py`):
an L1 manager creates it at construction, and callers only compare it, use it
as a dict key and pass it back. It is never persisted or sent to another
process.
`MemoryObj` starts unowned, rejects a different live owner, and resets
ownership when an allocator reuses an object for a new lifetime. The tag is not
a writer tag, key field, or serialized `MemoryObjMetadata` field. The manager
registry is O(managers); there is no second object-to-owner table.

```text
reserve_write(keys, layout) -> ({key: MemoryObj}, l1_owners {key: l1_manager_id})
                |
                v
   GPU copy completes on stream; the callback (kind "finish_write")
   carries the owners dict as its msgpack payload, never a MemoryObj
                |
                v
   finish_write(keys, l1_owners)  -> groups the keys by owner
                                  -> each L1's finish_write(keys, tag)
```

`finish_write(keys, l1_owners)` takes the owners the way
`finish_read` does, but requires them: every caller holds the
owners `reserve_write` returned with the objects, so there is no owner-less
completion. `reserve_write` takes them from the policy's placement, so
completion never re-runs the policy, callers never derive owners from the
objects, and the storage manager keeps no per-key state. A key whose owner is
missing or unregistered raises `ValueError`. The stream callbacks in
`lmcache_driven_transfer` and `qstore`
submit kind `"finish_write"` with the owners dict; the shared-memory store
path keeps the same dict in its pending-write table. Existing staging and
stream ordering retain allocations. The owner tag is neither a lifetime pin
nor a write generation and adds no stale-callback or crash-recovery guarantee.

The LMCache-driven store records the owners of each reservation before its
copy, inside its failure boundary. A copy failure skips admission and reports
`MP_STORE_END` with zero stored objects. The stream queues `abort_write` for
the reservations, releasing them only after queued GPU writes drain.

Reads are released with `finish_read(keys, l1_owners=...)`, where
`l1_owners` is the prefetch result's owner map (None when a single L1 serves
every key). The retrieve paths in `lmcache_driven_transfer`, `qstore` and the
blend retrieve take, when the retrieve starts, the owner of each key it will
release and queue kind `"finish_read"` with that `{key: l1_manager_id}` map
behind the device copies. On a single L1 every key maps to that L1. The
callback then releases each key in the L1 where the prefetch locked it, even if
another L1 has gained a copy of the same key in the meantime:

```python
retained = [...]                                   # keys the prefetch read-locked
owners = ctx.get_read_owners(request_id)           # None on a single L1
if owners is None:
    # Read once per module: the ids never change.
    (only_l1,) = storage_manager.describe_l1_memory()
    release = dict.fromkeys(retained, only_l1)
else:
    release = {k: owners[k] for k in retained}
submit_callback_to_stream(stream, "finish_read", release)
# later, on the dispatcher thread:
storage_manager.finish_read(list(release), l1_owners=release)
```

When tracing is enabled, `finish_write` and `finish_read` redact
`l1_owners`, so process-local owner ids never reach
the trace. The replay dispatcher keeps the owners of its own `reserve_write`
replays in `ReplayContext.write_owners`, by writer tag and key, and hands them to the matching
`finish_write`; reads replay without owners, which fan out. A trace therefore
replays against a fresh manager and against a multi-L1 target alike.

`test_multi_l1.py`, `test_write_policy.py`, `test_l1_owner.py`, and
`test_l1_owner_completion.py` cover placement, invalid policy answers,
owner-grouped completion, independent same-key copies, recycled
ownership, and serialized completion.

## Deleting keys

`delete_keys(keys, *, l1_memory_tags, l2_memory_tags, force=False)` is the one
delete entry point, for external controllers (the MP coordinator, the HTTP
cache-control service). Each tier is selected by memory tags (see
[`memory_tags.md`](memory_tags.md), "Delete targeting"); `None` or an empty set
selects nothing on that tier, and both arguments are required so a caller
always states both tiers.

```
delete_keys(keys, l1_memory_tags, l2_memory_tags, force)
  -> each L1 manager whose tags are selected: delete(keys, force)   (in the call)
  -> each L2 adapter whose tags are selected: delete(keys)          (submitted)
```

The call is thread-safe and synchronous. The L1 delete happens in the call;
`force` has the meaning it has on the L1 manager's `delete` (it also deletes
read-locked keys and keys with a live write reservation) and does not apply to
L2. The L2 delete is handed to the adapters and its completion is not tracked.
An adapter whose `delete` raises is logged and skipped, so one failing backend
does not stop the delete on the others or undo the L1 delete.
Nothing is returned: what was deleted is reported only by the events the
managers and adapters already publish (`L1_KEYS_EVICTED`, `L2_KEYS_DELETED`,
and the L1 / L2 listeners), so there is one source of truth for deletions.

A write that reserved objects and did not fill them is not a delete: release
it with `abort_write(keys, l1_owners)`, which discards the reservations without
admitting them. The inline engine-driven store does this for the reserved keys
whose chunk was missing or mis-shaped.

`test_storage_manager_delete_keys.py` covers the tier selection and `force`;
`test_multi_l1.py` covers selection among several L1 managers.

Prefill write pins live on the L1 object state as pending read-lock units. A
marked store admits an object and takes its read lock together, recording the
lock units as pending pins. A decode lookup's `reserve_read` hands up to
`read_locks` pending units over to the lookup instead of adding new locks;
the read lock is refreshed either way. `NO_LOCK` warm prefetch and L2 offload
reads keep the pins and only add their own temporary lock. A lapsed read lock
drops the pending count with it. Because the pin belongs to the object state,
eviction, delete and clear remove it together with the object, and a
non-forced clear or delete keeps a pinned key while its read lock is still
active.

## Configured peer L1 serving

`StorageManagerConfig.l1_manager_configs` lists tagged DRAM, Device-DAX, GDS
or shadow configurations; `create_l1_manager` turns each into a
`DramL1Manager`, `DevDaxL1Manager`, `GdsL1Manager` or `ShadowL1Manager`. The
legacy singular config aliases the first entry, which a shadow cannot be. Each
manager owns its allocator, eviction controller, and store controller (a
shadow's are inert). Initialization rolls back already-created managers,
adapters, and controllers on failure.

L2 affinity is resolved from memory tags (see `memory_tags.md`): each adapter's
config lists the L1 memory tags it wants, most preferred first, and
`resolve_l1_affinity` picks the first L1 in placement order that has the most
preferred matching tags. Stores and serde use that L1, and prefetch reloads
allocate there. There is no pluggable affinity policy. An adapter that no L1
matches, such as a host-buffer adapter in a GDS-only server, is rejected, and
so is a borrower without a configured shadow L1 of its segment. Runtime
adapter attachment updates the controller's mapping on its own loop thread;
removal drops it after draining. A borrower whose views are still held
refuses to close, and `delete_l2_adapter` keeps it for a retry as for any
failed close.

Prefetch uses synchronous L1 calls and the existing per-manager lock maps. Its
policy discards redundant copies and returns `PrefetchResult.l1_owners` for retained
keys. Each session keeps its own owner map. `unsafe_read` and
`finish_read` take that map as `l1_owners`;
with it, each key goes exactly to its owner. Without it a single L1 serves
every key, as before. With several L1s the storage manager probes them in
placement order with `unsafe_read` and the first L1 holding the key
read-locked serves or releases it, logging a warning on every such call
(`unsafe_read` rather than `finish_read`, because an L1 without the key
answers `unsafe_read` silently). That release is correct only while a key is
read-locked in at most one L1, which holds today because the prefetch policy
keeps one copy per cell and releases the others; engine lookups and retrieves
always pass owners under multi-L1 (`engine_context.get_read_owners`), so the
probe never runs on the hot path. Stream callbacks carry owner/key groups
captured before enqueue. A failed peer lookup releases earlier reservations,
and a failed GPU retrieve releases all retained groups after already-enqueued
work finishes.

GDS slab context lifetime belongs to its L1. GPU buffers register after L1
construction, transfers resolve the slab by object owner, and shutdown drains
GPU work before freeing the slab. One active GDS slab per process remains a hard
limit because native stream registration is shared. Device-DAX peers own disjoint
mappings; `create_l1_managers` rejects duplicate device ownership.

Status exposes manager and controller dictionaries keyed by tag. Capacity is
summed by physical backing medium (`backend_type`, as
`l1_capacity_bytes_by_backend`), while usage is the sum of allocator usage.
Prometheus gauges distinguish managers by `l1_tag` and `backend`; L1 operation
counters and optional lifecycle histograms include `l1_tag`. Lifecycle sampling
tracks `(tag, key)` so one copy's eviction cannot end another copy's lifetime.
Single-L1 status aliases remain. P2P startup still requires a single DRAM L1
(`l1_exposes_single_memory_region`); the P2P controller finds it as the
`(DRAM, LOCAL)` entry of `describe_l1_memory()`, registers its `memory_desc`
with the transfer channel, bounds peer reads by its `read_ttl_seconds`, and
passes its id as the L1 owner of the keys its lookups read and unlock. The
`/reconfigure/dax/l1/*` routes act on the one `(CXL, LOCAL)` L1
(`_devdax_l1()`), answering `409` when there is none or more than one.
