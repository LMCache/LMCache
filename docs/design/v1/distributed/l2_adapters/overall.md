# L2 Store and Prefetch Controller Design

This document describes how the StoreController and PrefetchController interact
with L2 adapters, the invariants they maintain, and the assumptions they rely on.
It is intended for developers implementing new L2 adapters or modifying the
controller logic.

## Architecture Overview

```
                    ┌────────────────────────┐
                    │    StorageManager       │
                    │  submit_prefetch_task   │
                    │  query_prefetch_status  │
                    │  reserve/finish_write   │
                    └────┬──────────┬─────────┘
                         │          │
              ┌──────────┘          └──────────┐
              ▼                                ▼
   ┌────────────────────┐           ┌────────────────────┐
   │  StoreController   │           │ PrefetchController  │
   │  (background thread)│          │  (background thread) │
   │                    │           │                     │
   │  L1 write done     │           │  external submit    │
   │   → store to L2    │           │   → lookup L2       │
   │   → release locks  │           │   → plan + load     │
   └────┬───────────────┘           │   → read-lock L1    │
        │                           └──────┬──────────────┘
        │                                  │
        ▼                                  ▼
   ┌─────────────────────────────────────────────┐
   │           L2AdapterInterface(s)             │
   │   store / lookup_and_lock / load / unlock   │
   │                                             │
   │  Each adapter has 3 distinct event fds:     │
   │   store_efd, lookup_efd, load_efd           │
   └─────────────────────────────────────────────┘
```

Both controllers run a single background thread each, using `select.poll()`
on eventfds for event-driven I/O. They share the same set of L2 adapter
instances (thread-safe by contract) but use different eventfds.

## L2 Adapter Interface

`L2AdapterInterface` (`l2_adapters/base.py`) provides the non-blocking I/O
primitives that both controllers call. All operations follow a
**submit → poll eventfd → query result** pattern.

### Event Fds

Each adapter exposes **three distinct** eventfds:

| Method                         | Used by            | Signaled when                |
|--------------------------------|--------------------|------------------------------|
| `get_store_event_fd()`         | StoreController    | A store task completes       |
| `get_lookup_and_lock_event_fd()` | PrefetchController | A lookup task completes    |
| `get_load_event_fd()`          | PrefetchController | A load task completes        |

**Critical invariant:** All event fds across all adapters must be globally
unique. The controllers build `fd → adapter_index` maps; duplicate fds would
silently misroute events.

### Store Operations

```
submit_store_task(keys, objects) -> L2TaskId
pop_completed_store_tasks() -> dict[L2TaskId, L2StoreResult]
```

- **Caller provides buffers:** The `objects` list contains `MemoryObj` references
  managed by the caller (StoreController holds L1 read locks on them).
- **Coarse-grained errors:** A store task either fully succeeds or fully fails.
  The completion dict maps each task id to an `L2StoreResult`
  (`lmcache.v1.distributed.internal_api.L2StoreResult`) that encodes both
  the success flag and the bytes actually transferred. Use
  `result.is_successful()` to check the outcome and
  `result.bytes_transferred()` to read the real byte count written to L2
  (always `0` on failure). Adapters that fast-path duplicate keys (e.g.
  skip the write when the key already exists in the backend) should
  report the real, non-skipped byte count here so the L2 throughput
  histogram reflects actual work — not submitted-but-skipped bytes.
- **Pop semantics:** `pop_completed_store_tasks()` drains all completed tasks.
  Each task appears exactly once.

### Lookup and Lock Operations

```
submit_lookup_and_lock_task(keys, group_layout_descs) -> L2TaskId
query_lookup_and_lock_result(task_id) -> Bitmap | None
submit_unlock(keys) -> None
```

- **Locking:** `lookup_and_lock` atomically checks which keys exist and acquires
  L2-side locks on found keys. This prevents L2 eviction between lookup and load.
- **Fine-grained results:** Returns a `Bitmap` where bit `i` is set if `keys[i]`
  was found and locked.
- **One-shot query:** `query_lookup_and_lock_result` returns `None` while pending,
  then the `Bitmap` exactly once. Subsequent calls return `None`.
- **Unlock contract:** `submit_unlock` is fire-and-forget. The adapter **must**
  guarantee eventual success (retry internally if needed). The caller will never
  retry.
- **Deprecated for callers:** the flat pair is deprecated in favour of the 2D
  pair below. The prefetch controller no longer calls it. Every adapter keeps
  implementing it, because the default 2D pair is built on it. It is frozen as
  is.

#### 2D (row-preserving) pair

```
submit_lookup_and_lock_2d_task(key_groups, skip=None) -> L2TaskId
query_lookup_and_lock_2d_result(task_id, key_groups=None) -> list[Bitmap] | None
```

A prefetch request is a list of `GroupedObjectKeys` rows, one per
`(object group, kv rank)`. The flat pair needs the rows flattened, which loses
the row structure: an adapter that needs rows (P2P forwards them to a peer)
has to rebuild them from `group_layout_descs`. The 2D pair passes the rows as
they are, and each row carries its own layout.

- **`skip` is a hint.** One bitmap per row, bit `i` for `keys[i]`. A set bit
  means the caller does not need that cell. `None` skips nothing. The adapter
  may still look up and lock a skipped cell.
- **The result is the truth.** One bitmap per submitted row, skipped cells
  included. A set bit always means the adapter holds a lock on that cell, also
  when the cell was marked in `skip`. The caller unlocks every set bit it does
  not load from, with the flat `submit_unlock(keys)`.
- **Same completion model** as the flat pair: non-blocking submit, the lookup
  event fd signals completion, and the query is one-shot.
- **Default implementation** (in `L2AdapterInterface`, not abstract): ignores
  `skip`, flattens the rows in row order, builds `group_layout_descs` from the
  rows, and calls the flat pair. It keeps no per-task state, so the query cuts
  the flat bitmap into rows using the row lengths of `key_groups`.
- **`key_groups` on the query is transitional** and will be removed. It must be
  the rows the task was submitted with. The prefetch controller always passes
  it. It exists only for the stateless default (which raises `ValueError`
  without it). An adapter that overrides the 2D pair must not rely on it.
- **Wrappers forward both methods** to the inner adapter (`SerdeL2AdapterWrapper`,
  `FaultInjectL2Adapter`). A wrapper that inherited the default would silently
  route a wrapped adapter's own 2D pair back to its flat pair.

### Load Operations

```
submit_load_task(keys, objects) -> L2TaskId
query_load_result(task_id) -> Bitmap | None
```

- **Caller provides buffers:** The `objects` list contains pre-allocated L1 write
  buffers. The adapter writes loaded data directly into these buffers.
- **Fine-grained results:** Returns a `Bitmap` where bit `i` is set if `keys[i]`
  was successfully loaded.
- **One-shot query:** Same semantics as lookup — returns the Bitmap exactly once.

### Python filesystem buffered reads

`FSL2Adapter` submits one executor job per file to open, read into the
caller-provided buffer and close it. The worker retries short reads until
the destination is full or EOF is reached. An optional `read_ahead_size`
splits the read into an initial prefix and a remainder within the same job.
Files within a load task remain sequential; separate tasks can overlap.

This avoids an event-loop round trip for each open, read and close while
keeping filesystem operations off the event-loop thread. A full destination
sets the key's result bit; missing files, short files and I/O failures remain
misses. O_DIRECT keeps its existing aligned-read and buffered-fallback path.

`close()` cancels coroutine tasks, then waits for the default executor's
workers before closing the loop and event notifiers. Cancelling an asyncio
future does not stop an already-running file read, so callers must not
release their destination buffers until this wait has finished.

### Thread Safety

The adapter must be safe for concurrent calls from the StoreController thread
and the PrefetchController thread. In practice, the store operations and
lookup/load operations use separate internal state, so this is usually
straightforward with per-operation locks or lock-free queues.

### Task ID Scope

`L2TaskId` values are only unique **within a single adapter**. When tracking
tasks across multiple adapters, use the composite key `(adapter_index, task_id)`.

### Memory Tags

```
get_memory_tags() -> MemoryTags                      # adapter instance
get_wanted_l1_memory_tags() -> tuple[MemoryTags, ...]  # adapter config
```

- **Own tags:** every adapter declares the segment and residency of the medium
  it stores bytes in. Declare `REMOTE` for anything off this host or shared
  with other hosts.
- **Wanted L1 tags:** the config lists acceptable L1 tags, most preferred
  first. The default `((DRAM, LOCAL), (CXL, LOCAL))` fits every host-buffer
  adapter; override it only for adapters that need a different L1.
- The storage manager picks the adapter's L1 from these tags before building
  the adapter. A borrowing peer adapter wants `SHADOW` first,
  which binds it to the configured shadow L1 of its segment
  (`../l1_manager/l1-manager-types.md`, "Shadow L1"). See `../memory_tags.md`
  for the rules and the scope restriction.
- Before allocating the pools, LMCache calls the unwrapped adapter config's
  `validate_l1_hugepages()` with whether any configured L1 uses hugepages.
  The default accepts either setting. An adapter that requires hugepages
  also checks the selected L1 descriptor when it is built.

## StoreController

**Purpose:** Asynchronously replicate L1 data to L2 after writes complete.

**Source:** `storage_controllers/store_controller.py`

### Lifecycle

```
StorageManager.__init__
  → StoreController(l1_manager, l2_adapters, descriptors, policy, eviction_config)
  → controller.start()        # spawns background thread
  ...
StorageManager.close()
  → controller.stop()         # joins thread, releases locks
```

### Event-Driven Loop

The StoreController's background thread polls on:

1. **StoreListener eventfd** — fired by BaseL1Manager when `finish_write()` completes.
   The listener is an `L1ManagerListener` registered with BaseL1Manager.
2. **Per-adapter store eventfds** — fired when L2 store tasks complete.

### Data Flow

```
L1 finish_write()
  │
  ▼ (BaseL1Manager listener callback, inside L1 lock — must be non-blocking)
StoreListener.on_l1_keys_write_finished(keys)
  │  appends keys + signals eventfd
  │  (on_l1_keys_deleted_by_manager records deleted keys, no signal)
  ▼
_store_loop: every round, pop written and deleted keys together;
  │  drop the deleted keys from the queue first
  ▼
_process_new_keys(keys)
  │
  ├─ 1. Group keys by shape (today: (model_name, kv_rank); L1 is a shared
  │     pool so one drain may span models/parallelism configs with different
  │     KV shapes, and each submit_store_task must see uniform (shape, dtype)).
  │
  ├─ 2. Queue the groups. Pop them oldest first while in-flight stores
  │     read-lock less than the budget (see below); the rest wait unlocked.
  │
  ├─ 3. For each popped group:
  │     StorePolicy.select_store_targets(group_keys, adapters)
  │       → dict[adapter_index, list[ObjectKey]]
  │
  ├─ 4. For each adapter target:
  │     BaseL1Manager.reserve_read(target_keys)  → get MemoryObj + read lock
  │     adapter.submit_store_task(keys, objs)
  │     Track as InFlightStoreTask
  │
  ▼ (later, for each adapter whose store_efd signaled)
_drain_l2_store_completions(signaled_adapters)
  │  adapter.pop_completed_store_tasks() → deposit L2StoreResult
  │  (success flag + bytes_transferred) on each InFlightStoreTask
  │
  ▼
_advance_request(task_key, task)  [state transition]
  │  skip if l2_store_result still None
  │
  ▼
_finalize_store(task_key, task)  [terminal execution]
  │
  ├─ 5. BaseL1Manager.finish_read(read_locked_keys)  → release read locks
  │
  ├─ 6. If success: StorePolicy.select_l1_deletions(keys, adapter) → delete
  │     from L1
  │     If failure: log warning (best-effort, no retry)
  │
  ▼
Done. Keys remain in L1 unless the policy deletes them. Queued groups are
submitted again once completions or lapsed read locks free some budget.
```

### In-Flight Budget

A store holds L1 read locks until L2 finishes writing, and eviction skips
locked keys. When L2 writes slower than L1 fills, unbounded submission would
lock all of L1 and new writes and prefetches would fail to allocate.

So stores get a budget of `trigger_watermark * (1 - eviction_ratio)` of L1's
bytes, from the L1's eviction config. One eviction round deletes
`eviction_ratio` of the keys in L1. At the watermark that is about
`trigger_watermark * eviction_ratio` of L1, and the budget is the watermark
minus that amount, so stores leave that space to eviction. With the defaults
(0.8 and 0.2) the budget is 64% of L1 and eviction needs 16%.

Before a group goes out, the controller checks how much of L1 in-flight
stores lock. If it is less than the budget, the group goes out; otherwise it
waits in the queue. A group goes out whole, so in-flight stores can end up
one group over the budget. When nothing is in flight, the next group always
goes out, even if it is bigger than the budget. The extra does not add up: no
more groups go out until in-flight stores drop below the budget again. With
`eviction_ratio = 1` the budget is 0, so stores go one group at a time. The
`noop` policy never evicts, so it has no budget.

L1 read locks lapse after `read_ttl_seconds`, and eviction can then free the
data. So a store counts against the budget only until its read locks lapse.
A store that never finishes, or whose completion is lost, cannot hold the
budget past that point.

Waiting groups hold no locks. When L1 deletes a waiting key, the controller
drops it from the queue, so it is never stored to L2 and the queue only holds
keys that are still in L1. Dropped keys count in `lmcache_mp.l1_read_failure`
(`during=l2_store`, `reason=not_found`), as they would at submit time.

### Lock Invariants

| Phase             | L1 Lock State | L2 Lock State |
|-------------------|---------------|---------------|
| Before store      | Unlocked      | N/A           |
| During store      | Read-locked   | N/A           |
| After store       | Unlocked      | N/A           |

- **Read locks during store** prevent eviction from removing L1 data while the
  adapter is reading it.
- **Always released:** `stop()` calls `_cleanup_in_flight_tasks()` which releases
  all in-flight read locks, even if tasks haven't completed, and drops the
  queued keys.

### StorePolicy

The policy decides two things:

1. **`select_store_targets(keys, adapters) → dict[int, list[ObjectKey]]`**
   Which adapters get which keys. A key can go to multiple adapters.
   `DefaultStorePolicy`: all keys → all adapters.

2. **`select_l1_deletions(keys, adapter) → list[ObjectKey]`**
   Which keys to evict from L1 after `adapter` stored them successfully.
   `DefaultStorePolicy`: never delete (empty list).

A policy is constructed with the storage manager's L1 managers, so it can
base its decisions on L1 state such as memory usage.

Policies are selected by name via `--l2-store-policy` (default: `"default"`).
New policies self-register with `register_store_policy(name, cls)` at import
time and are auto-discovered by `storage_controllers/__init__.py`. The
built-in policies, including the `p2p` policy that stores overflow objects
into P2P peers, are described in
[`storage_controllers/store_policy.md`](../storage_controllers/store_policy.md).

## PrefetchController

**Purpose:** Make the objects of a request resident in L1 ahead of a serving
request: read-lock what L1 already holds and load the rest from L2. Called by
`StorageManager.submit_prefetch_task()`.

**Source:** `storage_controllers/prefetch_controller.py`. The full design
(request grid, lock maps, invariants, per-step lock table) is in
[`../storage_controllers/prefetch_controller.md`](../storage_controllers/prefetch_controller.md);
this section covers only what an adapter implementer needs.

### Lifecycle

```
StorageManager.__init__
  → PrefetchController(l1_managers, l1_manager_descriptors,
                       l2_adapters, adapter_descriptors, policy)
  → controller.start()        # spawns background thread
  ...
StorageManager.close()
  → controller.stop()         # joins thread, releases all locks
```

Adapters can be attached and detached at runtime with `add_adapter` and
`request_remove_adapter`; a draining adapter receives no new lookups and is
detached once no in-flight request references it.

### External API (Thread-Safe)

```python
# Called from the serving thread
request_id = controller.submit_prefetch_request(spec)

# Polled by the serving thread
result = controller.query_prefetch_result(request_id)  # PrefetchResult | None
```

- `submit_prefetch_request` enqueues the request and signals the background
  thread via an eventfd. When the spec allows no L2 adapter, or none is
  attached, the request is served from L1 on the calling thread instead.
- `query_prefetch_result` returns `None` while in progress, then the result
  exactly once (pop semantics): one hit bitmap per key group, split into the
  cells L1 already held and the cells loaded from L2.
- To be notified instead of polling, set the spec's `on_lookup_finished` and
  `on_prefetch_finished` callbacks (see
  [`prefetch_controller.md`](../storage_controllers/prefetch_controller.md)).

### Event-Driven Loop

The PrefetchController's background thread polls on:

1. **Submission eventfd** — signaled by `submit_prefetch_request()`.
2. **Adapter-control eventfd** — signaled by `add_adapter` / `request_remove_adapter`.
3. **Per-adapter lookup eventfds** — signaled when lookup tasks complete.
4. **Per-adapter load eventfds** — signaled when load tasks complete.

### What the controller asks of an adapter

```
_start_lookup_phase
  ├─ submit_lookup_and_lock_2d_task(key_groups) to every
  │  non-draining adapter, with all rows of the request and no skip mask
  ▼ (lookup eventfd)
_poll_lookup_results
  ├─ query_lookup_and_lock_2d_result(task_id, key_groups) -> one found
  │  bitmap per row
  ▼ (all lookups done)
_transition_to_load_phase
  ├─ policy plans over L1 hits and every adapter's found bitmap
  ├─ submit_unlock(keys) for every locked key outside the plan
  ├─ L1 staging buffers reserved (a borrower's shadow L1 stages placeholders,
  │  no capacity check); on failure, submit_unlock for the affected keys
  │  and replan
  ├─ submit_load_task(keys, objs) per adapter in the plan; a borrower binds
  │  the placeholders to its reservations instead of copying
  ▼ (load eventfd, per adapter)
_poll_load_results
  ├─ query_load_result(task_id) -> loaded bitmap over the task's keys
  ├─ submit_unlock(keys) for every key of that adapter's plan
  ▼ (all loads done)
_finish_request
```

### L2 Lock Management

L2 locks prevent adapter-side eviction between lookup and load. They are
released in all cases — success, failure, and shutdown:

- after planning, for every key locked in lookup but not in the plan;
- after a failed L1 reservation, for the affected keys;
- after each adapter's load result is admitted, for that adapter's plan;
- on abort and on `stop()`, for everything the request still holds.

The controller never retries `submit_unlock`; the adapter must make it
eventually succeed.

### PrefetchPolicy

```python
plan_load(key_groups, l1_locked_keys, l2_locked_keys,
          l1_manager_descs, l2_adapter_descs, fetching_policy) -> PrefetchPlan
plan_l1_retention(keys, l1_manager_desc, l2_adapter_desc) -> list[bool]
```

`plan_load` sees the L1 hits and every adapter's found bitmap at once and
returns which cells to serve from which L1 manager and which to load from
which adapter; no cell is planned twice, and every planned cell is locked in
the tier it is planned from. `plan_l1_retention` decides, per key loaded from
an adapter into an L1 manager, whether it stays resident after the retrieve.

`DefaultPrefetchPolicy` (`"default"`) serves each needed cell from the
lowest-indexed tier that holds it and retains everything loaded from L2, as
the default store policy keeps stored keys. `BufferOnlyPrefetchPolicy`
(`"skip_l1"`) plans the same way and retains nothing, for buffer-only mode
with the `"skip_l1"` store policy. `"retain"` is a deprecated alias of
`"default"`.

Policies are selected by name via `--l2-prefetch-policy` (default: `"default"`).
New policies self-register with `register_prefetch_policy(name, cls)` at import
time and are auto-discovered by `storage_controllers/__init__.py`.

### In-Flight Watermark Admission

The controller admits a queued prefetch request when, in every L1 manager that
receives L2 loads, (1) the staging bytes plus the worst-case load bytes of
requests still in the lookup phase stay below `inflight_watermark` (default:
0.5, `--l2-prefetch-inflight-watermark`) of the L1 capacity, and (2) the free
bytes left after those lookup-phase requests can hold the new request's
worst-case load. Other requests wait in `_pending_queue` and start as in-flight
loads complete, so many small requests run concurrently while a few large ones
cannot overrun L1. See
[Admission](../storage_controllers/prefetch_controller.md#admission).

## Integration: StorageManager

`StorageManager` (`storage_manager.py`) is the top-level entry point that wires
everything together.

### Prefetch Flow (from the serving engine's perspective)

```python
# 1. Submit: one key row per (object group, kv rank). L1 hits and every
#    adapter's hits are planned together. See ../storage_manager.md.
finished = threading.Event()
handle = sm.submit_prefetch_task(
    PrefetchTaskSpec(
        key_groups=[GroupedObjectKeys(keys=keys, object_group_id=0, layout_desc=layout_desc)],
        on_prefetch_finished=lambda hits, l1_owners: finished.set(),
    )
)

# 2. Wait, then fetch the result (one hit bitmap per key row)
finished.wait(timeout=1.0)
result = sm.query_prefetch_status(handle)
hit_chunks, retain = fold_unfold_grouped(result.hit_cells, windows=[-1])

# 3. Read: access the prefetched data (holds read locks)
with sm.read_prefetched_results(retain[0].gather(keys)) as objs:
    # use objs ...
    pass

# 4. Release: drop read locks
sm.finish_read(retain[0].gather(keys))
```

### PrefetchHandle

```python
@dataclass(frozen=True)
class PrefetchHandle:
    prefetch_request_id: int        # -1 for an already-complete empty request
    external_request_id: str
    total_requested_keys: int
    submit_time: float              # for latency logging
    sliding_windows: tuple[int, ...]  # per key row, for folding the result
```

`query_prefetch_status` returns the controller's `PrefetchResult` once, with
the hit cells split into those L1 already held and those loaded from L2.

## Assumptions and Invariants Summary

1. **All eventfds are globally unique** across all adapters and all operation
   types. Violating this corrupts the poll-based dispatch.

2. **L2 task IDs are per-adapter, not global.** Use `(adapter_index, task_id)`
   as composite keys.

3. **Query results are one-shot.** `query_lookup_and_lock_result()`,
   `query_lookup_and_lock_2d_result()` and `query_load_result()` return a
   non-None value exactly once per task.

4. **`submit_unlock` must eventually succeed.** The controllers will never
   retry. The adapter must handle retries internally.

5. **The policy decides what is loaded.** Under `"prefix"` fetching only the
   cells of the longest prefix every key row can serve are loaded from L2;
   under `"full"` and `"whole_chunk"` every found cell is.

6. **Listener callbacks run inside BaseL1Manager's lock.** `StoreListener` must be
   non-blocking: it records written and deleted keys, signals the eventfd on
   writes, and removes deleted keys from the writes the loop hasn't popped yet.
   It must never call BaseL1Manager methods (deadlock).

7. **L1 write buffers for prefetch are staged per request.** They are
   reserved under a per-request write tag, invisible to readers until the
   load lands; the prefetch policy decides per key whether the loaded object
   is retained or deleted after the retrieve.

8. **Atomic write→read transition.** `finish_write_and_reserve_read()` prevents
   eviction between completing a prefetch write and acquiring the read lock
   for the serving engine.

9. **Both controllers release all locks on shutdown.** `stop()` always cleans
   up in-flight tasks, regardless of completion state.

10. **L2 adapters are thread-safe.** Concurrent calls from the StoreController
    thread and PrefetchController thread are expected.

## Implementing a New L2 Adapter

### Pure-Python Adapters

Implement `L2AdapterInterface` directly. See `mock_l2_adapter.py` for a
reference implementation for an in-memory adapter, or
[`raw_block.md`](raw_block.md) for a durable local-device adapter.
**No existing files need to be modified.** Create a new module
(e.g., `my_l2_adapter.py`) in the `l2_adapters/` package and self-register at
module level:

```python
# At the bottom of your module:
register_l2_adapter_type("my_type", MyL2AdapterConfig)
register_l2_adapter_factory("my_type", _create_my_l2_adapter)
```

The `__init__.py` uses `pkgutil.iter_modules()` to discover all
`*_l2_adapter.py` modules automatically, but imports them **lazily** — a
module (and its third-party dependencies) is only loaded when the
corresponding adapter type is actually requested at runtime.

### Persist / Recover (Optional)

Adapters that support persisting cached data across restarts use
`PersistConfig` (parsed from the JSON key `"persist_enabled"`, defaulting
to ``True``). Lookup always checks secondary storage on miss. There is
no dedicated interface method — adapters integrate persist into their
existing `close()` (to keep data on disk) path. See
`nixl_store_dynamic_l2_adapter.py` for a reference implementation and
[`nixl_store.md`](nixl_store.md) for design details.

### Native (C++/Rust) Storage Backends

For high-performance backends written in C++ or Rust, use the shared native
connector framework. A single C++ connector implementation works in **both**
non-MP mode (via `ConnectorClientBase`) and MP mode (via
`NativeConnectorL2Adapter`).

**Full guide:** [`csrc/storage_backends/README.md`](../../../../../csrc/storage_backends/README.md)

The `NativeConnectorL2Adapter` (`native_connector_l2_adapter.py`) bridges any
pybind-wrapped `IStorageConnector` to the `L2AdapterInterface`:

- Creates 3 Python eventfds from the connector's single eventfd
- Runs a background demux thread that routes completions by operation type
- Handles `ObjectKey` serialization and `MemoryObj` buffer extraction
- Implements client-side locking (refcount dict) for remote backends

**Reference implementation:** The Redis (RESP) connector in
`csrc/storage_backends/redis/` demonstrates all 5 steps of the integration
guide.

## Implementing a New Store or Prefetch Policy

Both store and prefetch policies use a name-based registry with automatic
module discovery. **To add a new policy, create a single file in
`storage_controllers/` — no changes to any existing file are needed.**

### Store Policy

1. Create a new file (e.g., `storage_controllers/store_policy_tiered.py`).
2. Subclass `StorePolicy` and implement `select_store_targets()` and
   `select_l1_deletions()`.
3. Call `register_store_policy("tiered", TieredStorePolicy)` at module level.

```python
from lmcache.v1.distributed.storage_controllers.store_policy import (
    StorePolicy,
    register_store_policy,
)
from lmcache.v1.distributed.storage_controllers.utils import L2AdapterDescriptor
from lmcache.v1.distributed.api import ObjectKey


class TieredStorePolicy(StorePolicy):
    # The inherited constructor keeps the L1 managers in self._l1_managers.

    def select_store_targets(self, keys, adapters):
        # custom logic ...
        ...

    def select_l1_deletions(self, keys, adapter):
        return []


register_store_policy("tiered", TieredStorePolicy)
```

The policy is now available via `--l2-store-policy tiered`. A policy that
defines its own `__init__` takes the list of L1 managers and passes it to
`super().__init__()`.

### Prefetch Policy

Same pattern: subclass `PrefetchPolicy`, implement `plan_load()` and
`plan_l1_retention()`, and call `register_prefetch_policy("name", cls)`.

### How Discovery Works

`storage_controllers/__init__.py` uses `pkgutil.iter_modules()` to import
every module in the package at import time. When your module is imported,
the `register_*_policy()` call at module level adds it to the registry.
The `--l2-store-policy` and `--l2-prefetch-policy` CLI arguments use the
registry to populate their `choices` list.
