# Controller state

The store and prefetch controllers keep their scheduling state, and the
choice of what each loop round runs, behind the interfaces in
`lmcache/v1/distributed/storage_controllers/controller_state.py`. Each has a
Python implementation and one in the Rust core
(`rust/core/src/controller_state.rs`, `rust/core/src/controller_loop.rs`).
This is step 5 of moving the core to native code: the state and the loop
schedule move first, and the loops stay in Python and drive them through
batch calls. The loops themselves move afterwards.

| Interface | Used by | Holds or decides |
|---|---|---|
| `StoreBudget` | store loop | bytes read-locked by in-flight L2 stores, per task deadline and shared key |
| `PrefetchQueue` | prefetch loop; `next_id`, `submit` and `sizes` from any thread | request ids, submissions, `HIGH` and `NORMAL` admission queues |
| `StoreLoop` | store loop | the watched notifiers and the `StoreStep`s of each round |
| `PrefetchLoop` | prefetch loop | the watched notifiers, the `PrefetchStep`s of each round, and each request's `PrefetchTransition` |

`--storage-controllers` (`StorageManagerConfig.controller_implementation`)
selects the implementations:

| Value | `StoreBudget`, `PrefetchQueue` | `StoreLoop`, `PrefetchLoop` |
|---|---|---|
| `python` (default) | Python | Python (`select.poll`) |
| `rust-state` | Rust | Python (`select.poll`) |
| `rust` | Rust | Rust (`poll(2)` without the GIL) |

The controllers call only the interfaces, so every mode runs the same
controller code: the policies, the L1 and L2 calls, and the events stay the
same. A Rust value without the extension fails at startup with a
`RuntimeError` instead of falling back.

## Loop rounds

```text
store loop                              prefetch loop
poll(500 ms) -> steps, completed, _     poll(500 ms) -> steps, lookups, loads
  CONTROL   adapter add/remove            CONTROL      adapter add/remove
  WRITES    new and deleted L1 keys       SUBMISSIONS  if submitted
  COMPLETE  if a store fd fired           ADVANCE      if a lookup or load fd fired
  SUBMIT    queued groups under budget      per request: next_transition
  DETACH    drained adapters                  PLAN after its last lookup
  RETRY     refused L1 deletions              FINISH after its last load
                                          ADMIT        queued requests L1 can take
                                          DETACH       drained adapters
```

Python runs each step with the existing controller methods; a step that
raises is logged and the round goes on. A round that wakes after `stop()`
runs no step. `report_status()` of each controller reports its
`implementation`.

## Contracts

- **Budget.** `record` counts a store once per task. A key that several
  stores hold counts once, at the size the first one recorded, until the last
  of them ends. Keys compare by `ObjectKey.identity`; request metadata in
  `extra_attributes` does not split them. A store ends at `finish` or once
  `expire` passes its read-lock deadline, whichever comes first; the other
  call is ignored. The controller passes deadlines from
  `time.monotonic_ns()`, all with the same TTL, so they ascend in record
  order. `record` builds the shared model, group, salt and tags once for a
  run of keys with equal values.
- **Queue.** `peek` and `pop` return the oldest `HIGH` request, else the
  oldest `NORMAL` one, among those moved by `drain_submissions`. Specs are
  returned unchanged; Rust holds them as Python references and never reads
  them, so admission (`_can_admit_new_prefetch`) stays in Python.
- **Loops.** `poll` consumes one notification from each ready notifier and
  returns the round above. An eventfd read resets its counter. A pipe read
  takes at most 4096 bytes, so a pipe that still holds bytes wakes the next
  poll instead of blocking it.

`tests/v1/distributed/rust_core_contract/test_controller_state.py` runs every
contract against each implementation, and
`test_distributed_storage_manager.py::TestStorageManagerL2Prefetch::test_prefetch_from_l2`
stores to and prefetches from a mock L2 through `StorageManager` in each mode.

## Cost

Moving the state does not make it cheaper yet. `StoreBudget.record` reads
each `ObjectKey`'s identity fields through Python attribute access to build
an owned native key, which costs more than the Python implementation's dict
update on the cached key hash. The cost goes away once the request path
hands native key batches to the controllers. The loop wait gains nothing on
its own either: `select.poll` also releases the GIL while it blocks.

## Not moved

- Admission and store-target decisions call the L1 manager and the policies,
  so they stay in Python until the loops move.
- The per-request state (memory objects, bitmaps, adapter tasks) stays in
  Python.
