# Controller state

The store and prefetch controllers keep their scheduling state behind two
interfaces in `lmcache/v1/distributed/storage_controllers/controller_state.py`.
Each has a Python implementation and one in the Rust core
(`rust/core/src/controller_state.rs`). This is step 5 of moving the core to
native code: the state moves first, and the controller loops stay in Python
and drive it through batch calls.

| Interface | Used by | State |
|---|---|---|
| `StoreBudget` | store loop | bytes read-locked by in-flight L2 stores, per task deadline and shared key |
| `PrefetchQueue` | prefetch loop; `next_id`, `submit` and `sizes` from any thread | request ids, submissions, `HIGH` and `NORMAL` admission queues |

`--storage-controllers` (`StorageManagerConfig.controller_implementation`)
selects the implementation: `python` (default) or `rust-state`. The
controllers call only the interfaces, so the flag changes nothing else: the
loops, the policies, the L1 and L2 calls, and the events stay the same. With
`rust-state` and no extension, startup fails with a `RuntimeError` instead of
falling back.

## Contracts

- **Budget.** `record` counts a store once per task. A key that several
  stores hold counts once, at the size the first one recorded, until the last
  of them ends. Keys compare by `ObjectKey.identity`; request metadata in
  `extra_attributes` does not split them. A store ends at `finish` or once
  `expire` passes its read-lock deadline, whichever comes first; the other
  call is ignored. The controller passes deadlines from
  `time.monotonic_ns()`, all with the same TTL, so they ascend in record
  order. `record` converts the keys of one call in a single pass and builds
  the shared model, group, salt and tags once for a run of keys that share
  them.
- **Queue.** `peek` and `pop` return the oldest `HIGH` request, else the
  oldest `NORMAL` one, among those moved by `drain_submissions`. Specs are
  returned unchanged; Rust holds them as Python references and never reads
  them, so admission (`_can_admit_new_prefetch`) stays in Python.

`tests/v1/distributed/rust_core_contract/test_controller_state.py` runs every
contract against both implementations, and
`test_distributed_storage_manager.py::TestStorageManagerL2Prefetch::test_prefetch_from_l2`
stores to and prefetches from a mock L2 through `StorageManager` in each mode.

## Not moved

- Admission and store-target decisions call the L1 manager and the policies,
  so they stay with the loop until the loop moves.
- The loops keep waiting with `select.poll`, which already releases the GIL
  while it blocks. Moving the wait alone would save nothing; it moves with
  the loop.
- `StorePhase`, `PrefetchPhase` and the per-request state machines stay in
  Python; they hold Python objects (memory objects, bitmaps, adapter tasks)
  on every transition.
