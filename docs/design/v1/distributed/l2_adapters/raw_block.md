# Raw Block L2 Adapter Design

This document describes the built-in `raw_block` L2 adapter for LMCache MP
mode. It covers the adapter shape, the shared raw-block core, and the recovery
model.

## Overview

`raw_block` is a persistent MP L2 adapter backed by a raw block device or a
dedicated file. It is designed to keep the MP request flow unchanged while
reusing the existing raw-block on-device metadata format and the low-level Rust
raw-device I/O path.

```text
StoreController / PrefetchController
                |
                v
        RawBlockL2Adapter
                |
                v
          RawBlockCore
       (index, locks, slots, checkpoints)
                |
                v
          RawBlockIO engine
         (posix / io_uring)
                |
                v
          lmcache_rust_raw_block_io
       (pwrite_from_buffer / pread_into)
                |
                v
         raw block device / file
```

## Goals

- Support LMCache MP mode using raw block storage as an L2 cache.
- Reuse the same durable metadata and checkpoint model as the existing
  non-MP raw-block backend.
- Reuse the existing Rust raw-device I/O layer.
- Preserve restart recovery semantics.
- Keep the MP controller flow unchanged: store, lookup-and-lock, load, unlock.

## FDP Placement Base

The MP `raw_block` adapter supports NVMe Flexible Data Placement (FDP) status
discovery when `io_engine="io_uring"` and `use_uring_cmd=true`. At startup, it
queries FDP reclaim unit handle status from the device and reports the
discovered mapping. Startup fails if the query fails or the device reports no
placement identifiers.

FDP plumbing is split by layer: `RawBlockL2Adapter` discovers and registers
non-zero placement identifiers, while `RawBlockCore` enforces that explicit
identifier 0 is never used. `fdp_placement_ids` is the KV data placement pool:
explicit data identifiers are rejected if they overlap with
`meta_checkpoint_placement_id` or are not reported by the device. If
`fdp_placement_ids` is omitted, the adapter registers all device-reported
non-zero identifiers except the metadata checkpoint identifier.

The adapter maps KV data writes onto FDP placement identifiers with a
cache-salt prefix policy. It derives a case-insensitive bucket from the part of
`ObjectKey.cache_salt` before `:` only when the separator is present, assigns
buckets to placement identifiers in first-seen order, and reuses the same
identifier for later writes in that bucket. Values without `:` or with an empty
prefix omit the directive; `rag:` is a valid opt-in to the `rag` bucket. The
mapping is availability-first: if the number of buckets exceeds the number of
registered data placement identifiers, extra buckets fall back to no directive
and the adapter emits one warning. Status reporting tracks a fallback count and
a bounded bucket sample rather than retaining all fallback bucket names. Empty
`cache_salt` values also omit the directive. The mapping is process-local and
may change after restart; read correctness is unaffected because `cache_salt` is
part of the object key rather than the read path's FDP directive. Metadata
checkpoint writes can use an explicit configured placement identifier while
defaulting to no directive when unset. User-facing FDP configuration rules live in
`docs/source/mp/l2_storage/raw_block.rst`; low-level NVMe command encoding
details live in `rust/raw_block/README.md`.

When `pid_affinity` slot reuse is enabled, `RawBlockCore` tracks each free
slot's latest placement identifier in memory and prefers a matching slot during
reuse. If no matching slot is available, it falls back to another free slot or
allocates a new slot.

Slot affinity is not checkpointed because FDP placement assignments are
process-local. After recovery, free slots have no recorded affinity until they
are reused.

## Key Design Choice

The implementation is split into:

- `RawBlockCore` in `lmcache/v1/distributed/l2_adapters/raw_block/`
- `RawBlockL2Adapter` in `lmcache/v1/distributed/l2_adapters/`
- `RustRawBlockBackend` as the legacy non-MP wrapper

`RawBlockCore` owns the durable state and orchestrates I/O through a pluggable
`RawBlockIO` engine:

- raw device open/close
- in-memory key index
- free-slot tracking
- lock refcounts used by MP lookup/load/unlock
- metadata checkpointing and recovery

The low-level "direct reads and writes through the Rust binding" responsibility
lives in the `RawBlockIO` engine so storage and transfer behavior stays behind a
single interface. `PosixBlockIO` implements synchronous `pread`/`pwrite` for
`io_engine="posix"`; `IoUringBlockIO` implements batched io_uring reads/writes for
`io_engine="io_uring"`, including optional NVMe raw-command (`use_uring_cmd`)
passthrough. `RawBlockCore` holds one `RawBlockIO` instance and leases buffers
through its `lease_buffer` / `lease_buffers` context managers, so callers never
touch the engine's buffer primitives directly. This keeps the durable-state logic
in one place while letting the I/O strategy be swapped without touching the core.

This avoids maintaining separate raw-block implementations for MP and non-MP
mode.

## Adapter Contract

`RawBlockL2Adapter` implements `L2AdapterInterface` directly. It exposes:

- three distinct eventfds: store, lookup, load
- non-blocking task submission APIs
- worker-thread execution for blocking raw-device operations
- result maps keyed by adapter-local task id
- listener notifications for stored, accessed, and deleted keys

The adapter uses caller-provided `MemoryObj` buffers for load operations. It
does not allocate destination buffers on the load path.

## Worker Failure and Task Completion

Recoverable io_uring submission errors (`EAGAIN`, `EINTR`, and `EBUSY`) retry
after completion progress or exponential backoff from 1 to 100 ms. Permanent
errors, or 30 seconds without submission or completion progress, stop new
native I/O admission. `RawBlockCore.report_status()` then reports
`is_healthy=False` and the terminal reason in `worker_error`. An ordinary
per-request I/O error does not mark the worker as failed. On a confirmed NVMe
unrecovered payload read, the core quarantines the physical slot until close,
invalidates its owner and keeps successful sibling keys in the load bitmap.
The prefetch controller combines available tiers and applies the request’s
fetching policy. A full-attention prefix ends at the first missing chunk.

An open adapter reports a known worker failure through its task results, not
through a synchronous exception from `submit_*`. It allocates a task ID and
passes an already-failed future to the existing completion callback without
queuing work in the thread pool:

- lookup and load complete with all-zero bitmaps of the submitted key count;
- store completes with `L2StoreResult(False, 0)` without writing data;
- each completion decrements its in-flight counter, publishes the result, and
  signals the corresponding eventfd. Results are consumed once.

This lets the controllers release failed-load buffers and lookup/store locks
through their normal completion paths. Existing L1 and healthy-adapter hits
remain usable; missing data can be recomputed by the serving engine. Unlocks
remain available after worker failure. Invalid arguments and submissions after
adapter close still raise. The legacy non-MP backend skips new stores after a
known worker failure without retaining objects or raising to its caller.

I/O already accepted by the kernel keeps its buffers until terminal completion
or cancellation completion; a worker error alone must not complete those
tasks. Close and destructor cleanup release the GIL while draining and joining
the worker. Cleanup can still wait indefinitely for uncancellable I/O: the
submission retry budget is not a shutdown timeout.

## Locking Model

LMCache MP already uses L1 locks for CPU-memory object lifetime. `raw_block`
adds a separate L2-side lock refcount so a looked-up key cannot be deleted
between `lookup_and_lock` and `load`.

Rules:

- `exists_many(..., lock=True)` increments the refcount for hits
- `unlock_many(keys)` decrements and floors at zero
- `delete(keys)` skips locked entries

## Persistence and Recovery

`RawBlockCore` keeps the existing metadata checkpoint model:

- metadata region reserved on the same device
- periodic checkpointing
- optional checkpoint load on startup
- optional verification on load
- recovery by loading the latest durable checkpoint and rebuilding the in-memory
  index
- header recovery dispatches by the engine's `max_batch_size`. Engines with
  `max_batch_size == 1` (such as posix) validate per-slot headers with an
  internal pool of 8 reader threads, while engines with `max_batch_size > 1`
  (such as io_uring including `io_uring_cmd`) read the same headers through the
  shared batched path in `max_batch_size`-sized chunks.

The on-device format is intentionally unchanged by the MP adapter work.

Recovered keys are exposed to the shared L2 eviction policy on adapter startup,
so reclaimed slots come from global L2 eviction or explicit `delete()` calls.

## Slot Size Classes

Opt-in (`slot_size_classes_enabled`, default false; off runs the code paths
above unchanged). Object sizes are unknown until engines register, and without
size classes `slot_bytes` must cover the largest of them from the start. With
size classes a slot is a fixed *segment* of `slot_bytes`, 256 MiB when omitted:
it only bounds the largest object (an object fits when
`header_bytes + round_up(payload_len, block_align) <= slot_bytes`), so models
registered later, with other or larger sizes that fit, are stored without a
restart. On the MP path
the sizes reaching raw-block are a small fixed set, so exact-size classes
inside segments let several sizes share one device without a general
allocator. Larger segments pack worse (a partly filled segment takes one size
only), so raise `slot_bytes` only for objects above the default; devices with
few segments gain less. Keeping a device's existing `slot_bytes` keeps its
cache on upgrade; any other value, including the default, is a geometry change
that needs the metadata region cleared first.

- **Layout.** Stride `s = header_bytes + round_up(payload_len, block_align)`.
  A slot in use is a *segment* of one class holding `k = slot_bytes // s`
  sub-slots at `slot_offset + j * s`. Every stride with `k = 1` shares one
  *whole-slot* class, so large objects reuse slots exactly as before. The
  checkpoint format is unchanged: entries already carry `offset` and `size`.
- **Allocation.** A free sub-slot of the class in a segment of the request's
  cache salt (with FDP slot affinity the most recent one last written with the
  request's placement id, else the most recent); else a whole slot from the
  existing allocator; else the most recent open segment in the first other
  salt's pool of the class; else the store fails. Deletes and failed or cancelled stores free one sub-slot.
- **Invariant.** A slot changes class only when no selectable checkpoint copy
  lists an entry in it (whole-slot objects of different strides share one
  class and reuse slots freely). Within a class every write is a same-offset reuse,
  which is the existing layout's case, so recovery never accepts an entry whose
  bytes another class wrote. Per container the core keeps the slots named by
  its last successful checkpoint plus every attempt since (a write reported
  failed may have landed); the attempt's slots are published under the core
  lock when the snapshot is copied. Writers are serialized by a checkpoint
  lock, and `close()` writes the final checkpoint and closes the device while
  holding it.
- **Parking.** An emptied segment named by either set is parked (still serving
  its class) and returns to the allocator after a successful checkpoint leaves
  it in neither set, i.e. two checkpoints taken after it emptied. While such a
  segment exists metadata counts as dirty. A store blocked by parked segments
  fails at once and wakes a forced checkpoint (writes even when clean, at most
  once per second, repeated while a slot that blocked a store is still parked;
  after a write error retried once per interval); waiting in the store worker
  would hold the L1 read lease across checkpoint I/O.
- **Startup.** Both copies are read; each is absent (bytes read, magic or CRC
  mismatch), valid, or unknown (I/O error after three attempts, or a valid copy
  with another magic or version). Unknown refuses to start: any repair either
  overwrites a copy that may hold the newest cache or lets writes proceed
  without knowing what it names. The sequence continues from the newest valid
  copy. Every slot a valid copy names stays gated; slots without a surviving
  entry become parked segments. Copies that disagree only at a slot base (a
  device written without size classes) make that slot whole-slot only; a
  disagreement inside a slot comes only from a corrupt copy and holds the slot.
  When nothing is loaded (`load_checkpoint_on_init=false`, or a `device_path`
  alias), named slots keep their class and never trigger forced checkpoints
  until this run has successfully written both containers (the unloaded copies
  are then gone), so an idle run writes nothing. The sub-slot cursor skips
  occupants recovered at startup.
- **Recovery checks.** Before header verification, and also with verification
  off: positive size, decodable key, slot below `next_slot`, offset on a
  sub-slot of the entry's class; a slot whose entries mix classes or share an
  offset loses all of them.
- **Checkpoint budget.** Each entry's record is prepared outside the core lock
  before reserving and charged to the budget at reservation, so the index
  never exceeds one container and a checkpoint assembles its payload from
  immutable records outside the lock. Usage reports at least `capacity *
  committed index bytes / container`; a refused record raises usage (total and
  the requesting salt when it has committed records) to the eviction watermark
  until it fits the committed index; salts without records share one global
  threshold, so the state stays bounded. The budget is checked with a bound on
  the record (largest offset and `next_slot` widths) before any allocator state
  is touched; a refusal by that bound is rechecked with the actual offset and
  `next_slot` the store would get, so a record that fits is never refused.
  Refusals caused by in-flight reservations do not evict, and a record larger
  than an empty container is refused without pressure. A rolled-back
  (uncommitted) store does not mark metadata dirty, so a load-off run with no
  successful store never supersedes the older copies.
- **Usage.** Logical bytes: the strides of committed entries, in total and
  per salt, so deleting any entry lowers usage (the eviction controller
  deletes while usage is at the watermark) and salts do not affect each other.
  Entries in retired (quarantined) segments are excluded, as is their slot
  from capacity. Logical bytes ignore free sub-slots, so they can stay below
  the watermark while no segment is free and stores of another class fail for
  good. A store refused for lack of a sub-slot or slot (not for its size)
  therefore raises usage to the eviction watermark, through the same floor as
  a refused checkpoint record, until that class has an open segment or a slot
  is free. Global eviction sees it on the total. Per-salt eviction must free
  space where it is fragmented, so the floor lands on the owner salts of the
  committed entries in the non-retired segment with the fewest owners
  (fallback placement makes segments shared by several salts common, so its
  home salt alone may never empty it; segments are kept in buckets by owner
  count, so the choice needs no scan), plus the requesting salt only when it has non-retired entries of
  the refused class; a salt's
  pressure ends with its last entry. While an unpinned emptied segment is
  parked the floor is not reported (a forced checkpoint frees that slot
  without eviction), and a refusal or a delete that parks a segment under
  pressure wakes the checkpoint thread. A record that exceeds an empty
  checkpoint copy even at the shortest offset is refused with no pressure.
  The interface carries one usage signal, so while a store is refused the
  floor also shows in `/status` and in per-salt quota numbers; physical
  occupancy is reported separately as `occupied_segment_count`, with
  `slot_refused_store_count` counting refusals. Listeners get the stride as
  the stored size.
- **Structure.** The flag selects `SizeClassRawBlockCore` and
  `SizeClassRawBlockL2Adapter`, subclasses that override allocation, slot
  release on delete, checkpoint writing, startup recovery, quarantine and
  usage. The checkpoint envelope and entry encoding, per-entry metadata
  recovery, header validation and the checkpoint due check are shared
  helpers, so the flag-off device and checkpoint bytes are unchanged. A core
  whose class does not match the flag refuses to start.
- **Store path.** A blocking engine writes keys one
  at a time in request order; a batching engine writes up to 64 per
  submission. A segment hands out sub-slots from a cursor plus a bitset of
  freed ones (state O(k) bits), and rebuilds its owner map when it shrinks
  below a quarter of its peak.
- **Size check.** Engine registration checks each full-chunk object layout
  against `slot_bytes` (unfull-chunk tails are not stored to L2). For an exact layout that
  cannot fit, the adapter logs the model, object group and minimum segment size.
  When a serde size estimate exceeds the segment, it warns that fit cannot be
  confirmed. Registration can still succeed because an L2 adapter is optional.
  The first store of each stride still logs its fit using the actual size.
- **Fragmentation and checkpoint I/O.** Free sub-slots in a live segment can
  serve only its class. A different class can fail to store even when enough
  bytes are unused. After the last object is deleted, a segment named by an
  older checkpoint remains gated until both copies stop naming it. Under
  allocation pressure, forced checkpoints rewrite one full live index per
  copy. Each write transfers one aligned header block plus the serialized
  index rounded up to block alignment. Grouping multiple emptied segments in
  the same snapshots can release them together.
- **Quarantine.** A payload media error retires the slot but drops only the
  entries overlapping the failed read.
- **Downgrade.** Clearing the metadata region is required: the default
  allocator would treat a slot holding only interior entries as free.

## Configuration

The MP adapter is configured through `--l2-adapter` JSON:

```json
{
  "type": "raw_block",
  "device_path": "/dev/nvme0n1",
  "slot_bytes": 1048576,
  "capacity_bytes": 0,
  "use_odirect": true,
  "block_align": 4096,
  "header_bytes": 4096,
  "meta_total_bytes": 268435456,
  "meta_magic": "LMCIDX01",
  "meta_version": 1,
  "meta_checkpoint_interval_sec": 60,
  "meta_enable_periodic": true,
  "load_checkpoint_on_init": true,
  "meta_verify_on_load": true,
  "num_store_workers": 2,
  "num_lookup_workers": 1,
  "num_load_workers": 4,
  "slot_size_classes_enabled": false
}
```

For FDP configuration examples, see `docs/source/mp/l2_storage/raw_block.rst`.

Important validation rules:

- `block_align` must be a power of two
- `slot_bytes`, `header_bytes`, and `meta_total_bytes` must be aligned to
  `block_align`
- with `use_uring_cmd=true`, `block_align` must be a multiple of the NVMe
  namespace LBA size
- `slot_bytes >= header_bytes + 1`
- `per_tp_device_paths` is rejected in MP mode
- `load_checkpoint_on_init=false` starts with an empty in-memory index instead
  of loading the latest on-device metadata checkpoint
- with `use_odirect=true` or `use_uring_cmd=true`, MP L1 alignment must satisfy
  `l1_align_bytes >= block_align`
- with `use_odirect=true`, raw-block I/O rejects offsets and total I/O lengths
  that are not aligned to `block_align`; misaligned write buffers use an
  aligned bounce buffer
- with `io_engine="io_uring"` and `enable_zero_copy=true`, a payload that is
  not a multiple of `block_align` (for example after AES-GCM serde) is
  transferred straight from its L1 allocation when that allocation covers the
  aligned length, which the L1 alignment rule above guarantees for L1 objects.
  Writes zero the padding after the payload in place; objects without such
  padding keep the bounce buffer

## Relationship to Non-MP Mode

The legacy `RustRawBlockBackend` now acts as a thin facade over `RawBlockCore`.
It preserves non-MP behavior such as prefix-oriented contains/get semantics,
while the MP adapter uses the core's full-bitmap lookup/load API.

## References

- Implementation: `lmcache/v1/distributed/l2_adapters/raw_block_l2_adapter.py`
- Shared core: `lmcache/v1/distributed/l2_adapters/raw_block/core.py`
- I/O engine: `lmcache/v1/distributed/l2_adapters/raw_block/io_engine.py`
- User docs: `docs/source/mp/l2_storage/raw_block.rst`
- Rust device layer: `rust/raw_block/README.md`
