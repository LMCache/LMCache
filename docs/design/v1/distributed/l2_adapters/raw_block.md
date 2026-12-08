# Raw Block L2 Adapter Design

This document describes the built-in `raw_block` L2 adapter for LMCache MP
mode. It covers the native connector and the recovery model.

## Overview

`raw_block` is a persistent MP L2 adapter backed by a raw block device or a
dedicated file. It is designed to keep the MP request flow unchanged while
reusing the existing raw-block on-device metadata format and the low-level Rust
raw-device I/O path.

```text
StoreController / PrefetchController
                |
                v
        NativeConnectorL2Adapter
                |
                v
          RawBlockConnector (Rust)
       (index, locks, slots, checkpoints)
                |
                v
          RawBlockDevice (Rust)
         (POSIX / io_uring)
                |
                v
         raw block device / file
```

## Goals

- Support LMCache MP mode using raw block storage as an L2 cache.
- Preserve the existing on-device metadata and checkpoint format.
- Reuse the existing Rust raw-device I/O layer.
- Preserve restart recovery semantics.
- Keep the MP controller flow unchanged: store, lookup-and-lock, load, unlock.

## FDP Placement Base

The MP `raw_block` adapter supports NVMe Flexible Data Placement (FDP) status
discovery when `io_engine="io_uring"` and `use_uring_cmd=true`. At startup, it
queries FDP reclaim unit handle status from the device and reports the
discovered mapping. Startup fails if the query fails or the device reports no
placement identifiers.

The Rust connector discovers and registers non-zero placement identifiers.
It rejects explicit data identifiers in the `fdp_placement_ids` pool if they
overlap with `meta_checkpoint_placement_id` or are not reported by the device. If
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

When `pid_affinity` slot reuse is enabled, the connector tracks each free
slot's latest placement identifier in memory and prefers a matching slot during
reuse. If no matching slot is available, it falls back to another free slot or
allocates a new slot.

Slot affinity is not checkpointed because FDP placement assignments are
process-local. After recovery, free slots have no recorded affinity until they
are reused.

## Key Design Choice

The Python factory passes `setup_config` to the Rust `RawBlockConnector` and
returns `NativeConnectorL2Adapter`. The connector owns the key index, free
slots, pins and checkpoints. It uses `RawBlockDevice` for POSIX and io_uring,
including NVMe command passthrough. The Rust key codec preserves the reversible
RawBlock key format used in version-1 checkpoints and constructs Python
`ObjectKey` instances for inventory and listener events.

## Adapter Contract

`NativeConnectorL2Adapter` exposes the standard L2 operations for RawBlock.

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
native I/O admission. The adapter's `core` status then reports
`is_healthy=False` and the terminal reason in `worker_error`. An ordinary
per-request I/O error does not mark the worker as failed. On a confirmed NVMe
unrecovered payload read, the connector quarantines the physical slot until
close, invalidates its owner and keeps successful sibling keys in the load bitmap.
The prefetch controller combines available tiers and applies the request’s
fetching policy. A full-attention prefix ends at the first missing chunk.

An open adapter reports a known worker failure through its task results, not
through a synchronous exception from `submit_*`. The connector publishes a
failed completion through its eventfd without queuing work for the device.

- lookup and load complete with all-zero bitmaps of the submitted key count;
- store completes with `L2StoreResult(False, 0)` without writing data;
- each completion decrements its in-flight counter, publishes the result, and
  signals the corresponding eventfd. Results are consumed once.

This lets the controllers release failed-load buffers and lookup/store locks
through their normal completion paths. Existing L1 and healthy-adapter hits
remain usable; missing data can be recomputed by the serving engine. Unlocks
remain available after worker failure. Invalid arguments and submissions after
adapter close still raise.

I/O already accepted by the kernel keeps its buffers until terminal completion
or cancellation completion; a worker error alone must not complete those
tasks. Close and destructor cleanup release the GIL while draining and joining
the worker. Cleanup can still wait indefinitely for uncancellable I/O: the
submission retry budget is not a shutdown timeout.

## Locking Model

LMCache MP already uses L1 locks for CPU-memory object lifetime. `raw_block`
adds a separate L2-side lock refcount so a looked-up key cannot be deleted
between `lookup_and_lock` and `load`.

Lookup increments the refcount for hits under the index lock. Unlock
decrements it, and deletion skips keys with a positive refcount.

## Persistence and Recovery

The Rust connector keeps the existing metadata checkpoint model.

- metadata region reserved on the same device
- periodic checkpointing
- optional checkpoint load on startup
- optional verification on load
- recovery by loading the latest durable checkpoint and rebuilding the in-memory
  index
- slot header verification uses io_uring batches or POSIX reads

Each store clears the slot's header magic before writing the payload and
publishes the new header only after the payload completes. With header
verification enabled, an older checkpoint cannot recover a slot whose
overwrite stopped partway through the payload. io_uring recovery retries
failed header reads individually before dropping the affected entries.

The connector publishes a store task's successful entries in request order as
one notification. This preserves prefix-aware eviction order even when the task
uses multiple I/O batches or only some of its writes succeed.

The on-device format is intentionally unchanged by the MP adapter work.

Recovered keys are exposed to the shared L2 eviction policy on adapter startup,
so reclaimed slots come from global L2 eviction or explicit `delete()` calls.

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
  "num_load_workers": 4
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

## References

- Implementation: `lmcache/v1/distributed/l2_adapters/raw_block_l2_adapter.py`
- Rust connector: `rust/raw_block/src/object_store.rs`
- Rust device I/O: `rust/raw_block/src/lib.rs`
- User docs: `docs/source/mp/l2_storage/raw_block.rst`
- Rust device layer: `rust/raw_block/README.md`
