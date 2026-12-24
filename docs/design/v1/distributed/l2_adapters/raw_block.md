# Raw Block L2 Adapter Design

This document describes the built-in `raw_block` L2 adapter for LMCache MP
mode. It covers the adapter shape, the shared raw-block core, and the recovery
model.

## Overview

`raw_block` is a persistent MP L2 adapter backed by a raw block device or a
dedicated file, though the exact backing depends on `io_engine`: `posix` and
`io_uring` (without `use_uring_cmd`) accept a raw block device or a dedicated
file, `io_uring_cmd` requires an NVMe namespace character device node
(`/dev/ngXnY`), and `spdk` connects to a remote NVMe-oF target or a local PCIe
device with no local file path. It is designed to keep the MP request flow
unchanged while reusing the existing raw-block on-device metadata format and the
low-level Rust raw-device I/O path.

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
        (posix / io_uring / spdk)
        +-------------------------------+
        |                               |
        v                               v
        posix/io_uring                  spdk
        (io_uring_cmd too)              (io_engine="spdk")
        |                               |
        v                               v
        lmcache_rust_raw_block_io       SpdkIoEngineCore
            Rust PyO3 binding               C++ / liblmcache_spdk.so
            pwrite_from_buffer / pread_into (zero-copy NVMe DMA via FFI)
        |                               |
        v                               v
        +-------------------------------+
                        v
        raw block device / file
posix/io_uring: raw block device or a dedicated file
io_uring_cmd:  NVMe namespace character device /dev/ngXnY
spdk:           remote NVMe-oF target or local PCIe address (no file)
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
passthrough; and `SpdkBlockIO` implements zero-copy NVMe DMA for
`io_engine="spdk"`, routing through the C++ `SpdkIoEngineCore` layer instead of
the Rust binding. `RawBlockCore` holds one `RawBlockIO` instance and leases buffers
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

This submit-worker retry and worker-error model is a property of the Linux
`io_uring` submission/completion queues and their polling worker, so it applies
to `posix`/`io_uring`/`io_uring_cmd`. The `spdk` engine instead drives I/O
synchronously through the C++/SPDK workers it launches at init
(`launch_spdk_workers`); it reports no terminal worker error (`worker_error()`
is always `None`), so `report_status()` stays healthy until close, and a
per-request SPDK I/O failure surfaces as an exception from the blocking
write/read call that the task's finish callback catches and reports as a failed
store/load result for that task only — without marking the engine failed or
triggering the known-worker-failure path (all-zero lookup/load bitmaps).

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
  (such as io_uring including `io_uring_cmd`, and spdk) read the same headers
  through the shared batched path in `max_batch_size`-sized chunks.

The on-device format is intentionally unchanged by the MP adapter work.

Recovered keys are exposed to the shared L2 eviction policy on adapter startup,
so reclaimed slots come from global L2 eviction or explicit `delete()` calls.

### Startup discard

An SSD treats every written LBA as live until it is overwritten or discarded,
and its garbage collection keeps copying such data. The allocator takes new
slots only from `next_slot` upward. When L2 eviction is configured, it frees
slots before the device fills, so the slots above the eviction watermark are
never written, and data an earlier run or another user left there stays live
to the SSD. With `discard_unused_on_init=true`, startup discards the range the
allocator would hand out as never-used slots:

| Startup state | Discarded range |
|---|---|
| Nothing recovered: `load_checkpoint_on_init=false` or no usable checkpoint | `[0, data_base + max_slots * slot_bytes)`, metadata included |
| Checkpoint loaded | `[data_base + next_slot * slot_bytes, data_base + max_slots * slot_bytes)` |

After a load, recovered entries and free slots are all below `next_slot`
(a checkpoint records `next_slot` and its entries under one lock), and the
metadata region keeps its checkpoint copies, so neither is touched. Free slots
are not discarded; they are reused first. When nothing is recovered, the
metadata region goes too: a checkpoint rejected for a layout or `device_path`
mismatch would otherwise survive and point a later run at discarded slots.
`BLKDISCARD` does not promise that discarded blocks read back as zeros; on a
device that keeps returning old data, the old checkpoint stays readable, as it
does with the key off.

The discard runs synchronously inside `RawBlockCore` construction, before the
checkpoint thread starts and before the adapter accepts requests, so no write
can land in the range while it is being discarded. `RawBlockIO.discard()`
issues `BLKDISCARD` for a block device and punches a hole in a regular file;
an engine without discard support, such as the SPDK engine, raises
`EOPNOTSUPP`. A rejected discard is logged as a warning and startup continues.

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
  "discard_unused_on_init": false,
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
- `discard_unused_on_init=true` is rejected with `use_uring_cmd=true`: an NVMe
  character device has neither `BLKDISCARD` nor hole punching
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

The JSON example targets `posix`/`io_uring`. For `spdk`, `device_path` is
optional (the `spdk_transport_type`, `spdk_target_ip`, `spdk_target_port`,
`spdk_target_nqn`, and `spdk_core_mask` fields select the target) and
`use_odirect` is always `false` because SPDK performs DMA rather than
O_DIRECT I/O (see `I/O Engines`); the `use_odirect`/`use_uring_cmd` validation
rules above therefore apply to `posix`/`io_uring`/`io_uring_cmd`.

## I/O Engines: posix, io_uring, and spdk

`io_engine` selects the low-level read/write path. `posix` and `io_uring` are
documented in the configuration section above. The `spdk` engine routes all I/O
through the SPDK/DPDK-based `SpdkIoEngineCore` (see
`csrc/storage_backends/raw_block/README.md` for the C++ implementation). It is
the only engine that supports zero-copy PCIe DMA: the L1 buffer is registered
with SPDK so payloads are read/written directly into device-mapped memory
instead of a DMA bounce buffer.

SPDK is configured with the `spdk_transport_type`, `spdk_target_ip`,
`spdk_target_port`, `spdk_target_nqn`, and `spdk_core_mask` fields. For NVMe-oF
targets `device_path` is optional (SPDK connects using the transport/target
fields); for local PCIe devices `spdk_target_ip` is the PCIe address.

SPDK reserves a fixed block of memory (4096 MiB by default) from the OS 2 MiB
hugepage pool at `spdk_env_init` time — the same pool that backs the L1 buffer.
The storage manager therefore forces `use_hugepages=True` for the L1 buffer and
validates the combined L1 payload + SPDK reservation against the free hugepage
pool at startup, failing fast with a clear error if the pool is short.

## Relationship to Non-MP Mode

The legacy `RustRawBlockBackend` now acts as a thin facade over `RawBlockCore`.
It preserves non-MP behavior such as prefix-oriented contains/get semantics,
while the MP adapter uses the core's full-bitmap lookup/load API.

## References

- Implementation: `lmcache/v1/distributed/l2_adapters/raw_block_l2_adapter.py`
- Shared core: `lmcache/v1/distributed/l2_adapters/raw_block/core.py`
- I/O engine: `lmcache/v1/distributed/l2_adapters/raw_block/io_engine.py`
- SPDK engine: `lmcache/v1/distributed/l2_adapters/raw_block/spdk_io_engine.py`
- User docs: `docs/source/mp/l2_storage/raw_block.rst`
- Rust device layer: `rust/raw_block/README.md`
