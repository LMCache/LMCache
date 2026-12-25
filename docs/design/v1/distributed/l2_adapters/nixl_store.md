# Nixl Store L2 Adapter Design

## Overview

The Nixl L2 adapter family implements `L2AdapterInterface` using the
[Nixl](https://github.com/ai-infra-org/nixl) library to offload KV-cache
objects from L1 (DRAM/VRAM) to a secondary storage tier via DMA. There are
two variants:

| Adapter | Type name | Storage mode | Persist | Backends |
|---|---|---|---|---|
| `NixlStoreL2Adapter` | `nixl_store` | Static (pre-allocated files) | Not supported | GDS, GDS_MT, POSIX, HF3FS, OBJ, AZURE_BLOB |
| `DynamicNixlStoreL2Adapter` | `nixl_store_dynamic` | Dynamic (per-operation files) | Supported (default on) | GDS, GDS_MT, POSIX, HF3FS |

The **static** adapter pre-allocates all storage files at init and registers
them with Nixl as a single prepped descriptor list. The **dynamic** adapter
opens/registers files per operation, enabling persist/recover of cached KV
metadata across restarts and avoiding OS open-file-descriptor limits.

Both adapters register the whole L1 pool with Nixl once. With HF3FS, their
configs set `mem_config` to `dram` and reject `dram_zc` through
`nixl_backend_params` (in `nixl_native_l2_adapter.py`): HF3FS zero-copy
registration maps a new shared-memory file over the pool, while the GPU (on
x86 servers with PCIe GPUs, and for `cudaHostAlloc` L1) and any other process
mapping the pool keep the old pages. The `nixl_native` design doc explains the
failure in detail.

---

## Static Adapter: `NixlStoreL2Adapter`

### Key Components

#### `NixlStoreObj`
Metadata record for a single cached object in Nixl storage:
- `page_indices` — list of pre-allocated storage slot indices holding the data.
- `size` — byte size of the stored object.
- `layout` — optional `MemoryLayoutDesc` (shapes/dtypes) for reconstruction.
- `pin_count` — reference count preventing eviction while a load is in flight.
  It has no lock of its own: every read and transition happens under the
  adapter lock (see Locking invariant).

#### `NixlObjPool`
Thread-safe integer index pool representing the fixed set of pre-allocated
storage slots (`pool_size` entries). Slots are allocated before a store and
freed after a failed transfer or when the object is evicted.

#### `NixlStorageAgent`
Thin wrapper around the Nixl agent API. Responsibilities:
- Register the L1 memory buffer with Nixl (`init_mem_handlers`).
- Register storage slots (files or object keys) with Nixl
  (`init_storage_handlers_file` / `init_storage_handlers_object`).
- Produce pre-prepared transfer handles for batched DMA reads/writes
  (`get_mem_to_storage_handle`, `get_storage_to_mem_handle`).
- Drive transfers asynchronously (`post_non_blocking`).

#### `NixlStoreL2Adapter`
The public adapter implementing `L2AdapterInterface`. It owns:
- A background asyncio event loop (in a dedicated daemon thread) that
  executes all DMA coroutines.
- Three Linux event-fds (store / lookup / load) used to signal completion
  to the caller without polling.
- A shared `dict[ObjectKey, NixlStoreObj]` as the in-memory index.
- A single `threading.Lock` (`_lock`) protecting all shared state.
  **Locking invariant:** every read of `_memory_objects` membership and
  every `NixlStoreObj.pin_count` transition — lookup pin, the eviction
  check-and-remove in `delete()`, and the decrement queued by
  `submit_unlock` — happens while holding `_lock`; `submit_unlock` itself
  stays fire-and-forget (it only queues). `NixlStoreObj` carries no lock
  of its own: with every transition serialized by `_lock`, a per-object
  lock would only add one allocation per stored object.

---

## Operation Flow

### Store
```
submit_store_task(keys, objects)
  └─ schedules _execute_store_in_the_loop on the asyncio loop
       ├─ for each key/object: allocate storage slots, collect page indices
       ├─ issue single batched DMA write (mem → storage)
       ├─ on success: record key→NixlStoreObj in _memory_objects
       └─ on failure: free allocated slots; mark task failed
  └─ signals store event-fd
```

### Lookup & Lock
```
submit_lookup_and_lock_task(keys)
  └─ schedules _execute_lookup_in_the_loop (sync, via call_soon_threadsafe)
       ├─ for each key present: set bitmap bit, increment pin_count
       └─ records bitmap in _completed_lookup_tasks
  └─ signals lookup event-fd

submit_unlock(keys)
  └─ schedules pin_count decrement for each key (fire-and-forget; the
     queued callback runs on the event-loop thread under the adapter
     lock — see Locking invariant)
```

### Load
```
submit_load_task(keys, objects)
  └─ schedules _execute_load_in_loop on the asyncio loop
       ├─ for each found key: collect mem/storage page indices, set bitmap bit
       ├─ issue single batched DMA read (storage → mem)
       └─ records bitmap in _completed_load_tasks
  └─ signals load event-fd
```

---

## Threading Model

| Thread | Role |
|---|---|
| Caller thread(s) | Call `submit_*` / `query_*`; never touch storage directly |
| Event-loop thread | Executes all Nixl DMA coroutines |
| Shared lock | Protects `_memory_objects` membership, every `NixlStoreObj.pin_count` transition, task result dicts, and task-id counter |

Lookup is synchronous (scheduled via `call_soon_threadsafe`); store and load
are async coroutines (scheduled via `run_coroutine_threadsafe`).

---

## Memory Address → Page Index Mapping

L1 memory is registered with Nixl as a single contiguous buffer split into
fixed-size pages of `align_bytes`. A memory object at address `addr` of size
`sz` maps to page indices:

```
[addr // align_bytes, addr // align_bytes + 1, ..., addr // align_bytes + sz // align_bytes - 1]
```

Both `addr` and `sz` must be multiples of `align_bytes`.

---

## Dynamic Adapter: `DynamicNixlStoreL2Adapter`

**Source:** `l2_adapters/nixl_store_dynamic_l2_adapter.py`

### Motivation

The static adapter pre-allocates all storage files and registers them with
Nixl at init time. This has two limitations:

1. **OS file descriptor limits.** Each storage slot requires an open fd,
   limiting pool size in practice.
2. **No persist/recover.** Files are created with random UUIDs and the
   in-memory index (`_memory_objects`) is lost on shutdown.

The dynamic adapter solves both by opening/registering files per operation
and using deterministic file names derived from `ObjectKey`.

### Key Differences from Static

| Aspect | Static | Dynamic |
|---|---|---|
| File lifecycle | All opened at init, closed and deleted at shutdown | Opened per store/load, closed after each transfer |
| File naming | Random UUID (`obj_{i}_{uuid}.bin`) | Readable fields (`{model}_{rank}_{group}_{hash}[@{cache_salt}].bin`) |
| Nixl registration | Single prepped dlist for all storage | Per-operation register → transfer → deregister |
| Pool / page indices | `NixlObjPool` manages fixed slots | No pool; `NixlStoreObj.page_indices` unused (`[]`) |
| Capacity control | Pool size (slot count) | `max_capacity_gb` (byte-based) |
| Persist/recover | Not supported | Supported |
| Batching | One DMA transfer per batch of keys | One DMA transfer per key (each key = separate file) |

For compatibility, keys with an empty `cache_salt` retain the legacy filename
and chunk-hash shard. Keys with a non-empty salt append `@<cache_salt>` before
the `.bin` extension, matching the trailing-salt representation used by the S3
and filesystem L2 adapters. Sharded layouts continue to use the chunk hash for
the directory levels; the filename provides the salt isolation.

### Key Components

#### `DynamicNixlStorageAgent`

Base class for dynamic NIXL storage agents. It owns the NIXL agent, L1 memory
registration, page-index calculation, transfer lifecycle, and shutdown. The
backend-specific subclasses operate on `ObjectKey` values rather than exposing
storage paths to the adapter; this keeps the shared mechanics reusable by both
file and object-storage backends.

#### `FileDynamicNixlStorageAgent`

The file-backed implementation registers L1 memory at initialization and
performs file registration per operation:

- `dynamic_store(mem_indices, key)` — create the key's data file,
  register with Nixl, DMA write, deregister, close fd.
- `dynamic_load(mem_indices, key)` — open the key's existing data file,
  register, DMA read, deregister, close fd.
- `dynamic_delete(key)` — delete the key's data file with `os.unlink()`.

#### `DynamicNixlStoreL2Adapter`

Same `L2AdapterInterface` contract as the static adapter. Differences:

- **Store:** Iterates per key, calling `dynamic_store` for each.
  Checks `_total_bytes + obj_size > _max_capacity_bytes` before each write;
  stops the batch if capacity is exceeded.
- **Delete:** Removes the file from disk via `dynamic_delete` in
  addition to removing the key from `_memory_objects`.
- **Capacity:** Tracks `_total_bytes` (incremented on store and on
  secondary lookup, decremented on delete). `get_usage()` returns
  `_total_bytes / _max_capacity_bytes` for the eviction controller.
- **Close:** Stops the event loop first (waits for in-flight tasks);
  when `persist_enabled`, data files are kept on disk, otherwise all
  indexed data files are deleted. Unless `shared` is set, it then
  deletes leftover `*.tmp.*` files.
- **Lookup:** A lookup miss always falls through to a synchronous
  secondary lookup on disk; see the Persist / Secondary Lookup section
  below.

### Operation Flow

#### Store
```
submit_store_task(keys, objects)
  └─ schedules _execute_store_in_the_loop on the asyncio loop
       ├─ for each key/object:
       │    ├─ check capacity (skip remaining if exceeded)
       │    ├─ compute deterministic file path from ObjectKey
       │    ├─ open file, register with Nixl, DMA write, deregister, close
       │    └─ record key→NixlStoreObj in _memory_objects, update _total_bytes
       └─ signals store event-fd
```

#### Load
```
submit_load_task(keys, objects)
  └─ schedules _execute_load_in_loop on the asyncio loop
       ├─ for each found key:
       │    ├─ compute file path from ObjectKey
       │    └─ open file, register with Nixl, DMA read, deregister, close
       └─ signals load event-fd
```

Lookup and unlock are identical to the static adapter (in-memory index
lookup + pin count management), including the locking invariant; the
dynamic adapter's secondary-lookup recovery also inserts into
`_memory_objects` and updates `_total_bytes` under its `_lock`.

---

## Persist / Secondary Lookup

### Config

`PersistConfig` (`l2_adapters/config.py`) has one boolean flag:

| Field | Default | Purpose |
|---|---|---|
| `persist_enabled` | `True` | If True, data files are kept on disk at shutdown. |

Parsed from the adapter JSON config key `"persist_enabled"` by
`L2AdapterConfigBase._parse_persist_config()`.

Lookup always checks secondary storage (disk) on miss — this is not
configurable.

Only the dynamic adapter (`nixl_store_dynamic`) uses persist; the
static adapter ignores it.

### How it works

There is no dedicated `persist()` or `recover()` method on the
`L2AdapterInterface`. Persist and recover are implemented implicitly
through two existing hooks:

#### Persist (file retention at shutdown)

In `close()`, after the event loop has stopped:

- If `persist_enabled`, data files are left on disk untouched.
- Otherwise, every file in `_memory_objects` is `os.unlink`'d to avoid
  orphaned storage. `_memory_objects` includes keys that secondary
  lookup found on disk, not only keys this adapter stored.
- Unless `shared` is set, `cleanup()` then walks `file_path` and deletes
  every `*.tmp.*` file. By this point the adapter's own temp files are
  gone: a store renames its temp file on success and unlinks it on
  failure or cancellation. Any temp file left belongs to another process,
  either one that crashed mid-store or a live server mid-store.

#### Shared directories

With `shared: true` (several servers on one `file_path`), shutdown deletes
no files:

- `cleanup()` is skipped, because a temp file may be a live peer's
  in-flight store. Deleting it makes the peer's `rename()` fail with
  `ENOENT`, so the peer loses that store. The cost is that temp files
  from crashed stores are not collected automatically.
- `persist_enabled: false` is rejected at construction. Secondary lookup
  indexes files that other servers wrote, and with deterministic file
  names even a file this server wrote may be in use by a peer, so no
  data file can safely be deleted at shutdown.

No metadata JSON is written — the deterministic `ObjectKey → filename`
mapping is sufficient to rediscover each file on restart.

Files created by older releases for non-empty salts are ambiguous because the
legacy filename did not record the salt. Salted lookup does not fall back to
that path. Clear or quarantine the old cache directory before upgrading a
deployment that previously used salted dynamic-NIXL traffic; unsalted paths
remain compatible.

#### Secondary Lookup (lazy disk recovery)

`_execute_lookup_in_the_loop` always extends the in-memory index lookup
with a secondary lookup on miss:

1. Compute deterministic file path from the ObjectKey.
2. `os.stat(file_path)` — if the file exists, treat as a hit.
3. Populate `_memory_objects[key]` lazily with `size` from the stat
   result and `layout=None`.
4. Update `_total_bytes`; enforce capacity (skip if it would exceed).

The `NixlStoreObj.layout` field is left as `None` on secondary lookup. Layout
information is only needed at load time, where the caller supplies it
via the provided `MemoryObj`'s shape/dtype/phy_size.

---

## Configuration

### Static Adapter (`nixl_store`)

```json
{
  "type": "nixl_store",
  "backend": "POSIX",
  "backend_params": {
    "file_path": "/path/to/storage",
    "use_direct_io": "false"
  },
  "pool_size": 100
}
```

### Dynamic Adapter (`nixl_store_dynamic`)

```json
{
  "type": "nixl_store_dynamic",
  "backend": "POSIX",
  "backend_params": {
    "file_path": "/path/to/storage",
    "use_direct_io": "false",
    "max_capacity_gb": "10"
  },
  "persist_enabled": true
}
```

---
