# Engine-Driven Transfer Design (Multiprocess Mode)

## 1. Motivation

LMCache multiprocess mode originally depended on CUDA IPC: workers send IPC
handles, and the server reads/writes worker GPU memory directly. That path
(now exposed as the **lmcache-driven** transfer mode) works well on CUDA, but
the required primitives are CUDA-specific (IPC memory handles, interprocess
CUDA events, CUDA stream semantics).

For **CPU, XPU, HPU, and other non-CUDA devices**, those primitives do not
exist. The **engine-driven** transfer mode introduces a device-agnostic path
where the engine side (worker adapter) gathers/scatters KV through CPU chunks
instead of CUDA IPC handles, then commits the bytes to the server.

Goal: keep the existing lmcache-driven (CUDA IPC) path unchanged while adding
a second engine-driven path that works across non-CUDA backends.

## 2. Design

### 2.1 Architecture Overview

```text
Worker adapter (vLLM MP adapter)
  └─ TransferContext (lmcache/v1/client/worker_transfer.py)
      ├─ LMCacheDrivenTransferContext  (IPC path via stream/event)
      └─ EngineDrivenTransferContext    (data path via data copying in adapter)
          ├─ AsyncEngineDrivenTransferContext (async_engine_driven.py)
          │    (store-only async: all three phases run in background thread pool)
          └─ EngineDrivenContext (transfer_context/base.py)
             ├─ EngineDrivenContextInline (safe inline tensor codec)
             └─ EngineDrivenContextShm    (transfer_context/shm.py)

MPCacheServer (server)
├─ MPCacheServerContext (engine_context.py)
│    ├─ StorageManager
│    ├─ TokenHasher
│    ├─ SessionManager
│    ├─ EventBus
│    ├─ LayoutDescRegistry
│    └─ shm_pool_info (pre-computed once)
└─ EngineDrivenTransferModule (modules/engine_driven_transfer.py)
     └─ TransferStrategy (modules/server_transfer.py)
          ├─ InlineTransferStrategy (safe inline tensor codec)
          └─ ShmTransferStrategy
```

State machine overview (worker-side):

```text
                       create_transfer_context()
                                 |
                 +---------------+---------------+
                 |                               |
                 v                               v
      LMCacheDrivenTransferContext    EngineDrivenTransferContext
          (device declares              (device declares
           lmcache-driven;               engine-driven;
           CUDA, NPU)                    sync fallback)
                 |                       AsyncEngineDrivenTransferContext
                 |                       (engine-driven, async primitives available)
                 |                               |
                 v                               v
              register()                      register()
                 |                               |
                 +---------------+---------------+
                                 |
                                 v
                                READY
                                 |
                 +---------------+-------------------------------+
                 |                                               |
                 v                                               v
    submit_store (lmcache-driven path)         submit_store (engine-driven path)
    -> STORE request (async)          sync:    -> prepare_store -> gather -> commit_store
                                      async:   -> background thread:
                                                    prepare_store -> gather (copy stream)
                                                    -> commit_store
                                                  returns unresolved future
                 |                                               |
                 +---------------+-------------------------------+
                                 |
                                 v
                                READY
                                 |
                 +---------------+-------------------------------+
                 |                                               |
                 v                                               v
  submit_retrieve (lmcache-driven path)      submit_retrieve (engine-driven path)
  -> RETRIEVE request (async)                 -> prepare_retrieve -> scatter -> commit_retrieve
                 |                                               |
                 +---------------+-------------------------------+
                                 |
                                 v
                                READY
                                 |
                                 v
                               close()
```

Overall data flow:
- **lmcache-driven path** (CUDA IPC): worker sends a handle, server pulls/pushes
  data directly via device memory.
- **engine-driven path** (CPU/SHM/inline): worker gathers/scatters paged KV and
  exchanges CPU-side data via a transport-specific `EngineDrivenContext`
  implementation.

### 2.2 Worker Side: TransferContext

`TransferContext` is the worker-side transport abstraction with four methods:
`register`, `submit_store`, `submit_retrieve`, and `close`.
The contract is intentionally minimal so worker adapters only depend on these
four lifecycle and transfer operations.

- **LMCacheDrivenTransferContext** keeps the original CUDA IPC behavior:
  worker sends a handle and server performs direct GPU-side transfer.
- **EngineDrivenTransferContext** is the engine-driven (non-CUDA) path:
  worker transfers actual data chunks through `EngineDrivenContext`.
- **AsyncEngineDrivenTransferContext** extends `EngineDrivenTransferContext` to make
  the store path fully asynchronous. `submit_retrieve` is unchanged (synchronous);
  only `submit_store` becomes async.

`EngineDrivenTransferContext` flows:
- **submit_store**: `prepare_store` → `gather_paged_kv_to_cpu` → `commit_store`
- **submit_retrieve**: `prepare_retrieve` → `scatter_cpu_to_paged_kv` → `commit_retrieve`

`AsyncEngineDrivenTransferContext` async store flow:
- **submit_store**: performs only O(1) work on the forward thread (registration check
and block-id flattening), then submits all three phases to a background
`ThreadPoolExecutor` (`commit_executor`) and returns an unresolved
`MessagingFuture`
- **submit_retrieve**: `prepare_retrieve` → `scatter_cpu_to_paged_kv` → `commit_retrieve`

During `register`, worker receives `RegisterEngineDrivenContextResponse(shm_name, pool_size)`
from server and then calls `create_engine_driven_context(...)` to construct
`EngineDrivenContextInline` or `EngineDrivenContextShm`.

Why `prepare → data operation → commit`:
- `prepare_*`: set up transport state (for SHM this allocates/returns shared buffers;
  for inline transfer it is a protocol RPC that does not allocate buffers).
- gather/scatter: worker-local data movement between paged KV and contiguous
  CPU chunks, performed between protocol phases.
- `commit_*`: finalize and notify server to consume or release transfer state.

`create_transfer_context()` selects the implementation once based on the
resolved mode and async capability. An explicit mode (extra_config /
`LMCACHE_MP_TRANSFER_MODE`) wins; `auto` resolves to the device spec's
declared default (`DeviceSpec.default_mp_transfer_mode()` — the base
derives it from `is_lmcache_driven_available()`, so CUDA and NPU get
lmcache-driven while opt-in-only stacks and every other device stay
engine-driven):
- Resolved lmcache-driven → `_build_lmcache_driven_context()`
- Resolved engine-driven → `_build_engine_driven_context()`, which probes async primitives:
  - async primitives available (stream, event with record/synchronize/wait, pin_memory) →
    `AsyncEngineDrivenTransferContext`
  - otherwise → `EngineDrivenTransferContext` (synchronous fallback)

It also validates that all KV cache tensors share one device type and rejects
mixed-device configurations by raising an error.

| Context | What is transferred | Who performs copy work | Completion style |
|---|---|---|---|
| LMCacheDrivenTransferContext | Device handle/reference | Server pulls/pushes via IPC | Async request future |
| EngineDrivenTransferContext | Actual CPU chunk data | Worker gather/scatter + transport commit | Synchronous worker-side flow |
| AsyncEngineDrivenTransferContext | Actual CPU chunk data | Worker gather/scatter (copy stream) + background commit | Async future (resolved in background thread) |

### 2.3 Server Side: LMCache-Driven Module vs Engine-Driven Module

- **LMCache-driven module (existing path):** server uses `LMCacheDrivenTransferModule`
  with CUDA IPC handles to access worker device memory directly.
- **Engine-driven module:** server uses `EngineDrivenTransferModule`, which
  stores per-instance `EngineDrivenContextEntry` metadata and delegates transfer
  logic to a `TransferStrategy`.

Server transfer strategy implementations:
- **InlineTransferStrategy**: typed inline tensor prepare/commit behavior.
- **ShmTransferStrategy**: SHM slot-based prepare/commit behavior, with the safe
  typed codec as fallback when inline bytes are provided.

This mirrors the worker split (`EngineDrivenContextInline` / `EngineDrivenContextShm`):
both sides keep common request flow while isolating transport-specific logic.

`MPCacheServerContext` is the shared container injected into modules at init.
It also computes `shm_pool_info` once from `StorageManagerConfig`:
- disable SHM when `shm_name` is empty or `use_lazy=True`
- normalize name (`lstrip("/")` and enforce `lmcache_l1_pool_` prefix)
- keep final `{shm_name, pool_size}` for all later registrations

### 2.4 Transport Comparison

**Store (worker → server storage):**

| Transport | Copies | Data flow |
|---|---|---|
| LMCache-driven (CUDA IPC) | 2 | GPU KV → GPU staging buffer → CPU memory object |
| Inline | 4 | GPU KV → CPU chunk → serialize → deserialize → CPU memory object |
| SHM | 1 | GPU KV → CPU memory object (SHM mapped) |

**Retrieve (server storage → worker):**

| Transport | Copies | Data flow |
|---|---|---|
| LMCache-driven (CUDA IPC) | 2 | CPU memory object → GPU staging buffer → GPU KV |
| Inline | 4 | CPU memory object → serialize → deserialize → CPU chunk → GPU KV |
| SHM | 1 | CPU memory object (SHM mapped) → GPU KV |

| Transport | Pros | Cons | Best fit |
|---|---|---|---|
| LMCache-driven (CUDA IPC) | Mature path, good async overlap | CUDA-only | NVIDIA CUDA deployments |
| Inline | Works everywhere, no SHM setup | Extra serialization + copy overhead | Universal fallback |
| SHM | Lowest copy count, no serialization | Requires enough `/dev/shm` and synchronization | High-throughput engine-driven setups |

### 2.5 Current File Layout (Key Components)

- `lmcache/v1/multiprocess/modules/engine_driven_transfer.py`: `EngineDrivenTransferModule`
- `lmcache/v1/multiprocess/modules/server_transfer.py`: `TransferStrategy`, `InlineTransferStrategy`, `ShmTransferStrategy`
- `lmcache/v1/client/worker_transfer.py`: `EngineDrivenTransferContext`, `LMCacheDrivenTransferContext`, `create_transfer_context`, `MPTransferMode`
- `lmcache/v1/client/async_engine_driven.py`: `AsyncEngineDrivenTransferContext`
- `lmcache/v1/client/transfer_context/base.py`: `EngineDrivenContext`, `gather_paged_kv_to_cpu`, `scatter_cpu_to_paged_kv`, `compute_kv_layout`
- `lmcache/v1/client/transfer_context/inline.py`:
  `EngineDrivenContextInline` using the safe inline tensor codec
- `lmcache/v1/common/transfer_context.py`: `EngineDrivenContextMetadata`
  and `ShmSlotDescriptor`, shared by workers and the server
- `lmcache/v1/transport/tensor_wire.py`: versioned tensor
  metadata and raw-byte encoding with strict layout validation
- `lmcache/v1/client/transfer_context/shm.py`: `EngineDrivenContextShm`

The server imports transfer metadata from `common` and tensor codecs from
`transport`, without loading worker contexts. Consumers use these shared modules
directly; the old client tensor-codec module and package-level metadata exports
are removed.

## 3. Protocol & Data Flow

### 3.1 Request Types Used by Engine-Driven Path

The engine-driven path uses five request types:

1. `REGISTER_KV_CACHE_ENGINE_DRIVEN_CONTEXT`  
   Worker registers engine-driven KV layout metadata. Server then:
   - stores `EngineDrivenContextEntry` (metadata + model/world info)
   - registers `MemoryLayoutDesc` in `LayoutDescRegistry`, under the
     payload's `worker_id` when it carries one (section 3.5)
   - creates `TransferStrategy` from engine-level `shm_pool_info`
   - returns `shm_name/pool_size` so worker creates matching `EngineDrivenContext`

2. `PREPARE_STORE`  
   Worker asks server/transport to prepare store-side transfer state.

3. `COMMIT_STORE`  
   Worker commits store data so server can persist it into storage.

4. `PREPARE_RETRIEVE`  
   Worker asks server to prepare retrieval payload/state for a key.

5. `COMMIT_RETRIEVE`  
   Worker acknowledges retrieval completion so transport state can be finalized.

### 3.2 Data Flow: Inline Tensor Path

For compressed KV groups, registration keeps logical token geometry separate
from physical buffer geometry. `GroupLayout.tokens_per_block` and
`window_tokens` describe logical coverage; `num_physical_slots` sizes the
stored tensor after compression and windowing. For example, a 256-token block
with 2 physical slots needs 4 slots for a 512-token chunk. Workers use the
existing `KVLayerGroupsManager` to calculate these sizes, including for a
single compressed group. Retrieve converts a logical prefix skip to blocks
using `tokens_per_block`, not the tensor's slot count.

This applies to both SHM and inline, including asynchronous stores. No
model-specific copy kernel is needed. Workers must report the physical-slot
count for every registered layout.

Store:
1. Worker `prepare_store` RPC.
2. Worker gathers paged KV into CPU chunks.
3. Worker `commit_store` sends serialized bytes.
4. Server deserializes and writes to storage.

Retrieve:
1. Worker `prepare_retrieve` RPC.
2. Server reads from storage and returns serialized bytes.
3. Worker deserializes to CPU chunks.
4. Worker scatters chunks back to paged KV.
5. Worker `commit_retrieve` finalizes protocol state.

The inline payload is a versioned MessagePack envelope. Each tensor carries only
an allowlisted dtype name, shape, and raw contiguous bytes. Both endpoints require
the registered dtype and shape, an exact request-derived tensor count, exact byte
lengths, and bounded individual and cumulative sizes. Unknown versions or fields
and payloads from the previous untyped protocol are rejected without a fallback.
This wire change is intentionally fail closed, so workers and servers must upgrade
together.

A transfer larger than 128 MiB of tensor data is sent as pages to stay within
transport message size limits. `commit_store` and `prepare_retrieve` take `chunk_start` and
`chunk_count`, chunk positions within the key; `chunk_count = 0` means through
the last chunk, so `0, 0` is the whole range and a transfer that fits in one
page is a single request as before. The worker cuts the positions into
consecutive pages of at most 128 MiB (or one chunk) and sends them in order.
The server keeps no state between store pages, and for a retrieve only where
the unread pages start:

- A store page reserves and writes only its chunks. A grouped page may carry
  any subset of them but nothing outside its range. The store's observation
  ends on the last page or on the first failed page, which also ends the
  store; earlier pages stay stored.
- A retrieve page computes each group's window over the whole key and returns
  the part of it inside the page, all or nothing. The observation starts on
  the first page and ends at `commit_retrieve`, or on a failed later page.
  A failed page releases the read locks of the pages after it. If the worker
  stops after a successful page, for example on a timeout, `commit_retrieve`
  releases the unread pages. The worker also passes `failed` to
  `commit_retrieve` when it did not get or apply the data, and the retrieve is
  then recorded as failed.

```text
Store (inline tensor)
Worker: prepare_store --> Server
Worker: gather paged KV -> CPU chunks
Worker: commit_store(serialized bytes) --> Server
Server: deserialize -> storage write

Retrieve (inline tensor)
Worker: prepare_retrieve --> Server
Server: read storage -> serialize bytes
Server: serialized bytes --> Worker
Worker: deserialize -> scatter to paged KV
Worker: commit_retrieve --> Server
```

### 3.3 Data Flow: SHM Path

Store:
1. Worker `prepare_store` gets `slots` and `chunk_indices`.
2. Server includes only chunks that still need writes (already-cached chunks are skipped).
3. Worker gathers only `chunk_indices` into SHM-backed buffers.
4. Worker `commit_store` notifies server to finalize reserved write locks.

If all chunks are already cached, server returns empty `slots/chunk_indices` and
worker short-circuits store as success (no gather, no commit payload).

Retrieve:
1. Worker `prepare_retrieve` asks server to populate SHM.
2. Server reads from storage and returns SHM slot descriptors.
3. Worker scatters from SHM-backed buffers into paged KV.
4. Worker `commit_retrieve` releases/read-completes SHM state.

Notes:
- SHM pool metadata is computed once in `MPCacheServerContext` init, not per registration.
- If a worker cannot open the advertised pool, it unregisters the SHM context
  and registers again with `inline_only`. It starts KV transfers only after
  the server confirms inline by returning an empty pool. Other workers can
  retain their own SHM registrations for the same model.
- `chunk_indices` optimization reduces unnecessary gather/copy work on partial cache hits.

### 3.4 Transfer observability

The server publishes `MP_STORE_SUBMITTED` / `MP_STORE_START` after a store
prepare returns buffers, and `MP_STORE_END` when its commit finishes. Retrieve
uses the corresponding events between a successful prepare and commit. Empty
SHM stores and retrieve misses do not start transfers because the worker does
not commit them. Failed commits and abandoned transfers (unregister, reaping,
or shutdown) close their events with zero bytes and chunks.

These are CPU-timestamped worker-handoff windows: they include worker
gather/scatter, RPC and serialization, not pure device DMA. `device="cpu"`
names the server endpoint, and `transfer_mode="engine_driven"` identifies
the timing contract. Byte counts use SHM slot lengths or registered inline
layouts, excluding serialization metadata. Each operation has a unique
`transfer_key`, so simultaneous transfers from workers serving the same request
cannot overwrite the throughput subscriber's timing state.

### 3.5 Ranks That Store Different Object Groups

Under pipeline parallelism each stage registers only the KV caches of its own
layers, so the workers of one model can store different object groups. With an
EAGLE3 drafter only the last stage holds the drafter's KV, and a MiniMax-M3
stage of dense layers holds no sparse-attention indexer cache.

`LayoutDescRegistry` used to keep the latest registration of a
`(model_name, world_size)`, and lookup asked every kv rank for every object
group of it, so the result depended on which stage registered last:

```text
latest = a stage with fewer groups -> the extra group is never prefetched
         -> "Failed to read prefetched object" -> vLLM KV load failure
latest = a stage with more groups  -> other ranks are asked for a group
         they never store -> every lookup misses
```

The worker therefore sends its `worker_id` in
`RegisterEngineDrivenContextPayload`, and the registry keeps every active
registration under its key: the `engine_id` when the worker sends one, else
the `(model_name, world_size)`. All stages of one engine share its
`engine_id`, so only the `worker_id` tells them apart. The registration with
the most object groups describes them,
and a group that not every registering worker stores gets
`ShardReplicationDesc.group_storing_workers`. Example, PP4 x TP2 with an
EAGLE3 drafter (workers 6 and 7 form the last stage):

```text
workers 0..5 register 1 group, workers 6 and 7 register 2
group 0: storing workers None (all) -> ranks 0..7
group 1: storing workers {6, 7}     -> ranks 6, 7
```

`_lookup_kv_ranks()` skips the ranks of other workers. Every path that expands
a key into kv ranks already reads `ShardReplicationDesc` (lookup, the
engine-covered prefix touch, `end_session` touch, lock release, the
cache-control key resolver and the blend lookup), so none of them changes.

Constraints:

- A group id must mean the same KV on every stage that registers it, which
  holds when stage-only groups follow the shared ones (the drafter, the
  indexer cache).
- A group's layout is the describing registration's; stages that hold
  different layer counts of the same group share it, as before.
- A registration without `worker_id` counts its groups as stored by every
  worker. The LMCache-driven `REGISTER_KV_CACHE` does not carry the worker id
  yet.
