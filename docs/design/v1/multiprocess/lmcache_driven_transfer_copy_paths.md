# LMCache-Driven Transfer: Engines and Copy Paths

Package: `lmcache/v1/multiprocess/object_group_transfer/` (eligibility and
planning) driven from `lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py`
(the STORE/RETRIEVE handlers), native side `csrc/cuda/mp_mem_kernels.cu`.

| Module | Holds |
|---|---|
| `planning.py` | batching, block-id downsampling, skip arithmetic shared by every path |
| `direct_copy.py` | the `direct` path: eligibility and planner |
| `staged_copy.py` | the `kernel` path: as one native plan, or one batch at a time (`run_staged_loop`) |
| `engines.py` | which transfer engine moves an object, the split of a group into same-engine runs, the `DMAEngine` protocol, the context class of each engine (`DMA_CONTEXT_TYPES`), `build_dma_contexts` / `get_dma_context`, and `maybe_execute_bulky_transfer` / `run_step`, which give a run or a step to the engine's context |
| `api.py` | The data a transfer is made of: `BulkyTransfer` (a run of consecutive chunks of one engine, offered to the engine as a whole), `StepTransfer` (one batch of it: objects, kernels, direction), and the `StagingBuffer` a step lands in |
| `dma_context.py` | `DMAContext`: one engine's side of a cache context (`maybe_execute_bulky_transfer`, `run_step`, `flush`, `close`), and `retrieve_dma_contexts` / `RetrieveDMAContexts` (the contexts one retrieve uses). See [multi_l1_transfer.md](multi_l1_transfer.md) |
| `gpu_dma.py` | `GpuDmaEngine`: host/GPU copies queued on the stream; `GpuDmaContext`, which picks the direct copy and the native plan |
| `nvme_dma.py` | `NvmeDmaEngine`: GDS slab reads and writes; `NvmeDmaContext`, which stages every batch through `run_step` |
| `nic_dma.py` | `NicDmaContext`: reads objects a peer owns into its own staging slots and queues their kernels after the reads landed; `NicDmaEngine`: the thread that watches those reads |
| `dispatch.py` | `transfer_kv_per_object_group`: gives each run to its engine's context, else stages it per batch |
| `unfull_chunk.py` | the request's trailing unfull chunk |

Callers import the public names from the package itself.

## Transfer engines

The engine is chosen per object, from its L1 type, so one storage-backed
chunk does not move its whole object group off the fast path.

An engine does one thing: `stage(objects, staging regions, direction)` moves
bytes between objects and staging regions. It
does not know whether a region holds a full chunk or the unfull chunk, nor
which blocks it maps to; the caller owns the kernels. So the full-chunk loop
and `transfer_unfull_chunk` use the same engines:

```
retrieve:  stage(engine, objects -> regions)   then the caller's kernels
store:     the caller's kernels                then stage(engine, regions -> objects)
```

Every engine implements the `DMAEngine` protocol, which has that one method,
so the three keep the same interface. Each is a class in its own module:
`GpuDmaEngine` queues host/GPU copies and `NvmeDmaEngine` queues GDS slab
reads and writes, both on the stream. `engines.stage(engine, ...)` looks the
engine up and calls it. They are separate because their tuning and failure handling differ,
even where the code is short today. Objects a peer owns cannot be staged
on the stream, so `NicDmaEngine.stage` raises `NotImplementedError`;
`NicDmaContext` reads them (see "NIC DMA").

### Retrieve steps: on-stream and off-stream

A retrieve moves a group in steps: one kernel batch of full chunks, or the
unfull chunk. `run_staged_loop` and `transfer_unfull_chunk` describe each as
a `StepTransfer` and give it to `engines.run_step(engine, context, step)`:

```python
StepTransfer(
    memory_objs,   # the objects to stage, all of one engine
    block_ids,     # the block ids the kernels use
    staging_regions,  # staging -> one region per object
    launch_kernels,   # (staging, block_ids) -> queues the kernels
    direction,        # H2D: stage, then kernels; D2H: kernels, then stage out
)
```

`staging_regions` and `launch_kernels` take the `StagingBuffer` the step
lands in, so the same
step works for the context's own buffer and for a buffer an engine owns.

`run_step` names no engine kind. It gives the step to the engine's
`DMAContext` (`dma_context.py`), which decides when the kernels are queued:

```python
class DMAContext:                    # the on-stream default
    def run_step(self, step):        # H2D: stage, then queue the kernels
        self._engine.stage(
            step.memory_objs, step.staging_regions(self._staging), H2D
        )
        step.launch_kernels(self._staging, step.block_ids)
    def flush(self, on_done):        # once per retrieve; nothing is pending
        on_done(True)
```

| Engine | When its bytes are in the staging | Its context |
|---|---|---|
| GPU DMA, NVMe DMA (on-stream) | The copy is queued on the stream, which orders the kernels after it. | The default `run_step`: staged and launched at once, in the engine's own slots. |
| NIC DMA (off-stream) | They arrive by a path the stream does not wait for (a NIC writing into GPU memory), so the kernels cannot be queued yet. | `NicDmaContext`: it keeps each step in `run_step`; `flush` reads them, one batched read per peer, and queues the kernels once the reads landed. |

`engines.DMA_CONTEXT_TYPES` maps each `TransferEngine` to its context class;
with `_ENGINES` it is the only place that pairs an engine with its behaviour.
A new off-stream engine subclasses `DMAContext`, overrides `run_step` and
`flush`, and is listed there. Contexts are built once per cache context
(`build_dma_contexts`), for GPU DMA and for each engine the server's L1s
select; `RetrieveDMAContexts` notes the ones a retrieve used.

A caller that can wait does not tell the two apart. It runs the transfers of
one retrieve inside `retrieve_dma_contexts()` and asks to be called back
once all of the retrieve's device work is queued on the stream:

```python
with retrieve_dma_contexts() as dma_contexts:
    ...  # the retrieve's transfers
    dma_contexts.flush(transfers_ran, on_done)
```

`RetrieveDMAContexts` holds the context of each engine the retrieve used.

| The retrieve | `dma_contexts.flush` |
|---|---|
| ran every transfer | flushes each context once and calls `on_done` once, after all of them called back: True if all reported True. With only on-stream steps that is before `flush` returns. |
| had a failed transfer (`transfers_ran` False) | flushes nothing and calls `on_done(False)` now |

A context that defers takes a completion callback and knows nothing about
requests or responses. Its contract:

- It calls `on_done` once; a failure is `on_done(False)`. A second call is
  not guarded against.
- It calls `on_done` on the thread that called `flush`, so callbacks never
  race and `RetrieveDMAContexts.flush` counts them without a lock. Calling
  it after `flush` returned needs something that runs the callback on that
  thread; nothing does yet.
- Every step is described against a staging whose slots start at 0, and the
  next step reuses them. A context that keeps several steps therefore stages
  each in slots of its own, and passes that staging to the step's
  `staging_regions` and `launch_kernels`.

The retrieve reaches `run_step` through a context variable and not as an
argument: a transfer runs as the cache context's `transfer_object_group`
callback, which takes no such argument on any platform. A transfer outside
`retrieve_dma_contexts()` has its context flushed as soon as
the step ran: an on-stream step works as before, and a step whose kernels
are not queued by then raises `RuntimeError`.

A store is a step with direction D2H: `run_step` queues the kernels first
and stages out after them.

**The RETRIEVE handler** (`lmcache_driven_transfer.py`) has no branch for
either kind. Its transfers run inside `retrieve_dma_contexts()`, and one
method completes a retrieve, `_RetrieveCompletion.finish(succeeded)`, which
the handler passes to `dma_contexts.flush`. `finish` records the completion
event, queues the read-lock release, publishes `MP_RETRIEVE_END` and answers
the request. Only its first call has an effect.

**Answering after the handler returned.** The inference engine waits on the
completion event, so the event must be recorded on the stream behind the
last kernel. For a context that reports after its flush returned, that is
after the handler returned, so the handler returns a
`Deferred[tuple[bytes, bool]]` (`lmcache/v1/multiprocess/deferred.py`) and
`finish` completes it. With only on-stream steps `finish` runs before the
handler returns and the `Deferred` is already completed. Only a handler with
client affinity may return a `Deferred` (registering another raises
`TypeError`). The client's later handlers do not wait for it (see
[request_transport.md](transport/request_transport.md)): the next retrieve
can start reading while this one's kernels are still pending. So a context
that reports late must accept a flush for the next retrieve before it
reports, and must not use the cache context's staging slots after its
flush returned.

**Which stream a retrieve completes on.** `DMAContext.kernel_stream` is
where a context queues a retrieve's kernels: the cache context's stream for
on-stream contexts, a stream of its own for `NicDmaContext`. The next
retrieve's handler queues a wait for its own producer event on the cache
context's stream, so late kernels there would wait for the engine's next
step. `finish` records the completion event on the retrieve's kernel stream
(`RetrieveDMAContexts.kernel_stream`), then makes the cache context's stream
wait for that event before the read-lock release and `MP_RETRIEVE_END`.

A retrieve is always answered, and its read locks released once:

- if `dma_contexts.flush` raises, the handler calls `finish(False)`;
- an error while completing becomes the reply;
- unregister, reap and shutdown close the `ContextEntry`, which calls
  `finish(False)` on its pending retrieves before the cache context closes,
  and on one still running as soon as its handler returns.

Not solved yet, for the NIC engine to settle: a context's own late call must
still come on the thread that called `flush` (see the contract above). A
retrieve that failed before its flush aborts its contexts
(`DMAContext.abort`), which drop the steps they kept. Nothing in the
handler times out a context that never reports, so an off-stream engine
bounds its own wait: `NicDmaContext` reports False when a lease ends while
its read is unfinished.

**Status.** GPU DMA and NVMe DMA report before their flush returns, so a
retrieve without peer-owned objects is answered when the handler returns.
A retrieve with peer-owned objects is answered when `NicDmaContext`
reports.

| Memory tags of the object's L1 | Engine | `stage` | Full-chunk copy path |
|---|---|---|---|
| `(DRAM, LOCAL)`, `(CXL, LOCAL)` (Device-DAX), `(CXL, SHADOW)` (a borrow from shared CXL memory); also an object no L1 owns | GPU DMA | host/GPU copy on the stream | `direct` when usable, else `kernel` (native plan, or per batch without it) |
| `(GDS, LOCAL)` | NVMe DMA | file read or write on the stream | `kernel`, per batch |
| `(DRAM, SHADOW)`: owned by a peer | NIC DMA | none: read off the stream by `NicDmaContext` | `kernel`, per batch, after the reads landed |

`select_engine` reads the owner id on the object (`get_l1_manager`), asks
the storage manager for that L1's tags (`StorageManager.get_l1_memory_tags`,
handed over in `build_dma_contexts`) and looks the engine up in
`ENGINE_BY_MEMORY_TAGS`. The object's class decides nothing: a
`BorrowedMemoryObj` of a `(CXL, SHADOW)` L1 has a host pointer and is moved by
GPU DMA. Tags without an entry raise `KeyError`.

`split_into_runs` cuts the group's chunks into consecutive runs of one engine
and each copy path gets its run as a `[start, end)` chunk range over the full
object list, so block-id positions stay absolute. Runs are consecutive because
a kernel launch takes its batch's block ids as one contiguous slice. A missing
entry (a chunk outside the sliding window, or a failed allocation on store)
joins the next object's run.

```
objects:  host host | storage storage | host host
runs:     GPU DMA [0,2) -> NVMe DMA [2,4) -> GPU DMA [4,6)   (in order, one stream)
```

A group whose objects are all of one type is a single run, which is what
every single-L1 deployment sees: the result is the same as before the split.

### Dispatch workflow

`transfer_kv_per_object_group` is called once per object group. It splits
the chunks into runs and offers each run to its engine's context
as a `BulkyTransfer` (`maybe_execute_bulky_transfer`); a run the context does
not take is staged per batch, one `StepTransfer` each. The direct copy and
the native plan bypass `stage`, so they are
`GpuDmaContext.maybe_execute_bulky_transfer`'s own choice.

```mermaid
flowchart TD
    H["STORE / RETRIEVE handler<br/>downsample_and_stage_block_ids"]
    D["transfer_kv_per_object_group<br/>one call per object group"]
    S["split_into_runs<br/>select_engine on each chunk's L1 object"]
    R{"next run<br/>engine, start, end"}
    G1{"GpuDmaContext: batch memcpy available<br/>and direct_transfer_supported?"}
    G2{"GpuDmaContext: native<br/>plan executor available?"}
    GD["run_direct_transfer<br/>one batched copy per chunk,<br/>host memory to or from the pages"]
    GP["run_object_group_transfer_plan<br/>staging copies and kernels<br/>in one native call"]
    L["run_staged_loop, per batch"]
    ST["stage: the run's engine<br/>GPU DMA: host copy<br/>NVMe DMA: file read or write<br/>NIC DMA: read by its context"]
    K["block transfer kernel<br/>staging slots to or from the pages"]
    E{"more runs?"}
    Q["work is queued on the context's stream"]
    U["transfer_unfull_chunk<br/>select_engine on its object"]
    UK["unfull-chunk kernels"]

    H --> D --> S --> R
    R --> G1
    G1 -->|yes| GD
    G1 -->|no| G2
    G2 -->|yes| GP
    G2 -->|no| L
    L --> ST
    ST --> K
    GD --> E
    GP --> E
    K --> E
    E -->|yes| R
    E -->|no| Q
    H --> U
    U --> ST
    U --> UK
```

- **Order.** Runs are issued in chunk order, all on the cache context's
  stream, staged in the cache context's slots.
- **Host memory** is decided per run, not per group: a run of host-memory
  chunks next to a storage-backed run still takes the direct path.
- **NVMe DMA** always uses the per-batch loop: its staging step is a file
  read or write, which the native plan cannot issue.
- **Skipped chunks.** On retrieve the loop does not stage the chunks of a
  batch that `skip_first_n_tokens` covers entirely; the kernel skips them.
- **Store.** Each batch is a D2H step: kernels, then stage out.
- **NIC DMA** always uses the per-batch loop, on retrieve only: a store
  step of objects a peer owns raises `NotImplementedError`.
- **Errors.** A retrieve raises on a missing object; a store skips the batch
  that contains one.
- **Partial work.** When a later run raises, the earlier runs are already
  queued. The handler marks the retrieve failed, so the blocks are not used.
- **One thread per context.** The handlers' client affinity makes one thread
  drive a context's stream and staging slots; the engines rely on it. The
  late work of a retrieve that returned a pending `Deferred` also runs on
  that thread, between handlers, but the client's later handlers do not
  wait for it.

### NIC DMA

An object of a `(DRAM, SHADOW)` L1 is owned by a peer
(`--p2p-load-mode gdr`, see
[GDR peer adapter](../distributed/l2_adapters/gdr_peer_l2_adapter.md)).
`NicDmaContext` reads it over the transfer channel into staging slots of
its own, and the step's kernels scatter it from there.

```mermaid
sequenceDiagram
    participant W as affinity worker
    participant N as watcher thread
    participant P as peer
    W->>W: retrieve 1: keep its steps, copy their block ids
    W->>W: flush: record start event on the cache stream, queue the steps
    W->>P: wave 1 (retrieve 1) into free slots, read_many per peer
    Note over W: handler returns a pending Deferred
    W->>W: retrieve 2: keep, flush, queue
    W->>P: wave 2 (retrieve 2) into other free slots
    W->>W: retrieves 3, 4: slots full, steps wait in the queue
    N-->>W: wave 1 landed
    W->>W: NIC stream waits for retrieve 1's start event, queue its kernels, on_done(True)
    N-->>W: wave 1 kernels finished: its slots are free
    W->>P: wave 3 (retrieves 3 and 4) in one read_many per peer
```

- **Slots.** `max(2 * max_batch_size, 512 MiB / chunk bytes)` slots,
  registered when the engine registers its KV cache. Flushed steps of every
  retrieve wait in one queue. Whenever slots are free, a wave takes steps
  from the queue's head, each into the first consecutive free slots it fits,
  at most half the slots per wave, so two waves of a large retrieve still
  overlap. Small retrieves start reading at once while slots are free, and
  share a wave and a `read_many` per peer once the slots are full. A step's
  slots are reused once the event after its wave's kernels completes.
- **Streams.** The kernels go on the context's own stream. At its flush a
  retrieve records an event on the cache context's stream (after its block
  id copy, its producer-event wait and its on-stream steps); the NIC stream
  waits for that event before the retrieve's first kernels, or before it
  reports if none ran (a failed read, an abort). A retrieve reports when its
  last kernels are queued; the completion event is then recorded on the NIC
  stream.
- **Threads.** A watcher thread polls reads, leases and events; the kernels
  are queued on the affinity worker. No stream waits on a host-written value.
- **Failure.** Once a wave's reads settled, a failed read, or one whose lease
  ended mid-read, fails the retrieves it read for; the other retrieves of the
  wave go on. A failed retrieve's later steps are dropped. Slots are reused
  only after their read stopped. If the queue's head does not fit and every
  wave in flight holds such a read, the head's retrieve fails at once.
- **Close** fails the queued retrieves, waits for reads and kernels in
  flight, then deregisters. Store is not supported.

## Problem

STORE/RETRIEVE moves each chunk between a pinned host memory object
(`[kv, layer, tokens, nh*hs]`) and the engine's paged KV buffers. The
default path stages every chunk through a GPU temp buffer with
`cudaMemcpyAsync` and scatters/gathers it with the
`multi_layer_block_kv_transfer` kernel (grid `(kv, blocks, layers)`, one
thread block per paged block). When blocks are huge and few -- Kimi Linear
with vLLM's 1024-token MLA pages has 7 blocks of 1.1 MB per chunk -- the
kernel runs 7 thread blocks and moves data at ~24 GB/s, about half the
staging copy's line rate, so the kernel dominates the transfer.

## Two copy paths

| | `kernel` (fallback) | `direct` (preferred when usable) |
|---|---|---|
| Mechanism | `cudaMemcpyAsync` to temp buffer + block kernel | one `cudaMemcpyBatchAsync` per chunk, host <-> pages |
| GPU resources | temp buffer (4 slots), SMs | copy engine only |
| CPU cost | ~1 launch + 1 copy per chunk | ~0.6 us per (kv, layer, block) entry |
| Layouts | all `EngineKVFormat`s | token-major, contiguous block: formats 0, 1, 2, 3, 4, 5, 9, 11, 13, 18 |
| Requirements | any CUDA / HIP | CUDA runtime and driver >= 12.8, or ROCm/HIP >= 7.15 (opt-in) |

On ROCm the direct path is **opt-in**: it is built when HIP >= 7.15 but stays
disabled at runtime unless `LMCACHE_ROCM_ENABLE_BATCH_MEMCPY` is set to a
non-zero value. The compile-time `HIP_VERSION` guard cannot prove the op is
functional -- some HIP builds link `hipMemcpyBatchAsync` but return
`hipErrorNotSupported` at runtime -- so `batch_memcpy_supported()` requires the
explicit opt-in before selecting the copy-engine path. Even when opted in, the
probe additionally requires
`hipDeviceAttributeCanUseHostPointerForRegisteredMem == 1`: the batched copy
engine dereferences the `hipHostRegister`'d host operand directly, so on
configs where a registered host VA is not device-addressable (attribute `0`,
observed on some MI300/MI355 ROCm builds) the batched D2H/H2D copy faults with a
GPU memory access fault, and the connector must fall back to the staging kernel.
Some ROCm builds report the attribute as `0` even though the registered host VA
is device-addressable (e.g. MI355X, ROCm 10 / HIP 7.15). On such platforms,
after `tests/v1/platform/devices/cuda/test_direct_copy_transfer_gpu.py` and
`test_direct_copy_planner_gpu.py` pass, set `LMCACHE_ROCM_FORCE_BATCH_MEMCPY`
to a non-zero value (together with `LMCACHE_ROCM_ENABLE_BATCH_MEMCPY`) to skip
the attribute check.
CUDA behaviour is unchanged (gated purely on the 12.8 runtime/driver check).

Every eligible format is affine in (kv plane, layer, block):
`address = base(kv, layer) + kv * kv_stride + layer * layer_stride +
block_id * block_stride`. `resolve_block_addressing` in
`mp_mem_kernels.cu` fills this table once per kernel group with strides
mirroring the kernel's `calculate_engine_global_offset` (so the padded
`block_stride_elems` of pool-shared MLA rows is honoured the same way); the
per-entry loop then has no format branches. Eligibility depends on the
geometry as well as the format, so `direct_copy_format_supported` takes the
kernel group's shape desc. An HND block (heads before tokens) with a single
head, `[1, bs, hs]`, holds the same bytes as the NHD block `[bs, 1, hs]`, so
formats 6, 7, 8 and 12 share the addressing of their NHD twins 1, 2, 0 and 13 when
`nh == 1` (DeepSeek-V4's latent cache, or any GQA model at one KV head per
rank). Multi-head HND, blocked-scale and per-layer (K, V)-tuple layouts are
rejected because their paged block is not one contiguous `[bs, nh*hs]` run.

Host ranges are split at `LazyMemoryAllocator.PIN_CHUNK_SIZE` boundaries of
the allocator's virtual offset, exactly as `lmcache_memcpy_async` does: each
64 MB pin chunk is a separate `cudaHostRegister` region and a copy spanning
two of them fails with `cudaErrorInvalidValue`.

## Flow (direct path)

```
handler (store/retrieve)
  |- downsample_and_stage_block_ids  -> device tensors (kernel path)
  |                                   + mutated host lists (direct path)
  `- transfer_kv_per_object_group(..., block_ids_host)
       `- for each run of host-memory chunks
            |- batch_memcpy_available      -> build + driver support (once, at import)
            |- direct_transfer_supported   -> per run
            `- run_direct_transfer
                 |- DirectCopyGroupSpec per kernel group: host layer pointers,
                 |  shape desc, format, slots/chunk, byte offset in object,
                 |  host block ids
                 |- DirectCopyObject per chunk: host ptr, allocator offset,
                 |  size, chunk index, per-group skip blocks
                 `- device_ops.execute_direct_copy_transfer (one GIL release)
                      for each object: expand entries -> split at pin
                      boundaries -> cudaMemcpyBatchAsync(stream)
```

Window skipping (`num_objects_to_skip`) and `skip_first_n_tokens` follow
the same rules as the staged planner, evaluated per chunk (the direct path
has no batch of 4; the skip is `recalculate_blocks_to_skip` of the chunk's
own skipped tokens).

## Selection

There is no configuration knob: the direct path is taken whenever it can be.
`batch_memcpy_available` reports the build- and driver-level support, resolved
once at import (`execute_direct_copy_transfer` exported, `batch_memcpy_supported()`
true), and `direct_transfer_supported` then checks the run of host-memory
chunks itself -- host block ids present, and every
kernel group of the object group on an eligible layout with a per-layer block
of at least 32 KB. Anything unmet falls back to `kernel`; an ineligible layout
or a block under the floor is logged once per layout and geometry, the rest at
debug level.

Callers that must stay on the kernel path pass no `block_ids_host`, which is
how the staged path is exercised in tests and how `qstore` keeps its existing
behaviour.

## Cost model

Measured on H200 (CUDA 13.0, driver 580): a batch entry costs ~0.6 us of
CPU and the copy engine starts only after the call returns, so per-chunk
time is `max(entries * 0.6 us, bytes / 55 GB/s)`. Break-even is ~34 KB per
entry; below that the kernel path is faster (see the floor table below).
For Kimi Linear's 1.1 MB blocks the direct path cut a 128k-token
store from 26.6 ms to 19.7 ms per rank (x0.74) and retrieve to x0.91.

`direct_transfer_supported` also applies a size floor: a kernel group whose
paged block is below 32 KB per layer (`bs * nh * hs * element_size`) stays on
the kernel path (the ~34 KB break-even rounded down to the smallest size
that measured faster). Measured through `transfer_kv_per_object_group` on H200
(256-token chunks, 32 per call), store time direct / kernel:

| per-layer block | 1-D (one tensor per layer) | 2-D (layers packed in the block) |
|---|---|---|
| 4 KB | 4.0x | |
| 8 KB | 2.7x | |
| 16 KB | 1.5-1.7x | |
| 18.7 KB (DeepSeek-V4.1 sliding window) | | 1.5x |
| 32-128 KB | 0.87-0.94x | 1.12-1.36x (37-131 KB) |

Common GQA deployments fall under the floor once the KV heads are split
across ranks: Step-3.7-Flash at TP 4 (16 KB bf16, 8 KB fp8) measured 1.7x and
3.0x, MiMo-V2.5 at TP 4 (20 KB) 1.5x, gpt-oss-120b at TP 8 (8 KB) 2.3x.

Packed layouts above the floor still take the 2-D path; the copy engine
moves strided 2-D rows more slowly than 1-D entries of the same size
(42.5 vs 50.6 GB/s at 131 KB rows), so they can lose to the kernel path.

## Testing

- `tests/v1/platform/devices/cuda/test_direct_copy_transfer_gpu.py`: bit-exact
  parity with the kernel path for every eligible format, both directions,
  multi-chunk plans with a skipped block prefix, a two-group object, padded
  MLA stride, and pin-boundary splitting; single-head HND layouts (including
  DeepSeek-V4.1's packed sliding-window block); rejection of multi-head HND
  layouts and out-of-range ids.
- `tests/v1/multiprocess/test_direct_transfer_dispatch.py`: eligibility and
  dispatch (CPU only).
- `tests/v1/multiprocess/test_transfer_engines.py`: memory tags to engine,
  the split into runs (including missing entries), the routing of each
  run with its chunk range, the unimplemented NIC engine, and `run_step`:
  an on-stream step is staged then launched, an off-stream step reaches
  its context at the flush, and `flush` reports each case (CPU only).
- `tests/v1/multiprocess/test_lmcache_driven_off_stream_steps.py`: the
  RETRIEVE handler completes a retrieve once and answers when its last
  context reports, also when a flush fails or raises (CPU only).
- `tests/v1/multiprocess/test_deferred_response.py`: a handler's `Deferred`
  reply is sent when it completes (CPU only).
- `tests/v1/multiprocess/test_staged_loop.py`: the per-batch loop's chunk
  range, block-id slices, skipped chunks, missing objects and the order of
  staging and kernels (CPU only, fakes).
- `tests/v1/multiprocess/test_direct_copy_planner_gpu.py`: a group split
  across engines gives the same bytes as one engine moving it whole, with
  the skipped prefix in a direct or a staged run and host runs on the
  direct copy or the native plan.
