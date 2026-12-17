# LMCache-Driven Transfer: Engines and Copy Paths

Package: `lmcache/v1/multiprocess/object_group_transfer/` (eligibility and
planning) driven from `lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py`
(the STORE/RETRIEVE handlers), native side `csrc/cuda/mp_mem_kernels.cu`.

| Module | Holds |
|---|---|
| `planning.py` | batching, block-id downsampling, skip arithmetic shared by every path |
| `direct_copy.py` | the `direct` path: eligibility and planner, for runs of full chunks and for the unfull chunk (`run_unfull_chunk_direct_transfer`) |
| `staged_copy.py` | the `kernel` path: as one native plan, or one batch at a time (`run_staged_loop`) |
| `engines.py` | which transfer engine moves an object, the split of a group into same-engine runs, the `DMAEngine` protocol, the context class of each engine (`DMA_CONTEXT_TYPES`), `build_dma_contexts` / `get_dma_context`, and `maybe_execute_bulky_transfer` / `run_step`, which give a run or a step to the engine's context, and `maybe_execute_unfull_chunk_transfer`, which offers it the unfull chunk |
| `api.py` | The data a transfer is made of: `BulkyTransfer` (a run of consecutive chunks of one engine, offered to the engine as a whole), `UnfullChunkBulkyTransfer` (the unfull chunk's object, offered the same way, with the fitted host block ids and where each block run sits in the object), `StepTransfer` (one batch of it: objects, kernels, direction), and the `StagingBuffer` a step lands in |
| `dma_context.py` | `DMAContext`: one engine's side of a cache context (`maybe_execute_bulky_transfer`, `maybe_execute_unfull_chunk_transfer`, `run_step`, `settle`, `flush`, `close`), and `retrieve_dma_contexts` / `RetrieveDMAContexts` (the contexts one retrieve uses). See [multi_l1_transfer.md](multi_l1_transfer.md) |
| `gpu_dma.py` | `GpuDmaEngine`: host/GPU copies queued on the stream; `GpuDmaContext`, which picks the direct copy and the native plan for a run, and the direct copy for the unfull chunk |
| `nvme_dma.py` | `NvmeDmaEngine`: GDS slab reads and writes; `NvmeDmaContext`, which stages every batch through `run_step` |
| `nic_dma.py` | `NicDmaEngine`, a placeholder: its `stage` raises `NotImplementedError`; `NicDmaContext`, whose `run_step` raises `NotImplementedError` too |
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
and the staged path of `transfer_unfull_chunk` use the same engines:

```
retrieve:  stage(engine, objects -> regions)   then the caller's kernels
store:     the caller's kernels                then stage(engine, regions -> objects)
```

Every engine implements the `DMAEngine` protocol, which has that one method,
so the three keep the same interface. Each is a class in its own module:
`GpuDmaEngine` queues host/GPU copies and `NvmeDmaEngine` queues GDS slab
reads and writes, both on the stream. `engines.stage(engine, ...)` looks the
engine up and calls it. They are separate because their tuning and failure handling differ,
even where the code is short today. `nic_dma.py` is a placeholder: objects a
peer owns select `NicDmaEngine`, whose `stage` raises
`NotImplementedError` until the engine is added.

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
        on_done(DMAFlushResult.OK)
```

| Engine | When its bytes are in the staging | Its context |
|---|---|---|
| GPU DMA, NVMe DMA in order (on-stream) | The copy is queued on the stream, which orders the kernels after it. | The default `run_step`: staged and launched at once, in the engine's own slots. |
| NVMe DMA with `io_concurrency` > 0 (off-stream) | Each read is checked on the host before its scatter is queued. | `NvmeDmaContext`: runs and steps are queued for its pipeline thread; `flush` reports once nothing of the retrieve is in flight. See [multi_l1_transfer.md](multi_l1_transfer.md#nvme-dma-overlapped-aligned-io). |
| NIC DMA (off-stream) | They arrive by a path the stream does not wait for (a NIC writing into GPU memory), so the kernels cannot be queued yet. | `NicDmaContext`: it will keep each step in `run_step` and submit one batched read and the kernels in `flush`. The engine is not implemented yet, so `run_step` raises `NotImplementedError`. |

`engines.DMA_CONTEXT_TYPES` maps each `TransferEngine` to its context class;
with `_ENGINES` it is the only place that pairs an engine with its behaviour.
A new off-stream engine subclasses `DMAContext`, overrides `run_step` and
`flush`, and is listed there. Contexts are built once per cache context
(`build_dma_contexts`); `RetrieveDMAContexts` notes the ones a retrieve used.

A caller that can wait does not tell the two apart. It runs the transfers of
one retrieve inside `retrieve_dma_contexts()` and asks to be called back
once the outcome of all its device work is known:

```python
with retrieve_dma_contexts() as dma_contexts:
    ...  # the retrieve's transfers
    dma_contexts.flush(handler_outcome, on_done)
```

`RetrieveDMAContexts` holds each context the retrieve used. `flush` flushes
each once, also after a transfer raised (work may still be in flight), then
calls `on_done` once with the worst of `handler_outcome` and the contexts'
results. With only on-stream steps that is before `flush` returns.

| `DMAFlushResult` | Meaning | What the retrieve does |
|---|---|---|
| `OK` | every step's kernels are queued behind its bytes | completes |
| `FAILED` | a transfer failed; the cache context's stream waits for anything still in flight | fails; its read locks are released behind the completion event |
| `UNCONFIRMED` | a DMA may still be running and nothing waits for it | answers with `UnconfirmedDMAError`; its read locks are kept |

A context that defers takes a completion callback and knows nothing about
requests or responses. Its contract:

- It calls `on_done` once, on any thread, possibly after `flush` returned;
  a second call is ignored.
- It reports once the cache context's stream waits for whatever of this
  flush is still in flight, or `UNCONFIRMED`.
- When closed, it reports what it still holds.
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
either kind. It passes `_RetrieveCompletion.finish(outcome)` to
`dma_contexts.flush`; `finish` records the completion event behind the last
kernel, queues the read-lock release, publishes `MP_RETRIEVE_END` and
answers, once. On `UNCONFIRMED` it releases nothing: the reply is an
`UnconfirmedDMAError` and the engine gets no completion event.

Before it queues the unfull chunk, the handler compares its block ids with
the full chunks'. If a kernel group has a block in both, it calls
`dma_contexts.settle()` first: a context that is still scattering full
chunks returns only once they ran, so a late scatter cannot overwrite the
unfull chunk. `DMAContext.settle` does nothing for on-stream work.

A context that reports after its flush returned does so after the handler
returned, so the handler returns a `Deferred[tuple[bytes, bool]]`
(`lmcache/v1/multiprocess/deferred.py`) that `finish` completes; while it is
pending the pool holds the client's later handlers (see
[request_transport.md](transport/request_transport.md)). The handler lifts
that with `Deferred.allow_overlap()` when every context of the retrieve
answers `requests_may_overlap()` with True (default False): such a context
keeps its own slots, streams and block ids, so the next handler shares
nothing in flight. Replies may then arrive out of request order.

STORE does not use `retrieve_dma_contexts()`: each transfer returns with
nothing in flight, and the handler commits and answers before it returns.
Answering later was measured and dropped: stores then queued faster than
the disk took them.

A late report, as the NIC engine of part 4 will make it:

```mermaid
sequenceDiagram
    autonumber
    participant V as Inference engine
    participant T as Request server
    participant P as Affinity pool worker
    participant H as RETRIEVE handler
    participant D as RetrieveDMAContexts
    participant E as Off-stream DMAContext
    participant C as _RetrieveCompletion

    V ->> T: RETRIEVE
    T ->> P: submit(handler), returns a future
    P ->> H: retrieve(...)
    Note over H: inside entry.running_retrieve(): run the transfers, build C, entry.add_pending_retrieve(C)
    H ->> D: flush(handler_outcome, C.finish)
    D ->> E: flush(on_done), once per context
    Note over E: keeps its steps and starts the reads (on-stream contexts call on_done here)
    E -->> D: returns without reporting
    D -->> H: returns, C.finish not called yet
    H -->> P: Deferred, not completed
    Note over P: the worker serves other clients, this client's next request waits (unless the Deferred allows overlap)
    E ->> D: on_done(OK) once its kernels are queued, from any thread
    D ->> C: finish(OK) after the last context reported
    Note over C: record the event behind the kernels, release the read locks, publish MP_RETRIEVE_END
    C ->> P: Deferred.set_result((event handle, True)) posts a resume
    P -->> T: the worker completes the future, then runs the waiting requests
    T -->> V: reply
    Note over V: waits on the event, then reads the KV blocks
```

With only on-stream contexts, steps 9 and 10 happen inside step 5: `finish`
runs before the handler returns, and the `Deferred` is already completed.

A retrieve is always answered and its read locks released once: a flush
that raises or an error while completing answers False or the error.
Unregister, reap and shutdown close the `ContextEntry`, which waits for
handlers inside `ContextEntry.running_retrieve` (all of a retrieve's device
work), closes the DMA contexts so each reports what it had in flight, fails
the retrieves nobody reported, then closes the cache context; a handler
that gets there after the close is refused without touching the context.
Neither the reply nor the completion holds the entry, so IPC memory is still
reclaimed.

Not solved yet, for the NIC engine to settle: a failed or closed retrieve
does not yet tell an off-stream context to drop the steps it kept or stop
its reads. Nothing times out a context that never reports: its retrieve
stays unanswered and keeps its read locks, so an off-stream engine must
report every flush.

**Status.** NIC DMA has no engine yet, so a retrieve of a peer-owned
object fails at its first such step with `NotImplementedError`, as before
(no tokens reported, read locks released, the reply is False). The NVMe
context with `io_concurrency` > 0 reports after its flush returned; every
other context reports before, so those `Deferred`s are completed before the
handler returns.

| Memory tags of the object's L1 | Engine | `stage` | Full-chunk copy path |
|---|---|---|---|
| `(DRAM, LOCAL)`, `(CXL, LOCAL)` (Device-DAX), `(CXL, SHADOW)` (a borrow from shared CXL memory); also an object no L1 owns | GPU DMA | host/GPU copy on the stream | `direct` when usable, else `kernel` (native plan, or per batch without it) |
| `(GDS, LOCAL)` | NVMe DMA | file read or write on the stream | `kernel`, per batch |
| `(DRAM, SHADOW)`: owned by a peer | NIC DMA | not implemented; raises `NotImplementedError` | none |
| An `AssembledChunk` (row spans of other objects); its sources must be in `(DRAM, LOCAL)` or `(CXL, LOCAL)` L1s, or no L1 | Assembled DMA | one 2-D H2D copy per (source, kernel group) into the staging region | `kernel` (native plan when every source is pinned local host memory and the backend has a strided copy, else per batch) |

`select_engine` reads the owner id on the object (`get_l1_manager`), asks
the storage manager for that L1's tags (`StorageManager.get_l1_memory_tags`,
handed over in `build_dma_contexts`) and looks the engine up in
`ENGINE_BY_MEMORY_TAGS`. The object's class decides nothing: a
`BorrowedMemoryObj` of a `(CXL, SHADOW)` L1 has a host pointer and is moved by
GPU DMA. Tags without an entry raise `KeyError`. An assembled chunk is
recognized before any tag lookup: it has no L1 of its own.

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
    ST["stage: the run's engine<br/>GPU DMA: host copy<br/>NVMe DMA: file read or write<br/>NIC DMA: not implemented"]
    K["block transfer kernel<br/>staging slots to or from the pages"]
    E{"more runs?"}
    Q["work is queued on the context's stream"]
    U["transfer_unfull_chunk<br/>select_engine on its object"]
    UD{"engine's context takes it?<br/>GpuDmaContext: direct copy usable"}
    UDC["run_unfull_chunk_direct_transfer<br/>one batched copy, host memory<br/>to or from the pages"]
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
    U --> UD
    UD -->|yes| UDC
    UD -->|no| ST
    UD -->|no| UK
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
- **Unfull chunk.** `transfer_unfull_chunk` first offers the object to its
  engine's context as an `UnfullChunkBulkyTransfer`
  (`maybe_execute_unfull_chunk_transfer`). `GpuDmaContext` takes it by the
  direct copy under the same conditions as a run of full chunks (batch
  memcpy available, `direct_transfer_supported`); the other contexts keep
  the default, which declines. A declined object is one step, staged as
  drawn above. See `unfull_chunk.md`.
- **NIC DMA** is not implemented: a step of objects a peer owns, retrieve
  or store, reaches `NicDmaContext.run_step`, which raises
  `NotImplementedError`.
- **Errors.** A retrieve raises on a missing object; a store skips the batch
  that contains one.
- **Partial work.** When a later run raises, the earlier runs are already
  queued. The handler marks the retrieve failed, so the blocks are not used.
- **One thread per context.** The handlers' client affinity makes one thread
  drive a context's stream and staging slots; the engines rely on it. A
  retrieve that returned a pending `Deferred` keeps that: the client's later
  handlers wait for it, unless the `Deferred` allows overlap (NVMe: its
  pipeline thread alone drives the slots).

### NIC DMA

An object of a `(DRAM, SHADOW)` L1 is owned by a peer and has no local bytes. The planned engine
is off-stream (see "Retrieve steps"): it reads the objects of a step into
slots of a staging buffer it owns, over the transfer channel, and launches
the step's kernels once the reads landed:

```
peer DRAM --transfer channel--> engine's staging slot --kernel--> paged KV
```

That engine is not part of this package yet. `select_engine` already routes
peer-owned objects to `NIC_DMA`, and its steps already go to
`NicDmaContext`, so the copy paths do not change when it arrives
(RFC #6399).

### Assembled DMA

A chunk that is not stored in the reader's form (one TP rank's heads held by
objects stored at another TP size) arrives as an `AssembledChunk`
(`lmcache/v1/common/assembled_chunk.py`): per source object, one `RowSpan`
`(src_offset, dst_offset, width)` per kernel group. `AssembledDmaEngine`
(`assembled_dma.py`) stages it with one strided copy per (source, kernel group),
after merging parts of one source whose spans are adjacent in both rows:
`width` bytes per row, `kv_size * L * T` rows, source pitch = the source
row, destination pitch = the staging slot's row. The slot then holds an
ordinary chunk and the block kernel is unchanged:

```
source objects --2-D H2D, span columns only--> staging slot --kernel--> paged KV
```

PCIe moves only the reader's bytes, once. When the backend has a strided
copy (`device_ops.has_strided_copy()`), a pinned source is copied by pointer
with `device_ops.lmcache_memcpy_2d_async`, which batches the rows into one
`cudaMemcpy2DAsync`. Like the 1-D H2D copy (`gpu_ops.lmcache_memcpy_async_h2d`),
a source from the lazy allocator is split at its 64 MB pin chunks, a row
that straddles two of them copied in two parts; any other pinned source (a
shared L1, say) is copied in one piece. Every other case takes a
non-blocking strided tensor copy, which every device supports: a pageable
source, and every source on a backend without a strided copy, where the
portable `lmcache_memcpy_2d_async` would go row by row. A tensor copy of a
pinned source would first gather the columns on the CPU into pageable
memory, which is why it is not the default. A source must have host bytes
on this node: `AssembledDmaContext` refuses a step unless every source's L1
tags select GPU DMA with `LOCAL` residency (`engines.has_local_host_bytes`).
That refuses GDS and peer-owned objects, and also a borrow from shared CXL
memory, which GPU DMA moves but which has no local tensor or pointer. A
source whose host tensor is gone (an invalidated object) is refused too, and
every chunk's spans are checked before any copy is queued. The lookup view
counts a cross-TP hit by the same `has_local_host_bytes`.

Measured on one H200 node (pinned host memory, 32 chunks of 256 tokens,
every copy bit-exact), against a plain 1-D copy of the same bytes and a
copy of the whole source objects (which a device-side gather would then cut):

| Span width (TP pair) | 2-D copy | Whole sources | Bytes the whole-source copy moves |
|---|---|---|---|
| 1 KiB, 512 B (1->2, 2->4, 1->4, 4->2, 2->1) | 54-55 GB/s, the 1-D rate | 55 GB/s | 2-4x the 2-D copy (splitting); the same (gathering) |
| 256 B (1->8) | 44 GB/s (Qwen3-4B), 37 GB/s (Llama-3.1-70B) | 55 GB/s | 8x the 2-D copy |

At 512 B and wider the 2-D copy runs at full rate and moves the fewest
bytes. At 256 B it is 20-33% slower per byte but moves 1/8 of the bytes, so
it still takes about a fifth of the whole-source copy's time. Copying whole
sources and gathering on the GPU therefore never wins on these shapes, and
is not implemented.

Assembled chunks always take the kernel path: `AssembledDmaContext` never
takes the direct path. On the direct path each
(kv, layer, block) entry would become one 2-D entry per source, multiplying
entries that already cost ~0.6 us of CPU each.

A run whose sources are all pinned local host memory, on a backend with a
strided copy and the native plan, is queued by one
`run_object_group_transfer_plan` call, like a GPU DMA run without the direct
path. `assembled_dma.staging_copies` builds each batch's `StagingCopy`
descriptors; a 2-D copy is one with `height > 1`, `nbytes` bytes per row and
`src_pitch` / `dest_pitch` between rows, and the plan issues it with
`lmcache_memcpy_2d_async` (a one-row copy with `lmcache_memcpy_async`). Any other run is staged per batch as above.
Staging from Python costs a few native calls per batch, each releasing and
re-taking the GIL; while gRPC and P2P threads hold it (a burst of requests),
each re-take waits and the GPU idles. On one H200 node with Qwen3-4B,
16K-token prompts and 64 concurrent requests, TP 1 to TP 2 (assembled) had
a decode-side request p50 latency of 4.3-4.5 s against 3.0 s for TP 2 to TP 2;
with the plan it is 2.6 s, and the slowest retrieve fell from 499 ms to
68 ms.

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
- `tests/v1/multiprocess/object_group_transfer/test_direct_transfer_dispatch.py`:
  eligibility and dispatch (CPU only).
- `tests/v1/multiprocess/object_group_transfer/test_transfer_engines.py`: memory
  tags to engine, the split into runs (including missing entries), the routing
  of each run with its chunk range, the unimplemented NIC engine, and
  `run_step`: an on-stream step is staged then launched, an off-stream step
  reaches its context at the flush, and `flush` reports each case (CPU only).
- `tests/v1/multiprocess/modules/test_retrieve_completion.py`: the RETRIEVE
  handler completes a retrieve once and answers when its last context
  reports, also when a flush fails or raises; an unconfirmed DMA keeps the
  read locks (CPU only).
- `tests/v1/multiprocess/test_deferred_response.py`: a handler's `Deferred`
  reply is sent when it completes (CPU only).
- `tests/v1/multiprocess/object_group_transfer/test_staged_loop.py`: the
  per-batch loop's chunk range, block-id slices, skipped chunks, missing objects
  and the order of staging and kernels (CPU only, fakes).
- `tests/v1/multiprocess/object_group_transfer/test_direct_copy_planner_gpu.py`:
  a group split across engines gives the same bytes as one engine moving it
  whole, with the skipped prefix in a direct or a staged run and host runs on
  the direct copy or the native plan.
- `tests/v1/multiprocess/test_nvme_dma_context.py`: the NVMe context's
  overlap and its pipeline: queued runs, the flush outcomes, requests
  sharing the slots, close (CPU only, fakes).
