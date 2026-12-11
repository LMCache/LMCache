# DMA Transfer Interface: One DMAContext per Engine

Status: **implemented**. The copy paths are described in
[lmcache_driven_transfer_copy_paths.md](lmcache_driven_transfer_copy_paths.md).

Goal: several L1s can be enabled at once. Shared transfer code branches on no
engine; each engine keeps its optimizations, and later its resources, in its
own module.

Scope: retrieve for every engine; store for GPU DMA and NVMe DMA.

## Why

- `dispatch.py` branched on `engine is TransferEngine.GPU_DMA` to pick the direct copy and the native plan.
- An engine had no object that lives with the cache context, so it had nowhere to keep streams or staging slots of its own.
- `select_engine` tested the object's class, so every `BorrowedMemoryObj` went to NIC DMA, also a borrow from shared CXL memory, which has a host pointer.

## Transfers

`transfer_kv_per_object_group` cuts an object group's chunks into runs of
consecutive chunks of one engine.

```python
# lmcache/v1/multiprocess/object_group_transfer/api.py
BulkyTransfer(memory_objs, object_group_id, chunk_range, skip_first_n_tokens,
              direction, batch_size, transfer_key, block_ids_gpu, block_ids_host)
StepTransfer(memory_objs, block_ids, staging_regions, launch_kernels, direction)
```

- A `BulkyTransfer` is one run, offered to its engine as a whole.
- If the engine does not take it, the run is split into `StepTransfer`s, one per batch: the objects to stage and the kernels of that batch. The unfull chunk is one step too.
- `StagingBuffer` (same file) is where a step's objects land; a cache context is one.

## The context

One `DMAContext` per engine, with the same lifecycle as the owning cache
context: built once for it and closed with it.

```python
# lmcache/v1/multiprocess/object_group_transfer/dma_context.py
class DMAContext(ABC):
    def __init__(self, engine, cache_context): ...

    @abstractmethod
    def maybe_execute_bulky_transfer(self, transfer: BulkyTransfer) -> bool:
        """Move the whole run by a path of its own; False: did nothing."""

    def run_step(self, step: StepTransfer) -> None:
        """H2D: stage, then kernels. D2H: kernels, then stage out."""

    def flush(self, on_done) -> None: ...   # reports when all is queued
    def abort(self) -> None: ...            # the retrieve failed: drop kept steps

    @abstractmethod
    def close(self) -> None: ...            # release what it holds
```

| | GPU DMA | NVMe DMA | NIC DMA |
|---|---|---|---|
| context class | `GpuDmaContext` | `NvmeDmaContext` | `NicDmaContext` |
| `maybe_execute_bulky_transfer` | direct copy, else native plan, else False | aligned I/O overlapped on slot streams, else False | False |
| `run_step` | default (on-stream) | default (on-stream), in its own slots | keeps the step |
| `flush` | default (on-stream) | default (on-stream) | reads the kept steps, then queues their kernels |
| `abort` | default | default | drops the kept steps |
| `close` | nothing to release | drains its slot streams, deregisters its slots | waits for reads in flight, then deregisters its staging |

Every engine states its bulky-transfer path and what it releases; only
`run_step`, `flush` and `abort` have a default.

GPU DMA stages in the cache context's slots and queues on its one stream.
NVMe DMA stages in slots of its own, registered with the GDS slab; see
[NVMe DMA](#nvme-dma-overlapped-aligned-io). NIC DMA reads into slots of its
own, registered with the transfer channel, and queues its kernels on the
cache context's stream.

`register_kv_cache` calls `build_dma_contexts(cache_context, ...)` once, on
whatever its `_create_cache_context` hook returned, so an override of the
hook needs no change. It builds GPU DMA and each engine an L1 of the server
selects, so NIC DMA, which registers staging when it is built, exists only on
a server with a DRAM shadow L1. Code that creates a cache context itself calls it
before the first transfer; a second call raises. The cache context holds the
contexts (`attach_dma_contexts`, `dma_context(kind)`) and its `close` closes
them first (`close_dma_contexts`). `lmcache/v1/platform` cannot import the
transfer package, so it sees them as `AttachedDMA` objects that only need
`close`.

`dma_context.py` also holds `RetrieveDMAContexts` and
`retrieve_dma_contexts`, which note the contexts one retrieve used and flush
them.

## Adding resources to an engine

An engine that needs a stream or staging slots of its own (GDS overlap in
#5701, the NIC DMA's reads) gets them from the cache context and keeps them
in its `DMAContext` subclass. Nothing outside the engine's module changes:
the step's callables take the staging they read from (`StagingBuffer`).

```python
# lmcache/v1/platform/base  (names no engine)
class BaseCacheContext:
    def allocate_dma_staging(self, slots, alignment=1) -> SlotStaging: ...
    def create_dma_stream(self): ...     # a new stream on the device

# an engine's module
class NvmeDmaContext(DMAContext):
    def __init__(self, engine, cache_context):
        super().__init__(engine, cache_context)
        self._stream = cache_context.create_dma_stream()
        self._staging = cache_context.allocate_dma_staging(slots, alignment=4096)
        register_gds_gpu_buffer(self._staging.buffer)

    def close(self): ...                 # drain its stream, deregister
    def maybe_execute_bulky_transfer(self, run): ...     # its own path
```

- `SlotStaging` lays its slots out like the cache context's own, so a slot holds an object exactly as before; each object group in each slot starts on a multiple of `alignment` bytes, so an engine that reads in aligned pages (NIXL) can read every group of a hybrid model's chunk. `buffer` is the one allocation, for the engine's driver to register.
- `create_dma_stream` returns a new stream on `cuda` (also `rocm`), `gcu`, `musa`, `npu` and `cpu` (a `StubStream`); a backend without the override returns the context's own stream.
- The engine orders its stream against the cache context's stream and drains it in `close`, which runs before the cache context releases its KV mappings.

NVMe DMA uses both.

## Which engine

The memory tags of the object's L1 decide, not the object's class:

```python
# engines.py
ENGINE_BY_MEMORY_TAGS = {
    (DRAM, LOCAL):  GPU_DMA,
    (CXL,  LOCAL):  GPU_DMA,    # Device-DAX
    (GDS,  LOCAL):  NVME_DMA,
    (DRAM, SHADOW): NIC_DMA,    # a peer's DRAM
    (CXL,  SHADOW): GPU_DMA,    # a borrow from shared CXL memory: host pointer
}

def select_engine(cache_context, memory_obj) -> TransferEngine:
    l1_manager_id = memory_obj.get_l1_manager()     # stamped at reserve
    if l1_manager_id is None:                       # no L1 owns it: host memory
        return GPU_DMA
    return ENGINE_BY_MEMORY_TAGS[l1_memory_tags[l1_manager_id]]
```

`l1_memory_tags` is the tags of the server's L1s by L1 manager id; the L1
topology is fixed at startup. `register_kv_cache` takes it from
`StorageManager.l1_memory_tags()` and hands it to `build_dma_contexts(cache_context,
l1_memory_tags)`, which builds a context for each engine those tags select
and keeps the mapping with the cache context's DMA contexts, so the transfer
package needs no storage manager and no global. An id that is not in it
raises `KeyError`. Every L1 that exists today selects the engine it did before. No
L1 reports `(CXL, SHADOW)` yet; the entry is covered by a test double.

## Dispatch

```python
# transfer_kv_per_object_group
for engine, start, end in split_into_runs(cache_context, memory_objs):
    transfer = BulkyTransfer(...)
    if maybe_execute_bulky_transfer(engine, cache_context, transfer):  # its own path
        continue
    run_staged_loop(..., run_step=partial(run_step, engine, cache_context))
```

`run_staged_loop` builds one `StepTransfer` per batch, for stores too
(`direction`), and names no engine. `maybe_execute_bulky_transfer` returning
False before it did anything is the shape #5701's `stage_overlapped` has
today, so that body can become
`NvmeDmaContext.maybe_execute_bulky_transfer`.

## Not done here

- A registry (`register_dma`) replacing the engine tables: left out to keep this change small.
- Overlap across the cache contexts of one slab (TP ranks): #5701 planned it as its part 2.
- Which thread queues a deferred scatter (NIC): the context's affinity thread or the engine's poller.

## NVMe DMA: overlapped aligned I/O

The design and the measurements are Dongjoo Seo's (DongDongJu), from
[#5701](https://github.com/LMCache/LMCache/pull/5701); this is that change
on the `DMAContext` interface, in `NvmeDmaContext`.

- **Slots.** The context allocates its own `SlotStaging`
  (`allocate_dma_staging`, 64 KiB alignment) and registers each slot with
  GDS as a buffer of its own, so no registered region spans two slots. The
  cache context's staging is no longer registered. Cost: one more buffer of
  `max_batch_size` chunks per cache context on a server with a GDS L1.
- **Slot streams.** With `io_concurrency > 0` the context opens that many
  streams (`create_dma_stream`) and registers them as aligned. On CUDA each
  is private, not from torch's pool, and a slab's aligned stream has one
  owner: a second owner would consume the first one's results in
  `synchronize_and_check`. A stream the slab refuses turns overlap off.
- **Eligible run.** One `GDSMemoryObject` per chunk, all of one slab with
  `io_concurrency > 0`, each the size of its staging region with whole
  aligned pages of slab space. A retrieve also needs host block ids with no
  block written twice. Any other run is staged in order.
- **Overlap.** Chunk i goes to slot stream i % n, after the cache context's
  stream. A read is checked (`synchronize_and_check`), then scattered and
  waited for before its slot is reused. A write is gathered, zero-padded to
  a page, written, and checked. Nothing is in flight when the run returns.
- **Failure.** A short transfer raises `GdsIOError` after every slot stream
  drained. If one cannot be drained, the context raises
  `UnconfirmedDMAError` and never uses or frees its slots again. `retrieve`
  then keeps the read locks and `store` keeps the write reservations, and
  both raise, so the engine gets no completion event.
- **Config.** `--gds-l1-io-concurrency` / `io_concurrency` (0 to 4, default
  0). It needs a backend with aligned streams (cuFile, flag 0x8 on top of
  0x7) and direct IO; otherwise the slab logs a warning and stays at 0.
