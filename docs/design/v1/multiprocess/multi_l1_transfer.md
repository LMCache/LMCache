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
| `maybe_execute_bulky_transfer` | direct copy, else native plan, else False | False | False |
| `run_step` | default (on-stream) | default (on-stream) | keeps the step |
| `flush` | default (on-stream) | default (on-stream) | reads the kept steps, then queues their kernels |
| `abort` | default | default | drops the kept steps |
| `close` | nothing to release | nothing to release | waits for reads in flight, then deregisters its staging |

Every engine states its bulky-transfer path and what it releases; only
`run_step`, `flush` and `abort` have a default.

GPU DMA and NVMe DMA stage in the cache context's slots; NIC DMA has slots
of its own. All queue on the cache context's one stream.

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

No engine uses these yet.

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
    return ENGINE_BY_MEMORY_TAGS[get_l1_memory_tags(l1_manager_id)]
```

`get_l1_memory_tags` is `StorageManager.get_l1_memory_tags`: the storage
manager owns the id-to-L1 mapping. `register_kv_cache` hands the method to
`build_dma_contexts(cache_context, get_l1_memory_tags, l1_memory_tags)`
(the second is the tags of its L1s), which keeps the lookup with
the cache context's DMA contexts, so the transfer package needs no storage
manager and no global. An id the storage manager does not know raises
`LookupError`. Every L1 that exists today selects the engine it did before. No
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
- An engine that uses a stream or slots of its own, and the ordering between streams: #5701 is the first.
- Which thread queues a deferred scatter (NIC): the context's affinity thread or the engine's poller.
