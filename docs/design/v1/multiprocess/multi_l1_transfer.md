# DMA Transfer Interface: One DMAContext per Engine

Status: **implemented** for GPU DMA and NVMe DMA; NIC DMA is a placeholder
that rejects its steps. The copy paths are described in
[lmcache_driven_transfer_copy_paths.md](lmcache_driven_transfer_copy_paths.md).
Still open: GDS overlap (#5701) as `NvmeDmaContext.transfer_run`, and the NIC
DMA's reads (GDR 4/4).

Goal: several L1s can be enabled at once. Shared transfer code branches on no
engine; each engine keeps its optimizations and its resources in its own
module.

Scope: retrieve for every engine; store for GPU DMA and NVMe DMA.

## Why

- `dispatch.py` branched on `engine is TransferEngine.GPU_DMA` to pick the direct copy and the native plan.
- Every engine staged into the cache context's one buffer on its one stream, and the handler registered that whole buffer with GDS even on a host-memory-only server.
- `select_engine` tested the object's class, so every `BorrowedMemoryObj` went to NIC DMA, also a borrow from shared CXL memory, which has a host pointer.

## The split

What every engine writes into stays in the cache context. What engines
contend for is owned by one `DMAContext` per engine, built once per cache
context.

```mermaid
flowchart TD
    subgraph CC["Cache context: one per vLLM instance, shared"]
        T["KV target<br/>KV pointers, layouts, formats, block ids"]
        E["READY event, completion event<br/>the stream, primary slots"]
    end
    CC --> G["GpuDmaContext<br/>the primary slots"]
    CC --> N["NvmeDmaContext<br/>slots of its own, registered with GDS<br/>only if a GDS L1 is enabled"]
    CC --> I["NicDmaContext<br/>placeholder"]
```

```python
# lmcache/v1/platform/base/dma_resources.py  (names no engine)
@dataclass(frozen=True)
class DMAContextSpec:               # what an engine asks the cache context for
    slots: int                      # staging slots, one chunk each; 0: the cache context's own

class BaseCacheContext:
    def allocate_dma_resources(self, spec) -> (staging, buffers): ...
    def attach_dma_contexts(self, contexts): ...
    def dma_context(self, kind): ...

# lmcache/v1/multiprocess/object_group_transfer/dma_context.py
class DMAContext:                   # the on-stream default
    def __init__(self, engine, cache_context, staging, buffers): ...

    @classmethod
    def spec(cls, cache_context) -> DMAContextSpec | None:
        """What the engine asks for; None: no enabled L1. Default: 0 slots."""

    def transfer_run(self, run: TransferRun) -> bool:
        """Move a whole run by a path of its own. Default: False."""

    def run_step(self, step: TransferStep) -> None:
        """H2D: stage, then kernels. D2H: kernels, then stage out."""

    def flush(self, on_done) -> None: ...   # reports when all is queued
    def close(self) -> None: ...            # release what it registered
```

`engines.py` keeps the `DMAEngine` classes (`stage` only) and one table,
`DMA_CONTEXT_TYPES`, from engine kind to context class.
`register_kv_cache` calls `build_dma_contexts(cache_context)` once, on
whatever its `_create_cache_context` hook returned, so an override of the
hook needs no change. Code that creates a cache context itself calls it
before the first transfer; a second call raises. For each kind
it asks the context class for its spec, has the cache context allocate it,
constructs the context and attaches it. `get_dma_context(cache_context, kind)`
returns it; a kind with no enabled L1 raises `LookupError`.

`lmcache/v1/platform` cannot import the transfer package, so the cache
context holds the contexts as opaque `AttachedDMA` objects that only need
`close`.

## What each engine does

| | `GpuDmaContext` | `NvmeDmaContext` | `NicDmaContext` |
|---|---|---|---|
| spec | default: the cache context's slots | `None` without a GDS slab; else `max_batch_size` slots | default |
| driver registration | none | its slots, with GDS, in `__init__`; released in `close` | none |
| `transfer_run` | direct copy, else native plan, else False | default (False) | default |
| `run_step` | default | default | rejects the step: not implemented |

GPU DMA does not get a second buffer, so a host-memory-only server
allocates exactly as before.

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

def select_engine(memory_obj) -> TransferEngine:
    l1_manager_id = memory_obj.get_l1_manager()     # stamped at reserve
    if l1_manager_id is None:                       # no L1 owns it: host memory
        return GPU_DMA
    return ENGINE_BY_MEMORY_TAGS[get_l1_memory_tags(l1_manager_id)]
```

`get_l1_memory_tags(l1_manager_id)` (`lmcache/v1/distributed/l1_manager`)
returns the tags of the open L1 with that id and raises `LookupError` for a
closed one. Every L1 that exists today selects the engine it did before. No
L1 reports `(CXL, SHADOW)` yet; the entry is covered by a test double.

## Dispatch

```python
# transfer_kv_per_object_group
for engine, start, end in split_into_runs(memory_objs):
    run = TransferRun(...)
    if transfer_run(engine, cache_context, run):    # the engine's own path
        continue
    run_staged_loop(..., run_step=partial(run_step, engine, cache_context))
```

`run_staged_loop` builds one `TransferStep` per batch, for stores too
(`direction`), and names no engine. `transfer_run` returning False before it
did anything is the shape #5701's `stage_overlapped` has today, so that body
can become `NvmeDmaContext.transfer_run`.

## Stream order

Every engine queues on the cache context's one stream, as before, so runs
stay ordered without any event. A stream of its own comes with the engine
that first needs one: #5701 creates and orders its slot streams inside
`NvmeDmaContext`.

## Platform side

`allocate_dma_resources(spec)` is generic: `SlotStaging` lays slots out from
the context's own `get_kernel_group_shape_dtype`, so a slot holds an object
exactly as the context's own slots do. A device backend adds two lines at
most:

| Backend | Cache context | Change |
|---|---|---|
| `cuda` (also `rocm`), `gcu`, `musa` | `GPUCacheContext`, `GcuCacheContext`, `MUSACacheContext` | `registers_dma_slots = True`; `close` closes the DMA contexts first |
| `npu`, `cpu` | `NpuCacheContext`, `CPUCacheContext` | `close` closes the DMA contexts first |
| `hpu`, `mlu`, `neuron`, `rbln`, `supa`, `xpu` | none | unchanged |

An engine is handed buffers to register only where `registers_dma_slots` is
set, the backends that implement `register_staging_buffer`. Elsewhere the
NVMe DMA gets slots but registers nothing, as before.

The cache context keeps its own stream and staging API (`stream`,
`get_temp_*`, `max_batch_size`, `register_staging_buffer`): CacheBlend and
out-of-tree contexts use it.

## Not done here

- A registry (`register_dma`) replacing the engine tables: left out to keep this change small.
- A stream per engine, their ordering, and slot alignment: #5701 adds them with its overlap.
- Which thread queues a deferred scatter (NIC): the context's affinity thread or the engine's poller.
