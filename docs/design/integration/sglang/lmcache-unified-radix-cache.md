# SGLang Unified Radix Cache Integration

## Summary

The SGLang unified radix cache integration connects SGLang's
`UnifiedRadixCache` to a standalone LMCache multiprocess (MP) server. It keeps
SGLang responsible for GPU-resident prefix metadata and GPU page allocation,
while LMCache independently manages CPU and remote cache tiers.
This is the only supported SGLang integration; legacy in-process and
pre-unified MP connectors are not supported.

The integration consists of two cooperating components:

- SGLang's `LMCacheUnifiedRadixCache`, which integrates asynchronous external
  lookup, retrieve, and store operations with the scheduler and radix tree;
- LMCache's `UnifiedLMCacheMPConnector`, which registers SGLang GPU tensors,
  translates SGLang cache groups into LMCache groups, communicates with the MP
  server, and synchronizes results across tensor-parallel (TP) and
  pipeline-parallel (PP) ranks.

The corresponding LMCache implementation is tracked by
[LMCache PR #4828](https://github.com/LMCache/LMCache/pull/4828).

## Goals and non-goals

### Goals

The design has the following goals:

1. Preserve `UnifiedRadixCache` support for multiple KV components.
2. Connect to an independent LMCache MP server without creating an in-process
   LMCache engine.
3. Keep LMCache-managed CPU and remote memory outside SGLang.
4. Register GPU KV tensors once at startup and route runtime transfers through
   the same LMCache-driven or engine-driven contexts used by vLLM.
5. Keep lookup and prefetch asynchronous. Preserve asynchronous device ordering
   where the selected transfer context supports it.
6. Make every scheduler rank reach the same admission or fallback decision when
   any TP or PP rank fails.
7. Confine layout adaptation to `LMCacheUnifiedRadixCache` and
   `UnifiedLMCacheMPConnector`, minimizing changes to general KV pools and
   attention implementations.

### Non-goals

The initial implementation does not:

- represent LMCache CPU or remote tiers in SGLang's radix tree;
- provide an in-process LMCache connector;
- use HiCache's host pool or `HybridCacheController`;
- overlap individual layer loads with model execution.

## Ownership boundary

The primary difference from SGLang's other cache implementations is where
non-GPU state lives:

| Implementation | Local radix tree | SGLang-managed L2 | External storage | GPU population |
| --- | --- | --- | --- | --- |
| `RadixCache` | GPU prefix tree | None | None | Data is already resident |
| HiCache / `UnifiedRadixCache` | GPU and host metadata | SGLang host pool | Optional L3 | L2 to L1, with per-layer overlap |
| `LMCacheUnifiedRadixCache` | SGLang GPU-resident data only | None | LMCache-managed CPU or remote tiers | LMCache MP writes through the selected transfer context |

For `LMCacheUnifiedRadixCache`, every LMCache tier is external to SGLang's
tree. SGLang treats retrieved data as locally available only after the transfer
has succeeded and the destination GPU slots are about to become owned by the
request or radix tree.

The SGLang class hierarchy is:

```text
BasePrefixCache
      |
      `-- UnifiedRadixCache
                |
                `-- LMCacheUnifiedRadixCache
```

The subclass reuses the device tree, FULL/SWA/MAMBA components, GPU allocator,
and node locks. It does not initialize a HiCache host pool.

## Code map

### SGLang

| Area | File |
| --- | --- |
| LMCache operations and unified radix cache integration | `python/sglang/srt/mem_cache/lmcache_unified_radix_cache.py` |
| Device tree, components, allocators, and node locks | `python/sglang/srt/mem_cache/unified_radix_cache.py` |
| Request admission and prefetch polling | `python/sglang/srt/managers/scheduler.py` |
| Deferred Mamba copy-on-write | `python/sglang/srt/managers/schedule_batch.py`, `python/sglang/srt/model_executor/model_runner.py` |

### LMCache

| Area | File |
| --- | --- |
| SGLang group mapping, MP RPC, transfer events, and rank synchronization | `lmcache/integration/sglang/unified_lmcache_mp_connector.py` |
| Server lookup and prefetch | `lmcache/v1/multiprocess/modules/lookup.py` |
| LMCache-driven registration, store, and retrieve | `lmcache/v1/multiprocess/modules/lmcache_driven_transfer.py` |
| Engine-driven registration, store, and retrieve | `lmcache/v1/multiprocess/modules/engine_driven_transfer.py` |
| Worker-side transfer selection and gather/scatter | `lmcache/v1/client/transfer_context/` |
| Engine-group registration contract | `lmcache/v1/common/group_view.py` |
| Server-side transfer grouping | `lmcache/v1/common/kv_layer_groups.py` |

## Configuration and initialization

SGLang enables the integration with:

```text
--enable-lmcache
--lmcache-config-file <path-to-lmcache-config>
```

The integration supports only MP mode and requires a standalone LMCache
server. `--enable-lmcache` selects `LMCacheUnifiedRadixCache`; the configuration
file supplies the MP server address through LMCache's native top-level
`mp_host` and `mp_port` fields. The transfer mode can use the same
`lmcache.mp.mp_transfer_mode` name as vLLM. For example:

```yaml
mp_host: 127.0.0.1
mp_port: 5555
extra_config:
  lmcache.mp.mp_transfer_mode: engine_driven
```

When `lmcache.mp.mp_transfer_mode` is absent, the transfer-context factory may
still use `LMCACHE_MP_TRANSFER_MODE`; otherwise CUDA defaults to the existing
LMCache-driven handle path. The MP server must enable a compatible mode; for
the example above, start it with `--supported-transfer-mode engine_driven` (or
`auto`). The shared engine-driven context currently supports only one transfer
group, matching the vLLM connector limitation, so hybrid FULL/SWA/MAMBA layouts
must use `auto` or `lmcache_driven`. LMCache is incompatible with
`--enable-hierarchical-cache` and
`--enable-unified-cache-external-linker`, and requires radix caching to remain
enabled.

When SGLang supplies a model revision, the connector adds it as
`lmcache.tag.revision` to every cache key, including lookup, store, retrieve,
and lock release. The MP server incorporates the tag into the stored object
identity. The model path and world size still identify the registered KV
layout, so revisions that share a registration must have compatible layouts.
If SGLang starts without `--revision`, the connector omits
`lmcache.tag.revision`, so requests can still hit KV entries stored before
revision tagging was added.

Use a full commit hash for `--revision`. The cache tag for a branch name is
the name itself, so after the branch moves to a new commit, a deployment
using that name can still hit KV entries generated by the previous weights.

Initialization follows this sequence:

```mermaid
sequenceDiagram
    participant R as Cache registry
    participant C as LMCacheUnifiedRadixCache
    participant U as UnifiedRadixCache
    participant M as UnifiedLMCacheMPConnector
    participant S as LMCache MP server

    R->>C: Construct cache
    C->>U: Initialize device tree and components
    C->>C: Resolve registered groups
    C->>M: Pass GPU tensors and group metadata
    M->>S: GET_CHUNK_SIZE
    M->>M: Validate chunk and block geometry
    M->>S: Register selected transfer context
    S-->>M: Establish handle or worker-driven context
    M->>M: Confirm registration across TP/PP ranks and start heartbeat
    M->>S: PING_REGISTERED with instance ID and registration type
    alt Registration probe fails and time remains
        M->>S: GET_EXPERIMENTAL
        opt Server does not advertise ping_registered
            M->>S: PING with instance ID
        end
    end
```

SGLang constructs the connector after model warmup, CUDA graph capture, and
final KV sizing. The connector starts its first heartbeat after all ranks in
its TP/PP mesh have registered, before any cache operation. This keeps idle
workers live and avoids probing while another rank is still importing CUDA
IPC handles. If a rank fails to register, all participating ranks abort startup
without starting heartbeats. The process groups' timeouts bound the wait for
a missing rank. The MP server's registration grace period covers workers
waiting for their first heartbeat.

SGLang uses the same registration probe as vLLM with the shared MP
`HeartbeatThread`. It checks the active KV registration first. If that request
fails and time remains, the worker checks server capabilities. It falls back
to ordinary `PING` when a reachable gRPC server reports no `ping_registered`
support. All requests share one heartbeat deadline.

A failed probe clears the connector's local health state. Existing operation
consensus propagates the resulting miss or failed transfer across TP/PP ranks,
so health checking adds no extra collective to the request path. When a
reachable server reports a missing registration, or becomes reachable after
an outage, the recovery callback creates and registers a replacement transfer
context before health is published. Replacing the context
is required for engine-driven mode because a restarted server exposes a new
shared-memory/IPC context. Operations skipped while unhealthy return cache
misses or failed placeholders, allowing SGLang to recompute the KV data.

Recovery callbacks flag a store progress reset. `ready_prefix_count()` propagates
the request through its existing `MIN` collective so all TP/PP ranks reset together.
This keeps store decisions aligned. For example, if TP0 recovers after all ranks
stored `[0, 512)`, every rank resets to zero at the next poll, allowing that range
to be retried.

## Data model and registration

### Token, page, and chunk granularity

The integration operates at three granularities:

- **Token:** radix key and prefix-length unit.
- **SGLang page:** GPU allocator and block-ID unit.
- **LMCache chunk:** hash, lookup, store, and retrieve unit.

An LMCache chunk must be divisible by the block granularity of every component:

```text
chunk_size % group.tokens_per_block == 0
```

For ordinary attention, one block normally covers `page_size` tokens. A Mamba
block is a complete recurrent-state checkpoint and may represent a different
number of tokens. The connector communicates these values explicitly in group
metadata instead of inferring logical block size from tensor shape.

Connector lookup and store accept the full prefix as a list of token IDs or as
bytes containing one big-endian unsigned 32-bit word per token. The connector
can pass prepacked tokens directly to the RPC key. Lookup, retrieve, store,
and lock release express their ranges in tokens in both cases.

### Components and LMCache groups

Each `UnifiedRadixCache` component maps to a separate LMCache engine group:

| SGLang component | LMCache meaning |
| --- | --- |
| FULL | Complete prefix KV |
| SWA | Sliding-window KV near the hit boundary |
| MAMBA | Recurrent-state checkpoint at a sequence boundary |

Tensors with different shapes, dtypes, or physical block strides inside one
engine group may be split into separate copy-kernel groups while retaining the
same block-ID space. For example, a DSA indexer and FULL KV may use different
kernels but refer to the same FULL pages.

The LMCache bridge currently accepts only contiguous, page-native buffers, as
validated by `_validate_page_native_tensors` and `_fold_dsv4_full_page_rows` in
`unified_kv_adapter.py`; shared or padded KV pools are unsupported. The
engine-side grouping key in `unified_lmcache_mp_connector.py` therefore does
not include stride today. If padded pools are supported later, that grouping
must reuse `group_layers_by_identity` or include physical block stride in its
key. Otherwise, the engine/server group mismatch fails registration in
`KVLayerGroupsManager` instead of transferring data with the wrong layout.

When groups resolve to different cross-chunk retention windows, or any group
holds recurrent state, object-group separation must remain enabled on the
LMCache MP server. It is enabled by default; explicitly disabling it collapses
distinct retention requirements into full-attention semantics.

### One-time GPU tensor registration

At startup, the connector registers layout and group information through the
selected transfer context. LMCache-driven mode exports tensor handles; the
engine-driven mode registers worker-side gather/scatter geometry:

```text
LMCache-driven: tensor handles + group metadata; requests carry IPC events
Engine-driven: gather/scatter geometry; requests carry worker-owned buffers
```

Each outer block-ID list represents one FULL, SWA, or MAMBA address space. The
connector expands those engine groups into the copy-kernel groups expected by
LMCache's transfer implementation.

## Runtime flow

### Overview

![Unified LMCache radix cache asynchronous runtime flow](assets/unified-radix-cache-runtime-flow.svg)

Lookup/prefetch and retrieve are deliberately separate. A request waiting for
an external lookup consumes no destination GPU slots. Slots are allocated only
after the request passes admission and is ready to enter a prefill batch.

### Asynchronous lookup and prefetch

Before a request enters the waiting queue, SGLang performs a local radix match
and calls `prefetch_from_storage()` to submit the LMCache lookup. Only the global
leader sends the control-plane request; its outcome is synchronized across all
TP and PP scheduler ranks.

A lookup operation contains two futures:

- a **submission future**, indicating that the server accepted the LOOKUP RPC;
- a **completion future**, representing one `QUERY_PREFETCH_STATUS` request.

Under the overlap scheduler a pass lasts one GPU step, and one check per pass
would need three passes to see a hit. The first `poll_lookup()` of a request
therefore waits for both replies while SGLang's last batch runs on the GPU:

```text
CPU  | LOOKUP -> ack -> QUERY_PREFETCH_STATUS -> reply, build batch N, launch |
GPU  | batch N-1 ............................................................| batch N
```

The next batch cannot start before the last one ends, so the wait costs nothing
if the reply leaves enough time to build and launch the next batch. A later reply
leaves the GPU idle for the rest of that time. `torch.Stream.query()` on
SGLang's forward stream ends the wait, so there is no timeout to configure and a
stalled server holds each lookup once. The stream is idle when the batch and any
load that an earlier request of the pass queued behind it have finished; the
next batch needs that load anyway. New
lookups of one pass wait for one status round trip each, one after another; those
that the batch does not leave time for are read by later passes.

`poll_lookup()` does not wait when:

- the forward stream is idle, because waiting would hold up the GPU;
- the request was polled before, for example while an L2 load runs;
- no load has been submitted yet. SGLang passes its forward stream with the
  load, so the connector learns it from the first one;
- PP is above 1, because the leader's stream does not tell whether the other
  stages are busy.

With TP only the leader waits. The other ranks wait for it in the status
reduction that every poll already runs.

`check_prefetch_progress()` polls without issuing a duplicate status query
while a previous query is still outstanding. When prefetch finishes, SGLang
repeats its local match because another request may have inserted or evicted the
same prefix during the wait. Retrieve begins at the shortest locally available
boundary shared by all ranks.

There is no LMCache host radix tree inside SGLang. The implementation exposes a
completed external hit temporarily as `host_hit_length` so that the scheduler
can reuse its existing GPU-memory admission logic.

### Retrieve ordering

During admission, the cache locks the local prefix anchor, allocates destination
GPU slots, and calls `submit_load()`. Allocation or submission failure can still
clear the external hit and fall back to ordinary prefill.

In LMCache-driven mode, LMCache performs H2D on its CUDA stream. The SGLang
forward stream waits on the completion event without blocking the CPU:

```text
SGLang stream: record producer event ----------------> wait completion -> forward
                        |                                      ^
LMCache stream:         `-> wait -> H2D all groups -> record --'
```

Multiple retrieves in one batch each enqueue their own event dependency; model
forward begins after all required data is ready. This integration does not yet
overlap individual layer H2D copies with layer execution.

In engine-driven mode, the worker prepares CPU buffers, scatters them into the
SGLang KV tensors, and returns an already-resolved plain future after device
completion. The connector uses the same `wait_on_stream()` call for both future
types; the plain future has no additional device event to enqueue.

`check_prefetch_progress()` handles lookup and prefetch only. Retrieve and store
futures are finalized by `check_hicache_events()`. CUDA events enforce the data
dependency, while event polling handles cross-rank agreement and CPU-side
resource cleanup.

### Slot and lock ownership

| Resource | During asynchronous transfer | After publication or completion |
| --- | --- | --- |
| LMCache read lock | Protects a prefetched object | Consumed by retrieve or explicitly released for unused ranges |
| Retrieve GPU slots | Owned by the request flow | Transferred to the radix tree after insertion |
| Retrieve anchor lock | Owned by the request flow | Released when the flow retires |
| Store source-node lock | Owned by the pending store | Released after D2H/store completion |

The locally matched portion of an external lookup is released exactly once as
a monotonic `[start, end)` range. Read locks covering the actual retrieve are
released by the MP server after H2D; SGLang must not release them again.

If another request inserts a longer prefix while a retrieve waits, private
slots superseded by the new canonical prefix are released after transfer. The
remaining slots continue into the request or radix tree.

### Cross-rank completion ordering

CUDA events can become ready at different times on different TP and PP ranks.
Both `complete_load()` and `complete_store()` use collectives, so allowing ranks
to enter them based only on local readiness could deadlock.

Only `check_hicache_events()` may complete retrieve and store operations. It
computes a TP-by-PP `MIN` over the number of consecutively ready operations,
then has all ranks complete that common prefix in identical order. Request
callbacks only mark operations ready to retire; they do not enter
readiness-gated collectives themselves.

### Publishing into the radix tree

FULL and SWA KV are immutable during later forwards. Retrieved slots initially
belong to the request and are transferred to the radix tree by
`cache_unfinished_req()` or `cache_finished_req()`. The request then adopts the
canonical slots returned by the tree.

For SWA, only the final sliding window of an external suffix receives GPU slots.
Earlier positions are represented by tombstones during tree insertion, rather
than treating a dummy page as valid SWA KV. This works whether or not SGLang is
configured to release out-of-window SWA slots immediately.

## Mamba copy-on-write

Mamba recurrent state is modified in place during prefill and decode. A cached
checkpoint therefore cannot share its slot with the request's active state:

```mermaid
flowchart LR
    H[LMCache H2D] --> C[Immutable checkpoint]
    C -->|Deferred COW| A[Request active state]
    C -->|Publish| T[Radix tree checkpoint]
    A -->|Forward mutates| N[New checkpoint]
    N -->|Normal cache callback| T2[New radix tree boundary]
```

LMCache retrieves into an independent checkpoint slot. After the forward stream
waits for H2D, SGLang's existing deferred Mamba copy-on-write path copies the
checkpoint into the request's active slot. The model mutates only the active
slot, so the original checkpoint remains safe to publish.

Mamba publication occurs in two phases. If LMCache hits at token 1024 and the
request computes through token 2048, the integration first publishes the
retrieved checkpoint at 1024. The parent cache callback later publishes the new
checkpoint at 2048. Collapsing these into one insertion would discard or
contaminate the externally retrieved boundary.

## Asynchronous store

Both `cache_unfinished_req()` and `cache_finished_req()` may initiate a store.
The connector records the chunk boundary already submitted for each request and
stores only a newly available suffix. A range already reported as an LMCache hit
is not stored again.

Before D2H starts, the cache locks the corresponding radix node. The lock is
held until the store future completes so eviction cannot recycle the GPU page
while LMCache's stream is reading it.

In SWA branching or concurrent insertion, a callback may find only part of the
target prefix resident on every rank. It stores the largest safe,
chunk-aligned prefix instead of skipping the entire operation:

```text
Common resident radix prefix: [0, 512)
Current STORE:                [0, 512)
Later STORE:                  [512, 2048)
```

One request may have several incremental stores. `cache_finished_req()` marks
the session as ready to end, but the leader sends `END_SESSION` only after all
pending stores for that request finish. This preserves the ordering requirement
that every STORE completes before session cleanup.

## Request cancellation and cleanup

The cache reports pending work while any load flow or store is outstanding. This
prevents the scheduler from treating the cache as idle or flushing it while an
asynchronous transfer still owns tree locks.

Cancellation, load failure, and shutdown distinguish unpublished resources from
published resources:

- the flow releases destination slots that have not been published;
- the radix tree owns published slots, which must not be freed by the flow;
- submitted CUDA work must complete or be drained before its source or
  destination addresses are recycled.

These ownership rules prevent both slot leaks and double-free errors during
fallback paths.

## MLA object deduplication

Ordinary multi-head attention KV differs across TP ranks, so every rank stores a
separate LMCache object. MLA latent KV is replicated across TP ranks. The
connector tags every MLA group with `EngineGroupInfo.tp_replicas = tp_size`, and
the server keys that group once per TP group, avoiding redundant storage.
Decode context parallelism is the other input to deduplication: it splits a
replicated group's tokens across the ranks of each TP group, so the server
keys `EngineGroupInfo.dcp_shards` objects per TP group instead of one, each
read by `tp_replicas // dcp_shards` ranks. This connector runs without decode
context parallelism and sends `dcp_shards = 1`; the vLLM connector sends its
`dcp_size`.

```mermaid
flowchart LR
    subgraph Store[Store one copy]
        S0[TP0 KV] --> O[LMCache MLA object]
        S1[TP1 KV equals TP0] -. skip .-> O
        S2[TP2 KV equals TP0] -. skip .-> O
    end

    subgraph Retrieve[Restore on every rank]
        O --> R0[TP0 GPU KV]
        O --> R1[TP1 GPU KV]
        O --> R2[TP2 GPU KV]
    end
```

The resulting behavior is:

- a rank submits STORE only if it is the keyed rank of at least one group
  (`group_view.is_kv_writer`): rank 0 of each TP group for a pure-MLA model,
  every rank once a sharded recurrent group is registered. Other ranks keep a
  completed placeholder so asynchronous operation ordering stays identical;
- LOOKUP queries the one shared object;
- every TP rank performs RETRIEVE into its own registered GPU tensor;
- the server reserves `tp_replicas` read locks on the shared object, one
  consumed by each rank's retrieve.

PP identity remains distinct, so each pipeline stage still owns its own object.
Recurrent state (Mamba/SSM/linear attention) is sharded and keeps one object
per rank, so a hybrid model deduplicates only its MLA groups.

## Invariants

- LMCache CPU and remote tiers are never represented as SGLang radix-tree
  nodes.
- Every runtime range is measured in tokens until it is converted using a
  group's explicit `tokens_per_block`.
- Destination GPU slots are allocated only after external lookup completes and
  admission succeeds.
- A slot has exactly one owner at a time: request flow, request, or radix tree.
- Every asynchronous source or destination remains protected until its CUDA
  operation is complete.
- All ranks complete collective-bearing operations in the same order.
- `END_SESSION` follows every store associated with the session.
- SWA and recurrent-state deployments use separate LMCache object groups.
