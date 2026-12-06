# Heterogeneous KV view and TP reshard (MP mode)

Engines that share KV through LMCache need not store it the same way. The
first case this design covers: a decode engine at TP=B serves KV that a
prefill engine stored at TP=A. Two setups are covered: each engine has its
own LMCache server joined by P2P (the native PD data path of RFC #5969,
`lmcache_driven` mode), or both engines share one server. RFC #5969 leaves
asymmetric TP open.

The design has two parts:

1. **`HeteroKVView`** (`multiprocess/hetero_kv_view.py`): a layer between the
   modules that prefetch and the storage manager. It has the storage
   manager's prefetch interface, so a caller asks for objects in its own form
   and gets a result as if they were stored that way. The storage manager
   stays unaware of the difference. How one form maps to another is a plan.
2. **The TP plan** (`multiprocess/tp_reshard.py`): keep the store in each
   rank's native layout. D's lookup locks the source-TP objects and returns
   a read plan: for each destination key, which source objects and which
   byte range of each row to read. D's retrieve follows the plan and copies
   those row segments straight into the engine's paged KV cache, on the GPU
   copy path. Only the planner knows about TP.

This document covers phase 1: vLLM to vLLM, attention-only, non-MLA models.
Later phases are listed under [Next phases](#next-phases).

## Part 1: HeteroKVView

```
LookupModule                         other callers: store, warm prefetch,
     |                               blend, P2P controller (peer lookups)
HeteroKVView --> HeteroTPPlanner                |
     |           (tp_reshard.py)                |
StorageManager <--------------------------------+
     |
L1 / L2 adapters (P2P included)
```

Only `LookupModule`'s prefetches pass through the view; every other caller
uses the storage manager directly. The view holds the TP planner and asks it
for a plan per prefetch.

### Why a layer above the storage manager

Objects stored in another engine's form can sit in any tier, L1 included.
For TP (A is the writer's TP size, B the reader's):

- **Peer L1 over P2P.** The P2P adapter reads the peer's DRAM L1 (tag
  `DRAM, REMOTE`); in PD that is P's L1, written at A.
- **Shared L1.** Several servers map one region through the memory
  orchestrator; servers whose engines differ in TP write both A and B keys
  into it.
- **Local L1 and L2.** A server or an L2 shared by engines at different TP.

So the translation sits in a layer just above the storage manager,
`HeteroKVView`, which calls `submit_prefetch_task` over every tier, the same
way the P2P controller serves a peer's lookup (`p2p_controller.py`). The root
cause is that keys match exactly and `kv_rank` encodes the TP; every placement
has to map B keys to A keys and reshape the data somewhere. The placements
considered for TP:

| Placement | Why not |
| --- | --- |
| Head-range keys and a cover lookup in L1 (the heads x layers `kv_rank` bitmap in `ComputeKVRank`'s TODO) | One lookup, but it changes key encoding and the L1 index, and orphans every persisted L2 object |
| An L2 adapter wrapper that reshards on load, like `SerdeL2AdapterWrapper` | Sees only the adapter it wraps, never L1 |
| An L2 adapter that maps B keys to A keys and looks them up in its own storage manager | No L2 adapter reads local L1 today, and the lookup re-enters the prefetch controller it is serving |
| Reshard on P: P's P2P controller sees B's world size in the keys and serves B objects | Covers P2P only, not local or shared L1. Kept as an option for native PD, where it would remove the source TP setting on D |

### Interface and flow

`LookupModule` never deals with heads or TP sizes. It sends every prefetch
through `HeteroKVView`, which has the storage manager's prefetch interface
(`submit_prefetch_task`, `query_prefetch_status`, `wait_prefetch_status`), so
the lookup code is the same as without it:

```
LookupModule --spec(B keys)--> HeteroKVView --same-TP spec--> StorageManager
            --query / wait-->  (next stage)  --cross-TP spec->      |
                               merged result <---------------------+
```

- `HeteroKVView.plan(spec)` accepts only what it can merge, a locked
  `prefix` prefetch, and asks the TP plan for the rest
  ([Planner and stages](#planner-and-stages)). Anything else, including
  every other module's prefetches, passes through unchanged.
- A plan has two steps. `cross_tp_spec(start, held)` rewrites the spec's
  rows for chunks from `start` on into the source form, keeping the spec's
  policy and tier filters; `held` (the first stage's hit cells) sets its
  `held_bytes`, and it is queued ahead of new lookups (`HIGH` priority).
  `merge` appends the source hit to the first result and
  attaches the read plan for the chunks it added
  ([Read plan](#read-plan)). Neither step moves bytes.
- A prefetch with a plan runs in two stages: the spec's own prefetch; if it
  missed chunks, `cross_tp_spec`, then `merge`. The view returns the storage
  manager's own handle and answers `query`/`wait` for it from the merged
  result, once.
- Before `merge`, the view cuts the cross-TP hit at the first chunk with a
  source object the retrieve cannot read: one in an L1 without local host
  bytes (GDS, a peer's objects, or a borrow from shared CXL memory), by the
  assembled engine's own `has_local_host_bytes`. It releases the locks past the cut at once, so a lookup never
  answers a hit the retrieve would refuse.

The engine's polls move the stages on: `query_prefetch_status` takes a
finished stage's result and submits the next stage (both without blocking),
and returns None until the merged result is known; `wait_prefetch_status`
waits on the current stage's prefetch and moves on until the result is known
or `timeout`, which covers every stage, runs out. No thread waits for a
stage, so lookups in flight never queue behind each other. The cost is one
poll's latency between the stages when the engine only polls. Per lookup,
the view keeps its plan, its stage's handle and, once taken, the own
prefetch's result.

### Locks, free and failures

The retrieve path needs what a prefetch leaves: every object it will read
read-locked once per read, plus one result with its L1 owners. The read plan
fixes both. A source key is locked once for every plan entry that names it,
so the cross-TP stage's lock counts are derived from the plan, not computed
separately (see [Read plan](#read-plan)), and the merged result needs no
further locking.

The session stores the read plan next to the hit length and L1 owners
(`Session.record_prefetch_result`), and both consumers of the locks expand
their keys through it:

- **Retrieve** resolves rank b's keys as today and replaces each key that
  has a plan entry with the entry's source keys. It releases one lock per
  key it read.
- **`free_lookup_locks`** expands the keys of its range the same way and
  releases the same keys with the same counts. Its extra ranges may belong
  to an earlier lookup of the request that a re-lookup replaced (vLLM's
  prefix cache shrank) or to the tail of the current hit. A re-lookup
  therefore does not drop the replaced lookup's plan: the session keeps the
  lock set (start, hit, locked groups, L1 owners, read plan) of each
  replaced lookup that hit. The connector names a replaced lookup's range
  `(its start, its hit end)`: it re-looks up from token 0 a lookup that
  started past vLLM's prefix-cache hit. So a range is released with the
  lookup that started and ended there (the current one if it matches, else
  the newest replaced one, once), and any other range, a tail of the current
  hit, as part of the current lookup. Matching on both ends keeps a range
  from taking another lookup's plan when several end at the same chunk. A
  free forgets the kept lock sets: it names every range they left.
- **A request that ends** with its lookup never consumed abandons it through
  the view (`abandon_prefetch_task`), which hands the locks the lookup holds
  back with their read plan: the merged result's, or the own prefetch's when
  the cross-TP stage is still running; the view releases a running
  cross-TP stage's own locks itself.

Neither consumer knows the TP sizes or the head mapping.

`free_lookup_locks` on a cross-TP lookup that is still running behaves as for
any running prefetch: it returns at once, and the result keeps its locks for
a later poll or until the read-lock TTL. An exception in the cross-TP stage,
including one while folding its result (which the storage manager hands
out once), is logged and the same-TP stage answers, so every prefetch with
a plan finishes and every lock it took is released.

### Extensions

TP is the view's first plan. Where the rest would go, none of it built yet:

- **More forms (vertical).** Another difference between the asking engine
  and the stored objects (hybrid groups, phase 2 below; KV dtype) is another
  plan next to `HeteroTPPlanner`, with the same `cross_tp_spec`/`merge`
  steps. It emits the same read plan of row segments, so retrieve, locks and
  free do not change.
- **Parallel stages (performance).** The view runs the two prefetches one
  after the other. For PD it can submit both at once; only the view changes.
- **More callers (horizontal).** Other modules (warm prefetch, blend) call
  the storage manager directly. If hetero TP grows beyond PD, so that A and B
  objects live side by side in a shared L2, they switch to the view; the
  view then has to merge `full` and `NO_LOCK` prefetches too.

## Part 2: The TP plan

### Problem

1. **Keys do not match.** `ObjectKey.kv_rank` packs `world_size`
   (`distributed/api.py`). A lookup at TP=B expands into B keys with
   `world_size=B`, but P wrote A keys with `world_size=A`. The P2P adapter
   forwards D's exact keys to P, so every lookup misses.
2. **Shapes do not match.** Each rank stores only its own shard: per kernel
   group, a dense `[kv_size, L, T, local_heads * head_elems]`. The GPU copy
   paths use one shape for both sides, so the source and destination local
   head counts must be equal.

Pure MLA has the key problem only. Its latent is stored once per TP group
(`ShardReplicationDesc`), keyed by the group's first rank at the server world
size, so P and D at different TP sizes key the same chunk differently. The
object holds the whole latent, so serving it across TP sizes needs a rekey,
not a reshard; phase 1 does neither.

### Decision: reshard in the retrieve copy

The store path is unchanged. A lookup at TP=B first counts what it already
hits with its own keys, on every tier. For the chunks after that prefix it
looks up the source TP's keys and pulls those objects unchanged into D's L1,
read-locked once per plan entry that reads them. The retrieve of rank b then
follows the read plan and copies, chunk by chunk, the row segments it owns
from those source objects into its paged KV cache. No B object is ever
built.

```
D lookup (B keys, c0..cn)  ── same-TP stage, L1/L2/P2P ────▶ hit c0..ck-1, B objects locked
D lookup (A keys, ck..cn)  ── cross-TP stage, L1/L2/P2P ──▶ hit ck..cm-1, A objects in D L1,
                                                             locked once per plan entry
answer                     ── c0..cm-1 + read plan: B key of ck..cm-1 -> [(A key, segment)]
retrieve (rank b)          ── keys without a plan entry: read the B object, as today
                              keys with one: copy the listed segments of the A objects
                                             into the paged cache
```

Why here:

- **No extra pass over the bytes.** The first version resharded on D's CPU
  into new B objects in L1. In e2e tests (Llama-3.1-8B, TP1 and TP2, P2P over
  RDMA) that copy was about half the cross-TP TTFT (0.8 s of 1.7 s at 124k
  tokens), topped out at 20-25 GB/s, below the ~30 GB/s single-node RDMA
  pull, and spent most of its time queued under concurrency (882 ms of
  1.1 s at 8k tokens x 64 requests). The retrieve already moves every byte
  once from L1 to the GPU; slicing heads there moves the same bytes and
  needs no temporary objects, no worker pool and no CPU memory bandwidth.
- **It composes with direct GPU retrieval.** A read plan entry names a key
  and a byte range of its rows, not a host address. When a transport lands
  source objects in GPU memory (GDR), the same segments become device-to-device
  copies; a DRAM reshard would force every cross-TP hit through D's DRAM.
- **No SM work added.** The segments are assembled with copy-engine
  operations; the scatter kernel is unchanged.
- **TP stays in the planner.** The retrieve sees row segments, not heads or
  TP sizes, so phase 2's other shardings reuse it.

The copy is a strided slice, not a transpose. Per kernel group an object is
`[kv_size, L, T, local_heads * head_elems]` with heads innermost, so a
rank's heads are one contiguous run inside each token row:

```
A=1 -> B=2: dst_b[kv, l, t, :] = src[kv, l, t, b*n*e : (b+1)*n*e]   (slice)
A=2 -> B=1: dst[kv, l, t, :]   = concat_a src_a[kv, l, t, :]         (concat)
```

with `n` heads per destination rank and `e` elements per head. Each run is
small (Qwen3-0.6B: 1 KiB per token and layer at TP2), so P2P cannot read a
rank's share as sub-ranges of P's object; it pulls whole objects, and each
rank's retrieve reads its slice. vLLM's NIXL connector avoids the slicing
because its block layout puts heads outside tokens, which makes a rank's
share one large run.

### Head mapping

An object does not record which KV heads it holds. With H the model's KV
head count, both TP sizes must divide H, and rank `r` holds the contiguous
heads `[r * H/tp, (r + 1) * H/tp)`. `tp_reshard.plan_head_reshard` walks a
destination rank's heads and takes each one from the source rank that holds
it. Each (destination rank, source rank) pair it yields becomes one read
plan entry, so a source object is locked once per destination rank whose
heads overlap it.

```
H=8, A=2, B=4: b=3 <- a=1 heads 2..3                  (one source per destination)
               a=1 is read by b=2, b=3: 2 entries, 2 locks
H=8, A=4, B=2: b=1 <- a=2 heads 0..1, a=3 heads 0..1  (gather)
               each a is read by one b: 1 entry, 1 lock
```

A TP size larger than H is not supported, by choice. The engine then
replicates heads across ranks, and which ranks share a head is the engine's
own rule (vLLM's `QKVParallelLinear` groups adjacent ranks). Contiguous
splitting is the only assumption this design makes about the writer; adding
a replication rule would tie the store format to one engine. Such a lookup
gets no cross-TP stage and misses as before.

vLLM sends H as the `total_num_kv_heads` layout hint. The shape alone cannot
tell a rank holding one of H = tp heads from one holding a replicated head,
so the hint is what rules the second case out. vLLM sends the hint only when
the reshard is valid:

- **Model:** not MLA, not hybrid, not attention-free (`vllm_layout_hints`).
- **Deployment:** server world size equal to TP and DCP=1
  (`LMCacheMPWorkerAdapter.register_kv_caches`). PP, DCP or several servers
  make server ranks differ from TP ranks.

Without the hint the cross-TP stage is off.

### Read plan

The read plan is what the lookup hands the retrieve for chunks it did not
hit in the asking form. One entry per destination key:

```python
ReadPlan = dict[ObjectKey, tuple[RowSegment, ...]]  # destination (B) key -> sources

RowSegment(src_key, spans)          # spans: one RowSpan per kernel group
RowSpan(src_offset, dst_offset, width)  # bytes, in every token row of the group
```

A kernel-group object is `[kv_size, L, T, row]` with one row per token and
layer; a span copies `width` bytes from `src_offset` in every source row to
`dst_offset` in every destination row. Row widths follow from the two
layouts, so a span needs no pitch, but each kernel group has its own row
width, hence one span per group. Keys without an entry are read as
themselves, by the ordinary path; the retrieve turns a key with an entry
into an `AssembledChunk` for the `ASSEMBLED_DMA` engine.

The TP planner fills the plan from `plan_head_reshard`: for H=8, A=1, B=2,
bf16, head size 128 (256 B per head), one kernel group, rank 1's key of
chunk c gets

```
B(c, rank 1) -> (RowSegment(A(c, rank 0), (RowSpan(src_offset=1024, dst_offset=0, width=1024),)),)
```

and for A=2, B=1 rank 0's key gets two segments, one per source rank, with
`dst_offset` 0 and 1024.

The plan lives as long as the lookup result: the merged `PrefetchResult`
carries it, `LookupModule` passes it to `Session.record_prefetch_result`
with the hit length and L1 owners, and `begin_lookup` clears it. Its size is
one entry per cross-TP chunk, destination rank and object group, with A / B
segments each when gathering: about 1,000 entries for 124k tokens at
`chunk_size=256` and TP2.

### Retrieve: segments on the kernel path

The kernel copy path (`lmcache_driven_transfer_copy_paths.md`) stages every
chunk into a GPU slot with one H2D copy and scatters the slot into the paged
cache with the block kernel. A chunk with a plan entry is staged with one
2-D H2D copy per (segment, kernel group) instead: width `width`, height
`kv_size * L * T` rows, source pitch = source row, destination pitch = the
slot's row. The slot then holds an ordinary B-shaped chunk and the kernel is
unchanged.

The retrieve wraps a planned chunk's sources in an `AssembledChunk`, which
the `ASSEMBLED_DMA` engine stages; see "Assembled DMA" in
`lmcache_driven_transfer_copy_paths.md` for the copy, the pin-chunk split,
and why assembled chunks never take the direct path. PCIe moves exactly rank
b's share, once. When source objects live in GPU memory (GDR), the same
copies are device-to-device; nothing above the copy changes.

### Cost

Measured on one H200 node (pinned host memory, CUDA build):

- **Narrow 2-D copies.** Host-to-device 2-D copies of rows 512 B or wider
  run at the 1-D rate (54-55 GB/s). 256 B rows drop to 44 GB/s
  (Qwen3-4B shapes) and 37 GB/s (Llama-3.1-70B shapes). Every copy was
  bit-exact. The whole-object fallback with a device-side cut is not needed.
- **Backends without a strided copy.** The portable
  `lmcache_memcpy_2d_async` copies row by row, so a cross-TP chunk becomes
  thousands of small copies. `LookupModule` turns cross-TP off with a
  warning when `device_ops.has_strided_copy()` is false.
- **End to end** (Qwen3-4B P/D, p50 TTFT, median of 3 runs): TP1 to TP2
  matches or beats TP2 to TP2 up to 16k tokens x 32 concurrent requests and
  32k x 8 (16k x 32: 1.94 s vs 2.54 s). Before #7151's native plan for
  assembled runs, TP1 to TP2 was 12-40% slower at 16k x 64 and above and at
  32k x 32 and above (16k x 64: 4.85 s vs 3.54 s): staging an assembled run
  per batch from Python re-took the GIL after every 2-D copy and kernel
  launch, and each re-take waited behind gRPC/P2P threads while the GPU sat
  idle. With the plan, 16k x 64 is 2.6 s for TP1 to TP2 against 3.1 s for
  TP2 to TP2 (another harness, 2 runs); the other high-concurrency points
  were not re-measured. A TP2 to TP2 run on this branch matches upstream.

### Planner and stages

`HeteroTPPlanner.plan` gives a prefetch a TP plan when its rows fan out to
every rank of one world size (a lookup), a source TP is configured and
differs from it, the engine reported the head count, both TP sizes divide
it, and no row has a sliding window. The plan's stages:

1. **Same-TP stage** (B keys, all chunks, every tier): a full hit is final.
   Otherwise its locks stay held, as part of the answer, and the cross-TP
   stage is submitted.
2. **Cross-TP stage** (A keys, chunks k..n, source layouts from
   `reshard_layout_desc`; each source row's `num_kv_readers` is the number of
   read plan entries that name its keys, the same for every chunk): a miss releases its locks and the
   same-TP stage answers.
3. **Merge**: the answer is the same-TP hit plus the cross-TP hit, counted as
   L2 hits, with the read plan for the cross-TP chunks.

### Lifetime of the source objects

Pulled source objects follow the L2 prefetch policy like any L2 load (P2P
included). Under the default policy they stay in D's L1 until eviction, so
a repeated prefix on D hits the cross-TP stage in L1 and is not pulled
again. With `--l2-prefetch-policy skip_l1` they are temporary: L1 deletes a
pulled source object when its last reading rank releases its lock. A
objects that were already in L1, written by a TP=A engine sharing this
server, stay under either policy.

The trade-off against the CPU version: that one kept converted B objects,
so a repeated prefix hit the same-TP stage. Now L1 holds the bytes once, in
A form, and every retrieve of those chunks reshards in the staging copy.

### Configuration

```bash
lmcache server ... --hetero-tp-source-world-size 1
```

The TP size the other engine stores at. Phase 1 has no discovery: the
operator sets it. A lookup whose own TP equals it skips the cross-TP stage.

### Constraints (phase 1)

- Attention-only, non-MLA models without sliding-window object groups.
- Both TP sizes divide the model's KV head count.
- LMCache-driven transfer. The engine-driven registration does not send the
  head-count hint, so the cross-TP stage is off there; its retrieve would
  also need to follow the read plan.
- One source TP per server.
- The source engines must be plain TP too: one LMCache server, no PP, no
  DCP. An object key encodes only the world size and rank, not how the
  world splits into TP and PP. A TP=1/PP=2 source stores world-size-2 keys
  whose rank `r` holds half the layers with all heads, the same keys and
  byte size as a TP=2 source's half the heads with all layers. D cannot
  tell them apart, and no size check would catch it: the retrieve would
  write wrong KV. The destination side checks its own deployment (the
  engine drops the head-count hint). When the source engine registers on
  the same server, the planner checks it the same way: a registration at
  the source world size must report the same head count and, per object
  group, the layout derived from the reader's (so the same dtype and head
  size), or no plan is made. A source registered only elsewhere (P2P) cannot be checked and is
  the operator's responsibility, stated in the flag's help.
- Both sides must produce the same LMCache object layout: same model, dtype,
  head size, KV format (K and V split or packed in one row) and
  `chunk_size`. The segments are taken on that object layout, so the engine's
  own paged layout does not matter, but a source whose objects pack K and V
  differently has rows the plan would slice at the wrong offsets.
- An object row must be the rank's heads one after another, each of the same
  width; the spans slice nothing else. The store kernel gives such rows for
  every per-layer attention format (split, fused-packed or single K/V, NHD
  or HND, blocks-first or not, cross-layer), which a GPU test checks format
  by format. A registration whose kernel groups may not
  (`rows_split_by_head`: an MLA format, per-block scales, a folded block
  axis, compressed tokens, recurrent state, a connector-private extra group,
  or a head count other than the rank's) keeps no head count, so the planner
  neither reads it nor serves it.
- The engine must send the KV head count. vLLM does; the SGLang MP connector
  sends only `kv_list_layout`, so the cross-TP stage is off for SGLang.

### Later: a PD source

The cross-TP stage is the single extension point for native PD. Two things
change there, inside `HeteroKVView`'s TP plan, and `LookupModule` does not:

- **Where A comes from.** From the request (the PD coordinator knows which P
  served it) or from a P2P RPC that asks the peer for its layout, instead of
  the static config value.
- **Which tiers the cross-TP stage reads.** PD pulls from P only, so the
  cross-TP stage is restricted to the P2P adapter's `REMOTE` tag through its
  `allowed_l2_memory_tags`. The same-TP stage stays on every tier.

**TODO (PD): take the source TP from `kv_transfer_params`, not from config.**
In vLLM PD the proxy already carries P's `kv_transfer_params` (returned by
P's connector in `request_finished`) into D's request. The plan:

1. P's `LMCacheMPConnector.request_finished` adds its KV world size to the
   returned params; today it returns only `num_lmcache_extra_cached_tokens`.
2. The proxy forwards the params to D unchanged, as it already does.
3. D's connector passes the value in the lookup RPC, and `HeteroTPPlanner.plan`
   uses it instead of `--hetero-tp-source-world-size`.

The same channel can name the P instance, which xPyD needs: today the P2P
controller builds one adapter per peer the coordinator lists, and a lookup
asks all of them.

## Verification

The e2e test is native PD on one node: two servers, a coordinator, NIXL P2P,
`chunk_size=256`, and a 2064-token prompt. The CPU version passed the cases
below. The GPU version passed every ordered pair in {1, 2, 4} on Qwen3-0.6B
and TP1 to TP2 and TP2 to TP1 on Qwen2.5-1.5B, including the partial-hit
cases; TP8 was run only on the CPU version:

- Qwen3-0.6B (8 KV heads): every ordered pair in {1, 2, 4, 8}.
- Qwen2.5-1.5B (2 KV heads): TP1 to TP2 and TP2 to TP1.
- Every pair hit 2048/2064 tokens on D.
- TP1 to TP2 and TP2 to TP1 with D's LMCache already holding the first 2 of
  8 chunks at B (vLLM prefix cache reset): D hit 2048 tokens and read only
  the other 6 chunks from source objects.
- The first-token top-5 logprobs on D matched a cold D run within the
  same-TP noise, and top-1 was the same token.
- Controls with a deliberately broken plan produced garbage text.

Unit level:

- Bit-exact parity between a retrieve that follows a read plan and a
  retrieve from the equivalent B objects, for every (A, B) pair above.
- For every pair, the planner's lock counts equal the number of reads the
  retrieves of all B ranks make, and `free_lookup_locks` releases the same
  set.
- For each per-head KV format the CUDA block kernel supports, in bf16 and
  fp8: source ranks stored by the kernel, a destination object assembled by
  the planner's head spans and loaded by the kernel equal the destination
  rank's heads byte for byte, for TP 1->2, 2->1, 4->2 and 2->4.

## Next phases

| Phase | Content |
| --- | --- |
| 2 | GDN and Mamba2 recurrent groups, and hybrid subpaged attention. This needs a per-kernel-group shard description (segments sharded along one axis), because GDN conv is `[q\|k\|v]_local` and ssm splits by v heads. Each is another planner that emits row segments; the read plan, retrieve, locks and free stay as they are. chunk_size must be a multiple of both engines' block sizes, which can differ by TP in hybrids. Sliding-window groups need the same window-aware skips the retrieve already applies. |

## TODOs

- **One lookup instead of two stages.** Today a lookup runs two prefetches
  in sequence (B keys, then A keys for the chunks B missed), so it pays two
  rounds of L1 checks and L2/P2P queries, and `HeteroKVView` keeps stage
  state per lookup to chain them. Instead, a prefetch spec could
  mark rows as alternatives: B's rows form one alternative and A's rows
  another, and a chunk is served when every row of either alternative hits
  (AND within an alternative, OR across them). The prefetch controller
  already looks up, locks and folds per row; it would fold with that rule,
  plan loads for one alternative per chunk, and release the other's locks.
  The result needs no change, since per-row `hit_cells` say which
  alternative served each chunk, and the planner turns them into the read
  plan. The storage manager learns only "alternatives", not TP, and the
  same mechanism serves any other stored form of the same KV. Needs a
  storage manager API change and maintainer agreement; measure the second
  stage's share of TTFT first. Rejected alternative: submitting both
  prefetches at once pulls A objects over P2P for chunks D already holds
  as B.

- **Sources outside local host memory.** A GDS, peer-owned or CXL-borrow
  source gives no cross-TP hit today (see the cut before `merge`). Possible
  directions, not designed: for GDS, read the whole source object into a GPU
  staging slot and pick the reader's heads there; for a peer's object, let
  the NIC DMA engine (not implemented yet) fetch only the reader's row spans.
  Revisit when a deployment needs either.

- **A direct-path variant of the cross-TP retrieve.** Assembled chunks always
  take the kernel path: the 2-D H2D copy runs on the copy engine, then the
  block kernel writes the staging slot into the pages on SMs. A direct
  variant would copy each source's row spans straight into the pages and
  skip the kernel, but `cudaMemcpyBatchAsync` entries are 1-D, at about
  0.6 us of CPU each: one (kv, layer, block) entry becomes one entry per
  source per token row (or one 2-D entry per source), and pieces may fall
  under the direct path's 32 KB block floor. That multiplies the CPU cost
  that was the bottleneck here (the GIL), to save a kernel that is not
  (16k x 64: TP 1->2 p50 2.6 s vs TP 2->2 3.0 s). Worth measuring only for a
  workload that is short on SMs and has CPU to spare.

## Open questions

1. Source TP discovery for generic hetero TP. The coordinator cannot answer it
   today: registration carries no model or TP; the coordinator only tells the
   P2P controller which peers exist. The candidate is a P2P RPC that returns
   the world sizes the peer has registered for a model. A peer can hold
   several, so the answer is a list.
2. Verifying a remote source (known limitation of this change). A source
   that registers only on another server is not checked: a PP, DCP or
   differently formatted source there gives wrong KV with no error. The
   flag is opt-in and its help states this. The follow-up is the same P2P
   RPC as in question 1, extended to return each registered world size's
   deployment (TP, PP, DCP, head count, dtype, KV format), so the planner
   refuses a source that is not plain TP with the same object layout.
3. Repeated prefixes on D (see
   [Lifetime of the source objects](#lifetime-of-the-source-objects)):
   a repeated prefix hits A objects in L1 and reshards again in every
   retrieve. Whether D should also store B objects after a cross-TP
   retrieve, so later lookups hit the same-TP stage, depends on the measured
   cost of narrow 2-D copies.

## Pre-existing P2P gap: no object size check

This is a P2P issue that exists at equal TP too; this change neither
introduces nor fixes it. `P2PL2Adapter.submit_load_task` hands NIXL the
peer's addresses (which carry the peer object's size) and the local buffers
(sized from the reader's layout) without comparing the two sizes, and the
NIXL channel pairs them page by page without checking either. An object key
does not encode dtype or head count, so a key can match while the shapes
differ, for example P and D with different KV dtypes. When both sizes
round to the same number of pages, D reads wrong bytes and reports a hit.

It matters more here because D derives the source shape (H / A heads per
rank) instead of reading it from its own registration. The fix is a size
comparison in `submit_load_task` that fails the mismatched keys, in its own
PR.
