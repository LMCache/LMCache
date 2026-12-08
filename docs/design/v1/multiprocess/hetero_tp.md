# Heterogeneous KV view and TP reshard (MP mode)

Engines that share KV through LMCache need not store it the same way. The
first case this design covers: a decode engine at TP=B serves KV that a
prefill engine stored at TP=A, with each engine on its own LMCache server
joined by P2P (the native PD data path of RFC #5969, `lmcache_driven` mode)
or both on one server. Phase 1: vLLM to vLLM, attention-only, non-MLA models.

```
D lookup (B keys, c0..cn)  ── same-TP stage, every tier ──▶ hit c0..ck-1, B objects locked
D lookup (A keys, ck..cn)  ── cross-TP stage, every tier ─▶ hit ck..cm-1, A objects in D L1,
                                                            locked once per plan entry
answer                     ── c0..cm-1 + read plan: B key of ck..cm-1 -> [(A key, row spans)]
retrieve (rank b)          ── keys without a plan entry: read the B object, as today
                              keys with one: copy the listed row spans of the A objects
                                             into the staging slot, then the block kernel
```

Three pieces, each knowing as little as it can:

1. **`HeteroKVView`** (`multiprocess/hetero_kv_view.py`): runs the two lookup
   stages behind the storage manager's prefetch interface, so `LookupModule`
   is unchanged.
2. **The TP plan** (`multiprocess/tp_reshard.py`): the only code that knows
   heads and TP sizes. It turns the missed chunks into source keys and a
   read plan.
3. **The read plan** (`distributed/api.py`): which byte spans of which
   objects build each hit key. Retrieve and every lock release follow it,
   without knowing why it exists.

## Part 1: HeteroKVView

```
LookupModule --spec(B keys)--> HeteroKVView --same-TP spec--> StorageManager
            --query / wait-->  (next stage)  --cross-TP spec->      |
                               merged result <---------------------+
```

Only `LookupModule`'s prefetches pass through the view; store, warm
prefetch, blend and the P2P controller call the storage manager directly.

### Why a layer above the storage manager

Objects in another engine's form can sit in any tier: a peer's L1 over P2P
(tag `DRAM, REMOTE`), a shared L1 that servers at different TP sizes write,
or a local L1 or L2. Keys match exactly and `kv_rank` encodes the TP, so
some layer has to map B keys to A keys over every tier. Just above the
storage manager is the lowest place that sees them all; the P2P controller
already serves a peer's lookup the same way (`p2p_controller.py`).

| Placement | Why not |
| --- | --- |
| Head-range keys and a cover lookup in L1 | Changes key encoding and the L1 index, orphans every persisted L2 object |
| An L2 adapter wrapper that reshards on load | Sees only the adapter it wraps, never L1 |
| An L2 adapter that looks up A keys in its own storage manager | Re-enters the prefetch controller it is serving |
| Reshard on P, in its P2P controller | Covers P2P only; kept as an option for native PD |

### Stages

`HeteroKVView.plan(spec)` takes only a locked `prefix` prefetch whose rows
fan out to every rank of one world size, and asks `HeteroTPPlanner` for a
plan (below). Anything else passes through unchanged. With a plan:

1. **Same-TP stage**: the spec itself. A full hit is final; otherwise its
   locks stay held as part of the answer.
2. **Cross-TP stage**: `cross_tp_spec(start, held)` rewrites the rows from
   the first missed chunk on into source keys and layouts, keeping the
   spec's policy and tier filters, at `HIGH` priority. A miss releases its
   locks and the same-TP stage answers.
3. **Merge**: the view cuts the cross-TP hit at the first chunk with a
   source the retrieve cannot read (an L1 without local host bytes: GDS, a
   peer's objects, a CXL borrow, by the assembled engine's own
   `has_local_host_bytes`) and releases the locks past the cut. `merge`
   appends the rest to the same-TP hit, counted as L2 hits, with its read
   plan.

The view returns the storage manager's handle of the first stage and
answers `query`/`wait` for it from the merged result, once. The engine's
polls move the stages on: `query_prefetch_status` takes a finished stage's
result and submits the next one without blocking; `wait_prefetch_status`
waits on the current stage until the result is known or `timeout`, which
covers every stage, runs out. No thread waits for a stage, at the cost of
one poll's latency between stages.

### Locks and failures

Every source key is locked once per plan entry that names it (the
cross-TP spec's `num_kv_readers`, derived from the same plan), so the merged
result needs no further locking. The read plan's consumers release them
([Read plan](#read-plan)); the view adds two cases:

- **A request that ends** with its lookup unconsumed abandons it through
  the view (`abandon_prefetch_task`), which hands back the same-TP stage's
  locks as the storage manager does, while that stage runs, and abandons a
  cross-TP stage that has no merged result: a running one releases its
  locks when it finishes, a finished one the view releases. The same-TP
  stage's locks once the view took its result, and a merged result's,
  wait for the read-lock TTL.
- **A failure** in the cross-TP stage, including while folding its result
  (which the storage manager hands out once), is logged, its locks are
  released and the same-TP stage answers.

`free_lookup_locks` on a lookup whose cross-TP stage is still running
returns at once, as for any running prefetch: its locks wait for a later
poll or the read-lock TTL.

## Part 2: The TP plan

### Problem

1. **Keys do not match.** `ObjectKey.kv_rank` packs `world_size`, so a
   lookup at TP=B never finds objects P wrote at TP=A.
2. **Shapes do not match.** Each rank stores only its shard: per kernel
   group, a dense `[kv_size, L, T, local_heads * head_elems]`, and the copy
   paths use one shape for both sides.

Pure MLA has only the key problem (its latent is stored once per TP group,
keyed by the group's first rank); it needs a rekey, not a reshard, and phase
1 does neither.

### Decision: reshard in the retrieve copy

The store path is unchanged. The lookup pulls the A objects unchanged into
D's L1, and each rank's retrieve copies the head spans it owns straight into
its staging slot. No B object is ever built.

- **No extra pass over the bytes.** The first version resharded on D's CPU
  into new B objects; that copy was about half the cross-TP TTFT (0.8 s of
  1.7 s at 124k tokens, Llama-3.1-8B over RDMA) and queued under
  concurrency. The retrieve already moves every byte once from L1 to the
  GPU; slicing heads there costs no extra pass, memory or CPU bandwidth.
- **It composes with direct GPU retrieval.** A plan entry names a key and a
  byte range of its rows, not a host address, so sources in GPU memory
  (GDR) become device-to-device copies.
- **TP stays in the planner.** The retrieve sees byte spans, so other
  shardings reuse it.

The copy is a strided slice, not a transpose: with heads innermost in a
row, a rank's heads are one contiguous run of each token row.

```
A=1 -> B=2: dst_b[kv, l, t, :] = src[kv, l, t, b*n*e : (b+1)*n*e]   (slice)
A=2 -> B=1: dst[kv, l, t, :]   = concat_a src_a[kv, l, t, :]         (concat)
```

Each run is small (Qwen3-0.6B: 1 KiB per token and layer at TP2), so P2P
pulls whole objects and each rank's retrieve reads its slice.

### Head mapping

An object does not record which KV heads it holds. With H the model's KV
head count, both TP sizes must divide H, and rank `r` holds heads
`[r * H/tp, (r + 1) * H/tp)`. `plan_head_reshard` walks a destination
rank's heads and takes each from the source rank that holds it; each
(destination rank, source rank) pair is one plan entry and one lock.

```
H=8, A=2, B=4: b=3 <- a=1 heads 2..3                  a=1 is read by b=2, b=3: 2 locks
H=8, A=4, B=2: b=1 <- a=2 heads 0..1, a=3 heads 0..1  each a is read by one b: 1 lock
```

`head_row_spans` turns a pair into byte spans per kernel group, and
`reshard_layout_desc` derives the source object layout from the reader's.

A TP size above H is not supported, by choice: ranks then replicate heads by
the engine's own rule, and adding that rule would tie the store format to
one engine.

vLLM sends H as the `total_num_kv_heads` layout hint, only when the reshard
is valid: not MLA, hybrid or attention-free (`vllm_layout_hints`), and
server world size equal to TP with DCP=1 (`register_kv_caches`). Without
the hint the cross-TP stage is off. The shape alone cannot tell a rank
holding one of H = tp heads from one holding a replicated head.

These checks cover registrations on this server. A source TP size reachable
only through L2 or P2P has no registration here, and an object key names
only its world size and rank: a TP=1/PP=2 source writes keys and sizes
identical to a TP=2 source's. Reading such objects is an operator contract,
not a check: the source engines are plain TP with the reader's model, dtype,
head size and KV format (see the server flag's constraints).

The spans assume an object row is the rank's heads one after another, each
of the same width. The store kernel gives such rows for every per-layer
attention format (split, fused-packed or single K/V, NHD or HND,
blocks-first or not, cross-layer), which a GPU test checks format by
format. Registration drops the head count (so the planner neither reads nor
serves that KV) for kernel groups that may not (`rows_split_by_head`): an
MLA format, per-block scales, a folded block axis, compressed tokens,
recurrent state, a connector-private extra group, or a head count other
than the rank's.
The registry keeps a pair's head count only while every registration of
it reports the same one: an engine-driven or qstore registration of the
same model and world size, which reports none, clears it until the pair is
dropped.

### Read plan

What the lookup hands the retrieve for chunks it did not hit in the asking
form, one entry per destination key:

```python
ReadPlan = dict[ObjectKey, tuple[RowSegment, ...]]  # destination key -> sources
RowSegment(src_key, spans)              # spans: one RowSpan per kernel group
RowSpan(src_offset, dst_offset, width)  # bytes, in every token row of the group
```

A span copies `width` bytes from `src_offset` of every source row to
`dst_offset` of every destination row; each kernel group has its own row
width, hence one span per group. A key without an entry is read as itself.
For H=8, A=1, B=2, bf16, head size 128, rank 1's key of chunk c gets

```
B(c, rank 1) -> (RowSegment(A(c, rank 0), (RowSpan(1024, 0, 1024),)),)
```

The merged `PrefetchResult` carries the plan; `LookupModule` records it in
the session with the hit length and L1 owners, and the next lookup clears
it. About 1,000 entries for 124k tokens at `chunk_size=256` and TP2.

Two consumers of the lookup's locks expand its keys through the plan, so
a source key read by several keys is released once per read:

- **Retrieve** replaces each key that has an entry with the entry's source
  keys, reads them, and releases one lock per key it read.
- **`free_lookup_locks`** expands the keys of its range the same way. An
  extra range may belong to an earlier lookup of the request that a
  re-lookup replaced (vLLM's prefix cache shrank), so the session keeps the
  lock set (start, hit, locked groups, L1 owners, read plan) of the last
  four replaced lookups that hit. A range is released with the lookup that
  started and ended there (the current one, else the newest replaced one,
  once); a tail of the current hit with the current lookup. A range of no
  kept lookup is left to the read-lock TTL: guessing its locks could strip
  another reader's. A free with extra ranges forgets the kept lock sets: it
  names every range they left. A free without them (a multi-server tail
  free) keeps them.

The other consumers (the engine-driven transfer, server modules such as
qstore) read and release the keys as stored, so a plan is made only where
they cannot run: whatever makes plans must refuse those configurations.

### Retrieve

The retrieve wraps a planned key's source objects and spans in an
`AssembledChunk`, which the `ASSEMBLED_DMA` engine stages with one H2D copy
per (source, kernel group); the slot then holds an ordinary B chunk
and the block kernel is unchanged. See "Assembled DMA" in
`lmcache_driven_transfer_copy_paths.md` for the copy and why it never takes
the direct path.

### Cost

On one H200 node, Qwen3-4B P/D, p50 TTFT: TP1 to TP2 matches or beats TP2
to TP2 up to 16k tokens x 32 requests and 32k x 8 (16k x 32: 1.94 s vs
2.54 s). At 16k x 64 and more its speed is that of the assembled DMA
under load: staged batch by batch from Python it was 12-43% slower; see
"Assembled DMA" in `lmcache_driven_transfer_copy_paths.md` for the path
that queues a run in one call. These runs copied pinned sources by pointer
with a native 2-D copy. The strided tensor copy, the engine's path when it
has no such copy, gathers each span on the host first; it was not measured
under load.

### Lifetime of the source objects

Pulled source objects follow the L2 prefetch policy like any L2 load. By
default they stay in D's L1 until eviction, so a repeated prefix hits the
cross-TP stage in L1 and reshards again in each retrieve; with
`--l2-prefetch-policy skip_l1` L1 deletes one when its last reading rank
releases it. A objects that a TP=A engine on this server wrote stay under
either policy.

## Configuration and constraints

```bash
lmcache server ... --hetero-tp-source-world-size 1
```

The TP size the other engine stores at; the operator sets it (phase 1 has
no discovery). A lookup at that TP skips the cross-TP stage. Constraints:

- Attention-only, non-MLA models without sliding-window object groups,
  under LMCache-driven transfer (the engine-driven registration sends no
  head count). vLLM only: SGLang sends no head count.
- The server refuses the flag with another `--supported-transfer-mode` or
  any `--server-module`: those read a lookup's locks as stored, not through
  its read plan ([Read plan](#read-plan)).
- Both TP sizes divide the model's KV head count. One source TP per server.
- The source engines must be plain TP on one server. A key encodes only
  world size and rank: a TP=1/PP=2 source stores keys and sizes identical to
  a TP=2 source's, and the retrieve would write wrong KV. A source registered
  on the same server is checked (same head count and the derived layout per
  object group, or no plan); one registered only elsewhere (P2P) is not, and
  the flag's help says so.
- Both sides produce the same LMCache object layout: model, dtype, head
  size, KV format and `chunk_size`.

## Verification

- **E2E**, native PD on one node (two servers, NIXL P2P, `chunk_size=256`,
  a 2064-token prompt): every ordered TP pair in {1, 2, 4} on Qwen3-0.6B and
  TP1 to TP2 and back on Qwen2.5-1.5B hit 2048/2064 tokens on D, including
  with D already holding 2 of 8 chunks at its own TP. D's first-token top-5
  logprobs matched a cold D run within same-TP noise; a deliberately broken
  plan produced garbage text.
- **Unit**: a retrieve that follows a read plan equals one from the
  equivalent B objects, bit for bit, for every pair; the planner's lock
  counts equal the reads all B ranks' retrieves make, and
  `free_lookup_locks` releases the same set.
- **Per format**: for each per-head KV format of the CUDA block kernel, in
  bf16 and fp8, source ranks stored by the kernel and assembled by the
  planner's head spans load into exactly the destination rank's heads, for
  TP 1->2, 2->1, 4->2 and 2->4.

## TODOs

- **Source TP from the request (PD).** P's connector returns its KV world
  size in `kv_transfer_params`, the proxy forwards it, and D passes it in the
  lookup instead of `--hetero-tp-source-world-size`. The same channel can
  name the P instance for xPyD, and the cross-TP stage can then read only
  P's `REMOTE` tier.
- **One lookup instead of two stages.** A prefetch spec could mark B's rows
  and A's rows as alternatives (a chunk hits when every row of either one
  hits), saving the second round of L1 checks and L2/P2P queries and the
  view's stage state. Needs a storage manager API change; measure the
  second stage's share of TTFT first.
- **Sources outside local host memory** (GDS, peer-owned, CXL borrow) give
  no cross-TP hit today. For GDS, read the whole object into a GPU slot and
  pick the heads there; for a peer, let the NIC DMA engine fetch only the
  reader's spans.
- **A direct-path variant of the retrieve** would skip the block kernel but
  turn each (kv, layer, block) entry into one entry per source, multiplying
  the CPU cost that was the bottleneck (the GIL). Worth measuring only for a
  workload short on SMs with CPU to spare.
- **Verify a remote source.** A P2P RPC that returns a peer's registered
  world sizes and their deployment (TP, PP, DCP, head count, dtype, KV
  format) would let the planner refuse a source that is not plain TP with
  the same layout, and discover the source TP.
- **Interleaved hits.** The answer is a same-TP prefix plus a cross-TP run.
  A prompt whose chunks alternate between the two forms (a multi-turn
  conversation stored partly by each engine) hits only up to the first
  switch back.

## Next phases

| Phase | Content |
| --- | --- |
| 2 | GDN and Mamba2 recurrent groups, and hybrid subpaged attention: a per-kernel-group shard description (GDN conv is `[q\|k\|v]_local`, ssm splits by v heads), as another planner that emits row spans. chunk_size must be a multiple of both engines' block sizes. Sliding-window groups need the retrieve's window-aware skips. |
